"""Round 2: per-field clocks, partial resets and multi-year weather.

* A batch mixing seasons of different years (1976 and 1984/85 scenarios) reproduces the golden
  traces of every scenario (per-env dates, day of year, crop calendars, timed events).
* Every env receives the weather of its own date (checked against the scalar provider every day),
  also after resets to other years; envs on the same date get identical weather.
* ``Engine.reset(mask, ...)`` restarts only the masked envs: a restarted env reproduces a fresh run
  (golden trace and bit-identical to an un-reset engine), the other envs stay bit-identical.
"""
import datetime as dt

import pytest
import torch

import harness
from harness import GOLDEN_DIR
from harness.batch_trace import LIB, run_group, compare_scenario, compare_outputs, snapshot
from harness.inputs import build_inputs
from harness.scenarios import batch_groups, KNIFE_EDGE

WVARS = ("IRRAD", "TMIN", "TMAX", "VAP", "RAIN", "WIND", "E0", "ES0", "ET0")


def _check_golden(name, df, eng, i):
    res = compare_scenario(name, df)
    outs = compare_outputs(name, eng, i)
    ok = res["ok"] and not any(outs.values())
    if not ok and name in KNIFE_EDGE:
        alt = GOLDEN_DIR / "_alt"
        res = compare_scenario(name, df, golden_dir=alt)
        outs = compare_outputs(name, eng, i, golden_dir=alt)
        ok = res["ok"] and not any(outs.values())
    return ok, (res["first"], {k: v[:2] for k, v in outs.items() if v})


def _engine(scs):
    built = [build_inputs(sc, LIB) for sc in scs]
    return built[0][0]([b[1] for b in built], built[0][2], [b[3] for b in built], dtype=torch.float64)


def _check_weather(eng):
    """drv of every running env equals the scalar provider's value on that env's date."""
    wdp = eng.weatherdataprovider.provider
    dates = eng.day.dates()
    running = eng.ctx.masks["env"].tolist()
    for v in WVARS:
        t = getattr(eng.drv, v).tolist()
        for i, d in enumerate(dates):
            if running[i]:
                ref = getattr(wdp(d), v)
                assert abs(t[i] - ref) <= 1e-12 * max(1., abs(ref)), (v, i, d, t[i], ref)
    return dates


def _mixed_scenarios(config):
    a = batch_groups()[(config, "NL_1976")]
    b = batch_groups()[(config, "NL_8485")][:3]
    return [b[0], a[0], b[1], a[1], b[2], a[2]]       # interleaved years


@pytest.mark.parametrize("config", ["Wofost81_NWLP_CWB_CNB", "Wofost81_WLP_MLWB"])
def test_mixed_years_match_golden(config):
    scs = _mixed_scenarios(config)
    eng, scs, dfs = run_group(config, None, scenarios=scs)
    assert len({d.year for d in eng.agromanager.start_dates}) >= 2
    bad = {}
    for i, (sc, df) in enumerate(zip(scs, dfs)):
        ok, info = _check_golden(sc.name, df, eng, i)
        if not ok:
            bad[sc.name] = info
    assert not bad, bad


def test_weather_follows_each_env_date():
    scs = _mixed_scenarios("Wofost81_NWLP_CWB_CNB")
    eng = _engine(scs + scs[:1])                     # last env repeats env 0 (same dates)
    years = set()
    steps = 0
    while eng.timer.any_running() and steps < 60:
        dates = _check_weather(eng)
        years |= {d.year for d in dates}
        for v in WVARS:
            t = getattr(eng.drv, v)
            assert torch.equal(t[0], t[-1])           # repeated season: identical weather
        eng._run()
        steps += 1
    assert {1976, 1984} <= years


def test_reset_to_other_years_gets_their_weather():
    scs = batch_groups()[("Wofost81_NWLP_CWB_CNB", "NL_8485")][:3]
    eng = _engine(scs)
    wdp = eng.weatherdataprovider
    am = eng.agromanager
    b_start, b_end = am.start_dates[1], am.end_dates[1]
    shifts = wdp.valid_year_shifts(b_start, b_end)
    assert 0 in shifts and len(shifts) >= 2
    for _ in range(30):
        eng._run()
    target = b_start.year + [s for s in shifts if s != 0][0]
    before = [list(x) for x in zip(*[getattr(eng.drv, v).tolist() for v in WVARS])]
    eng.reset([False, True, False], years=target)
    # the reset env restarts at the shifted campaign start, the others are unchanged
    assert eng.day.dates()[1] == b_start.replace(year=target)
    assert eng.agromanager.start_dates[1].year == target
    assert eng.agromanager._cc_start.tolist()[1] == \
        am._scalar[1].crop_calendars[0].crop_start_date.toordinal()
    after = [list(x) for x in zip(*[getattr(eng.drv, v).tolist() for v in WVARS])]
    assert after[0] == before[0] and after[2] == before[2]
    for _ in range(40):
        _check_weather(eng)
        eng._run()
    # random reset: a valid year, reproducible with a generator
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    eng.reset([True, False, False], generator=g1)
    y1 = eng.agromanager.start_dates[0].year
    eng.reset([True, False, False], generator=g2)
    assert eng.agromanager.start_dates[0].year == y1
    s0, e0 = eng._base_span(0)
    assert y1 - s0.year in wdp.valid_year_shifts(s0, e0)
    _check_weather(eng)


@pytest.mark.parametrize("config,steps", [("Wofost81_NWLP_CWB_CNB", None),
                                          ("Wofost81_NWLP_MLWB_SNOMIN", 160)])
def test_partial_reset_reproduces_fresh_run(config, steps):
    """Env R is restarted (same year) after 120 days: from then on it must equal a fresh engine
    step by step (bitwise), match its golden trace (full season), and the other envs must stay
    bit-identical to an engine without reset."""
    scs = batch_groups()[(config, "NL_8485")]
    R = 2
    fresh, ref, rst = _engine(scs), _engine(scs), _engine(scs)
    for _ in range(120):
        ref._run(); rst._run()
    rst.reset([i == R for i in range(len(scs))], years=rst.agromanager.start_dates[R].year)
    rows = [snapshot(rst)[R]]
    k = 0
    while rst.timer.any_running() and (steps is None or k < steps):
        done = rst.terminated.tolist()
        snap_f = snapshot(fresh)
        snap_rs = snapshot(rst)
        snap_ref = snapshot(ref)
        assert repr(snap_rs[R]) == repr(snap_f[R]), ("reset env differs from fresh run", k)
        for i in range(len(scs)):
            if i != R and not done[i]:
                assert repr(snap_rs[i]) == repr(snap_ref[i]), ("other env changed", i, k)
        fresh._run(); rst._run(); ref._run()
        if not done[R]:
            rows.append(snapshot(rst)[R])
        k += 1
    if steps is None:
        import pandas as pd
        ok, info = _check_golden(scs[R].name, pd.DataFrame(rows), rst, R)
        assert ok, info
        assert rst.get_summary_output()[R] == fresh.get_summary_output()[R]
        assert rst.get_terminal_output()[R] == fresh.get_terminal_output()[R]
        others = [i for i in range(len(scs)) if i != R]
        assert [rst.get_terminal_output()[i] for i in others] == [ref.get_terminal_output()[i] for i in others]
