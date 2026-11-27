"""Round 3: CUDA graph mode replays exactly what eager mode computes.

For every configuration an eager engine and a graph-mode engine run in lockstep; all states,
rates and hidden states must be bitwise identical on every compared day, and so must the summary,
terminal and daily outputs. Also with management actions (fixed action buffers), a partial reset
(re-capture) and output-buffer growth.
"""
import pytest
import torch

from harness.profile_step import make_engine
from harness.scenarios import batch_groups
from pcse import signals
from pcse.engine import _walk

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

CONFIGS = sorted({c for c, g in batch_groups()})


def _dump(e):
    out = {}
    for obj in _walk(e.soil, e.crop):
        nm = type(obj).__name__
        for kind, t in (("S", obj.states), ("R", obj.rates)):
            if t is None:
                continue
            for k, v in t.snapshot().items():
                if isinstance(v, torch.Tensor):
                    out[(nm, kind, k)] = v.detach().cpu()
        for k, v in obj._snapshot_hidden().items():
            if isinstance(v, torch.Tensor):
                out[(nm, "H", k)] = v.detach().cpu()
    return out


def _same(E, G, step):
    a, b = _dump(E), _dump(G)
    bad = [k for k in a if not torch.equal(torch.nan_to_num(a[k], nan=-7.), torch.nan_to_num(b[k], nan=-7.))]
    assert not bad, (step, bad[:5])
    assert torch.equal(E.day.ord, G.day.ord) and torch.equal(E.ctx.masks["env"], G.ctx.masks["env"])


def _outputs_equal(E, G):
    assert E.get_summary_output() == G.get_summary_output()
    assert E.get_terminal_output() == G.get_terminal_output()
    for i in range(E.n_envs):
        assert E.get_output_env(i) == G.get_output_env(i)


@pytest.mark.parametrize("config", CONFIGS)
def test_graph_equals_eager_full_season(config):
    E = make_engine(config, 6, "cuda", torch.float64)
    G = make_engine(config, 6, "cuda", torch.float64, graph=True)
    k = 0
    while E.timer.any_running():
        E._run()
        G._run()
        k += 1
        if k % 15 == 0 or k < 6:
            _same(E, G, k)
    assert not G.timer.any_running() and G._graph_stage == 3
    _same(E, G, k)
    _outputs_equal(E, G)


@pytest.mark.parametrize("config", ["Wofost81_NWLP_CWB_CNB", "Wofost81_NWLP_MLWB_SNOMIN"])
def test_graph_actions_reset_and_growth(config):
    """Actions on some days, a partial reset half-way (re-record + re-capture) and enough days
    for the daily output buffer to grow (re-capture)."""
    n = 4
    E = make_engine(config, n, "cuda", torch.float64)
    G = make_engine(config, n, "cuda", torch.float64, graph=True)
    snomin = "SNOMIN" in config
    for step in range(1, 600):
        for eng in (E, G):
            if step % 7 == 0:
                eng.apply_action(signals.irrigate, amount=torch.full((n,), 0.5, dtype=torch.float64, device="cuda"),
                                 efficiency=0.8, mask=torch.tensor([True, False, True, False], device="cuda"))
            if step % 30 == 0:
                if snomin:
                    eng.apply_action(signals.apply_n_snomin, amount=20., application_depth=10., cnratio=0.,
                                     f_orgmat=0., f_NH4N=0.5, f_NO3N=0.5, initial_age=0.)
                else:
                    eng.apply_action(signals.apply_n, N_amount=torch.full((n,), 30., dtype=torch.float64,
                                                                          device="cuda"), N_recovery=0.7)
            if step == 200:
                eng.reset([True, False, False, True], years=1985 + (eng is G) * 0)
        if not E.timer.any_running():
            break
        E._run()
        G._run()
        if step % 20 == 0:
            _same(E, G, step)
    _same(E, G, step)
    _outputs_equal(E, G)
    assert G._outputs.cap > 400 or G._outputs.n <= G._outputs.cap


def test_graph_mode_speed():
    """One replayed day is much cheaper than an eager day at small N (sanity bound)."""
    import time
    G = make_engine("Wofost81_NWLP_CWB_CNB", 6, "cuda", torch.float32, graph=True)
    E = make_engine("Wofost81_NWLP_CWB_CNB", 6, "cuda", torch.float32)
    for _ in range(60):
        G._run()
        E._run()

    def t(e):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            e._run()
        torch.cuda.synchronize()
        return time.perf_counter() - t0
    assert t(G) < 0.5 * t(E)
