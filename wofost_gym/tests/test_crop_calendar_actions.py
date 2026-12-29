"""Planting and harvesting actions (action.calendar): the plant/harvest actions send crop_start /
crop_finish to the engine, and a season driven by them equals the season driven by a crop calendar
with the same dates."""

import datetime as dt

import pytest
import torch
import yaml
from wofost_gym import ObsVar, WofostEnv, make_env
from wofost_gym.factory import make_config
from wofost_gym.config import DATA_DIR

OBS = [ObsVar(v, fill=float("nan")) for v in ["DVS", "LAI", "TAGP", "TWSO", "SM", "NAVAIL", "RD"]]
NAN = -999.0


def _calendar_file(tmp_path, base, plant, harvest):
    """Copy of agromanagement ``base`` whose calendar sows on ``plant`` and harvests on ``harvest``."""
    d = yaml.safe_load((DATA_DIR / "agromanagement" / base).read_text())
    for camp in d["AgroManagement"]:
        for v in camp.values():
            if v and v.get("CropCalendar"):
                v["CropCalendar"].update(crop_start_date=plant, crop_end_type="harvest", crop_end_date=harvest)
    p = tmp_path / f"calendar_{plant}_{harvest}_{base}"
    p.write_text(yaml.safe_dump(d))
    return str(p)


def _run(env, plant=None, harvest=None):
    """Run to termination; plant/harvest on the given dates (each action acts on the next day)."""
    names = env.action_names
    obs, _ = env.reset()
    rows, planted, harvested = [obs], [], []
    while True:
        tomorrow = env.engine.day.dates()[0] + dt.timedelta(days=1)
        a = names.index("plant") if tomorrow == plant else names.index("harvest") if tomorrow == harvest else 0
        obs, _, term, trunc, info = env.step(torch.full((env.num_envs,), a))
        rows.append(obs)
        if "planted" in info and info["planted"].any():
            planted.append(tomorrow)
        if "harvested" in info and info["harvested"].any():
            harvested.append(tomorrow)
        if bool((term | trunc).all()):
            return torch.nan_to_num(torch.stack(rows), NAN), planted, harvested


CASES = [
    ("Wofost81_NWLP_CWB_CNB", "ww103_NL_8485.yaml", dt.date(1984, 11, 20), dt.date(1985, 7, 10)),
    ("Wofost81_WLP_CWB", "maize_NL_8485.yaml", dt.date(1985, 5, 15), dt.date(1985, 9, 12)),
    ("Wofost81_NWLP_MLWB_SNOMIN", "barley_NL_8485.yaml", dt.date(1985, 4, 9), dt.date(1985, 8, 7)),
    # emergence start type, calendar with its own harvest date (ignored with harvest actions)
    ("Wofost81_WLP_MLWB", "ww106_emerg_harvest_NL_8485.yaml", dt.date(1984, 11, 5), dt.date(1985, 7, 25)),
]


@pytest.mark.parametrize("model,agro,plant,harvest", CASES)
def test_actions_equal_calendar(tmp_path, model, agro, plant, harvest):
    kw = dict(n_envs=2, dtype=torch.float64, observation=OBS)
    act = make_env(model, agromanagement=agro, **kw)
    cal = make_env(
        model, agromanagement=_calendar_file(tmp_path, agro, plant, harvest), planting=False, harvesting=False, **kw
    )
    a, planted, harvested = _run(act, plant, harvest)
    b, _, _ = _run(cal)
    assert planted == [plant] and harvested == [harvest]
    assert torch.equal(a, b)
    sa, sb = act.engine.get_summary_output(), cal.engine.get_summary_output()
    for i in range(2):
        assert sa[i] == sb[i]
        assert sa[i][0]["DOH"] == harvest
        assert sa[i][0]["DOS" if "emerg" not in agro else "DOE"] == plant


def test_plant_once_and_harvest_needs_crop():
    env = make_env(n_envs=3, dtype=torch.float64, observation=OBS)
    plant, harvest = env.action_names.index("plant"), env.action_names.index("harvest")
    env.reset()
    # harvest without a crop: no signal, the season goes on
    _, _, term, _, info = env.step(torch.tensor([harvest, 0, 0]))
    assert not info["harvested"].any() and not term.any()
    _, _, _, _, info = env.step(torch.tensor([plant, plant, 0]))
    assert info["planted"].tolist() == [True, True, False]
    for _ in range(30):
        env.step(torch.zeros(3, dtype=torch.long))
    assert env.engine.crop_active.tolist() == [True, True, False]
    tagp = env.engine.get_variable("TAGP").clone()
    # a second plant action has no effect (a crop_start would re-initialise the crop to TDWI)
    _, _, _, _, info = env.step(torch.tensor([plant, 0, 0]))
    assert not info["planted"].any()
    assert (env.engine.get_variable("TAGP")[:2] >= tagp[:2]).all()
    _, _, _, _, info = env.step(torch.tensor([harvest, 0, plant]))
    assert info["harvested"].tolist() == [True, False, False] and info["planted"].tolist() == [False, False, True]
    assert env.engine.crop_active.tolist() == [False, True, True]
    # partial reset: env 0 may plant again
    env.reset(options={"reset_mask": torch.tensor([True, False, False]), "years": 1984})
    _, _, _, _, info = env.step(torch.tensor([plant, plant, plant]))
    assert info["planted"].tolist() == [True, False, False]


def test_crop_stays_after_maturity_until_harvest():
    env = make_env(n_envs=1, dtype=torch.float64, observation=OBS)
    plant, harvest = env.action_names.index("plant"), env.action_names.index("harvest")
    env.reset()
    env.step(torch.tensor([plant]))
    while env.engine.get_variable("DVS")[0] < 2.0:
        env.step(torch.tensor([0]))
    for _ in range(10):  # mature crop is not removed without a harvest
        env.step(torch.tensor([0]))
    assert env.engine.crop_active.all()
    assert env.engine.get_summary_output()[0] == []
    env.step(torch.tensor([harvest]))
    assert not env.engine.crop_active.any()
    s = env.engine.get_summary_output()[0][0]
    assert s["DOH"] == env.engine.day.dates()[0] and s["DOM"] < s["DOH"]


def test_continuous_flags():
    env = make_env(n_envs=2, dtype=torch.float64, observation=OBS, action_mode="continuous")
    env.reset()
    _, _, _, _, info = env.step(torch.tensor([[0.0, 0.0, 0.9, 0.0], [0.0, 0.0, 0.4, 0.0]], dtype=torch.float64))
    assert info["planted"].tolist() == [True, False]
    assert env.engine.crop_active.tolist() == [True, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_graph_matches_eager():
    envs = [
        make_env(n_envs=3, device="cuda", dtype=torch.float64, observation=OBS, cuda_graph=g) for g in (False, True)
    ]
    names = envs[0].action_names
    plant, harvest = names.index("plant"), names.index("harvest")
    for env in envs:
        env.reset()
    # env i plants on step 10 + 15 i and harvests on step 250 + 20 i
    for t in range(366):
        a = torch.zeros(3, dtype=torch.long, device="cuda")
        for i in range(3):
            if t == 10 + 15 * i:
                a[i] = plant
            if t == 250 + 20 * i:
                a[i] = harvest
        res = [env.step(a) for env in envs]
        for x, y in zip(res[0][:4], res[1][:4]):
            assert torch.equal(torch.nan_to_num(x, nan=NAN), torch.nan_to_num(y, nan=NAN)), t
        if bool(res[0][2].all()):
            break
    s0, s1 = (env.engine.get_summary_output() for env in envs)
    assert s0 == s1 and all(s[0]["DOH"] is not None for s in s0)


def test_reset_starts_from_zero_yield():
    """A second season on the same env scores like the first: reset must not carry the previous
    season's final yield into the next (the first growth step would then be charged for it)."""
    env = make_env("Wofost81_NWLP_CWB_CNB", agromanagement="ww103_NL_8485.yaml", n_envs=2, observation=OBS)
    plant, harvest = dt.date(1984, 11, 20), dt.date(1985, 7, 10)
    names = env.action_names

    def season_reward():
        env.reset()
        total = torch.zeros(env.num_envs)
        while True:
            tomorrow = env.engine.day.dates()[0] + dt.timedelta(days=1)
            a = names.index("plant") if tomorrow == plant else names.index("harvest") if tomorrow == harvest else 0
            _, r, term, trunc, _ = env.step(torch.full((env.num_envs,), a))
            total += r.float()
            if bool((term | trunc).all()):
                return total

    first, second = season_reward(), season_reward()
    assert float(first.min()) > 1000  # kg grain: a real season
    torch.testing.assert_close(second, first)


def test_n_limit_penalty():
    """reward.max_n (WOFOSTGym's threshold wrapper): N applied once the season total is over the
    limit scores -threshold_penalty * amount; N within the limit and other steps are unchanged."""
    env = make_env("Wofost81_NWLP_CWB_CNB", agromanagement="ww103_NL_8485.yaml", n_envs=2, observation=OBS)
    env.cfg.reward.max_n = 100.0
    names = env.action_names
    n = max((x for x in names if x.startswith("fertilization:")), key=lambda x: float(x.split(":")[1]))
    amount = float(n.split(":")[1])
    env.reset()
    rewards = []
    for _ in range(4):
        _, r, _, _, _ = env.step(torch.tensor([names.index(n), 0]))
        rewards.append(r)
    totals = [amount * (i + 1) for i in range(4)]
    for r, total in zip(rewards, totals):
        if total > 100.0:
            assert float(r[0]) == -env.cfg.reward.threshold_penalty * amount
        else:
            assert float(r[0]) > -1000
        assert float(r[1]) > -1000  # the env that applied nothing is never penalised


def _never_harvest(finish_at_maturity):
    """Plant in the first week from 15 Oct, never harvest; weekly steps. Returns the env, the weekly
    DVS and TWSO observations and the season's total reward."""
    cfg = make_config("Wofost81_NWLP_CWB_CNB", agromanagement="ww103_NL_8485.yaml", intervention_interval=7, observation=OBS)
    cfg.action.calendar.finish_at_maturity = finish_at_maturity
    env = WofostEnv(cfg)
    names = env.action_names
    env.reset()
    planted, dvs, twso, total = False, [], [], 0.0
    while True:
        d = env.engine.day.dates()[0]
        a = 0
        if not planted and d >= dt.date(d.year, 10, 15) and d.month >= 10:
            a, planted = names.index("plant"), True
        obs, r, term, trunc, _ = env.step(torch.tensor([a]))
        total += float(r[0])
        dvs.append(float(obs[0, 0]))
        twso.append(float(obs[0, 3]))
        if bool(term[0] or trunc[0]):
            return env, dvs, twso, total


def test_finish_at_maturity():
    """action.calendar.finish_at_maturity: a crop left standing ends at maturity, keeps its grain
    (the reward pays exactly the grain at maturity) and stops growing; without it, it stays."""
    env, dvs, twso, total = _never_harvest(True)
    grown = next(k for k, v in enumerate(twso) if v > 0)
    i = next(k for k in range(grown, len(twso)) if twso[k] != twso[k])  # first week the crop is gone (NaN fill)
    assert dvs[i - 1] > 1.8  # removed in the week it matured (DVS reached 2 mid-week)
    assert not bool(env.engine.crop_active[0])
    assert total == pytest.approx(env.cfg.reward.yield_weight * twso[i - 1], rel=1e-5)
    env2, dvs2, twso2, _ = _never_harvest(False)
    assert twso2[i] == twso2[i]  # the crop is still in the field the week after maturity
