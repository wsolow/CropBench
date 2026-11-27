"""WofostEnv construction, spaces, actions, truncation and resets on the real engine (N >= 2)."""

import pytest
import torch
from wofost import signals
from wofost.engine import Engine
from wofost_gym import MODEL_CONFIGS, ActionConfig, CropCalendarActionConfig, ObservationConfig, ObsVar, WofostEnv


def test_engine_built_in_init(make_cfg):
    env = WofostEnv(make_cfg())
    assert isinstance(env.engine, Engine) and type(env.engine).__name__ == "Wofost81_NWLP_CWB_CNB"
    assert env.engine.n_envs == 3 and env.engine.ctx.dtype == torch.float64


def test_spaces_from_config(make_cfg):
    env = WofostEnv(make_cfg(action=ActionConfig(mode="discrete")))
    assert env.single_action_space.n == 1 + 3 + 3 + 2  # no-op + 3 irrigation + 3 N levels + plant, harvest
    assert env.action_names[-2:] == ["plant", "harvest"]
    assert env.observation_space.shape == (3, 10)
    env = WofostEnv(make_cfg(action=ActionConfig(mode="continuous")))
    assert env.single_action_space.shape == (4,)  # irrigation, N, plant, harvest
    assert env.action_space.shape == (3, 4)
    assert env.action_names == ["irrigation", "fertilization", "plant", "harvest"]
    no_calendar = CropCalendarActionConfig(planting=False, harvesting=False)
    env = WofostEnv(make_cfg(action=ActionConfig(mode="discrete", calendar=no_calendar)))
    assert env.single_action_space.n == 1 + 3 + 3


def test_config_errors(make_cfg):
    with pytest.raises(ValueError, match="unknown model_config"):
        WofostEnv(make_cfg(model_config="NoSuchModel"))
    with pytest.raises(FileNotFoundError, match="agromanagement"):
        WofostEnv(make_cfg(agromanagement="missing.yaml"))
    with pytest.raises(ValueError, match="empty list"):
        WofostEnv(make_cfg(soil=[]))
    with pytest.raises(ValueError, match="layered soil profile"):
        WofostEnv(make_cfg(model_config="Wofost81_WLP_MLWB", soil="texture_1_coarse.yaml"))


@pytest.mark.parametrize("model", MODEL_CONFIGS)
def test_every_model_config_builds_and_steps(make_cfg, model):
    env = WofostEnv(make_cfg(model_config=model, n=2))
    assert type(env.engine).__name__ == model
    obs, _ = env.reset()
    for _ in range(5):
        obs, r, term, trunc, _ = env.step(torch.zeros(2, dtype=torch.long))
    assert obs.shape == (2, 10) and torch.isfinite(obs).all() and torch.isfinite(r).all()


def test_per_env_files_and_overrides(make_cfg):
    cfg = make_cfg(
        agromanagement=["maize204_NL_1976.yaml"] + ["potato_fontane_NL_1976.yaml"] * 2,
        soil=["texture_1_coarse.yaml", "texture_4_fine.yaml", "texture_4_fine.yaml"],
        site_overrides={"WAV": 3.0},
        soil_overrides={"RDMSOL": 90.0},
        param_overrides={"TSUM1": 777.0},
    )
    env = WofostEnv(cfg)
    pp = env.engine.parameterprovider
    assert pp.per_env("SMW") == [0.04, 0.16, 0.16]
    assert pp.per_env("WAV") == [3.0] * 3 and pp.per_env("RDMSOL") == [90.0] * 3
    assert pp.providers[1] is pp.providers[2] is not pp.providers[0]  # identical inputs share
    assert [a[0][next(iter(a[0]))]["CropCalendar"]["crop_name"] for a in env.engine._init_args[2]] == [
        "maize",
        "potato",
        "potato",
    ]


def test_layered_variables_reduced_per_field(make_cfg):
    obs_vars = [ObsVar("SM"), ObsVar("SM", layer=0), ObsVar("SM", reduce="max"), ObsVar("RFWS", reduce="min")]
    env = WofostEnv(make_cfg(model_config="Wofost81_WLP_MLWB", observation=ObservationConfig(obs_vars)))
    obs, _ = env.reset()
    sm = env.engine.get_variable("SM")
    assert sm.shape == (3, 6) and obs.shape == (3, 4)
    assert torch.allclose(obs[:, 0], sm.mean(1)) and torch.equal(obs[:, 1], sm[:, 0])
    assert torch.equal(obs[:, 2], sm.max(1).values)


def test_reset_to_given_years(make_cfg):
    env = WofostEnv(make_cfg())
    env.reset(options={"years": 1980})
    assert {d.year for d in env.engine.day.dates()} == {1980}
    env.reset(options={"years": [1981, 1982, 1983], "reset_mask": torch.tensor([True, False, True])})
    assert [d.year for d in env.engine.day.dates()] == [1981, 1980, 1983]


def test_step_before_reset_raises(make_cfg):
    env = WofostEnv(make_cfg())
    with pytest.raises(RuntimeError, match="reset"):
        env.step(torch.zeros(3, dtype=torch.long))


def test_discrete_actions_reach_engine(make_cfg):
    env = WofostEnv(make_cfg(action=ActionConfig(mode="discrete")))
    obs, info = env.reset()
    assert obs.shape == (3, 10) and isinstance(obs, torch.Tensor) and info["reset_mask"].all()
    calls = []
    apply = env.engine.apply_action
    env.engine.apply_action = lambda sig, **kw: (calls.append((sig, kw)), apply(sig, **kw))[1]
    obs, r, term, trunc, info = env.step(torch.tensor([0, 2, 5]))  # no-op, irrigation 1 cm, 40 kg N
    assert r.shape == term.shape == trunc.shape == (3,)
    sent = dict(calls)
    f64 = dict(dtype=torch.float64)
    assert torch.equal(sent[signals.irrigate]["amount"], torch.tensor([0.0, 1.0, 0.0], **f64))
    assert torch.equal(sent[signals.apply_n]["N_amount"], torch.tensor([0.0, 0.0, 40.0], **f64))
    # the queued actions were applied during the simulated day: irrigation rate = amount * efficiency
    assert torch.allclose(env.engine.get_variable("RIRR"), torch.tensor([0.0, 0.7, 0.0], **f64))


def test_truncation(make_cfg):
    env = WofostEnv(make_cfg(max_steps=10, intervention_interval=2))
    env.reset()
    for k in range(10):
        _, _, term, trunc, _ = env.step(torch.zeros(3, dtype=torch.long))
        assert bool(trunc.all()) == (k == 9) and not term.any()
    assert (env.engine.day.dates()[0] - env.engine.day.dates()[0].replace(month=1, day=1)).days == 20


def test_full_reset_restarts_original_inputs(make_cfg):
    env = WofostEnv(make_cfg(action=ActionConfig(mode="continuous")))
    o0, _ = env.reset()
    d0 = env.engine.day.dates()
    for _ in range(40):
        env.step(torch.tensor([[1.0, 5.0, 1.0, 0.0]] * 3, dtype=torch.float64))  # plant on day 1
    assert env.engine.day.dates() != d0
    o1, _ = env.reset()
    assert env.engine.day.dates() == d0
    assert torch.equal(torch.nan_to_num(o0, nan=-1.0), torch.nan_to_num(o1, nan=-1.0))


def test_close_then_reset_rebuilds_engine(make_cfg):
    env = WofostEnv(make_cfg())
    env.reset()
    env.close()
    assert env.engine is None
    obs, _ = env.reset()
    assert isinstance(env.engine, Engine) and obs.shape == (3, 10)
