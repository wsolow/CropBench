"""RslRlVecEnv: rsl_rl VecEnv interface over WofostEnv (TensorDict obs, autoreset, discrete/continuous)."""

import pytest
import torch

pytest.importorskip("rsl_rl")
from pcse_gym import WofostEnv, config_from_dict, config_to_dict  # noqa: E402
from pcse_gym.config import ActionConfig  # noqa: E402
from pcse_gym.rsl_rl_env import RslRlVecEnv  # noqa: E402


def test_discrete_interface_and_autoreset(make_cfg):
    env = RslRlVecEnv(WofostEnv(make_cfg(n=3)), randomize_years=False)
    obs = env.get_observations()
    assert obs["policy"].shape == (3, 10) and obs["policy"].dtype == torch.float32
    assert env.num_actions == 9 and env.discrete
    assert env.max_episode_length == 366  # 1976-01-01 .. 1976-12-31
    plant = env.env.action_names.index("plant")
    obs, rew, dones, extras = env.step(torch.full((3, 1), float(plant)))
    assert rew.shape == dones.shape == (3,) and set(extras) == {"time_outs", "log"}
    steps = 1
    while not dones.any():
        obs, rew, dones, extras = env.step(torch.zeros(3, 1))
        steps += 1
    assert steps == 365 and dones.all()
    assert extras["log"]["/episode/length"].tolist() == [365.0] * 3
    # finished envs were reset into a new season
    assert not env.env.engine.terminated.any() and env.episode_length_buf.tolist() == [0, 0, 0]
    assert torch.isfinite(obs["policy"]).all()


def test_continuous_interface(make_cfg):
    env = RslRlVecEnv(WofostEnv(make_cfg(n=2, action=ActionConfig(mode="continuous"))))
    assert env.num_actions == 4 and not env.discrete
    obs, rew, dones, extras = env.step(torch.zeros(2, 4))
    assert obs["policy"].shape == (2, 10) and rew.dtype == torch.float32


def test_config_to_dict_roundtrip(make_cfg):
    cfg = make_cfg(n=2)
    assert config_from_dict(config_to_dict(cfg)) == cfg
