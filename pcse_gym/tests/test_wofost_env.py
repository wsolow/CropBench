"""Smoke tests for WofostEnv against the mock batched engine (N >= 2, per the project rule)."""
import torch

from pcse_gym import ActionConfig, RewardConfig, WofostEnv, WofostEnvConfig
from pcse_gym.engine import APPLY_N, IRRIGATE
from pcse_gym.testing import MockBatchedEngine


def make(mode="discrete", n=3, **kw):
    cfg = WofostEnvConfig(n_envs=n, dtype=torch.float64, action=ActionConfig(mode=mode), **kw)
    return WofostEnv(cfg, lambda c: MockBatchedEngine(c.n_envs, c.device, c.dtype))


def test_spaces_from_config():
    env = make("discrete")
    assert env.single_action_space.n == 1 + 3 + 3          # no-op + 3 irrigation + 3 N levels
    assert env.observation_space.shape == (3, 10)
    env = make("continuous")
    assert env.single_action_space.shape == (2,)
    assert env.action_space.shape == (3, 2)


def test_reset_and_discrete_step_send_signals():
    env = make("discrete")
    obs, info = env.reset()
    assert obs.shape == (3, 10) and isinstance(obs, torch.Tensor)
    actions = torch.tensor([0, 2, 5])   # no-op, irrigation level 2, N level 2
    obs, r, term, trunc, info = env.step(actions)
    assert r.shape == term.shape == trunc.shape == (3,)
    sig = dict(env.engine.signals)
    assert torch.equal(sig[IRRIGATE]["amount"], torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64))
    assert torch.equal(sig[APPLY_N]["N_amount"], torch.tensor([0.0, 0.0, 40.0], dtype=torch.float64))


def test_termination_truncation_and_partial_reset():
    env = make("discrete", max_steps=10)
    env.reset()
    for _ in range(10):
        _, _, term, trunc, _ = env.step(torch.zeros(3, dtype=torch.long))
    assert trunc.all() and not term.any()
    env.engine._state["day"][0] = 1e9          # finish env 0
    _, r, term, _, _ = env.step(torch.zeros(3, dtype=torch.long))
    assert term[0] and not term[1:].any() and r[0] == 0
    env.reset(options={"reset_mask": torch.tensor([True, False, False])})
    assert not env.engine.terminated[0]


def test_gradient_flows_to_continuous_actions():
    env = make("continuous", reward=RewardConfig(irrigation_cost=0.1, fertilizer_cost=0.01))
    env.reset()
    a = torch.full((3, 2), 1.0, dtype=torch.float64, requires_grad=True)
    total = 0
    for _ in range(5):
        _, r, _, _, _ = env.step(a)
        total = total + r.sum()
    total.backward()
    assert a.grad is not None and torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
