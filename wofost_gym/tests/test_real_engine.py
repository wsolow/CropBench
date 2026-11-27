"""WofostEnv over full seasons: gradients, termination, partial
resets, CUDA graph mode."""

import datetime as dt

import pytest
import torch
from wofost_gym import WofostEnv
from wofost_gym.config import (
    ActionConfig,
    CropCalendarActionConfig,
    FertilizationConfig,
    IrrigationConfig,
    ObservationConfig,
    ObsVar,
)


def _cfg(make_cfg, mode="continuous", **kw):
    return make_cfg(
        n=3,
        **kw,
        observation=ObservationConfig(
            variables=[
                ObsVar("DVS", fill=-1.0),
                ObsVar("LAI", fill=0.0),
                ObsVar("SM"),
                ObsVar("NAVAIL"),
                ObsVar("TMAX", source="weather"),
            ]
        ),
        action=ActionConfig(
            mode=mode,
            irrigation=IrrigationConfig(enabled=True, max_amount=5.0),
            fertilization=FertilizationConfig(enabled=True, max_amount=100.0),
            # sown and harvested by the crop calendar of the agromanagement files
            calendar=CropCalendarActionConfig(planting=False, harvesting=False),
        ),
    )


def test_env_runs_on_batched_wofost_and_is_differentiable(make_cfg):
    env = WofostEnv(_cfg(make_cfg))
    obs, info = env.reset()
    assert obs.shape == (3, 5) and torch.isfinite(obs).all()
    total = torch.zeros(3, dtype=torch.float64)
    acts = []
    for t in range(200):
        a = torch.full((3, 2), 0.0, dtype=torch.float64)
        if 160 <= t < 170:  # June 1976 (dry): irrigation + N
            a = torch.tensor([[1.0, 10.0]] * 3, dtype=torch.float64, requires_grad=True)
            acts.append(a)
        obs, r, term, trunc, info = env.step(a)
        assert obs.shape == (3, 5) and torch.isfinite(obs).all()
        assert r.shape == (3,) and torch.isfinite(r).all()
        total = total + r
    g = torch.autograd.grad(total.sum(), acts)
    gsum = sum(x.abs().sum() for x in g)
    assert all(torch.isfinite(x).all() for x in g) and gsum > 0


def test_discrete_env_until_termination(make_cfg):
    env = WofostEnv(_cfg(make_cfg, "discrete"))
    env.reset()
    steps = 0
    while True:
        obs, r, term, trunc, info = env.step(torch.zeros(3, dtype=torch.long))
        steps += 1
        if bool(term.all()):
            break
    assert steps == 365  # 1976-01-01 .. 1976-12-31
    # finished envs get zero reward and stay terminated
    _, r, term, _, _ = env.step(torch.ones(3, dtype=torch.long))
    assert torch.equal(r, torch.zeros_like(r)) and term.all()
    # partial reset: field 0 restarts (random year with weather), the others stay terminated
    torch.manual_seed(0)
    obs, _ = env.reset(options={"reset_mask": torch.tensor([True, False, False])})
    assert env.engine.terminated.tolist() == [False, True, True]
    d0 = env.engine.day.dates()[0]
    assert (d0.month, d0.day) == (1, 1)
    for _ in range(10):
        obs, r, term, trunc, info = env.step(torch.zeros(3, dtype=torch.long))
    assert env.engine.day.dates()[0] == d0 + dt.timedelta(days=10)
    assert torch.isfinite(obs[0]).all() and not bool(term[0])
    obs, _ = env.reset()  # full reset
    assert obs.shape == (3, 5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_env_cuda_graph_matches_eager(make_cfg):
    """The same policy in eager and CUDA-graph mode gives identical observations and rewards,
    including a partial reset after termination."""
    envs = [WofostEnv(_cfg(make_cfg, device="cuda", cuda_graph=g)) for g in (False, True)]
    outs = [env.reset() for env in envs]
    assert torch.equal(outs[0][0], outs[1][0])
    for t in range(420):
        a = torch.zeros((3, 2), dtype=torch.float64, device="cuda")
        if t % 20 == 0:
            a[:, 0] = 1.0
        if t % 50 == 0:
            a[:, 1] = 20.0
        res = [env.step(a) for env in envs]
        for x, y in zip(res[0][:4], res[1][:4]):
            assert torch.equal(torch.nan_to_num(x, nan=-1.0), torch.nan_to_num(y, nan=-1.0)), t
        if bool(res[0][2][0]):
            torch.manual_seed(t)
            o0 = envs[0].reset(options={"reset_mask": torch.tensor([True, False, False])})[0]
            torch.manual_seed(t)
            o1 = envs[1].reset(options={"reset_mask": torch.tensor([True, False, False])})[0]
            assert torch.equal(o0, o1)
