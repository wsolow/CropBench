"""WofostEnv on the real batched PCSE engine (CropBench). Skipped if pcse/harness are unavailable."""
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "_path"))
harness = pytest.importorskip("harness")
pytest.importorskip("pcse")

from harness.inputs import build_inputs           # noqa: E402
from harness.scenarios import batch_groups         # noqa: E402
from pcse_gym import WofostEnv                     # noqa: E402
from pcse_gym.config import (WofostEnvConfig, ActionConfig, IrrigationConfig,  # noqa: E402
                             FertilizationConfig, ObservationConfig, ObsVar)


def _factory(cfg):
    scs = batch_groups()[(cfg.model_config, "NL_1976")][: cfg.n_envs]
    built = [build_inputs(sc, "pcse") for sc in scs]
    return built[0][0]([b[1] for b in built], built[0][2], [b[3] for b in built],
                       dtype=cfg.dtype, device=cfg.device, cuda_graph=cfg.cuda_graph)


def _cfg(mode="continuous"):
    return WofostEnvConfig(
        n_envs=3, model_config="Wofost81_NWLP_CWB_CNB", dtype=torch.float64,
        observation=ObservationConfig(variables=[ObsVar("DVS", fill=-1.0), ObsVar("LAI", fill=0.0),
                                                 ObsVar("SM"), ObsVar("NAVAIL"),
                                                 ObsVar("TMAX", source="weather")]),
        action=ActionConfig(mode=mode, irrigation=IrrigationConfig(enabled=True, max_amount=5.0),
                            fertilization=FertilizationConfig(enabled=True, max_amount=100.0)))


def test_env_runs_on_batched_pcse_and_is_differentiable():
    env = WofostEnv(_cfg(), _factory)
    obs, info = env.reset()
    assert obs.shape == (3, 5) and torch.isfinite(obs).all()
    total = torch.zeros(3, dtype=torch.float64)
    acts = []
    for t in range(200):
        a = torch.full((3, 2), 0.0, dtype=torch.float64)
        if 160 <= t < 170:          # June 1976 (dry): irrigation + N
            a = torch.tensor([[1.0, 10.0]] * 3, dtype=torch.float64, requires_grad=True)
            acts.append(a)
        obs, r, term, trunc, info = env.step(a)
        assert obs.shape == (3, 5) and torch.isfinite(obs).all()
        assert r.shape == (3,) and torch.isfinite(r).all()
        total = total + r
    g = torch.autograd.grad(total.sum(), acts)
    gsum = sum(x.abs().sum() for x in g)
    assert all(torch.isfinite(x).all() for x in g) and gsum > 0


def test_discrete_env_until_termination():
    env = WofostEnv(_cfg("discrete"), _factory)
    env.reset()
    steps = 0
    while True:
        obs, r, term, trunc, info = env.step(torch.zeros(3, dtype=torch.long))
        steps += 1
        if bool(term.all()):
            break
    assert steps == 365       # 1976-01-01 .. 1976-12-31
    # partial reset: field 0 restarts (random year with weather), the others stay terminated
    torch.manual_seed(0)
    obs, _ = env.reset(options={"reset_mask": torch.tensor([True, False, False])})
    assert env.engine.terminated.tolist() == [False, True, True]
    d0 = env.engine.day.dates()[0]
    assert (d0.month, d0.day) == (1, 1)
    for _ in range(10):
        obs, r, term, trunc, info = env.step(torch.zeros(3, dtype=torch.long))
    assert env.engine.day.dates()[0] == d0 + __import__("datetime").timedelta(days=10)
    assert torch.isfinite(obs[0]).all() and not bool(term[0])
    obs, _ = env.reset()      # full reset
    assert obs.shape == (3, 5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_env_cuda_graph_matches_eager():
    """The same policy in eager and CUDA-graph mode gives identical observations and rewards,
    including a partial reset after termination."""
    from dataclasses import replace
    envs = [WofostEnv(replace(_cfg(), device="cuda", cuda_graph=g), _factory) for g in (False, True)]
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
            assert torch.equal(torch.nan_to_num(x, nan=-1.), torch.nan_to_num(y, nan=-1.)), t
        if bool(res[0][2][0]):
            torch.manual_seed(t)
            o0 = envs[0].reset(options={"reset_mask": torch.tensor([True, False, False])})[0]
            torch.manual_seed(t)
            o1 = envs[1].reset(options={"reset_mask": torch.tensor([True, False, False])})[0]
            assert torch.equal(o0, o1)
