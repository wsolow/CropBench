"""Shared fixtures: WofostEnv configs built from the files shipped in pcse_gym/data."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "_path"))   # makes the CropBench `harness` importable

from pcse_gym import WofostEnvConfig  # noqa: E402

# one crop per env, weather group NL_1976 (season 1976-01-01 .. 1976-12-31), no scheduled events
NL_1976 = ["maize204_NL_1976.yaml", "potato_fontane_NL_1976.yaml", "soybean_NL_1976.yaml"]


@pytest.fixture
def make_cfg():
    """make_cfg(n=3, **WofostEnvConfig fields) -> config with one NL_1976 crop per env."""
    def make(n=3, **kw):
        kw.setdefault("dtype", torch.float64)
        kw.setdefault("agromanagement", [NL_1976[i % 3] for i in range(n)])
        return WofostEnvConfig(n_envs=n, **kw)
    return make
