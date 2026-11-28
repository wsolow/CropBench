"""Shared fixtures: WofostEnv configs built from the files shipped in wofost_gym/data."""

import pytest
import torch
from wofost_gym import WeatherConfig, WofostEnvConfig
from wofost_gym.config import DATA_DIR

# the tests run on the CABO NL1 station files shipped in wofost_gym/data/weather (1976-1999)
CABO_NL1 = WeatherConfig(source="cabo", name="NL1", path=str(DATA_DIR / "weather"))

# one crop per env, weather group NL_1976 (season 1976-01-01 .. 1976-12-31), no scheduled events
NL_1976 = ["maize204_NL_1976.yaml", "potato_fontane_NL_1976.yaml", "soybean_NL_1976.yaml"]


@pytest.fixture
def make_cfg():
    """make_cfg(n=3, **WofostEnvConfig fields) -> config with one NL_1976 crop per env."""

    def make(n=3, **kw):
        kw.setdefault("dtype", torch.float64)
        kw.setdefault("agromanagement", [NL_1976[i % 3] for i in range(n)])
        kw.setdefault("weather", CABO_NL1)
        return WofostEnvConfig(n_envs=n, **kw)

    return make
