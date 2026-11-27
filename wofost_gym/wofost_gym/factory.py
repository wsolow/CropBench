"""Factory functions for WofostEnvConfig and WofostEnv from flat keyword arguments.

``make_config(...)`` maps a flat set of options (as used by scripts and CLIs, e.g.
``plot_wofost.py``) onto the nested dataclass config and applies the model-dependent rules:

* SNOMIN (``Wofost81_NWLP_MLWB_SNOMIN``): fertilization sends ``apply_n_snomin`` (amounts in kg
  material/ha), and the classic N site parameters (NAVAILI, NSOILBASE) are dropped;
* ``rootable_depth`` (RDMSOL) applies to the classic soils only (layered profiles define their
  depth by their layers).

``make_env(...)`` takes the same arguments and returns the built ``WofostEnv``.

Example::

    from wofost_gym.factory import make_env

    env = make_env("Wofost81_WLP_CWB", n_envs=16, agromanagement="maize_NL_8485.yaml", wav=8.0)
    obs, info = env.reset()
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from wofost_gym.config import (
    LAYERED_MODELS,
    ActionConfig,
    CropCalendarActionConfig,
    FertilizationConfig,
    IrrigationConfig,
    ModelConfig,
    ObservationConfig,
    ObsVar,
    RewardConfig,
    WeatherConfig,
    WofostEnvConfig,
)
from wofost_gym.wofost_env import WofostEnv

SNOMIN = "Wofost81_NWLP_MLWB_SNOMIN"
DEFAULT_MODEL: ModelConfig = "Wofost81_NWLP_CWB_CNB"


def make_weather(
    weather: str | WeatherConfig = "nasapower", latitude: float | None = None, longitude: float | None = None
) -> WeatherConfig:
    """ "nasapower" (latitude/longitude; default Wageningen NL), or a WeatherConfig as is (e.g. CABO
    station files: ``WeatherConfig(source="cabo", name="NL1", path=...)``)."""
    if isinstance(weather, WeatherConfig):
        return weather
    if weather == "nasapower":
        default = WeatherConfig()
        return WeatherConfig(
            source="nasapower",
            latitude=default.latitude if latitude is None else latitude,
            longitude=default.longitude if longitude is None else longitude,
        )
    raise ValueError(f"weather: 'nasapower' or a WeatherConfig, got {weather!r}")


def make_config(
    model_config: ModelConfig = DEFAULT_MODEL,
    *,
    n_envs: int = 1,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    cuda_graph: bool = False,
    # inputs
    agromanagement: str | Sequence[str] = "ww103_NL_8485.yaml",
    soil: str | Sequence[str] | None = None,
    site: str | Sequence[str] | None = None,
    weather: str | WeatherConfig = "nasapower",
    latitude: float | None = None,
    longitude: float | None = None,
    # site / soil parameters (None = keep the file's value)
    wav: float | None = None,
    co2: float | None = None,
    navaili: float | None = None,
    nsoilbase: float | None = None,
    rootable_depth: float | None = None,
    site_overrides: dict | None = None,
    soil_overrides: dict | None = None,
    param_overrides: dict | None = None,
    # stepping and observations
    intervention_interval: int = 1,
    max_steps: int | None = None,
    observation: ObservationConfig | Sequence[ObsVar | str] | None = None,
    # actions
    action_mode: str = "discrete",
    irrigation: bool = True,
    irrigation_levels: Sequence[float] = (0.5, 1.0, 2.0),
    irrigation_max: float = 5.0,
    irrigation_efficiency: float = 0.7,
    fertilization: bool = True,
    fertilizer_levels: Sequence[float] = (20.0, 40.0, 80.0),
    fertilizer_max: float = 100.0,
    n_recovery: float = 0.7,
    planting: bool = True,
    harvesting: bool = True,
    reward: RewardConfig | None = None,
    **kwargs,
) -> WofostEnvConfig:
    """Build a WofostEnvConfig. Remaining ``kwargs`` are passed to WofostEnvConfig as is (e.g.
    ``data``, ``engine_kwargs``)."""
    snomin = model_config == SNOMIN
    site_ov = {k: v for k, v in [("WAV", wav), ("CO2", co2), ("NAVAILI", navaili), ("NSOILBASE", nsoilbase)]}
    site_ov = {k: v for k, v in site_ov.items() if v is not None}
    site_ov.update(site_overrides or {})
    if snomin:  # SNOMIN has its own soil N pools
        site_ov.pop("NAVAILI", None)
        site_ov.pop("NSOILBASE", None)
    soil_ov = dict(soil_overrides or {})
    if rootable_depth is not None and model_config not in LAYERED_MODELS:
        soil_ov["RDMSOL"] = rootable_depth

    if observation is None:
        observation = ObservationConfig()
    elif not isinstance(observation, ObservationConfig):
        observation = ObservationConfig([ObsVar(v) if isinstance(v, str) else v for v in observation])

    action = ActionConfig(
        mode=action_mode,
        irrigation=IrrigationConfig(
            enabled=irrigation,
            levels=tuple(irrigation_levels),
            max_amount=irrigation_max,
            efficiency=irrigation_efficiency,
        ),
        fertilization=FertilizationConfig(
            enabled=fertilization,
            levels=tuple(fertilizer_levels),
            max_amount=fertilizer_max,
            recovery=n_recovery,
            signal="apply_n_snomin" if snomin else "apply_n",
        ),
        calendar=CropCalendarActionConfig(planting=planting, harvesting=harvesting),
    )
    return WofostEnvConfig(
        n_envs=n_envs,
        model_config=model_config,
        device=device,
        dtype=dtype,
        cuda_graph=cuda_graph,
        agromanagement=agromanagement,
        soil=soil,
        site=site,
        weather=make_weather(weather, latitude, longitude),
        site_overrides=site_ov,
        soil_overrides=soil_ov,
        param_overrides=dict(param_overrides or {}),
        intervention_interval=intervention_interval,
        max_steps=max_steps,
        observation=observation,
        action=action,
        reward=reward or RewardConfig(),
        **kwargs,
    )


def make_env(model_config: ModelConfig = DEFAULT_MODEL, **kwargs) -> WofostEnv:
    """``WofostEnv(make_config(model_config, **kwargs))``."""
    return WofostEnv(make_config(model_config, **kwargs))
