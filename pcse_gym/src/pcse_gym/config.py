"""Dataclass configuration from which WofostEnv builds its action and observation spaces."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import torch


@dataclass
class ObsVar:
    """One observed quantity. ``source`` is "engine" (a model state/rate read with
    ``engine.get_variable``) or "weather" (a driving variable of the current day)."""
    name: str
    low: float = -float("inf")
    high: float = float("inf")
    source: Literal["engine", "weather"] = "engine"
    fill: float = 0.0  # value used where the model returns NaN (e.g. crop variables before sowing)


@dataclass
class ObservationConfig:
    variables: Sequence[ObsVar] = field(default_factory=lambda: [
        ObsVar("DVS", -0.1, 2.0),
        ObsVar("LAI", 0.0, 15.0),
        ObsVar("TAGP", 0.0, 5e4),
        ObsVar("TWSO", 0.0, 3e4),
        ObsVar("SM", 0.0, 1.0),
        ObsVar("NAVAIL", 0.0, 1e3),
        ObsVar("TMIN", -50.0, 60.0, source="weather"),
        ObsVar("TMAX", -50.0, 60.0, source="weather"),
        ObsVar("RAIN", 0.0, 25.0, source="weather"),
        ObsVar("IRRAD", 0.0, 4e7, source="weather"),
    ])


@dataclass
class IrrigationConfig:
    enabled: bool = True
    levels: Sequence[float] = (0.5, 1.0, 2.0)  # cm per application (discrete mode)
    max_amount: float = 5.0                     # cm per step (continuous mode)
    efficiency: float = 0.7


@dataclass
class FertilizationConfig:
    enabled: bool = True
    levels: Sequence[float] = (20.0, 40.0, 80.0)  # kg N/ha per application (discrete mode)
    max_amount: float = 100.0                       # kg N/ha per step (continuous mode)
    recovery: float = 0.7
    # "apply_n" for the classic N balance; "apply_n_snomin" for SNOMIN (amount = kg material/ha)
    signal: Literal["apply_n", "apply_n_snomin"] = "apply_n"
    snomin_kwargs: dict = field(default_factory=lambda: dict(
        application_depth=10.0, cnratio=0.0, initial_age=0.0, f_NH4N=0.135, f_NO3N=0.135, f_orgmat=0.0))


@dataclass
class CropCalendarActionConfig:
    """Planting and harvesting as agent actions. Not wired to the engine yet: the batched
    engine needs a per-env crop_start/crop_finish entry point first (PLAN §3.5/3.6)."""
    planting: bool = False
    harvesting: bool = False
    crop_name: str | None = None
    variety_name: str | None = None


@dataclass
class ActionConfig:
    # "discrete": a single Discrete(K) per env: 0 = no-op, then each level of each enabled action.
    # "continuous": a Box per env with one amount per enabled action. Amounts stay tensors, so
    #               gradients can flow from the engine back to the actions.
    mode: Literal["discrete", "continuous"] = "discrete"
    irrigation: IrrigationConfig = field(default_factory=IrrigationConfig)
    fertilization: FertilizationConfig = field(default_factory=FertilizationConfig)
    calendar: CropCalendarActionConfig = field(default_factory=CropCalendarActionConfig)


@dataclass
class RewardConfig:
    yield_var: str = "TWSO"          # reward = increase of this variable per step ...
    yield_weight: float = 1.0
    irrigation_cost: float = 0.0     # ... minus cost per cm water applied
    fertilizer_cost: float = 0.0     # ... minus cost per kg N (or material) applied


@dataclass
class WofostEnvConfig:
    n_envs: int = 2
    model_config: str = "Wofost81_NWLP_CWB_CNB"
    device: str | torch.device = "cpu"
    dtype: torch.dtype = torch.float32
    cuda_graph: bool = False         # replay each simulated day as a CUDA graph (fast, no gradients)
    intervention_interval: int = 1   # simulated days per env step
    max_steps: int | None = None     # truncation; None = run until the engine terminates
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
