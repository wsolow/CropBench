"""Dataclass configuration from which WofostEnv builds its action and observation spaces."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Literal

import torch

DATA_DIR = Path(__file__).resolve().parent / "data"

# The six WOFOST 8.1 configurations of wofost (class names in wofost.models).
MODEL_CONFIGS = (
    "Wofost81_PP",  # potential production
    "Wofost81_WLP_CWB",  # water-limited, classic water balance
    "Wofost81_NWLP_CWB_CNB",  # N- and water-limited, classic water and N balance
    "Wofost81_WLP_MLWB",  # water-limited, multi-layer water balance
    "Wofost81_NWLP_MLWB_CNB",  # N- and water-limited, multi-layer water balance, classic N
    "Wofost81_NWLP_MLWB_SNOMIN",  # N- and water-limited, multi-layer water balance, SNOMIN
)
ModelConfig = Literal[
    "Wofost81_PP",
    "Wofost81_WLP_CWB",
    "Wofost81_NWLP_CWB_CNB",
    "Wofost81_WLP_MLWB",
    "Wofost81_NWLP_MLWB_CNB",
    "Wofost81_NWLP_MLWB_SNOMIN",
]
LAYERED_MODELS = frozenset({"Wofost81_WLP_MLWB", "Wofost81_NWLP_MLWB_CNB", "Wofost81_NWLP_MLWB_SNOMIN"})


@dataclass
class ObsVar:
    """One observed quantity. ``source`` is "engine" (a model state/rate read with
    ``engine.get_variable``) or "weather" (a driving variable of the current day)."""

    name: str
    low: float = -float("inf")
    high: float = float("inf")
    source: Literal["engine", "weather"] = "engine"
    fill: float = 0.0  # value used where the model returns NaN (e.g. crop variables before sowing)
    # per-layer variables of the layered soil models (e.g. SM is (N, n_layers) there): observe one
    # ``layer`` or reduce over the layers (unweighted)
    layer: int | None = None
    reduce: Literal["mean", "sum", "min", "max"] = "mean"


@dataclass
class ObservationConfig:
    variables: Sequence[ObsVar] = field(
        default_factory=lambda: [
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
        ]
    )


@dataclass
class IrrigationConfig:
    enabled: bool = True
    levels: Sequence[float] = (0.5, 1.0, 2.0)  # cm per application (discrete mode)
    max_amount: float = 5.0  # cm per step (continuous mode)
    efficiency: float = 0.7


@dataclass
class FertilizationConfig:
    enabled: bool = True
    levels: Sequence[float] = (20.0, 40.0, 80.0)  # kg N/ha per application (discrete mode)
    max_amount: float = 100.0  # kg N/ha per step (continuous mode)
    recovery: float = 0.7
    # "apply_n" for the classic N balance; "apply_n_snomin" for SNOMIN (amount = kg material/ha)
    signal: Literal["apply_n", "apply_n_snomin"] = "apply_n"
    snomin_kwargs: dict = field(
        default_factory=lambda: {
            "application_depth": 10.0,
            "cnratio": 0.0,
            "initial_age": 0.0,
            "f_NH4N": 0.135,
            "f_NO3N": 0.135,
            "f_orgmat": 0.0,
        }
    )


@dataclass
class CropCalendarActionConfig:
    """Planting and harvesting as agent actions (one crop per season, crop and variety from the
    agromanagement file).

    * ``planting``: the crop calendar's start date is ignored; the "plant" action starts the crop
      (sowing or emergence, the calendar's ``crop_start_type``) on the next simulated day. It
      has effect only while the env has not planted yet this season.
    * ``harvesting``: the calendar's harvest date is ignored and the crop is not removed at
      maturity; the "harvest" action removes the crop on the next simulated day. It has effect
      only while a crop is in the field. The calendar's ``max_duration`` still ends the crop.

    Disabled kinds keep the agromanagement behaviour (sowing on ``crop_start_date``; harvest on
    ``crop_end_date`` or removal at maturity).

    * ``finish_at_maturity`` (with ``harvesting``): the agromanagement still ends the crop (at
      maturity for ``crop_end_type: maturity``), and the "harvest" action can end it earlier. The
      grain at that point is kept. Without it a crop left standing keeps growing after maturity
      for as long as it has green leaves, until ``max_duration``."""

    planting: bool = True
    harvesting: bool = True
    finish_at_maturity: bool = False


@dataclass
class ActionConfig:
    # "discrete": a single Discrete(K) per env: 0 = no-op, then each level of each enabled amount
    #             action (irrigation, fertilization), then "plant" and "harvest" if enabled.
    # "continuous": a Box per env with one amount per enabled amount action, then one entry in
    #               [0, 1] each for "plant" and "harvest" (> 0.5 = do it). Amounts stay tensors, so
    #               gradients can flow from the engine back to the actions.
    mode: Literal["discrete", "continuous"] = "discrete"
    irrigation: IrrigationConfig = field(default_factory=IrrigationConfig)
    fertilization: FertilizationConfig = field(default_factory=FertilizationConfig)
    calendar: CropCalendarActionConfig = field(default_factory=CropCalendarActionConfig)


@dataclass
class RewardConfig:
    yield_var: str = "TWSO"  # reward = increase of this variable per step ...
    yield_weight: float = 1.0
    irrigation_cost: float = 0.0  # ... minus cost per cm water applied
    fertilizer_cost: float = 0.0  # ... minus cost per kg N (or material) applied
    # Hard limits, as in WOFOSTGym's RewardFertilizationThresholdWrapper: a step that applies N
    # (water) once the season's total is above max_n kg/ha (max_irrigation cm) gets
    # -threshold_penalty * amount instead of its reward. inf = no limit.
    max_n: float = float("inf")
    max_irrigation: float = float("inf")
    threshold_penalty: float = 1e4
    # As in WOFOSTGym's RewardLimitedRunoffWrapper: a step in which N washes off the surface
    # gets -runoff_penalty * kg N lost instead of its reward. 0 = off. Needs the surface N pool
    # (site parameter N_SURFACE: 1), which tracks TOTN_RUNOFF.
    runoff_penalty: float = 0.0


@dataclass
class DataPaths:
    """Folders the env loads its input files from (defaults: the files shipped in wofost_gym/data)."""

    crops: str | Path = DATA_DIR / "crops"  # YAMLCropDataProvider repository
    soils: str | Path = DATA_DIR / "soils"  # soil YAML files
    sites: str | Path = DATA_DIR / "sites"  # site parameter YAML files
    agromanagement: str | Path = DATA_DIR / "agromanagement"  # WOFOST YAML agromanagement files

    def __post_init__(self):
        for f in fields(self):
            setattr(self, f.name, Path(getattr(self, f.name)))


@dataclass
class WeatherConfig:
    """Weather provider: "nasapower" (default; ``latitude``/``longitude``, default Wageningen NL;
    daily data from 1981 on, downloaded on first use and cached in ~/.wofost/meteo_cache), "cabo"
    (CABO station files: station ``name`` in folder ``path``), "csv" / "excel" (file ``name`` in
    folder ``path``, in the wofost reader formats)."""

    source: Literal["cabo", "nasapower", "csv", "excel"] = "nasapower"
    name: str = "NL1"
    path: str | Path | None = None
    latitude: float | None = 51.97
    longitude: float | None = 5.67


@dataclass
class WofostEnvConfig:
    n_envs: int = 2
    model_config: ModelConfig = "Wofost81_NWLP_CWB_CNB"  # one of MODEL_CONFIGS
    # input files: a file name in the matching ``data`` folder (or an absolute path), shared by
    # all envs, or a list (env i gets entry i mod the list length). soil/site None = default for
    # the model config (texture_3_medium_fine.yaml or layered_base.yaml; classic.yaml or snomin.yaml).
    data: DataPaths = field(default_factory=DataPaths)
    agromanagement: str | Sequence[str] = "ww103_NL_8485.yaml"
    soil: str | Sequence[str] | None = None
    site: str | Sequence[str] | None = None
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    soil_overrides: dict = field(default_factory=dict)  # e.g. {"RDMSOL": 100.0}
    site_overrides: dict = field(default_factory=dict)  # e.g. {"WAV": 5.0, "CO2": 400.0}
    param_overrides: dict = field(default_factory=dict)  # any parameter, incl. crop/Afgen tables
    engine_kwargs: dict = field(default_factory=dict)  # extra Engine kwargs (output_vars, ...)
    device: str | torch.device = "cpu"
    dtype: torch.dtype = torch.float32
    cuda_graph: bool = False  # replay each simulated day as a CUDA graph (fast, no gradients)
    intervention_interval: int = 1  # simulated days per env step
    max_steps: int | None = None  # truncation; None = run until the engine terminates
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)


_NESTED = {
    (None, "data"): DataPaths,
    (None, "weather"): WeatherConfig,
    (None, "observation"): ObservationConfig,
    (None, "action"): ActionConfig,
    (None, "reward"): RewardConfig,
    ("ActionConfig", "irrigation"): IrrigationConfig,
    ("ActionConfig", "fertilization"): FertilizationConfig,
    ("ActionConfig", "calendar"): CropCalendarActionConfig,
}


def _build(cls, d, where):
    if not isinstance(d, dict):
        raise TypeError(f"{where}: expected a mapping, got {type(d).__name__}")
    valid = {f.name for f in fields(cls)}
    unknown = sorted(set(d) - valid)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}; valid keys: {sorted(valid)}")
    kw = {}
    owner = None if cls is WofostEnvConfig else cls.__name__
    for k, v in d.items():
        sub = _NESTED.get((owner, k))
        if sub is not None and v is not None:
            v = _build(sub, v, f"{where}.{k}")
        elif cls is ObservationConfig and k == "variables":
            v = [ObsVar(x) if isinstance(x, str) else _build(ObsVar, x, f"{where}.variables") for x in v]
        elif cls is WofostEnvConfig and k == "dtype" and isinstance(v, str):
            dt = getattr(torch, v.replace("torch.", ""), None)
            if not isinstance(dt, torch.dtype):
                raise ValueError(f"{where}.dtype: unknown torch dtype {v!r}")
            v = dt
        elif k == "levels" and v is not None:
            v = tuple(v)
        kw[k] = v
    return cls(**kw)


def config_from_dict(d: dict) -> WofostEnvConfig:
    """Build a WofostEnvConfig from a plain nested dict (as in the YAML files). Unknown keys raise;
    ``dtype`` is a string such as "float32"; observation variables are mappings of ObsVar fields
    or plain names."""
    return _build(WofostEnvConfig, dict(d), "config")


def config_to_dict(cfg: WofostEnvConfig) -> dict:
    """Plain nested dict of a config (YAML-safe: dtype as a string, paths as strings, tuples as
    lists); ``config_from_dict(config_to_dict(cfg))`` rebuilds it."""

    def plain(v):
        if isinstance(v, torch.dtype):
            return str(v).replace("torch.", "")
        if isinstance(v, torch.device | Path):
            return str(v)
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [plain(x) for x in v]
        return v

    return plain(asdict(cfg))


def _load_yaml_tree(path: Path, seen=()):
    from omegaconf import OmegaConf

    path = Path(path).resolve()
    if path in seen:
        raise ValueError(f"circular 'extends' in {path}")
    conf = OmegaConf.load(path)
    base = conf.pop("extends", None)
    if base is None:
        return conf
    base_path = Path(base) if Path(base).is_absolute() else path.parent / base
    return OmegaConf.merge(_load_yaml_tree(base_path, seen + (path,)), conf)


def load_config(path, overrides: Sequence[str] = ()) -> WofostEnvConfig:
    """Load a WofostEnvConfig from a YAML file with OmegaConf.

    * ``extends: other.yaml`` (relative to the file) merges the file onto another config; lists
      are replaced, mappings are merged.
    * ``overrides``: OmegaConf dotlist, e.g. ``["n_envs=8", "device=cuda", "weather.name=NL1"]``.
    * Interpolations are resolved; ``${wofost_gym_data:}`` is the folder of the shipped data files
      (e.g. ``crops: ${wofost_gym_data:}/crops``). Relative data paths are relative to the working
      directory.
    """
    from omegaconf import OmegaConf

    if not OmegaConf.has_resolver("wofost_gym_data"):
        register = getattr(OmegaConf, "register_resolver", None) or OmegaConf.register_new_resolver
        register("wofost_gym_data", lambda: str(DATA_DIR))  # register_resolver: OmegaConf >= 2.4
    conf = _load_yaml_tree(Path(path))
    if overrides:
        conf = OmegaConf.merge(conf, OmegaConf.from_dotlist(list(overrides)))
    return config_from_dict(OmegaConf.to_container(conf, resolve=True))
