"""Build the wofost Engine inputs (parameters, weather, agromanagement) from a WofostEnvConfig.

Files are looked up in the folders of ``config.data`` (defaults: ``wofost_gym/data/{crops, soils,
sites, agromanagement}``). ``agromanagement``, ``soil`` and ``site`` are a file name (shared by
all envs) or a list of file names (env i gets entry i mod the list length). Envs with the same
(agromanagement, soil, site) share one ParameterProvider.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml
from wofost import models
from wofost.base import ParameterProvider
from wofost.engine import Engine
from wofost.input import (
    CABOWeatherDataProvider,
    CSVWeatherDataProvider,
    ExcelWeatherDataProvider,
    NASAPowerWeatherDataProvider,
    WOFOST81SiteDataProvider_Classic,
    WOFOST81SiteDataProvider_SNOMIN,
    YAMLAgroManagementReader,
    YAMLCropDataProvider,
)
from wofost_gym.config import LAYERED_MODELS, MODEL_CONFIGS, WofostEnvConfig

DEFAULT_SOIL = {"classic": "texture_3_medium_fine.yaml", "layered": "layered_base.yaml"}
DEFAULT_SITE = {"classic": "classic.yaml", "snomin": "snomin.yaml"}
DEFAULT_OMEGAC = 0.8  # not in the WOFOST 8.1 crop files; needed by the layered water balance


def model_class(name: str) -> type[Engine]:
    if name not in MODEL_CONFIGS:
        raise ValueError(f"unknown model_config {name!r}; choose one of {list(MODEL_CONFIGS)}")
    return getattr(models, name)


def _per_env(value, n, what):
    """One entry per env: a single name is shared; with a list, env i gets value[i % len] (a short
    list repeats round-robin, so a YAML config can mix files without listing every env, and
    n_envs can be overridden without editing the list)."""
    if isinstance(value, (str, Path)):
        return [value] * n
    value = list(value)
    if not value:
        raise ValueError(f"{what}: empty list")
    return [value[i % len(value)] for i in range(n)]


def _file(folder, name, what):
    p = Path(name)
    if not p.is_absolute():
        p = Path(folder) / p
    if not p.exists():
        raise FileNotFoundError(f"{what} file not found: {p}")
    return p


def _load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def load_agromanagement(path):
    return list(YAMLAgroManagementReader(str(path)))


def first_crop(agro):
    """(crop_name, variety_name) of the first campaign with a crop calendar."""
    for campaign in agro:
        for defs in campaign.values():
            if not defs:
                continue
            for key in ("CropCalendar", "CropCalendarWithCropResidues"):
                if defs.get(key):
                    return defs[key]["crop_name"], defs[key]["variety_name"]
    return None


def make_weather(cfg: WofostEnvConfig):
    w = cfg.weather
    if w.source == "cabo":
        if w.path is None:
            raise ValueError("weather.source='cabo' needs weather.path (folder with the CABO station files)")
        return CABOWeatherDataProvider(w.name, fpath=str(w.path))
    if w.source == "nasapower":
        if w.latitude is None or w.longitude is None:
            raise ValueError("weather.source='nasapower' needs latitude and longitude")
        return NASAPowerWeatherDataProvider(latitude=w.latitude, longitude=w.longitude)
    fname = Path(w.name) if w.path is None else Path(w.path) / w.name
    if w.source == "csv":
        return CSVWeatherDataProvider(str(fname))
    if w.source == "excel":
        return ExcelWeatherDataProvider(str(fname))
    raise ValueError(f"unknown weather source {w.source!r}")


def _snap_rdmcr(params, cropd, crop, soil, overrides):
    """The layered water balance requires the crop's maximum rooting depth to lie on a layer
    boundary: use the deepest boundary not deeper than the crop's RDMCR."""
    cropd.set_active_crop(*crop)
    bounds, z = [], 0.0
    for layer in soil["SoilProfileDescription"]["SoilLayers"]:
        z += layer["Thickness"]
        bounds.append(z)
    rdmcr = overrides.get("RDMCR", cropd["RDMCR"])
    params.set_override("RDMCR", max([b for b in bounds if b <= rdmcr] or [bounds[0]]), check=False)


def build_inputs(cfg: WofostEnvConfig):
    """-> (model class, [ParameterProvider] * N, weather provider, [agromanagement] * N)."""
    cls = model_class(cfg.model_config)
    n = cfg.n_envs
    layered = cfg.model_config in LAYERED_MODELS
    snomin = cfg.model_config == "Wofost81_NWLP_MLWB_SNOMIN"
    d = cfg.data

    agro_names = _per_env(cfg.agromanagement, n, "agromanagement")
    soil = DEFAULT_SOIL["layered" if layered else "classic"] if cfg.soil is None else cfg.soil
    site = DEFAULT_SITE["snomin" if snomin else "classic"] if cfg.site is None else cfg.site
    soil_names = _per_env(soil, n, "soil")
    site_names = _per_env(site, n, "site")

    agro_cache, providers, shared = {}, [], {}
    for a, s, t in zip(agro_names, soil_names, site_names):
        key = (str(a), str(s), str(t))
        if key in shared:
            providers.append(shared[key])
            continue
        apath = _file(d.agromanagement, a, "agromanagement")
        if apath not in agro_cache:
            agro_cache[apath] = load_agromanagement(apath)
        soil = _load_yaml(_file(d.soils, s, "soil"))
        soil.update(copy.deepcopy(cfg.soil_overrides))
        if layered and "SoilProfileDescription" not in soil:
            raise ValueError(f"{cfg.model_config} needs a layered soil profile, {s} is a classic soil")
        if not layered and "SoilProfileDescription" in soil:
            raise ValueError(f"{cfg.model_config} needs a classic soil, {s} is a layered profile")
        site = _load_yaml(_file(d.sites, t, "site"))
        site.update(cfg.site_overrides)
        sited = (WOFOST81SiteDataProvider_SNOMIN if snomin else WOFOST81SiteDataProvider_Classic)(**site)
        # one crop data provider per ParameterProvider (it holds the active crop); loading is
        # fast after the first time (pickle cache in the crops folder)
        cropd = YAMLCropDataProvider(cls, fpath=str(Path(d.crops)))
        params = ParameterProvider(cropdata=cropd, soildata=soil, sitedata=sited)
        # crop parameters only exist after set_active_crop (at crop start): no existence check
        if layered:
            params.set_override("OMEGAC", DEFAULT_OMEGAC, check=False)
            crop = first_crop(agro_cache[apath])
            if crop is not None:
                _snap_rdmcr(params, cropd, crop, soil, cfg.param_overrides)
        for k, v in cfg.param_overrides.items():
            params.set_override(k, v, check=False)
        shared[key] = params
        providers.append(params)

    agro = [copy.deepcopy(agro_cache[_file(d.agromanagement, a, "agromanagement")]) for a in agro_names]
    return cls, providers, make_weather(cfg), agro
