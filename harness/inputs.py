"""Build PCSE inputs for a Scenario against any pcse-like package (``pcse_ref`` or ``pcse``)."""
from __future__ import annotations

import copy
import datetime as dt
import importlib
from pathlib import Path

import yaml

from . import CROP_PARAM_DIR, DATA_DIR
from .scenarios import LAYERED, Scenario

N_LAYERS = 6  # all layered variants share the layer count (plan §1)


def _layered_profile(variant: str) -> dict:
    """Soil profile description for the multi-layer water balance / SNOMIN.

    Variants differ in hydraulic curves, thicknesses and organic matter, but all have
    N_LAYERS layers.
    """
    d = yaml.safe_load((DATA_DIR / "soil_profile_example.yaml").read_text())
    spd = copy.deepcopy(d["SoilProfileDescription"])
    layers = spd["SoilLayers"]
    if variant == "base":
        pass
    elif variant == "fine":
        thick = [5, 15, 10, 20, 40, 30]
        for lyr, t in zip(layers, thick):
            lyr["Thickness"] = t
            sm = lyr["SMfromPF"]
            lyr["SMfromPF"] = [v if i % 2 == 0 else round(v * 1.12, 4) for i, v in enumerate(sm)]
            lyr["CONDfromPF"] = [v if i % 2 == 0 else round(v - 0.4, 4) for i, v in enumerate(lyr["CONDfromPF"])]
            lyr["CRAIRC"] = 0.07
        layers[0]["FSOMI"] = 0.03
    elif variant == "coarse":
        thick = [10, 10, 15, 25, 30, 40]
        for lyr, t in zip(layers, thick):
            lyr["Thickness"] = t
            sm = lyr["SMfromPF"]
            lyr["SMfromPF"] = [v if i % 2 == 0 else round(v * 0.85, 4) for i, v in enumerate(sm)]
            lyr["CONDfromPF"] = [v if i % 2 == 0 else round(v + 0.3, 4) for i, v in enumerate(lyr["CONDfromPF"])]
            lyr["RHOD"] = 1.5
        layers[0]["FSOMI"] = 0.015
        spd["SurfaceConductivity"] = 90.0
    else:
        raise ValueError(variant)
    assert len(layers) == N_LAYERS
    # Root dynamics still reads RDMSOL with a layered soil; use the depth of the profile layers.
    return {"SoilProfileDescription": spd, "RDMSOL": float(sum(l["Thickness"] for l in layers))}


def build_inputs(sc: Scenario, lib: str = "pcse_ref"):
    """Return (model_class, ParameterProvider, WeatherDataProvider, agromanagement list)."""
    pcse = importlib.import_module(lib)
    models = importlib.import_module(f"{lib}.models")
    inp = importlib.import_module(f"{lib}.input")
    base = importlib.import_module(f"{lib}.base")

    model_cls = getattr(models, sc.config)
    cropd = inp.YAMLCropDataProvider(model_cls, fpath=str(CROP_PARAM_DIR))

    if sc.config in LAYERED:
        soild = _layered_profile(sc.soil)
    else:
        soild = inp.CWBSimpleSoilDataProvider(sc.soil, rootable_depth=sc.rootable_depth)

    site = {"CO2": 360.0, "WAV": 10.0, "SMLIM": 0.4}
    site.update(sc.site)
    if sc.config == "Wofost81_NWLP_MLWB_SNOMIN":
        site.setdefault("NH4I", [8.0, 6.0, 4.0, 2.0, 1.0, 0.5][:N_LAYERS])
        site.setdefault("NO3I", [15.0, 10.0, 8.0, 5.0, 2.0, 1.0][:N_LAYERS])
        site.setdefault("NH4ConcR", 0.9)
        site.setdefault("NO3ConcR", 2.1)
        sited = inp.WOFOST81SiteDataProvider_SNOMIN(**site)
    else:
        site.setdefault("NAVAILI", 10.0)
        sited = inp.WOFOST81SiteDataProvider_Classic(**site)

    params = base.ParameterProvider(cropdata=cropd, soildata=soild, sitedata=sited)
    # Overrides only become valid after set_active_crop() at CROP_START, so apply them
    # without the existence check; the crop modules read them through the normal lookup.
    if sc.config in LAYERED:
        # OMEGAC (root water uptake compensation threshold, EvapotranspirationCO2Layered) is not
        # in the WOFOST 8.1 crop parameter files, so it must be supplied. 1.0 = no compensation.
        params.set_override("OMEGAC", 1.0 if sc.crop.crop in ("potato", "soybean") else 0.8, check=False)
        # The layered water balance requires the crop's max rooting depth (RDMCR) to coincide with
        # a layer boundary (SoilProfile.validate_max_rooting_depth). Snap RDMCR down to the deepest
        # boundary not deeper than the crop's value.
        cropd.set_active_crop(sc.crop.crop, sc.crop.variety)
        bounds, z = [], 0.0
        for lyr in soild["SoilProfileDescription"]["SoilLayers"]:
            z += lyr["Thickness"]
            bounds.append(z)
        rdmcr = sc.param_overrides.get("RDMCR", cropd["RDMCR"])
        params.set_override("RDMCR", max([b for b in bounds if b <= rdmcr] or [bounds[0]]), check=False)
    for k, v in sc.param_overrides.items():
        params.set_override(k, v, check=False)

    test_data = Path(pcse.__file__).parent / "tests" / "test_data"
    wdp = inp.CABOWeatherDataProvider(sc.weather_id, fpath=str(test_data))

    start, end = sc.window
    c = sc.crop
    cal = {"crop_name": c.crop, "variety_name": c.variety,
           "crop_start_date": c.start_date, "crop_start_type": c.start_type,
           "crop_end_date": c.end_date, "crop_end_type": c.end_type,
           "max_duration": c.max_duration}
    cal_key = "CropCalendar"
    if hasattr(c, "frac_LV_harvested"):
        cal_key = "CropCalendarWithCropResidues"
        cal.update(frac_LV_harvested=c.frac_LV_harvested, frac_ST_harvested=c.frac_ST_harvested,
                   frac_SO_harvested=c.frac_SO_harvested, ploughing_depth=c.ploughing_depth)
    agro = [
        {start: {cal_key: cal,
                 "TimedEvents": copy.deepcopy(sc.timed_events) or None,
                 "StateEvents": copy.deepcopy(sc.state_events) or None}},
        {end: None},
    ]
    return model_cls, params, wdp, agro
