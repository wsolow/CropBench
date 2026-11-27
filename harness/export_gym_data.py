"""Export the harness inputs as the pcse_gym data folder (pcse_gym/pcse_gym/data).

    crops/            WOFOST 8.1 crop parameters (copy of harness/data/wofost81_crop_params)
    soils/            classic water balance soils (CWBSimpleSoilDataProvider textures, RDMSOL 120)
                      and layered profiles (harness/inputs._layered_profile variants)
    sites/            site parameters: classic (all non-SNOMIN configs) and SNOMIN
    agromanagement/   one file per harness crop setup: <tag>_<group>.yaml (crop calendar only) and
                      <tag>_<group>__<management>.yaml (with the scenario's timed/state events)

Usage: python -m harness.export_gym_data [--out DIR]
"""
import argparse
import copy
import shutil
from pathlib import Path

import yaml

from . import CROP_PARAM_DIR, ROOT
from .inputs import _layered_profile
from .scenarios import CONFIGS, LAYERED, N_LIMITED, SCENARIOS

OUT = ROOT / "pcse_gym" / "pcse_gym" / "data"

CLASSIC_SITE = {"CO2": 360.0, "WAV": 10.0, "SMLIM": 0.4, "NAVAILI": 10.0,
                "NSOILBASE": 30.0, "NSOILBASE_FR": 0.025, "BG_N_SUPPLY": 0.05}
SNOMIN_SITE = {"CO2": 360.0, "WAV": 10.0, "SMLIM": 0.4,
               "NH4I": [8.0, 6.0, 4.0, 2.0, 1.0, 0.5], "NO3I": [15.0, 10.0, 8.0, 5.0, 2.0, 1.0],
               "NH4ConcR": 0.9, "NO3ConcR": 2.1}


class _NoAliasDumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def _dump(path, obj, header):
    text = yaml.dump(obj, Dumper=_NoAliasDumper, sort_keys=False, default_flow_style=None, width=100)
    path.write_text("".join("# " + line + "\n" for line in header.splitlines()) + text)


def management_label(config):
    if config == "Wofost81_PP":
        return None
    if config == "Wofost81_NWLP_MLWB_SNOMIN":
        return "snomin"
    return "irrigation_n" if config in N_LIMITED else "irrigation"


def agro_definition(sc, events=True):
    start, end = sc.window
    c = sc.crop
    cal = {"crop_name": c.crop, "variety_name": c.variety, "crop_start_date": c.start_date,
           "crop_start_type": c.start_type, "crop_end_date": c.end_date, "crop_end_type": c.end_type,
           "max_duration": c.max_duration}
    key = "CropCalendar"
    if hasattr(c, "frac_LV_harvested"):
        key = "CropCalendarWithCropResidues"
        cal.update(frac_LV_harvested=c.frac_LV_harvested, frac_ST_harvested=c.frac_ST_harvested,
                   frac_SO_harvested=c.frac_SO_harvested, ploughing_depth=c.ploughing_depth)
    te = copy.deepcopy(sc.timed_events) if events else []
    se = copy.deepcopy(sc.state_events) if events else []
    return {"AgroManagement": [{start: {key: cal, "TimedEvents": te or None, "StateEvents": se or None}},
                               {end: None}]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    out = Path(ap.parse_args(argv).out)
    for sub in ("crops", "soils", "sites", "agromanagement"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # crops
    for f in CROP_PARAM_DIR.iterdir():
        if f.suffix in (".yaml", ".txt"):
            shutil.copy2(f, out / "crops" / f.name)

    # soils
    from pcse.input import CWBSimpleSoilDataProvider
    for name, d in CWBSimpleSoilDataProvider.soil_definitions.items():
        if name.startswith("default"):
            continue
        soil = {k: float(v) for k, v in d.items()}
        soil["RDMSOL"] = 120.0
        _dump(out / "soils" / f"{name.replace(' ', '_')}.yaml", soil,
              f"Classic water balance soil '{name}' (pcse CWBSimpleSoilDataProvider).\n"
              "RDMSOL: rootable depth [cm] (override with WofostEnvConfig.soil_overrides).")
    for variant in ("base", "fine", "coarse"):
        _dump(out / "soils" / f"layered_{variant}.yaml", _layered_profile(variant),
              f"Layered soil profile '{variant}' for the multi-layer water balance and SNOMIN\n"
              "(6 layers; RDMSOL = depth of the profile layers).")

    # sites
    _dump(out / "sites" / "classic.yaml", CLASSIC_SITE,
          "Site parameters for all configs except SNOMIN (WOFOST81SiteDataProvider_Classic).")
    _dump(out / "sites" / "snomin.yaml", SNOMIN_SITE,
          "Site parameters for Wofost81_NWLP_MLWB_SNOMIN (WOFOST81SiteDataProvider_SNOMIN).")

    # agromanagement
    written = {}
    for name, sc in SCENARIOS.items():
        tag = name.split("__")[2]
        base = f"{tag}_{sc.group}"
        if base not in written:
            _dump(out / "agromanagement" / f"{base}.yaml", agro_definition(sc, events=False),
                  f"{sc.crop.crop} / {sc.crop.variety}, weather group {sc.group}: crop calendar only.")
            written[base] = None
        label = management_label(sc.config)
        if label and (sc.timed_events or sc.state_events):
            d = agro_definition(sc)
            fname = f"{base}__{label}.yaml"
            if sc.config in LAYERED and label != "snomin":
                prev = out / "agromanagement" / fname
                if prev.exists() and yaml.safe_load(prev.read_text()) != yaml.safe_load(
                        yaml.dump(d, Dumper=_NoAliasDumper)):
                    fname = f"{base}__{label}_mlwb.yaml"
            _dump(out / "agromanagement" / fname, d,
                  f"{sc.crop.crop} / {sc.crop.variety}, weather group {sc.group}, management of the\n"
                  f"harness scenario {name}.")
    print("wrote", out)


if __name__ == "__main__":
    main()
