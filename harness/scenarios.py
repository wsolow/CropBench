"""Scenario matrix for golden-data generation.

Every scenario belongs to a *group*. A group fixes the simulation window and the weather
(shared calendar, shared weather), so all scenarios of one group and one config can later
run as a single heterogeneous batch: different crops, varieties, soils, site parameters,
parameter overrides and management per env.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

D = dt.date

CONFIGS = [
    "Wofost81_PP",
    "Wofost81_WLP_CWB",
    "Wofost81_NWLP_CWB_CNB",
    "Wofost81_WLP_MLWB",
    "Wofost81_NWLP_MLWB_CNB",
    "Wofost81_NWLP_MLWB_SNOMIN",
]
LAYERED = {"Wofost81_WLP_MLWB", "Wofost81_NWLP_MLWB_CNB", "Wofost81_NWLP_MLWB_SNOMIN"}
N_LIMITED = {"Wofost81_NWLP_CWB_CNB", "Wofost81_NWLP_MLWB_CNB", "Wofost81_NWLP_MLWB_SNOMIN"}
WATER_LIMITED = set(CONFIGS) - {"Wofost81_PP"}

# group -> (campaign start, simulation end, CABO weather file id)
GROUPS = {
    "NL_8485": (D(1984, 10, 1), D(1985, 9, 30), "NL1"),
    "NL_1976": (D(1976, 1, 1), D(1976, 12, 31), "NL1"),
}


@dataclass
class CropSpec:
    crop: str
    variety: str
    start_date: dt.date
    start_type: str = "sowing"
    end_type: str = "maturity"
    end_date: dt.date | None = None
    max_duration: int = 330


@dataclass
class Scenario:
    name: str
    group: str
    config: str
    crop: CropSpec
    soil: str  # classic: texture name; layered: profile variant name
    rootable_depth: float = 120.0  # classic soils only
    site: dict = field(default_factory=dict)
    param_overrides: dict = field(default_factory=dict)  # crop/soil params (incl. Afgen tables)
    timed_events: list = field(default_factory=list)  # AgroManager TimedEvents definitions
    state_events: list = field(default_factory=list)  # AgroManager StateEvents definitions

    @property
    def window(self):
        return GROUPS[self.group][:2]

    @property
    def weather_id(self):
        return GROUPS[self.group][2]


def irrigation(dates_amounts, efficiency=0.8):
    return {
        "event_signal": "irrigate",
        "name": "irrigation",
        "comment": "cm",
        "events_table": [{d: {"amount": a, "efficiency": efficiency}} for d, a in dates_amounts],
    }


def n_fert(dates_amounts, recovery=0.7):
    return {
        "event_signal": "apply_n",
        "name": "N fertilizer",
        "comment": "kg N/ha",
        "events_table": [{d: {"N_amount": a, "N_recovery": recovery}} for d, a in dates_amounts],
    }


def n_fert_snomin(dates_amounts):
    """Mineral fertilizer (calcium ammonium nitrate-like) for SNOMIN: material amount in kg/ha."""
    return {
        "event_signal": "apply_n_snomin",
        "name": "N fertilizer (SNOMIN)",
        "comment": "kg material/ha",
        "events_table": [
            {
                d: {
                    "amount": a,
                    "application_depth": 10.0,
                    "cnratio": 0.0,
                    "initial_age": 0.0,
                    "f_NH4N": 0.135,
                    "f_NO3N": 0.135,
                    "f_orgmat": 0.0,
                }
            }
            for d, a in dates_amounts
        ],
    }


def manure_snomin(d, amount):
    """Organic amendment for SNOMIN."""
    return {
        "event_signal": "apply_n_snomin",
        "name": "manure (SNOMIN)",
        "comment": "kg material/ha",
        "events_table": [
            {
                d: {
                    "amount": amount,
                    "application_depth": 15.0,
                    "cnratio": 15.0,
                    "initial_age": 2.0,
                    "f_NH4N": 0.003,
                    "f_NO3N": 0.0,
                    "f_orgmat": 0.15,
                }
            }
        ],
    }


def dvs_n_events(thresholds_amounts, snomin=False):
    if snomin:
        tbl = [
            {
                t: {
                    "amount": a,
                    "application_depth": 10.0,
                    "cnratio": 0.0,
                    "initial_age": 0.0,
                    "f_NH4N": 0.135,
                    "f_NO3N": 0.135,
                    "f_orgmat": 0.0,
                }
            }
            for t, a in thresholds_amounts
        ]
        sig = "apply_n_snomin"
    else:
        tbl = [{t: {"N_amount": a, "N_recovery": 0.7}} for t, a in thresholds_amounts]
        sig = "apply_n"
    return {
        "event_signal": sig,
        "event_state": "DVS",
        "zero_condition": "rising",
        "name": "DVS-based N",
        "comment": "",
        "events_table": tbl,
    }


def sm_irrigation_event(threshold, amount=3.0):
    """Irrigate when root-zone soil moisture falls below a threshold."""
    return {
        "event_signal": "irrigate",
        "event_state": "SM",
        "zero_condition": "falling",
        "name": "SM-triggered irrigation",
        "comment": "",
        "events_table": [{threshold: {"amount": amount, "efficiency": 0.8}}],
    }


# Each entry: (crop spec, classic soil, rootable depth, layered variant, site overrides, param overrides)
CROPS = {
    "NL_8485": [
        (
            "ww103",
            CropSpec("wheat", "Winter_wheat_103", D(1984, 10, 15)),
            "texture_3_medium_fine",
            120.0,
            "base",
            {"WAV": 10.0},
            {},
        ),
        (
            "ww106_emerg_harvest",
            CropSpec("wheat", "Winter_wheat_106", D(1984, 10, 28), "emergence", "harvest", D(1985, 8, 1)),
            "texture_4_fine",
            150.0,
            "fine",
            {"WAV": 20.0},
            {"TSUM1": 1100.0, "SPAN": 33.0},
        ),
        (
            "barley",
            CropSpec("barley", "Spring_barley_301", D(1985, 3, 20)),
            "texture_2_medium_coarse",
            80.0,
            "coarse",
            {"WAV": 5.0},
            {},
        ),
        (
            "maize",
            CropSpec("maize", "Grain_maize_201", D(1985, 4, 25)),
            "texture_1_coarse",
            100.0,
            "base",
            {"WAV": 8.0},
            {"SLATB": [0.0, 0.0030, 0.78, 0.0025, 2.0, 0.0020]},
        ),  # Afgen override
        (
            "potato_maxdur",
            CropSpec("potato", "Potato_701", D(1985, 5, 1), "emergence", max_duration=100),
            "texture_3_medium_fine",
            120.0,
            "fine",
            {"WAV": 12.0},
            {},
        ),
        (
            "sugarbeet_earliest",
            CropSpec("sugarbeet", "Sugarbeet_601", D(1985, 4, 10), "sowing", "earliest", D(1985, 9, 20)),
            "texture_4_fine",
            120.0,
            "coarse",
            {"WAV": 15.0},
            {},
        ),
    ],
    "NL_1976": [
        (
            "maize204",
            CropSpec("maize", "Grain_maize_204", D(1976, 4, 20)),
            "texture_2_medium_coarse",
            120.0,
            "base",
            {"WAV": 6.0},
            {},
        ),
        (
            "potato_fontane",
            CropSpec("potato", "Fontane", D(1976, 4, 15)),
            "texture_3_medium_fine",
            100.0,
            "coarse",
            {"WAV": 10.0},
            {},
        ),
        (
            "soybean",
            CropSpec("soybean", "Soybean_901", D(1976, 5, 10)),
            "texture_4_fine",
            120.0,
            "fine",
            {"WAV": 14.0},
            {"CVO": 0.65},
        ),
    ],
}


def _management(config, group, tag, crop):
    """Management per (config, scenario). Signals a config does not use are left out."""
    timed, state = [], []
    y = crop.start_date.year if crop.start_date.month < 10 else crop.start_date.year + 1
    snomin = config == "Wofost81_NWLP_MLWB_SNOMIN"
    if config in WATER_LIMITED:
        if tag in ("barley", "maize204", "sugarbeet_earliest"):
            timed.append(irrigation([(D(y, 6, 1), 2.5), (D(y, 6, 25), 3.0), (D(y, 7, 15), 2.0)]))
        if tag in ("potato_fontane", "maize"):
            if config in LAYERED:  # SM is a per-layer array there, so use timed irrigation
                timed.append(irrigation([(D(y, 6, 10), 3.0), (D(y, 7, 5), 3.0)]))
            else:
                state.append(sm_irrigation_event(0.25))
    if config in N_LIMITED:
        if tag.startswith("ww"):
            if snomin:
                timed.append(n_fert_snomin([(D(y, 3, 15), 300.0), (D(y, 4, 25), 250.0)]))
                timed.append(manure_snomin(D(y - 1, 10, 5), 20000.0))
            else:
                timed.append(n_fert([(D(y, 3, 15), 60.0), (D(y, 4, 25), 60.0)]))
        elif tag in ("maize", "soybean", "sugarbeet_earliest"):
            state.append(dvs_n_events([(0.3, 250.0 if snomin else 40.0), (0.8, 200.0 if snomin else 30.0)], snomin))
        elif tag in ("potato_maxdur", "potato_fontane", "maize204"):
            if snomin:
                timed.append(n_fert_snomin([(crop.start_date + dt.timedelta(days=20), 400.0)]))
            else:
                timed.append(n_fert([(crop.start_date + dt.timedelta(days=20), 80.0)]))
        # barley gets no N: N-starved case
    return timed, state


def build_matrix() -> list[Scenario]:
    out = []
    for config in CONFIGS:
        for group, crops in CROPS.items():
            for tag, crop, soil_c, rdepth, soil_l, site, overrides in crops:
                timed, state = _management(config, group, tag, crop)
                site = dict(site)
                if config in N_LIMITED and config != "Wofost81_NWLP_MLWB_SNOMIN":
                    site.update(
                        NAVAILI=10.0 + 5.0 * (len(out) % 3), NSOILBASE=30.0, NSOILBASE_FR=0.025, BG_N_SUPPLY=0.05
                    )
                out.append(
                    Scenario(
                        name=f"{config}__{group}__{tag}",
                        group=group,
                        config=config,
                        crop=crop,
                        soil=soil_l if config in LAYERED else soil_c,
                        rootable_depth=rdepth,
                        site=site,
                        param_overrides=dict(overrides),
                        timed_events=timed,
                        state_events=state,
                    )
                )
    return out


@dataclass
class ResidueCropSpec(CropSpec):
    """Crop calendar with crop residues returned to the soil (CropCalendarWithCropResidues)."""

    frac_LV_harvested: float = 0.5
    frac_ST_harvested: float = 0.7
    frac_SO_harvested: float = 1.0
    ploughing_depth: float = 15.0


def residue_scenarios() -> list[Scenario]:
    """SNOMIN scenarios with crop residues (extra batch group 'NL_8485' members)."""
    cfg = "Wofost81_NWLP_MLWB_SNOMIN"
    out = []
    for tag, crop in [
        ("ww103_residues", ResidueCropSpec("wheat", "Winter_wheat_103", D(1984, 10, 15))),
        (
            "barley_residues",
            ResidueCropSpec(
                "barley",
                "Spring_barley_301",
                D(1985, 3, 20),
                frac_LV_harvested=0.2,
                frac_ST_harvested=0.5,
                ploughing_depth=25.0,
            ),
        ),
    ]:
        out.append(
            Scenario(
                name=f"{cfg}__NL_8485__{tag}",
                group="NL_8485",
                config=cfg,
                crop=crop,
                soil="base" if tag.startswith("ww") else "fine",
                timed_events=[n_fert_snomin([(D(1985, 3, 15), 300.0)])],
            )
        )
    return out


SCENARIOS = {s.name: s for s in build_matrix() + residue_scenarios()}


def batch_groups() -> dict[tuple[str, str], list[Scenario]]:
    """(config, group) -> scenarios that can run as one batch (shared calendar and weather)."""
    g: dict[tuple[str, str], list[Scenario]] = {}
    for s in SCENARIOS.values():
        g.setdefault((s.config, s.group), []).append(s)
    return g


# Knife-edge scenarios: the oracle trajectory is decided by the sign of a quantity that is zero up
# to rounding (here: LIMDRY between two layers at identical moisture in WaterBalanceLayered). A
# relative perturbation of 1e-13 of any input flips the oracle onto the alternate trajectory. For
# these scenarios an alternate golden run (perturbed input) is recorded as well, and the batched
# run must match one of the two oracle trajectories exactly (to tolerance).
KNIFE_EDGE = {
    "Wofost81_NWLP_MLWB_SNOMIN__NL_8485__barley": {"site": {"CO2": 360.0 * (1 + 1e-13)}},
    # flips on CUDA (GPU math rounding), CPU follows the primary trajectory
    "Wofost81_NWLP_MLWB_CNB__NL_8485__ww106_emerg_harvest": {"site": {"CO2": 360.0 * (1 + 1e-13)}},
}


def knife_edge_variant(name):
    import copy

    sc = copy.deepcopy(SCENARIOS[name])
    pert = KNIFE_EDGE[name]
    sc.site.update(pert.get("site", {}))
    sc.param_overrides.update(pert.get("params", {}))
    return sc
