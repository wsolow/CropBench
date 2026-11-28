"""Batched engines for the tests, built from the wofost_gym data files (wofost_gym.inputs.build_inputs).

Two weather groups (CABO NL1), each with heterogeneous crops in one batch:

* ``NL_8485``: campaign 1984-10-01 .. 1985-09-30, six crop calendars;
* ``NL_1976``: campaign 1976-01-01 .. 1976-12-31, three crop calendars.

The management variant of each agromanagement file follows the model configuration (irrigation
for the water-limited models, irrigation + N for the N-limited ones, SNOMIN amendments for SNOMIN),
and the soils alternate between three textures (classic) or three layered profiles.
"""

from __future__ import annotations

import torch
from wofost.engine import _walk
from wofost_gym.config import DATA_DIR, LAYERED_MODELS, MODEL_CONFIGS, WeatherConfig, WofostEnvConfig
from wofost_gym.inputs import build_inputs

CONFIGS = list(MODEL_CONFIGS)
CROPS = {
    "NL_8485": ["ww103", "barley", "maize", "potato_maxdur", "sugarbeet_earliest", "ww106_emerg_harvest"],
    "NL_1976": ["maize204", "potato_fontane", "soybean"],
}
VARIANT = {
    "Wofost81_PP": [],
    "Wofost81_WLP_CWB": ["irrigation"],
    "Wofost81_NWLP_CWB_CNB": ["irrigation_n"],
    "Wofost81_WLP_MLWB": ["irrigation_mlwb", "irrigation"],
    "Wofost81_NWLP_MLWB_CNB": ["irrigation_n_mlwb", "irrigation_n"],
    "Wofost81_NWLP_MLWB_SNOMIN": ["snomin"],
}
SOILS = {
    "classic": ["texture_1_coarse.yaml", "texture_3_medium_fine.yaml", "texture_4_fine.yaml"],
    "layered": ["layered_base.yaml", "layered_fine.yaml", "layered_coarse.yaml"],
}


def agro_files(config: str, group: str) -> list[str]:
    """The agromanagement files of a group, with the management variant of the config."""
    out = []
    for crop in CROPS[group]:
        name = f"{crop}_{group}.yaml"
        for v in VARIANT[config]:
            if (DATA_DIR / "agromanagement" / f"{crop}_{group}__{v}.yaml").exists():
                name = f"{crop}_{group}__{v}.yaml"
                break
        out.append(name)
    return out


def make_engine(
    config: str,
    n: int | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float64,
    group: str = "NL_8485",
    graph: bool = False,
    param_overrides: dict | None = None,
    agromanagement: list[str] | None = None,
    soil: list[str] | str | None = None,
):
    """Engine of ``n`` envs (default: one per agromanagement file of the group; files and soils
    repeat round-robin). ``agromanagement`` replaces the group's file list (e.g. mixed years),
    ``soil`` the soil list (default: three textures / layered profiles, by env index)."""
    agro = agromanagement or agro_files(config, group)
    n = n or len(agro)
    cfg = WofostEnvConfig(
        n_envs=n,
        model_config=config,
        agromanagement=agro,
        soil=soil or SOILS["layered" if config in LAYERED_MODELS else "classic"],
        device=device,
        dtype=dtype,
        weather=WeatherConfig(source="cabo", name="NL1", path=DATA_DIR / "weather"),  # shipped NL1 files, 1976-1999
    )
    cls, params, weather, agros = build_inputs(cfg)
    return cls(
        params, weather, agros, n_envs=n, device=device, dtype=dtype, cuda_graph=graph, param_overrides=param_overrides
    )


def dump_states(engine) -> dict:
    """{(class, kind, name): tensor (N, ...)} of every state ("S"), rate ("R") and registered
    hidden attribute ("H") of the soil and crop components."""
    out = {}
    for obj in _walk(engine.soil, engine.crop):
        nm = type(obj).__name__
        for kind, t in (("S", obj.states), ("R", obj.rates)):
            if t is None:
                continue
            for k, v in t.snapshot().items():
                if isinstance(v, torch.Tensor):
                    out[(nm, kind, k)] = v.detach().cpu()
        for k, v in obj._snapshot_hidden().items():
            if isinstance(v, torch.Tensor):
                out[(nm, "H", k)] = v.detach().cpu()
    return out


def env_state(dump: dict, i: int) -> dict:
    """Slice of ``dump_states`` for env ``i`` (NaN replaced by a sentinel so equal NaNs compare)."""
    return {k: torch.nan_to_num(v[i], nan=-7.0) for k, v in dump.items() if v.ndim >= 1 and v.shape[0] > i}


def same_env_state(a: dict, b: dict) -> list:
    """Keys whose values differ (bitwise) between two env_state dicts."""
    return [k for k in a if k not in b or not torch.equal(a[k], b[k])]


def assert_outputs_close(a, b, rtol=1e-12, atol=1e-12, where=""):
    """Recursive comparison of engine outputs (dicts / lists / dates / floats): floats within
    rtol/atol, everything else equal. Used where bitwise equality is too strict: CPU kernels may
    vectorize differently for different batch sizes (1-ulp differences in the layered soil)."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), (where, a.keys() ^ b.keys())
        for k in a:
            assert_outputs_close(a[k], b[k], rtol, atol, f"{where}.{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), (where, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            assert_outputs_close(x, y, rtol, atol, f"{where}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        assert a == b or abs(a - b) <= atol + rtol * max(abs(a), abs(b)) or (a != a and b != b), (where, a, b)
    else:
        assert a == b, (where, a, b)
