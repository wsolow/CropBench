"""WofostEnv reproduces the oracle's golden outputs when configured from the shipped data files.

For a harness scenario of each model configuration, the env is configured only through
WofostEnvConfig (agromanagement / soil files + overrides), runs the season with no-op actions
(N = 2 identical envs) and the engine's summary, terminal and daily outputs must equal the golden
data (rtol = atol = 1e-9, float64). Skipped without the CropBench harness and golden data.
"""
import pytest
import torch

harness = pytest.importorskip("harness")
from harness.batch_trace import compare_outputs   # noqa: E402
from harness.scenarios import LAYERED, SCENARIOS  # noqa: E402

from pcse_gym import ActionConfig, FertilizationConfig, IrrigationConfig, WofostEnv, WofostEnvConfig
from pcse_gym.config import DataPaths

NAMES = [
    "Wofost81_PP__NL_8485__maize",                         # with an Afgen override (SLATB)
    "Wofost81_WLP_CWB__NL_8485__barley",
    "Wofost81_NWLP_CWB_CNB__NL_8485__ww103",
    "Wofost81_WLP_MLWB__NL_1976__potato_fontane",
    "Wofost81_NWLP_MLWB_CNB__NL_8485__sugarbeet_earliest",
    "Wofost81_NWLP_MLWB_SNOMIN__NL_8485__ww103",
    "Wofost81_NWLP_MLWB_SNOMIN__NL_8485__barley_residues",  # crop residues calendar
]
LABEL = {"Wofost81_PP": None, "Wofost81_WLP_CWB": "irrigation", "Wofost81_WLP_MLWB": "irrigation",
         "Wofost81_NWLP_CWB_CNB": "irrigation_n", "Wofost81_NWLP_MLWB_CNB": "irrigation_n",
         "Wofost81_NWLP_MLWB_SNOMIN": "snomin"}


def scenario_config(name, n=2):
    sc = SCENARIOS[name]
    tag = name.split("__")[2]
    agro_dir = DataPaths().agromanagement
    agro = f"{tag}_{sc.group}.yaml"
    label = LABEL[sc.config]
    if label and (sc.timed_events or sc.state_events):
        agro = f"{tag}_{sc.group}__{label}.yaml"
        mlwb = f"{tag}_{sc.group}__{label}_mlwb.yaml"
        if sc.config in LAYERED and (agro_dir / mlwb).exists():
            agro = mlwb
    overrides = dict(sc.param_overrides)
    if sc.config in LAYERED:
        overrides.setdefault("OMEGAC", 1.0 if sc.crop.crop in ("potato", "soybean") else 0.8)
        soil, soil_ov = f"layered_{sc.soil}.yaml", {}
    else:
        soil, soil_ov = f"{sc.soil}.yaml", {"RDMSOL": sc.rootable_depth}
    no_actions = ActionConfig(irrigation=IrrigationConfig(enabled=False),
                              fertilization=FertilizationConfig(enabled=False))
    return WofostEnvConfig(n_envs=n, model_config=sc.config, dtype=torch.float64, agromanagement=agro,
                           soil=soil, soil_overrides=soil_ov, site_overrides=dict(sc.site),
                           param_overrides=overrides, action=no_actions)


@pytest.mark.parametrize("name", NAMES)
def test_env_matches_golden(name):
    env = WofostEnv(scenario_config(name))
    env.reset()
    assert env.single_action_space.n == 1                    # only the no-op
    noop = torch.zeros(2, dtype=torch.long)
    while not bool(env.step(noop)[2].all()):
        pass
    for i in range(2):
        diffs = compare_outputs(name, env.engine, i)
        assert not any(diffs.values()), {k: v[:3] for k, v in diffs.items() if v}
