"""YAML configs (OmegaConf): the files in CropBench/_config load and build envs; extends,
overrides, interpolation and validation of the loader."""
from pathlib import Path

import pytest
import torch

from pcse_gym import WofostEnv, load_config
from pcse_gym.config import DATA_DIR, ObsVar

CONFIG_DIR = Path(__file__).resolve().parents[2] / "_config"
FILES = sorted(CONFIG_DIR.glob("*.yaml"))
OFFLINE = [f for f in FILES if "nasapower" not in f.name]


@pytest.mark.skipif(not FILES, reason="no _config folder")
@pytest.mark.parametrize("path", OFFLINE, ids=[f.stem for f in OFFLINE])
def test_config_files_build_envs(path):
    env = WofostEnv.from_yaml(path, ["n_envs=2", "device=cpu", "cuda_graph=false"])
    obs, _ = env.reset()
    for _ in range(3):
        obs, r, term, trunc, _ = env.step(torch.as_tensor(env.action_space.sample()))
    assert obs.shape == (2, len(env.cfg.observation.variables)) and torch.isfinite(r).all()


@pytest.mark.skipif(not FILES, reason="no _config folder")
def test_extends_and_overrides():
    base = load_config(CONFIG_DIR / "default.yaml")
    sn = load_config(CONFIG_DIR / "snomin_layered.yaml", ["n_envs=5", "action.fertilization.recovery=0.5"])
    assert base.data.crops == DATA_DIR / "crops"                    # ${pcse_gym_data:} resolved
    assert sn.model_config == "Wofost81_NWLP_MLWB_SNOMIN" and sn.n_envs == 5
    assert sn.action.fertilization.signal == "apply_n_snomin" and sn.action.fertilization.recovery == 0.5
    assert sn.action.irrigation == base.action.irrigation           # merged from default.yaml
    assert sn.observation.variables == base.observation.variables
    pm = load_config(CONFIG_DIR / "potential_maize.yaml")
    assert pm.action.irrigation.enabled is False and pm.action.irrigation.levels == (0.5, 1.0, 2.0)
    ic = load_config(CONFIG_DIR / "irrigation_continuous.yaml")
    assert ic.dtype == torch.float64 and ObsVar("SM", 0.0, 1.0, layer=0) in ic.observation.variables


def test_loader_validation(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("n_envs: 2\nobservation: {variables: [DVS, {name: TMAX, source: weather}]}\n")
    cfg = load_config(f)
    assert cfg.observation.variables == [ObsVar("DVS"), ObsVar("TMAX", source="weather")]
    f.write_text("n_envs: 2\naction: {irigation: {enabled: false}}\n")
    with pytest.raises(ValueError, match="irigation"):
        load_config(f)
    f.write_text("dtype: float17\n")
    with pytest.raises(ValueError, match="dtype"):
        load_config(f)
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ValueError, match="circular"):
        load_config(tmp_path / "a.yaml")
