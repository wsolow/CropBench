# _config: WofostEnv configurations (YAML, OmegaConf)

Each file describes a `wofost_gym.WofostEnvConfig`. Load one with:

```python
from wofost_gym import WofostEnv, load_config

env = WofostEnv.from_yaml("_config/_env_config/snomin_layered.yaml")
cfg = load_config("_config/_env_config/default.yaml", overrides=["n_envs=64", "device=cuda"])   # dotlist overrides
env = WofostEnv(cfg)
```

| File | What |
|---|---|
| `default.yaml` | Every field spelled out, with comments: N- and water-limited winter wheat 1984/85 (`Wofost81_NWLP_CWB_CNB`), 2 fields, CPU, daily discrete irrigation/N actions. |
| `snomin_layered.yaml` | SNOMIN with a layered soil; fertilizer actions in kg of material (`apply_n_snomin`). |
| `potential_maize.yaml` | Potential production of maize in 1985; no actions, weekly steps (a yield ceiling). |
| `irrigation_continuous.yaml` | Water-limited potato with the multi-layer water balance; continuous irrigation with a water cost, per-layer soil moisture observations, float64 (gradients). |
| `multi_crop_gpu.yaml` | 4096 fields in CUDA graph mode, six crop calendars and three soils assigned round-robin, weekly steps. |
| `nasapower_corvallis.yaml` | NASA POWER weather for Corvallis, OR (downloads on first use; move the season with `env.reset(options={"years": 2019})`). |

## How the files work

- **`extends: default.yaml`** merges a file onto another one, so a variant lists only what it changes. Mappings are merged and lists are replaced.
- **Interpolation**: OmegaConf interpolation works. `${wofost_gym_data:}` is the folder of the data files shipped with wofost_gym. Relative paths are relative to the working directory.
- **Validation**: unknown keys raise an error that lists the valid ones. `dtype` is a string (`float32`, `float64`). Observation variables are `ObsVar` mappings, or a plain variable name.
- **File lists**: `agromanagement`, `soil` and `site` can be lists. Field i gets entry i mod the list length, so `n_envs` can be overridden freely.
- **Available files**: see `wofost_gym/wofost_gym/data/README.md` for the shipped crop, soil, site and agromanagement files.
