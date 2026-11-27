# wofost_gym

Gymnasium environments around the **batched (tensor, CPU/GPU) WOFOST/WOFOST 8.1 engine** of CropBench (`../wofost/BATCHED.md`, `../PLAN_batched_wofost.md`).

One `WofostEnv` simulates N fields with one batched engine. Everything is a `torch.Tensor` of shape `(N,)` on the engine's device, and the env returns tensors directly (no numpy round trip):

| `step()` output | shape | meaning |
|---|---|---|
| `obs` | `(N, n_obs)` | configured engine variables and weather drivers |
| `reward` | `(N,)` | increase of the yield variable minus water/fertilizer costs |
| `terminated` | `(N,)` bool | the engine ended that field's simulation |
| `truncated` | `(N,)` bool | `max_steps` reached |

In continuous action mode the reward is differentiable with respect to the action amounts: gradients flow through the engine back to the irrigation and fertilizer actions.

## Engine and inputs

`WofostEnv(config)` builds its `wofost.engine.Engine` in `__init__`, entirely from the config:

- **`model_config`**: one of the six WOFOST 8.1 configurations (`wofost_gym.MODEL_CONFIGS`): `Wofost81_PP`, `Wofost81_WLP_CWB`, `Wofost81_NWLP_CWB_CNB`, `Wofost81_WLP_MLWB`, `Wofost81_NWLP_MLWB_CNB`, `Wofost81_NWLP_MLWB_SNOMIN`.
- **Input files**: `agromanagement`, `soil` and `site` name a file in the matching folder of `config.data` (`DataPaths`; defaults: the files in `wofost_gym/data/`, see its README). Each can be one file for all envs or a list (env i gets entry i mod the list length). `soil` and `site` default to the model's type: a classic soil and site, or a layered profile and the SNOMIN site.
- **Crop parameters**: read from `data.crops`. The crop and variety come from the agromanagement file.
- **`weather`** (`WeatherConfig`): NASA POWER (default; latitude/longitude, default Wageningen NL; data from 1981, downloaded on first use and cached), CABO station files (`path` required), or CSV/Excel files.
- **Overrides**: `soil_overrides`, `site_overrides` and `param_overrides` (any parameter, including crop parameters and Afgen tables) apply to every env. `engine_kwargs` passes extra Engine arguments (`output_vars`, ...).
- **Layered configurations**: OMEGAC defaults to 0.8 (it is not in the 8.1 crop files). The crop's RDMCR is snapped to a soil layer boundary, as the model requires.

Envs with the same (agromanagement, soil, site) share one `ParameterProvider`. The engine is available as `env.engine`.

- **Actions**: queued with `Engine.apply_action`, so they take effect during the next simulated day, like scheduled agromanagement events. Events in the agromanagement file are applied as well.
- **`reset()`**: restarts every env with the original inputs (rebuilds the engine, about 0.2 s).
- **`reset(options={"reset_mask": mask})`**: restarts only the masked envs, in a random year with complete weather. The other envs continue untouched.
- **`reset(options={"years": 1990})`**: restarts all envs (or the masked ones) with the agromanagement shifted to that campaign start year (int, or one per env).
- **Layered soil observations**: per-layer variables such as SM are `(N, n_layers)` in the layered configurations. `ObsVar(layer=k)` observes one layer, and `ObsVar(reduce="mean"|"sum"|"min"|"max")` reduces over the layers (unweighted; the default is the mean).
- **`cuda_graph=True`**: replays each simulated day as a CUDA graph. This is fast but gives no gradients.

| Action | Signal sent to the engine |
|---|---|
| Irrigation | `irrigate` (amount, efficiency) |
| N fertilization | `apply_n`, or `apply_n_snomin` for SNOMIN |
| Planting (on by default) | `crop_start` for the envs that plant |
| Harvesting (on by default) | `crop_finish` (finish type "harvest") for the envs that harvest |

### Planting and harvesting

`ActionConfig.calendar` (`CropCalendarActionConfig(planting=True, harvesting=True)`) makes planting and harvesting agent actions. The crop and variety still come from the agromanagement file (one crop per season).

- **Engine flags**: the engine is built with `manual_crop_start` / `manual_crop_finish`. The crop calendar then neither sows on `crop_start_date` nor harvests on `crop_end_date`, and the crop is not removed at maturity. `max_duration` still ends the crop.
- **Plant**: starts the crop on the next simulated day, by sowing or emergence (the calendar's `crop_start_type`). It has effect only once per season (`info["planted"]`). The first day of a season is simulated by `reset()`, so the earliest planting day is the second day.
- **Harvest**: removes the crop on the next simulated day. It has effect only while a crop is in the field (`info["harvested"]`). Then, as with a calendar harvest, the env terminates if nothing else is scheduled.
- **Equivalence with the calendar**: a season with plant/harvest actions on days D/H is identical to a season whose crop calendar sows on D and harvests on H (`tests/test_crop_calendar_actions.py`).
- **Calendar behaviour**: set `planting=False` / `harvesting=False` to let the agromanagement file sow / harvest.
- **Reward**: the default reward (increase of TWSO) does not depend on harvesting. A harvest only ends the crop.

## Configuration

```python
import torch
from wofost_gym import WofostEnv, WofostEnvConfig, WeatherConfig, ActionConfig, RewardConfig

cfg = WofostEnvConfig(
    n_envs=1024, device="cuda", dtype=torch.float32,
    model_config="Wofost81_NWLP_MLWB_SNOMIN",
    agromanagement=["ww103_NL_8485.yaml", "barley_NL_8485.yaml"] * 512,   # one per env (or one file)
    soil="layered_fine.yaml",                  # None = the model's default soil
    site_overrides={"WAV": 8.0},
    weather=WeatherConfig(source="nasapower", latitude=51.97, longitude=5.67),
    intervention_interval=7,                    # days per step
    action=ActionConfig(mode="discrete"),       # Discrete: no-op + each irrigation/N level
    reward=RewardConfig(irrigation_cost=10.0, fertilizer_cost=1.0),
)
env = WofostEnv(cfg)                            # loads the inputs and builds the engine
obs, info = env.reset()
obs, r, term, trunc, info = env.step(torch.zeros(1024, dtype=torch.long))
env.reset(options={"reset_mask": term | trunc})  # per-env reset (autoreset is disabled)
```

For SNOMIN, set `FertilizationConfig(signal="apply_n_snomin")`; the amounts are kg of material per ha.

### Factory

`wofost_gym.factory.make_config(model_config, **options)` builds a `WofostEnvConfig` from flat keyword options, and `make_env(...)` builds the env (both also exported from `wofost_gym`). Examples of options: `n_envs`, `agromanagement`, `soil`, `weather="nasapower"`, `latitude`, `longitude`, `wav`, `co2`, `navaili`, `rootable_depth`, `action_mode`, `irrigation_levels`, `planting`, `harvesting`. It applies the model-dependent rules: for SNOMIN, fertilization sends `apply_n_snomin` and NAVAILI/NSOILBASE are dropped; RDMSOL applies to classic soils only. `CropBench/scripts/plot/plot_wofost.py` builds its env this way.

```python
from wofost_gym import make_env
env = make_env("Wofost81_WLP_CWB", n_envs=16, agromanagement="maize_NL_8485.yaml", wav=8.0)
```

### YAML configs

`wofost_gym.load_config(path, overrides)` reads a config from YAML with OmegaConf, and `WofostEnv.from_yaml(path, overrides)` builds the env from it.

- **Composition**: `extends:` composes files.
- **Overrides**: dotlists such as `["n_envs=64", "device=cuda"]`.
- **Data folder**: `${wofost_gym_data:}` is the shipped data folder.
- **Examples**: `CropBench/_config/_env_config/` (see its README).
- **RL training**: `wofost_gym.rsl_rl_env.RslRlVecEnv` adapts the env to the rsl_rl `VecEnv` interface (TensorDict observations, autoreset into random years); `CropBench/scripts/rl/train.py` trains PPO with it (`python scripts/rl/train.py n_envs=256`).
- **Plain dicts**: `config_from_dict(d)` converts a dict.

- **Discrete mode:** one `Discrete(K)` action per env. Index 0 is the no-op, followed by each level of each enabled amount kind, then "plant" and "harvest" (`env.action_names` lists them).
- **Continuous mode:** a `Box` per env with one amount per enabled kind, clamped to `[0, max_amount]`, then one entry in `[0, 1]` each for "plant" and "harvest" (> 0.5 acts).
- **Finished envs:** they receive no-op actions and zero reward.

## Install and test

```bash
pip install -e ".[test]"
python -m pytest                       # 38 tests, about 40 s (CUDA tests skip without a GPU)
python -m benchmarks.profile_env       # step time vs N, seasons with resets -> benchmarks/PROFILE.md
```

The package lives in `wofost_gym/wofost_gym/`. Pytest puts this folder on the path (`pythonpath = ["."]`), so the tests also run without installing. From the CropBench root, add `wofost_gym/` to `sys.path` (as `plot_wofost.py` does) or install the package.

- `tests/test_crop_calendar_actions.py`: plant/harvest actions equal the crop calendar with the same dates (four models), plant once, harvest needs a crop, mature crop stays until harvested, CUDA graph equal to eager.
- `tests/test_wofost_env.py`: construction from the config for all six models, per-env files and overrides, layer reduction, actions, truncation, resets.
- `tests/test_real_engine.py`: full seasons, gradients, partial reset, and CUDA graph equal to eager.
- `tests/test_yaml_config.py`: every `_config/*.yaml` builds an env; `extends`, overrides and validation of the loader.
