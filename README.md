# CropBench

CropBench is a benchmark for evaluating LLM agents on farm management. An agent manages one or
many simulated fields over a growing season. Each day (or each step) it decides whether to plant,
irrigate, fertilize or harvest, and it is scored on the outcome: crop yield, minus the cost of
water and fertilizer.

The fields are simulated with **WOFOST 8.1**, a widely used, process-based crop growth model, in
a batched PyTorch version of [WOFOST](https://github.com/ajwdewit/pcse). One engine simulates
thousands of fields at once on CPU or GPU, and the simulation is differentiable. The same
environments serve LLM agents, scripted policies and reinforcement-learning baselines.

**Authors:** Jared Wilber (NVIDIA) and William Solow (Oregon State University).

## Repository layout

| Path | What |
|---|---|
| `wofost/` | Batched, GPU-capable, differentiable WOFOST (WOFOST 8.1, six model configurations: potential, water-limited and nitrogen-limited production; classic or multi-layer soil water; SNOMIN soil nitrogen). |
| `wofost_gym/` | `WofostEnv`, a vectorized Gymnasium environment around the engine. It holds the configuration dataclasses, the env factory (`make_env`), crop/soil/site/agromanagement data files and an adapter for rsl_rl. See `wofost_gym/README.md`. |
| `discrete_rsl_rl/` | [rsl_rl](https://github.com/leggedrobotics/rsl_rl) with discrete (multi-discrete) action support, for PPO baselines. |
| `_config/_env_config/` | Example environment configs (YAML). `default.yaml` lists every field. |
| `_config/_rl_config/` | PPO configuration for the RL baseline. |
| `scripts/plot/plot_wofost.py` | Runs one season with a scripted management schedule and plots the daily crop, soil and weather trajectories. |
| `scripts/rl/train.py` | Trains a PPO baseline on `WofostEnv`. |
| `tests/` | Regression tests of the batched engine (CUDA graph vs eager, gradients, batch properties, primitives). `wofost_gym/tests/` tests the environment. |

## Installation

```bash
git clone <repository-url> CropBench
cd CropBench

# 1. A Python 3.12 environment
conda create -n cropbench python=3.12 -y
conda activate cropbench

# 2. The local packages, editable, in one command
pip install -e ./wofost -e ./wofost_gym -e ./discrete_rsl_rl -e ".[plot,test]"

```


With [uv](https://docs.astral.sh/uv/), `uv sync --extra plot --extra test` installs the same set
(the local packages are declared in `[tool.uv.sources]`).

**Weather.** The default weather source is [NASA POWER](https://power.larc.nasa.gov/) at
Wageningen (NL). Data covers 1981 to the present. The first run needs internet; the data is then
cached in `~/.wofost/meteo_cache`. Choose another location with `weather.latitude` /
`weather.longitude` in a config, or `--lat` / `--lon` for the plot script. CABO station files and
CSV/Excel files also work (`weather.source: cabo | csv | excel` with `weather.path`).

**Working directory.** Don't start Python in the repository root to import the packages: the
source folders `./wofost` and `./wofost_gym` would be imported as empty namespace packages and shadow
the installed ones. The scripts below handle this and can be run from the root.

## Quick start

### Run a season from Python

```python
import torch
from wofost_gym import make_env

# 4 fields of winter wheat (1984/85, Wageningen), N- and water-limited WOFOST 8.1, one step per day
env = make_env("Wofost81_NWLP_CWB_CNB", n_envs=4, agromanagement="ww103_NL_8485.yaml")
print(env.action_names)
# ['noop', 'irrigation:0.5', 'irrigation:1', 'irrigation:2', 'fertilization:20',
#  'fertilization:40', 'fertilization:80', 'plant', 'harvest']
obs_names = [v.name for v in env.cfg.observation.variables]   # DVS, LAI, TAGP, TWSO, SM, ...

obs, info = env.reset()
A = {name: i for i, name in enumerate(env.action_names)}
total = torch.zeros(env.num_envs)
for day in range(400):
    # a simple scripted policy; an LLM agent would choose these actions from the observations
    dvs = obs[:, obs_names.index("DVS")]
    action = torch.full((env.num_envs,), A["noop"])
    if day == 14:
        action[:] = A["plant"]                    # sow on day 15 of the season
    action[dvs >= 2.0] = A["harvest"]             # harvest once the crop is mature
    obs, reward, terminated, truncated, info = env.step(action)
    total += reward
    if bool((terminated | truncated).all()):
        break
print("yield-based return per field:", total.tolist())
```

Observations are a `(n_envs, n_obs)` tensor and rewards a `(n_envs,)` tensor. Every config option
can also be given in YAML; see `_config/_env_config/default.yaml` and `wofost_gym/README.md`:

```python
from wofost_gym import WofostEnv
env = WofostEnv.from_yaml("path/to/CropBench/_config/_env_config/default.yaml",
                         overrides=["n_envs=64", "device=cuda"])
```

### Plot one season

```bash
python scripts/plot/plot_wofost.py                                  # -> wofost_run.png
python scripts/plot/plot_wofost.py --plant 11-01 --harvest 07-20 --fert 03-20:80 --irrigate 05-15:2
python scripts/plot/plot_wofost.py --model Wofost81_WLP_CWB --agro maize_NL_8485.yaml --year 2010
python scripts/plot/plot_wofost.py --lat 44.56 --lon -123.26 --year 2019   # Corvallis, Oregon
python scripts/plot/plot_wofost.py --help
```

### Train a PPO baseline

```bash
python scripts/rl/train.py n_envs=256                      # default env and PPO configs, logs in exp/
python scripts/rl/train.py --env_config _config/_env_config/snomin_layered.yaml n_envs=128 \
    --rl_overrides train_cfg.algorithm.learning_rate=1e-4 --num_iterations 1000
tensorboard --logdir exp
```

Arguments of the form `key=value` override the env config. Each finished field restarts in a
random year with complete weather.

### Run the tests

```bash
python -m pytest tests -c tests/pytest.ini -q        # batched engine (GPU tests skip without CUDA)
(cd wofost_gym && python -m pytest -q)                 # environment
```

## License

EUPL-1.2 (see `LICENSE`). WOFOST is developed by Allard de Wit and Herman Berghuijs (Wageningen
University & Research); this repository modifies it for batched, GPU and differentiable use.
