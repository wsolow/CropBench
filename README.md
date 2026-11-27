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

**Weather.** The default weather source is [NASA POWER](https://power.larc.nasa.gov/) at
Wageningen (NL). Data covers 1981 to the present. The first run needs internet; the data is then
cached in `~/.wofost/meteo_cache`. Choose another location with `weather.latitude` /
`weather.longitude` in a config, or `--lat` / `--lon` for the plot script. CABO station files and
CSV/Excel files also work (`weather.source: cabo | csv | excel` with `weather.path`).

**Working directory.** Don't start Python in the repository root to import the packages: the
source folders `./wofost` and `./wofost_gym` would be imported as empty namespace packages and shadow
the installed ones. The scripts below handle this and can be run from the root.

## Quick start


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
python scripts/rl/train.py n_envs=256                     
python scripts/rl/train.py --env_config _config/_env_config/snomin_layered.yaml n_envs=128 \
    --rl_overrides train_cfg.algorithm.learning_rate=1e-4 --num_iterations 1000
tensorboard --logdir exp
```

Arguments of the form `key=value` override the env config. Each finished field restarts in a
random year with complete weather.
