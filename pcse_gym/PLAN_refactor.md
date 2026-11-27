# Plan: WofostEnv on the pcse Engine directly (no BatchedEngine protocol)

pcse_gym now depends on the batched `pcse` package, so the indirection that existed while the
engine was being built (a `BatchedEngine` protocol, an `engine_factory` argument and a mock
engine) goes away. Only code in `pcse_gym/` changes.

## Changes

1. **Absolute imports** everywhere in `src/pcse_gym` (`from pcse_gym.config import ...`).
2. **Config owns the engine inputs** (`config.py`):
   * new `EngineInputs(parameterprovider, weatherdataprovider, agromanagement)`, mirroring the
     first three arguments of `pcse.engine.Engine` (each: one shared object, or a list of N);
   * `WofostEnvConfig.inputs: EngineInputs` and `WofostEnvConfig.engine_kwargs: dict` (extra
     Engine keyword arguments: `output_vars`, `param_overrides`, ...);
   * `model_config` names a class in `pcse.models` (e.g. `"Wofost81_NWLP_CWB_CNB"`).
3. **`WofostEnv(config)`** (`wofost_env.py`):
   * `__init__` builds the engine with `_build_engine()`:
     `getattr(pcse.models, cfg.model_config)(params, weather, agro, n_envs=, device=, dtype=,
     cuda_graph=, **engine_kwargs)`. Clear `ValueError`s for an unknown model or missing inputs, and
     a check that the engine has `n_envs` environments;
   * `self.engine` is typed `pcse.engine.Engine`;
   * `reset()` without a mask: `engine.reset()` (full restart with the original inputs). This is
     skipped on the first reset after construction, when the engine is already fresh;
     `reset(options={"reset_mask": m})`: `engine.reset(m)` (partial reset, random year);
   * actions go straight to `engine.apply_action(pcse.signals.irrigate / apply_n /
     apply_n_snomin, ...)` in two private methods (`_irrigate`, `_fertilize`). The queued dispatch
     keeps the agromanagement-event timing;
   * `step()` before `reset()` still raises; `close()` drops the engine (a later `reset()`
     rebuilds it).
4. **Remove** `engine.py` (protocol, `EngineFactory`, `send_*` helpers, signal-name fallbacks) and
   `testing.py` (`MockBatchedEngine`). `__init__.py` exports `EngineInputs` instead of
   `BatchedEngine` and `EngineFactory`.
5. **Tests**: everything runs on the real engine (N = 3, float64, CPU), with inputs built by
   `harness.inputs.build_inputs` (the pinned offline crop parameters) in a shared `conftest.py`.
   * `test_wofost_env.py`: spaces from config, actions reach the engine with the right
     amounts (recorded `apply_action` calls), truncation, terminated envs get zero reward,
     full reset reproduces the initial observation, config errors;
   * `test_real_engine.py`: the existing season / gradient / partial reset / CUDA-graph tests,
     converted to `WofostEnv(cfg)`.
6. **README**: the new constructor and config, no protocol or mock.

## Outside pcse_gym (not changed, as requested)

`plot_wofost.py` uses `WofostEnv(cfg, engine_factory)`; it has to move its inputs into
`cfg.inputs` to keep working.

## Round 2 (done): inputs built from the config, flat package layout

Supersedes the `EngineInputs` part above:
* The package moved from `src/pcse_gym` to `pcse_gym/pcse_gym`.
* `pcse_gym/inputs.py` builds the parameter providers, weather and agromanagement from
  `model_config` (any of the six models), `data` folder paths and file names, `weather` and the
  override dicts.
* Data files ship in `pcse_gym/data/{crops,soils,sites,agromanagement}`, exported from the harness
  by `python -m harness.export_gym_data`.
* `reset(options={"years": ...})` was added.
* `ObsVar.layer` / `ObsVar.reduce` were added for per-layer variables.
* `plot_wofost.py` uses the new config.
* Tests include a golden-output check per model. The profile is in `benchmarks/PROFILE.md`.
