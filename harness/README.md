# harness/: verification and benchmarking tools

Tools that check the batched/tensor `pcse` (in `pcse/pcse`) against the frozen scalar oracle
`pcse_ref` (`reference/pcse_ref`), plus benchmarks and profiling. Background:
`PLAN_batched_pcse.md`, `PLAN_phase2.md`, `PLAN_phase3.md`, and `pcse/BATCHED.md` for the batched
design.

## The three pieces of the testing setup

| Path | Role | Rule |
|---|---|---|
| `reference/pcse_ref/` | **Oracle**: the original scalar PCSE, frozen (see its README) | never edit |
| `golden/` | Oracle runs of 56 scenarios: daily traces, call records, outputs (see its README) | regenerate only with `gen_golden` |
| `harness/` (this folder) | Builds scenario inputs, records the oracle, runs the batched model, compares | edit freely |

Tests live in `tests/` (run with `-c tests/pytest.ini`); the gym package has its own tests in
`pcse_gym/tests/`.

## Running things

Always run from the project root, as modules (`python -m harness.X`). The checkout folder
`./pcse` would shadow the installed (editable) `pcse` package as an empty namespace package, so
`harness/__init__.py` and `tests/conftest.py` remove the project root from `sys.path`. Scripts
outside these folders must do the same (see `plot_wofost.py`).

```bash
python -m pytest tests -c tests/pytest.ini -q            # full suite (~10-15 min, GPU tests skip without CUDA)
python -m pytest tests -c tests/pytest.ini --full        # + exhaustive oracle replay of every scenario
python -m pytest tests/test_phase6_equivalence.py -c tests/pytest.ini -k CWB_CNB   # one config
(cd pcse_gym && python -m pytest -q)                     # gym wrapper tests

python -m harness.gen_golden [--only SUBSTR]             # regenerate golden/ from the oracle (~1.5 min)
python -m harness.check_replay [--only SUBSTR]           # replay every module of every scenario vs the oracle
python -m harness.audit                                  # regenerate AUDIT.md (hidden state, kiosk use)
python -m harness.benchmark [--max-n 12288]              # season wall time vs N/device/dtype -> BENCHMARK.md
python -m harness.profile_step [--graph] [--n 6] [--device cuda] [--cprofile]   # ms per simulated day
```

## Files

| File | What |
|---|---|
| `__init__.py` | Paths (`ROOT`, `GOLDEN_DIR`, `DATA_DIR`, `CROP_PARAM_DIR`) and the `sys.path` fix. |
| `scenarios.py` | Scenario matrix: 6 configs x 9 crop/management setups in 2 weather groups (`NL_1976`, `NL_8485`), plus 2 SNOMIN crop-residue scenarios = 56. `SCENARIOS` (name -> Scenario), `batch_groups()` ((config, group) -> scenarios that run as one batch), `KNIFE_EDGE`. |
| `inputs.py` | `build_inputs(scenario, "pcse_ref" | "pcse")` -> (model class or engine, parameters, weather, agromanagement). For the batched package, pass lists of parameters/agromanagement to build one engine for N envs (see `profile_step.make_engine`). |
| `data/` | Offline inputs: WOFOST 8.1 crop YAMLs pinned to commit `4b81668`, and a layered soil profile. |
| `recorder.py` | Instruments `pcse_ref` at runtime and records daily traces, every method call, signals and zerofy. `run_scenario`, `save_golden`. |
| `gen_golden.py` | Writes `golden/` (and `golden/_alt/` for knife-edge scenarios). |
| `replay.py`, `check_replay.py` | Rebuild one module (or subtree) of the oracle alone and drive it with the recorded inputs; compare every call. Checks the recording, not the batched model. |
| `compare.py` | Value/trace comparison with tolerances (tensors accepted, NaN = None). |
| `batch_trace.py` | Runs a batch group on the batched `pcse` and builds per-env traces with the oracle's column names. `run_group`, `compare_scenario`, `compare_outputs`. The core of the equivalence tests. |
| `audit.py`, `AUDIT.md` | Static/dynamic audit of hidden state, kiosk membership and batching hazards. |
| `benchmark.py`, `BENCHMARK.md`, `benchmark.json` | Season wall time vs N, device, dtype, eager vs CUDA graph. `BENCHMARK_round1.md` is the old round-1 table. |
| `profile_step.py` | `make_engine(config, n, device, dtype, graph=False)` (an N-env engine from the `NL_8485` group) and a per-day profiler (ms/day, kernel launches, GPU busy time, cProfile). |
| `export_gym_data.py` | Writes the pcse_gym data folder (`pcse_gym/pcse_gym/data`: crops, soils, sites, agromanagement) from the pinned harness inputs and scenarios. |

## Comparison rules for the batched model (`batch_trace.py`)

- Tolerance rtol = atol = 1e-9 in float64 on CPU. Bitwise equality is impossible (1-ulp
  differences in transcendental functions; Python 3.12's compensated `sum`).
- Skipped columns: `_for_finalize` dicts, `_increments_W` (only used by `set_variable`), constant
  tables and engine bookkeeping flags (`SKIP_COLUMNS`, `SKIP_SUFFIXES`).
- Hidden attributes that are unset (None/NaN) in the oracle equal the declared default (0/False)
  in the batched model.
- Leaf classes lighter than 1e-12 kg/ha are dropped from LV/SLA/LVAGE in both traces.
- A scalar equals an array of identical values (the oracle's 0-d zero arrays).
- Knife-edge scenarios may match the alternate oracle trajectory (`golden/_alt`) instead.

## Harness input choices (not model behaviour)

- `OMEGAC` is not in the 8.1 crop files: 0.8, or 1.0 for potato/soybean (layered configs only).
- `RDMSOL` for layered soils = depth of the profile layers.
- `RDMCR` snapped down to a layer boundary for layered soils (a model requirement).
- Parameter overrides use `set_override(check=False)`, because crop parameters only exist after
  `set_active_crop`.

## Standing conventions for tests

- Always test batches with N >= 2 (bugs hide at N = 1).
- float64 in correctness tests; float32 is the runtime default.
- Branch semantics are exact (`where` on the same conditions as the oracle), no smoothing.
- New model behaviour needs a golden comparison or an oracle-based test, not only a unit test.

## Which test file covers what

| Test | Covers |
|---|---|
| `test_phase0_oracle.py` | Oracle unmodified (SHA manifest), golden complete, oracle replay (`--full`: all) |
| `test_phase1_core.py` | Batch primitives: templates, kiosk, zerofy/masks, decorators, ops, Afgen, astro, parameter provider |
| `test_phase6_equivalence.py` | Every batch group vs golden (traces + outputs), CPU float64 |
| `test_phase8_clocks_weather.py` | Per-env clocks, partial resets, multi-year weather, year sampling |
| `test_batch_properties.py` | Permutation invariance, env independence, N independence, float32 vs oracle, CUDA vs oracle / CPU |
| `test_gradients.py` | Parameter/Afgen-table/action gradients vs finite differences, inactive envs, truncated BPTT |
| `test_cuda_graph.py` | CUDA graph mode bitwise equal to eager mode (all configs, actions, reset, growth) |
| `test_weather_readers.py` | CABO, CSV, Excel, NASA POWER (cache), AgERA5, Open-Meteo feed the weather table |
| `test_lint.py` | AST rules for converted components (no in-place ops, no `min`/`max`, declared hidden state) |
