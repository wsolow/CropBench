# CropBench verification harness (Phase 0)

The oracle-based test infrastructure for the batched/tensor PCSE conversion (`PLAN_batched_pcse.md`).

## Pieces

| Path | What |
|---|---|
| `reference/pcse_ref/` | **Frozen oracle**: a verbatim copy of `pcse/pcse` taken before conversion (imports renamed only). Read-only; checked against `reference/MANIFEST.sha256.json`. |
| `harness/data/wofost81_crop_params/` | WOFOST 8.1 crop YAMLs pinned to commit `4b81668` (offline, reproducible). |
| `harness/data/soil_profile_example.yaml` | Layered soil profile (from the `SoilProfile` docstring, with `FSOMI` added to `SubSoilType`). |
| `harness/scenarios.py` | Scenario matrix: 6 configs × 9 crop/management setups in 2 shared-weather groups, plus 2 SNOMIN crop-residue scenarios (56 scenarios). `batch_groups()` gives the (config, group) sets that run as one batch. |
| `harness/inputs.py` | Builds inputs for a scenario against any pcse-like package (`pcse_ref` or `pcse`). |
| `harness/recorder.py` | Runtime instrumentation of `pcse_ref`: daily full traces, per-call records (kiosk reads, membership checks, args, return value, rates/states/hidden after the call, shared soil profile at entry), signals, zerofy. |
| `harness/replay.py` | Rebuilds any subtree alone and drives it with recorded inputs; compares every call. |
| `harness/compare.py` | Value/trace comparison with tolerances (accepts tensors, NaN = None). |
| `harness/audit.py` | Writes `AUDIT.md`: hidden state, kiosk membership, static batching hazards. |
| `harness/batch_trace.py` | Runs a batch group on the batched `pcse` and builds per-env traces with the oracle's column names; `compare_scenario` / `compare_outputs`. |
| `harness/benchmark.py` | Season wall time vs N, device and dtype (`BENCHMARK.md`). |
| `golden/<scenario>/` | `trace.parquet`, `calls.pkl.gz`, `meta.json` per scenario. |
| `golden/_alt/<scenario>/` | Alternate oracle trajectories of knife-edge scenarios (perturbed input, see `scenarios.KNIFE_EDGE`). |

## Commands

Run from the project root (the harness removes the root from `sys.path`, because `./pcse` would shadow the installed package):

```bash
python -m harness.gen_golden            # regenerate golden data (~1.5 min)
python -m harness.check_replay          # replay every module of every scenario against the oracle
python -m harness.audit                 # regenerate AUDIT.md
python -m harness.benchmark             # BENCHMARK.md
python -m pytest tests -c tests/pytest.ini          # full suite (oracle, core, equivalence, gradients, lint)
python -m pytest tests -c tests/pytest.ini --full   # + exhaustive oracle replay of all scenarios
```

## Comparison rules for the batched model (harness/batch_trace.py)

- Tolerance rtol = atol = 1e-9 (float64). Bitwise equality is impossible (1-ulp differences in transcendental functions; Python 3.12's compensated `sum`).
- Skipped columns: `_for_finalize` dicts, `_increments_W` (only used by `set_variable`), constant tables, engine bookkeeping flags (listed in `SKIP_*`).
- Hidden attributes that are unset (None/NaN) in the oracle equal the declared default (0/False) in the batched model.
- Leaf classes lighter than 1e-12 kg/ha are dropped from LV/SLA/LVAGE in both traces.
- A scalar equals an array of identical values (oracle 0-d zero arrays).
- Knife-edge scenarios may match the alternate oracle trajectory instead (`golden/_alt`).

## Harness input choices (not model behavior)

- `OMEGAC` is not in the 8.1 crop files: 0.8, or 1.0 for potato/soybean (layered configs only).
- `RDMSOL` for layered soils = depth of the profile layers.
- `RDMCR` snapped down to a layer boundary for layered soils (model requirement).
- Parameter overrides use `set_override(check=False)`, because crop parameters only exist after `set_active_crop`.
