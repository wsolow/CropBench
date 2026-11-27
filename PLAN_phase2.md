# Plan (round 2): sync-free GPU loop, cleanup, efficiency, per-field clocks, multi-year weather

Builds on the batched PCSE of `PLAN_batched_pcse.md` (all 56 golden scenarios reproduced).
Validation after every step: a "small suite" = Phase 1 core tests + equivalence for 4 representative
batch groups (CWB_CNB-1976, WLP_CWB-8485, MLWB_CNB-8485, SNOMIN-1976) + gradient smoke test.
Where a change alters arithmetic (no longer bitwise faithful to the scalar loop), the expected match
is rtol/atol 1e-6 on traces; summary and terminal outputs must stay within 1e-6 relative.

## Step 1: remove per-day GPU→CPU syncs

Inventory of hot-path syncs (`bool(t.any())`, `.all()`, `nonzero().tolist()`, `while` loops on
tensors):

| Where | Sync | Replacement |
|---|---|---|
| Engine `calc_rates` | `_flag_crop_finish.any()` | always run the finish step masked; summary output kept as **tensors** (one crop per env) and decoded on request |
| Engine `_run` | `new_term.any()` | always run the terminate step masked; terminal output as tensors |
| Engine `run_till_terminate` / `flag_terminate` | `all()` every day | loop over the host-known number of days (end dates are known); `flag_terminate` stays available (one sync, not used in the loop) |
| Engine `_on_CROP_START` | consistency check `.any()` | only with `ctx.debug` |
| Timer | `term.any()` | end dates are known on the host: the terminate mask is computed on the host and copied |
| AgroManager crop calendar | `start.any()`, `finish.any()` | always send `crop_start` / `crop_finish` with masks; handlers are masked; the crop `reset` runs every day (cheap) |
| AgroManager timed events | per-element writes into device tensors | precomputed per-day device tensors (mask, payload) at init |
| AgroManager state events | `win.any()`, `fm.any()` | always evaluate and send masked |
| AgroManager `_on_CROP_FINISH` | `nonzero().tolist()` + host loop (terminate rule) | tensorised: per-env "may terminate after finish" flag and last timed-event ordinal precomputed |
| AgroManager residues | `rm.any()` | send masked if any env has residues (static) |
| Phenology | `(em & active).any()`, `fin.any()` | always send masked (crop_emerged has no listeners: dropped) |
| Leaf dynamics | `while go.any()` removal loop | vectorised oldest-first removal with a reverse cumulative sum (not bitwise equal to the scalar subtraction sequence; differences ~1e-16) |
| WaterBalanceLayered | `crop_start.any()` | always run `_setup_new_crop` masked |
| WaterBalanceLayered | `(~same).any()` | static, known at init on the host |
| WaterBalanceLayered | `done.all()` early exit in both bisections | fixed 50 iterations with frozen converged elements (identical results); bisections of all layer pairs vectorised at once (Step 3) |
| SNOMIN | residue flag `.any()` | run masked when any env can receive residues (static) |

Then rebenchmark (`harness/BENCHMARK.md`, sync-free columns) and run the small suite plus the full
equivalence suite on CPU float64 and CUDA float64.

## Step 2: remove non-batched functionality from `pcse/`

Remove the set-aside models and every scalar-only simulation code path:
* crop: wofost72/73, winterkill, lintul3, lingra(N), lingra_ndynamics, alcepas, abioticdamage,
  greenlayercrop; the scalar classes left in converted files (WOFOST72/73_Assimilation, plain
  Evapotranspiration, Simple_*, CSDM/WOFOST_Leaf_Dynamics, DVS_Partitioning, Simple_Root_Dynamics);
* soil: snowmaus, lintul3soil, soiln_profile, WaterbalanceFDSnow, WaterBalanceLayered_PP, scalar
  SoilLayer/SoilProfile/pFCurve/MFPCurve;
* conf files and `models.py` classes of removed models; `CGMSEngine`; `StatesWithImplicitRatesTemplate`;
  `start_wofost`, `fileinput`, the scalar test package `pcse/tests` (keep `tests/test_data`, used for
  weather input), the demo-database bootstrap in `pcse/__init__`.
Keep: input/data providers (scalar file/web readers produce the inputs), `ScalarAgroManager` and the
calendar/event classes (used to parse and validate agromanagement), `util` helpers used by inputs.
Tests that compared with scalar helpers use `pcse_ref` instead.

## Step 3: efficiency pass (output-preserving)

Candidates (each verified by the small suite):
* WaterBalanceLayered: all per-layer-pair quantities (LIMWET, LIMDRY, equal-potential amounts,
  bisections) are independent of the sequential FlowMX recursion → compute vectorised over (N, L-1)
  once; only the cheap FlowMX/flow recursions remain sequential.
* Weather: one gather per day from a preloaded device table (Step 5) instead of per-day host→device
  copies.
* Rates `apply_mask`: skip float/int/bool rates that are untouched zero tensors.
* Repeated identical Afgen evaluations in one call (e.g. `NMAXLV_TB(DVS)` three times) computed once.
* Remove per-call allocations in the decorators where an object has no hidden state / rates.

## Step 4: per-field clocks and partial resets

* Shared step counter, per-env date: `ctx.day` becomes a `BatchDate` (`.ord` int64 (N,), `.doy`
  (N,), `.year`), passed as `day` to all components (same signatures). Components that used Python
  date arithmetic (`toordinal`, `doy`) use the tensor fields: phenology dates, DOF, DOV,
  `daylength`/`astro` (per-env day of year).
* Timer: per-env start/end ordinals; terminate mask = `day.ord >= end_ord`; output every step.
* AgroManager: all schedule comparisons in per-env date space with tensors: crop calendar
  (start/end/max_duration), timed events as padded (N, E) ordinal tables per signal group (fire when
  `ord == day.ord`), state-event windows. Per-env definitions may have different years.
* `Engine.reset(mask, agromanagement=None, start_dates=None)`: re-initialises the masked envs: new
  start date (agromanagement shifted by whole years if only a start date/year is given, or a new
  definition), soil states re-initialised (`soil.reset(day, mask)` via `_init_states` for every soil
  component), crop made inactive and re-armed, agromanager rows rebuilt for those envs, per-env clock
  set to the new start, outputs/summary cleared for those envs. Other envs continue untouched.
* Tests: (a) the existing equivalence groups; (b) one batch mixing scenarios of different years
  (1976 and 1984/85 groups of the same config) against their golden traces; (c) partial reset: env 0
  reset mid-run to a new year must reproduce a fresh run of that year (golden), env 1 bit-identical
  to an un-reset run.

## Step 5: multi-year weather from one location

* `BatchWeatherDataProvider(provider, ctx, years=None | dates range)`: at engine setup load every day
  of the needed date range at once from the (cached) scalar provider into a device table
  `(D, V)` indexed by ordinal; check completeness (missing days) and record the years that are fully
  available.
* `drv = wdp(day)` with a `BatchDate`: gather `table[day.ord - first_ord]` → `drv.RAIN`, `drv.TMAX`,
  ... are (N,) tensors that differ per env (repeats allowed). TEMP/DTEMP derived as before.
* `wdp.sample_start_dates(n, template_start, rng)`: picks start dates in valid years (same month/day
  as the template, full season available) for resets; `Engine.reset(mask, start_dates=...)` uses
  them.
* The on-disk cache format is unchanged (scalar providers keep their caches).
* Tests: weather per env equals the scalar provider value for that env's date on every step; resets
  move an env to the requested year's weather; repeats (two envs, same year) identical.

## Results (round 2)

| Step | Outcome |
|---|---|
| 1 Syncs | No device→host sync in the daily loop (checked with `torch.cuda.set_sync_debug_mode("error")` on CWB_CNB, MLWB_SNOMIN, WLP_MLWB). Remaining host work uses host-known calendars only. Leaf removal vectorised (reverse cumulative sum). All 56 golden scenarios still match at 1e-9 (CPU float64). |
| 2 Cleanup | Set-aside models, scalar classes, scalar tests, `CGMSEngine`, `StatesWithImplicitRatesTemplate`, demo DB bootstrap and non-8.1 confs removed (`git rm` on branch `batched`); inputs, `ScalarAgroManager` (parsing) and helpers used by the input readers kept. |
| 3 Efficiency | Layered WB: LIMWET/LIMDRY/EPA and both bisections for all layer pairs vectorised over (N, L-1) with paired Afgen tables (one call instead of L); only the FlowMX recursion is sequential. Rates `apply_mask` skips untouched zero rates. Leaf buffer sized from the longest crop cycle (max_duration) instead of 400. Weather: one gather per day from a preloaded device table. Outputs unchanged (small suite + full suite). |
| 4 Clocks | `BatchDate` (`ord`/`doy`/`year` tensors + host copy); Timer with per-env start/end; AgroManager on per-env date tensors (timed events as (N, E) tables); per-env day of year in `astro`/`daylength`/phenology. `Engine.reset(mask, years=None, agromanagement=None, generator=None)`: init-snapshot restore of soil/crop, schedule rebuild (year-shifted definitions), clock restart, masked start-of-season step, merge-back of the other envs, outputs cleared. |
| 5 Weather | `BatchWeatherDataProvider` loads every day of the provider once into a `(D, V)` device table + validity mask; `drv.X` is (N,) per env; `valid_year_shifts` / `sample_year_shifts` pick seasons with complete weather (NL1: 1976-1999). Scalar providers/caches unchanged. |
| 6 Tests | `tests/test_phase8_clocks_weather.py`: mixed-year batches vs golden (classic + layered), weather of every env = scalar provider on its own date every day (incl. repeats and after resets), reset to another year moves the env's clock/schedule/weather, seeded random resets reproducible, partial reset = fresh run bitwise + golden (full season, CWB_CNB) and other envs bit-identical (CWB_CNB full season, MLWB_SNOMIN 160 days). `pcse_gym` real-engine test now exercises a partial reset. |

Benchmark (`harness/BENCHMARK.md`): CUDA season with 12288 fields 36→29 s (float32) and 38→29 s (float64), about 157x the scalar oracle per field-season. Small N is unchanged at ~15 s (launch-bound). Full suite: 231 passed (56 opt-in `--full` replays skipped); `pcse_gym` 6 passed.

Limitations: one weather location per batch; a reset keeps each env's crop/variety and the capacities
fixed at construction (SNOMIN amendment rows, leaf buffer).
