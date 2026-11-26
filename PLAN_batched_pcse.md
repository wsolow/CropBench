# Plan: batched, device-agnostic, differentiable PCSE (WOFOST 8.1)

Status: **IMPLEMENTED (Phases 0-9)**, 2026-11-26. Decisions are in §1; results are in §0.1.

## 0.1 Results

| Phase | Outcome |
|---|---|
| 0 Oracle | `reference/pcse_ref` frozen (sha256 manifest). 56 golden scenarios (6 configs, 9 crop/management setups, 2 shared-weather groups, plus 2 SNOMIN crop-residue scenarios). Every module of every scenario replays exactly from recorded inputs (930 module/scenario pairs). |
| 1 Core | `pcse.batch` (context, declarations, ops, `BatchAfgen`, astro); tensor templates; kiosk without flush; mask-aware decorators; hidden-state registry. `BatchAfgen` is bitwise equal to scalar `Afgen` on all 1000+ AFGEN tables of the WOFOST 8.1 crop files. |
| 2 Weather | `BatchWeatherDataProvider` (shared weather, or per-env providers on one calendar), `BatchDrivingVariables`. |
| 3 Engine + agro | Batched Engine (same loop order), batched AgroManager (crop calendar, timed and state events, crop residues), per-env finish/terminate, outputs as tensors plus per-env decoding, `apply_action` queue, `param_overrides` / `set_param`, `detach_states`. |
| 4-7 Soil, crop, full model, layered | All WOFOST 8.1 components converted. **All 56 scenarios reproduce the oracle** in 12 heterogeneous batches: every state, rate and hidden variable, every day, plus daily/summary/terminal outputs, rtol = atol = 1e-9 (float64, CPU). The same holds on CUDA (float64): all 56, where one scenario follows the alternate knife-edge trajectory (F15). |
| 8 Gradients | Gradients reach scalar crop parameters, AFGEN table values, soil parameters, irrigation and N actions. They are finite with inactive envs and match central finite differences wherever the output is smooth (exact-only policy). |
| 9 Perf | `harness/BENCHMARK.md` (idle machine): the scalar oracle takes 0.38 s per field-season. Batched wall time per season is nearly flat in N (about 15 s on GPU, 4 s on CPU at small N; launch-bound). GPU float32 at 12,288 envs: 2.9 ms per field-season (130x vs scalar); CPU float32 at 3072 envs: 5.0 ms (76x). Below about 50 envs the scalar model is faster. |
| Gym | `pcse_gym.WofostEnv` runs on the batched engine (differentiable continuous actions). |

Tests: `python -m pytest tests -c tests/pytest.ini` (Phase 0 oracle tests, core, equivalence for all
batch groups, batch properties, gradients, AST lint); `cd pcse_gym && PYTHONPATH=src pytest tests`.

## 0. Goal

Today one `Engine` simulates one field with Python floats. The goal is for one `Engine` to simulate **N fields at once**:

- every parameter, state and rate becomes a `torch.Tensor` of shape `(N,)`, or `(N, K)` for soil layers and leaf classes;
- tensors live on a chosen `device` and `dtype`;
- the model is differentiable end to end with autograd, so **gradients reach crop/soil parameters and actions** (irrigation and N amounts);
- module code stays as close to the current syntax as possible.

## 1. Decisions (from you)

| Topic | Decision |
|---|---|
| Model scope | WOFOST 8.1 crop chain plus **classic soils** (`WaterbalancePP`, `WaterbalanceFD`, `N_PotentialProduction`, `N_Soil_Dynamics`) **and layered soils** (`WaterBalanceLayered(_PP)`, `SoilProfile`, `SNOMIN`). That covers all six `Wofost81_*` configs. |
| Other models | Set aside for now (7.2/7.3, LINTUL, LINGRA, ALCEPAS, winterkill, …); maybe converted later. They will not run on the converted base classes. |
| Scalar path | **None.** The converted modules are tensor-only. A single field is just N=1. |
| Reference model | **Freeze the local pcse as it is now** (the current working tree of `pcse/pcse`) as a separate read-only package `pcse_ref`. It is the oracle for every test. |
| Prior work | **Do not use `~/Projects/param-calib`** (a different WOFOST version, with assumptions that could leak in). Everything is derived from this repo's 8.1 code. |
| Time axis | Final target: one shared step clock with per-env start dates and years. **For now:** a shared calendar date, and all envs get the same weather. Code is written so per-env dates and weather can be added later without touching the modules (`drv` fields already `(N,)`-broadcastable, day-of-year computed per env). |
| Batch size in tests | **Always N ≥ 2**, even with identical weather. Envs differ by parameters and actions, so batching bugs show up. |
| Gradient targets | Crop and soil parameters (scalars and, by extension, Afgen tables if needed) and actions (irrigation and fertilizer amounts). Weather is **not** a gradient target, so Penman ET0/E0/ES0 can stay in numpy. |
| Hidden state | Every piece of state outside the templates becomes a tensor (§2, item 7; §3.2). |
| In-place ops | All of them rewritten (§2, item 12). |
| Crop presence | Comes from explicit masks, never kiosk membership (§2, item 9). |
| NaN gradients from masked envs | Handled explicitly (§3.3). |
| Hard branches under autograd | **Exact only.** Gradients follow the branch actually taken; no smoothing (may revisit later). |
| dtype | Default **float32**; **float64 for all tests**. |
| Batch heterogeneity | Per-env **parameters and management** only. Different crops/varieties and different soils are expressed as different parameter values per env, so they are supported. **Same number of soil layers** for every env. A batch is **either** classic soil **or** layered soil (one config per batch), with per-env soil parameters. |
| Crop rotations | Not supported for now: one crop campaign per env. |
| Kiosk flush | **Dropped.** |
| Lookup tables | Afgen `*TB` values must be differentiable (§3.10). |

## 2. What the current code does that won't batch (findings)

| # | Pattern | Where | Resolution |
|---|---|---|---|
| 1 | `if x > y:` on model values | ~150 sites (phenology 30, leaf 20, CWB 20, MLWB 48, SNOMIN 43) | `torch.where` / masks. |
| 2 | Builtin `min/max`, `limit()`, `math.*` | ~90 sites | `pcse.batch.ops` equivalents. Builtin `max(t1, t2)` silently works at N=1, hence the N≥2 rule. |
| 3 | `Afgen` uses bisect on lists | every `*TB(x)` | `BatchAfgen` (searchsorted, tables `(N, K)`, padded per env), written fresh from `util.Afgen`. |
| 4 | String states | `STAGE`, `FINISH_TYPE` | Integer enum tensors. |
| 5 | Date states | `DOS/DOE/DOA/DOM/DOH/DOF`, CropCalendar | int64 day-index tensors, -1 = None. Converted back to dates only in output helpers. |
| 6 | Variable-length containers | leaf classes `LV/SLA/LVAGE` (deque); `_TMNSAV` deque(7); `_increments_W` list; layered-soil lists | Fixed-size tensor buffers. Leaf death runs oldest-first over a cumulative sum instead of a pop loop. |
| 7 | **Hidden state outside templates** | `RINold`, `DSLR`, `RDold`, `RDM`, `_RIRR`, `_RIRR_APPLIED`, `_WLV_REALLOC`, `_WST_REALLOC`, `NSOILI`, `in_crop_cycle`, `rooted_layer_needs_reset`, `_for_finalize`, `_TMNSAV`, vernalisation flags, MLWB/SNOMIN internals, … | **All become registered tensor variables** (a third template kind, `InternalStates`, or plain tensor states). Phase 0 writes an audit script that lists every non-template attribute assigned in `initialize`/`calc_rates`/`integrate`/handlers. The list is reviewed before conversion, and a test fails if a converted module assigns an unregistered attribute. |
| 8 | Crop create/delete per crop cycle | `Engine._on_CROP_START/_FINISH` | Crop built once for all N; `crop_active` mask; masked `reset` (§3.6). |
| 9 | **Crop presence via kiosk membership** | soil: `"TRA" not in kiosk`, `"RD" in kiosk`, `"RNuptake" in kiosk`; others found by audit | Replaced by the **explicit `crop_active` mask**: `where(crop_active, k.RD, DEFAULT_RD)`. Membership checks remain only for structural (config-level) questions; each one is classified in the audit. |
| 10 | Early `return` by stage | `wofost81.calc_rates/integrate` while `"emerging"` | Masks, with sub-masks for the children. |
| 11 | Global flags, `if self.flag_*` | engine | Per-env bool tensors; finished envs freeze completely. |
| 12 | **In-place ops** | `s.X += r.X` (in place on a tensor attribute), slice assignment `buf[:, 0] = x`, `.pop()`/`.append()` | **Rewrite all of them** out-of-place (`s.X = s.X + r.X`, `torch.cat`/`where`), plus an AST lint test that forbids augmented assignment and subscript assignment on state/rate/param attributes in converted modules. |
| 13 | `assert` and balance checks that raise | CWB, MLWB, carbon balance, water balance | Per-env violation masks; `debug=True` raises. |
| 14 | traitlets `observe` and `float()` coercion | `StatesRatesCommon` | Light custom `__setattr__`/descriptor that keeps the declaration syntax. |
| 15 | lock/unlock already disabled upstream | | Drop, or re-implement cheaply. |
| 16 | Global pydispatcher (`sender=Any`) | `DispatcherObject` | Scope signals per engine instance. |
| 17 | Layered soil profile is a Python list of layer objects | `soil_profile.py`, MLWB, SNOMIN | `(N, L)` tensors. L is the same for all envs; per-layer parameters (thickness, hydraulic properties, pF tables) can differ per env. |

### 2.1 Phase 0 findings (from the recorder, replay and audit; details in `harness/AUDIT.md`)

| # | Finding | Consequence for the batched design |
|---|---|---|
| F1 | **Engine zerofy is part of the semantics.** After integration every rate is reset to 0 (`settings.ZEROFY`). Modules depend on it: conditional rate assignments (`lv_dynamics` `GLAIEX`/`GLASOL` set only when `LAIEXP < 6`), and one-day pulses (`_on_APPLY_N` sets `FERT_N_SUPPLY`, which applies for exactly one day). | The batched engine must zero all rates (new tensors) at the same point in the loop. Signal handlers write into rates *after* zerofy and before `calc_rates`, as today. |
| F2 | **Shared mutable `SoilProfile`.** Created by `WaterBalanceLayered`, stored into `parvalues._soildata["soil_profile"]`, and held by `EvapotranspirationCO2Layered.soil_profile` and `SNOMIN.soiln_profile`. Layer `rooting_status` and the weights `Wtop`/`Wpot`/`Wund` are mutated by the water balance and read by the others. | Becomes explicit tensor state `(N, L)` (rooting status as an int enum, the weights as floats), owned by the water balance and published through the kiosk. No shared Python object. |
| F3 | **SNOMIN amendment pools grow.** `_RORGMATAM`, `_RCORGAM`, `_RNORGAM`, `_RAGEAM` gain a row per organic amendment (`[1,6]`→`[4,6]` in the scenarios). | Fixed-capacity buffer `(N, A_max, L)` plus a per-env count and validity mask. A_max is a config value (error if exceeded). |
| F4 | **Layer-boundary constraint.** With the layered water balance, `RDMCR` must coincide with a layer boundary of that env's profile (`validate_max_rooting_depth`). | Per-env validation at batch construction. Different crops in one batch need RDMCR values that hit boundaries of their own profiles. |
| F5 | **`OMEGAC` is not in the WOFOST 8.1 crop files** but is required by `EvapotranspirationCO2Layered`. | Must be supplied (site/soil/crop override). The harness uses 0.8, and 1.0 (= no compensation) for potato/soybean. |
| F6 | **`RDMSOL` is still read by root dynamics with layered soils.** | Supplied as the profile depth in the harness; must be supplied per env. |
| F7 | **Presence-dependent kiosk checks** (both True and False seen): `WaterbalancePP: TRA`; `WaterbalanceFD: TRA, RD`; `WaterBalanceLayered: RD, TRALY`; `N_Soil_Dynamics: RNuptake`; `SNOMIN: RD, RNuptake`. The only structural check is `WOFOST_Leaf_Dynamics_N: RF_FROST` (always False). | The first group becomes the `crop_active` mask; `RF_FROST` stays a config-level decision. |
| F8 | **Hidden state:** 52 attributes across 15 classes, 46 dynamic, including one-shot latches (`Float(None)` traits set once, e.g. `_WST_REALLOC`) and `_for_finalize` dicts. | Each becomes a registered tensor (latches: value plus a bool "set" mask). The list in AUDIT.md §1 is the conversion checklist. |
| F9 | **`drv` carries derived variables in `__dict__`** (`TEMP`, `DTEMP` via `add_variable`), not only slots. | The batched `drv` container exposes both. |
| F10 | **pydispatcher filters kwargs by signature** only for receivers without `**kwargs`. | The batched signal handlers declare explicit tensor kwargs. |

### 2.2 Findings during conversion (Phases 1-9)

| # | Finding | Handling |
|---|---|---|
| F11 | **Traitlets aliasing in WaterBalanceLayered:** `_RDold = _default_RD` binds one descriptor, so the default rooting depth follows the last crop depth after harvest. | Reproduced (`_RDold` is the default depth); documented. |
| F12 | **`N_Demand_Uptake` writes `NTranslocatable*`** (capital T); the declared states stay 0. | Reproduced. |
| F13 | **WaterBalanceLayered bugs:** irrigation counted twice in `AVAIL`; `SMfromPF` evaluated at SM in the equal-potential bisection; `IFUNRN != 0` would crash (no `NINFTB`). | First two reproduced; the third raises at initialisation. |
| F14 | **Python >= 3.12 `sum()` over floats is compensated (Neumaier)**, and torch/numpy transcendental functions differ from libm by about 1 ulp. Bitwise equality with the oracle is therefore not achievable; differences are 1e-16 relative. | Tolerance 1e-9. Sums feeding discrete decisions (leaf death) use sequential `cumsum` (`ops.seq_sum`). |
| F15 | **Knife-edge branches:** decisions on the sign of a quantity that is zero up to rounding (e.g. `LIMDRY` between two layers at identical moisture). A 1e-13 relative perturbation of any input flips the oracle itself. | `harness.scenarios.KNIFE_EDGE` (2 scenarios): an alternate oracle run (perturbed input) is recorded, and the batched run must match one of the two trajectories. SNOMIN barley follows the alternate trajectory on CPU and GPU; MLWB_CNB ww106 follows the primary on CPU and the alternate on CUDA. Both match exactly. Leaf classes < 1e-12 kg/ha are ignored in comparisons (remnant classes from 1-ulp differences in the death rate). |
| F16 | **Action timing:** a signal sent before `run()` takes effect after the next zerofy, so rate-type effects (the one-day `FERT_N_SUPPLY`) would be lost. | `Engine.apply_action` queues actions to the AgroManager slot of the next step; pcse_gym uses it. |
| F17 | **Oracle hidden values that are "unset" (None)** until the first assignment (lazy traitlets defaults); the batched code holds the declared default. | Comparator treats None vs default as equal for hidden columns. |

### 2.3 Remaining limitations

* Shared calendar: all envs share the start date and weather (per-env providers on one calendar
  are possible). Per-env dates, years and `reset(mask)` need per-env clocks (next step).
* One crop calendar per env (no rotations); every env must have a crop.
* Host syncs per day (lifecycle signals, leaf-death loop, bisection convergence, termination):
  they keep exactness but prevent CUDA graphs / `torch.compile` capture. See the benchmark.
* SNOMIN amendment capacity is fixed per engine (counted from the agromanagement); actions that
  add more amendments than counted are recorded as a model-check violation.

## 3. Core design

### 3.1 BatchContext
`ctx = BatchContext(n_envs, device, dtype)` is created by the Engine and attached to the kiosk (`kiosk.ctx`). Signatures `initialize(day, kiosk, parvalues)`, `calc_rates(day, drv)`, `integrate(day, delt)` **stay unchanged**.

### 3.2 Templates (first code change)

**ParamTemplate:**
- each param becomes a `(N,)` tensor (from a list of N ParameterProviders, or one broadcast);
- Afgen params become `BatchAfgen` `(N, K)`;
- the user can pass parameter tensors with `requires_grad=True` (via `ParameterProvider` override or an engine method); they flow into the templates without being copied out of the autograd graph.

**States, rates, internal states:**
- existing declarations keep working: `Float` → float `(N,)`, `Int` → int64, `Bool` → bool, `Instance(date)` → int64 day index, `Unicode` → int64 enum;
- new `Tensor(shape=(K,))` for buffers and layers;
- scalar kwargs broadcast to `(N,)`;
- `zerofy()` creates new tensors;
- `reset(mask, **init)` does `where(mask, init, current)`;
- `snapshot()` / `restore()` and `detach()` (for truncated BPTT) cover all three kinds, so nothing is missed.

**Kiosk:** same registry and uniqueness checks, values are tensors. No flush.

### 3.3 Masks instead of control flow; NaN safety
- Each SimulationObject has an active mask:
  - crop subtree: `crop_active`;
  - children skipped during emergence: `crop_active & (STAGE != EMERGING)`;
  - terminated envs: off.
- `@prepare_rates` returns rates zeroed where inactive. `@prepare_states` keeps old states where inactive (`where(mask, new, old)`, valid because nothing is mutated in place).
- Value-dependent branches *inside* modules become `where`.
- **NaN-gradient handling:**
  - Inactive or degenerate envs still compute (LAI=0, RD=0, division by zero).
  - `where(cond, a/b, 0)` gives a correct forward value but a NaN gradient when `b=0` in the untaken branch.
  - Rule: sanitize the *inputs* of dangerous ops, not the outputs: `safe_div(a, b)` = `a / where(b==0, 1, b)` then `where`; same for `sqrt`, `log`, `exp` overflow, `asin`.
  - `ops` provides these.
  - Test: batches where half the envs are inactive or degenerate must give finite gradients, and gradients for the active envs identical to those of a batch containing only active envs.
- Ops library `pcse.batch.ops`: `limit`, `tmin(*xs)`, `tmax(*xs)`, `where`, `safe_div`, `safe_sqrt`, `exp`/`cos`/`asin`, batched `astro`/`daylength`. They accept floats or tensors, so call sites barely change.

### 3.4 Signals → masked tensor events
- Same signal names and handler style; payloads are tensors:
  - `crop_start(mask)`;
  - `crop_finish(mask, finish_type)`;
  - `irrigate(amount, efficiency)`, with amount 0 = no-op;
  - `apply_n(N_amount, N_recovery)`;
  - `apply_n_snomin(...)`.
- Sent every step (no `if mask.any()` host syncs).
- **Actions stay in the autograd graph:** irrigation and N amounts passed in as tensors with grad flow straight through the handlers into the soil rates (no `float()`, no `.item()`).
- Dispatcher scoped per engine.

### 3.5 Agromanagement → schedules
- Per-env agromanagement compiled at init into tensors over the window: `crop_start[t, n]`, `irrig_amount[t, n]`, `N_amount[t, n]`, `max_duration[n]`, `end_day[n]`.
- StateEvents become crossing detection on tensors.
- The Gym and differentiable action optimization write into the same slots. Schedule tensors may themselves require grad.

### 3.6 Crop lifecycle
- Crop built at engine init for all N, every env inactive.
- `CROP_START[n]`: masked `reset` that replays `initialize()` logic **in the same module order**, because init reads `FR`, `FL`, `DVS`, `SAI`, `PAI` from siblings. Each `initialize` is split into structure (once) and `_initial_states(mask)` (values).
- `CROP_FINISH[n]`: per-env finalize (HI, DOF, FINISH_TYPE), then `crop_active[n] = False`.
- Output helpers show crop variables for inactive envs as NaN, matching today's `None`.

### 3.7 Weather
- **Now:** shared calendar, one weather source for the whole batch. A `BatchWeatherDataProvider` wraps an existing scalar provider, preloads the window into `(T,)` tensors on the device, and produces a daily `drv` whose fields broadcast against `(N,)`.
- `TEMP`, `DTEMP` and astro are precomputed.
- **Later:** per-env locations and years become `(T, N_loc)` plus an env→location index and per-env day offsets. Modules need no change.
- Gotcha: `TMINRA` (7-day TMIN mean) uses a deque **reset at crop start**. It becomes a ring buffer internal state reset by `crop_start`.

### 3.8 Engine API (sketch)
```python
Engine(parameterprovider, weatherdataprovider, agromanagement, config=None,
       n_envs=2, device="cpu", dtype=torch.float64, debug=False)
# parameterprovider / agromanagement: one (broadcast) or a list of length n_envs
eng.run(days=1); eng.run_till_terminate()       # until done.all()
eng.get_output() -> dict[str, Tensor(T, N)]     # plus a DataFrame helper with an env column
eng.get_summary_output() -> dict[str, Tensor(N)]
eng.set_variable(name, value, mask=None)
eng.reset(mask)                                 # per-env reset, for the vectorized Gym
eng.detach_states()                             # truncated BPTT
```

### 3.9 Differentiability
- Gradient targets: params and actions (§1).
- Hard branches: **exact only** (the gradient of the branch taken). Gradients are zero across discrete events such as stage switches, clamps and finish; documented, not relaxed.
- No in-place ops on graph tensors.
- Gradient checkpointing per k days and truncated BPTT for memory.

### 3.10 Differentiable Afgen (`BatchAfgen`)

Today `Afgen` precomputes Python-float slopes and uses `bisect`, so no gradient reaches the table.

New design, written fresh from `util.Afgen`:
- **Construction:**
  - per env, apply the same `_check_x_ascending` logic, including truncation of trailing `(0, 0)` pairs, so behavior is identical;
  - pad tables to a common length K by **repeating the last real point**, and store `n_valid[n]`;
  - keep `x (N, K)` and `y (N, K)` as **tensors that may require grad**, either user-supplied or built from parameter values.
- **Evaluation `f(q)`, with q of shape `(N,)`:**
  - `i = searchsorted(x_valid, q)`, computed without grad (indices are discrete, which is fine);
  - gather `x0, x1, y0, y1` at `i-1, i`;
  - `v = y0 + (y1 - y0) / safe(x1 - x0) * (q - x0)`, **with the slope computed on the fly from the tensors** (not precomputed);
  - clamp to `y[0]` below `x[0]` and to `y[n_valid-1]` above the last real x, both via `where` so they have their own gradients.
  - Padding segments have zero width; `safe` keeps their gradient finite, and they are never selected for interior points.
- **Gradients:** flow to y values (always), to x knots (inside segments), and to the query `q` (the slope). This matches the exact-only policy: at a knot the gradient is that of the selected segment, the same as the scalar choice.
- **Parameter API:** an Afgen parameter can be overridden per env with a tensor `(N, 2K)` (the PCSE flat layout) or `(x, y)`, with `requires_grad`.
- **Tests:**
  - vs scalar `Afgen` on every real table in the 8.1 crop files, at random and edge queries (at knots, outside range, at padding);
  - `gradcheck` wrt y, x and q;
  - heterogeneous table lengths across envs.

### 3.11 Performance expectations
- Each step is launch-bound (thousands of tiny kernels), so GPU only wins at large N. The crossover gets measured.
- Keep `torch.compile` / CUDA graphs possible: no `.item()`, no `if tensor`, static shapes.
- RTX 4070 fp64 throughput is about 1/64 of fp32.

## 4. Verification harness (Phase 0, before any conversion)

1. **Frozen oracle `pcse_ref`:** a verbatim copy of the current local `pcse/pcse`, installed as an importable package with a different name. It is never edited.
2. **Scenario matrix:** all six `Wofost81_*` configs × ≥3 crops (winter wheat with vernalisation, maize, potato) × several years at one location (shared weather, per the time-axis decision). Management covers:
   - sowing vs emergence start;
   - maturity vs harvest vs max_duration end;
   - irrigation and N events (plus SNOMIN amendments);
   - DVS StateEvents;
   - a fallow tail;
   - early termination.
3. **Full-trace recorder:** every registered state and rate **plus every hidden attribute from the audit**, every day, along with summary and terminal output and `drv`. Stored as parquet golden files plus a regeneration script.
4. **Module harness:** replay the recorded kiosk inputs and `drv` into one batched module and compare day by day, so modules are converted and verified one at a time.
5. **Batch tests (always N≥2):**
   - batch of k scenarios that share weather but differ in parameters and management, vs k oracle runs;
   - permutation invariance;
   - env independence (perturbing env j leaves env i bit-identical);
   - CPU vs CUDA parity.
6. **Gradient tests:**
   - `gradcheck` on modules (float64);
   - finite differences vs autograd for TWSO / TAGP wrt selected crop and soil params and wrt irrigation and N amounts;
   - finite gradients when masked or degenerate envs are present.
7. **Lint tests (AST) on converted modules:**
   - no augmented assignment or subscript assignment on `s.`/`r.`/`p.` attributes or internal states;
   - no builtin `min/max`/`math.*`;
   - no `float()`/`.item()` on model values;
   - no assignment to unregistered `self.` attributes outside `initialize`.
8. **Benchmark:** time per season vs N, on CPU and GPU.

## 5. Phases

| Phase | Work | Exit criteria |
|---|---|---|
| **0** Oracle | `pcse_ref` copy; git branch `batched` in `pcse/`; scenario matrix; recorder; golden data; comparison tool; module harness; **hidden-state and `in kiosk` audit** | Golden data deterministic; audit list reviewed with you |
| **1** Core | `BatchContext`; tensor Param/States/Rates/Internal templates; kiosk; mask-aware decorators; `ops` (incl. safe ops); `BatchAfgen`; per-engine dispatcher; lint tests | Unit tests green (Afgen vs scalar on random and real tables, heterogeneity, grads) |
| **2** Weather | `BatchWeatherDataProvider`, `drv`, batched astro/daylength | `drv` and astro match the oracle |
| **3** Engine + agro | Schedules, masked signals with action grad flow, crop lifecycle, per-env terminate/freeze, output | End-to-end with the crop stubbed; event days match the oracle |
| **4** Classic soil | WaterbalancePP, N_PotentialProduction → WaterbalanceFD, N_Soil_Dynamics | Module harness green |
| **5** Crop | phenology(+vernalisation) → partitioning → respiration → stem → storage organs → roots → ET wrapper (all three ET variants used by 8.1: plain, CO2, CO2Layered) → assimilation (TMINRA) → leaf dynamics → N dynamics/demand/uptake/stress → `Wofost81` (reallocation latch per env) | Module harness green |
| **6** Full model, classic soil | `Wofost81_PP`, `WLP_CWB`, `NWLP_CWB_CNB` | Full traces match the oracle |
| **7** Layered soil | `SoilProfile` → `WaterBalanceLayered_PP` → `WaterBalanceLayered` → `SNOMIN`, as `(N, L)`; then `WLP_MLWB`, `NWLP_MLWB_CNB`, `NWLP_MLWB_SNOMIN` | Module harness and full traces green |
| **8** Gradients | NaN audit, gradcheck, FD vs autograd (params and actions), checkpointing / truncated BPTT, branch policy | Gradient tests green; memory profile documented |
| **9** Perf | Benchmarks; remove syncs; `torch.compile` trial | Benchmarks recorded |

Afterwards: per-env dates and weather (the shared-clock target), then the Gym `VectorEnv`.

## 6. Risks

| Risk | Mitigation |
|---|---|
| Subtle divergence from the scalar model | Full-trace golden data and the per-module harness |
| Hidden state missed | Audit script plus a lint test for unregistered attributes |
| Masked compute produces NaN/inf | Safe ops, `debug` mode with `isfinite` checks and anomaly detection |
| MLWB/SNOMIN complexity (~2,100 lines, deep branching) | Done after the classic stack is green, module by module |
| Step overhead makes the GPU slow at practical N | Measure at end of Phase 3 |

## 7. Out of scope (for now)

Gym wrapper; models other than WOFOST 8.1; per-env weather and dates (designed for, not built); weather gradients.

## 8. Testing rules (summary)

N ≥ 2 always. Validation in float64 on CPU, rtol 1e-10 / atol 1e-12 against `pcse_ref`. Nothing moves forward on a red test.

## 9. Resolved items (history)

All of §1 (scope, scalar path, oracle, prior work, time axis, gradient targets, hidden state, in-place ops, crop masks, NaN gradients, exact branches, dtype, heterogeneity, rotations, flush, Afgen gradients).

## 10. Open questions

None currently.
