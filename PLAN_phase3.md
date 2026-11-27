# Plan (round 3): fast wall-clock steps for few fields

Goal: lower the wall time of one simulated day at small N (6 fields) on CUDA, keeping the
SimulationObject structure readable (no packed state buffers, no `torch.compile`).

## Profile (baseline, CUDA float32, N = 6, NWLP_CWB_CNB, mid-season)

* 43 ms per simulated day; **GPU busy 5.0 ms** (12 %). The step is CPU-bound by op dispatch.
* Per day: ~3160 kernel launches, ~7600 aten ops, 4 memcpys.
* Microbenchmarks (CUDA, N = 6): any small op costs 8-10 us of CPU time; `where(m, a, <python
  scalar>)` 20 us (the scalar is materialised on the device each call) vs 10 us with a cached
  device constant; `masked_fill` 17 us; `torch.zeros` 7 us (memset); `empty` 2.4 us; `copy_` 7 us;
  `isinstance` 0.06 us.
* cProfile (CPU time per day, approx.): torch.where (~630 calls) 9.5 ms; Afgen (24 calls, ~22
  kernels each) 10 ms; assimilation Gaussian loops 9 ms; zerofy/`zero_value` allocations (~180
  `torch.zeros`) 1-2 ms; daily output lookups (`_lookup` on every output variable every day) 2 ms;
  template coercion (`.to()` on every assignment) 1 ms; signal dispatch 2 ms; AgroManager 3 ms.
* **Weather: 0.35 ms per day (< 1 %)**: round 2 already gathers from a preloaded device table.
  It is still restructured (below) so that the drivers are fully precomputed.

Conclusion: per-op dispatch dominates. Two levers: (1) fewer ops per day in eager mode, (2) replay
the whole day as one CUDA graph (removes the per-op CPU cost; the GPU work is 5 ms).

## Steps

1. **Profiling tool** `harness/profile_step.py`: ms/day, launches/day, GPU-busy, top functions.
2. **Weather / drivers**: precompute TEMP, DTEMP and the astronomical quantities (DAYL, DAYLP,
   SINLD, COSLD, DIFPP, ATMTR, DSINBE, ANGOT; they depend only on the date, LAT and IRRAD) as
   columns of the preloaded table. One `index_select` per day into a persistent row buffer; `drv`
   is one persistent object whose fields are fixed column views (no tensors or Python objects
   created per day). Date validity is checked on the host at setup/reset (dates are host-known),
   not per day. The table is built straight from `provider.store`. Verified with every reader:
   CABO, CSV, Excel, NASA POWER (cache file), AgERA5 and Open-Meteo (offline, mocked HTTP
   responses through the readers' own processing code).
3. **Batch ops**: scalar operands become cached 0-d device constants (`ops.const`); type checks
   removed from the tensor fast paths (the measured cost is negligible, but the code is simpler).
   `where` stays the masking primitive: it is faster than mask arithmetic/`masked_fill` and correct
   with NaN/inf.
4. **Afgen**: slopes, first/last points precomputed at construction (same arithmetic), one
   stacked gather per call; ~10 kernels instead of ~22. Constant-argument lookups (CO2 tables)
   cached per parameter object.
5. **Assimilation**: the 3 x 3 Gaussian loops vectorised over (N, 3, 3) with the same left-fold
   summation order.
6. **Templates / engine**: shared zero constants (no allocation in zerofy/apply_mask/reset);
   zerofy removed if the golden suite shows all rates are always assigned (else kept,
   kernel-free); fast path in `coerce`; output variable lookups resolved once.
7. **Host bookkeeping O(1) per day**: Timer keeps per-env offsets as NumPy arrays and a step
   counter (no per-day list comprehensions over N); AgroManager CROP_START gating from a
   precomputed set of steps.
8. **Fixed buffers for outputs and actions**: daily outputs written into preallocated device
   buffers `(T, N)` per variable at a device step index (no Python list of records);
   summary/terminal stores preallocated. Actions: preallocated per-signal payload + mask buffers;
   `apply_action` copies into them; dispatched every step masked and cleared (payloads that
   require grad use the direct path so gradients still work).
9. **CUDA graph mode** (`Engine(..., cuda_graph=True)` / `eng.enable_cuda_graph()`): one day is
   captured once and replayed. States, rates, hidden states, kiosk, clocks, masks, AgroManager
   and engine flags live in fixed buffers (the tensors present before the captured step); the
   graph copies each step's results back into them. Control flow is static in graph mode
   (CROP_START/terminate sent every step, masked). Host-side clock bookkeeping is mirrored
   outside the replay. Reset / set_param re-capture. Inference only (no autograd through replays);
   eager mode stays the default and keeps gradients.
10. **Verification**: small suite after every step; full golden suite at the end; graph mode
    equals eager mode bitwise over full seasons (all 6 configs, with actions and a partial reset);
    reader tests; sync check; benchmark ms/day at small N (eager before/after, graph mode); docs.

## Results (round 3)

| Item | Outcome |
|---|---|
| Profile | 43 ms/day eager at N = 6 with the GPU busy 5 ms: per-op dispatch bound; weather < 1 % |
| Weather | Derived drivers (TEMP, DTEMP, astro) precomputed in the table; one `index_select` per day, persistent `drv`; host-side validity checks. All readers verified (CABO, CSV, Excel, NASA POWER cache, AgERA5 and Open-Meteo offline) |
| Ops | Cached device constants for scalar operands (where: 20 -> 10 us); `where` kept as the masking primitive (faster than masked_fill / mask arithmetic, NaN-safe) |
| Afgen | Precomputed slopes/endpoints, one stacked gather: ~11 kernels per call instead of ~22; one-entry memo for constant arguments |
| Assimilation | 3 x 3 Gaussian loops vectorised, same summation order |
| Templates | Shared zero constants (zerofy and masking allocate nothing); concrete device in the context (no `.to()` per assignment). **zerofy is required**: rates set only by event handlers (e.g. FERT_N_SUPPLY from apply_n) rely on it, and removing it breaks the golden tests |
| Host bookkeeping | Timer as NumPy offsets + step counter, crop-start gating vectorised: O(1) per day |
| Outputs / actions | Daily outputs in preallocated device buffers; summary/terminal stores stacked per group; actions in fixed buffers in graph mode (eager mode dispatches the given tensors directly so autograd stays valid) |
| CUDA graph mode | `cuda_graph=True`: one launch per day, bitwise identical to eager (all 6 configs, actions, partial reset, buffer growth); 2.1 ms/day (CWB_CNB) and 4.6 ms/day (SNOMIN) at N = 6 |
| Tests | Full suite 246 passed (56 opt-in skipped), then the 63 tests of the files affected by the last edits rerun green; new `tests/test_weather_readers.py`, `tests/test_cuda_graph.py`, gym eager-vs-graph test; eager loop still sync-free |

Not done (by design): packing states into buffers (readability), torch.compile, fixed state buffers in
eager mode (a copy costs more than a fresh allocation there; graph mode gets them automatically).
