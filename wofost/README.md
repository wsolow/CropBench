# Batched, device-agnostic, differentiable WOFOST (WOFOST 8.1)

This branch (`batched`) turns WOFOST's WOFOST 8.1 stack into a tensor model. One `Engine`
simulates **N fields at once**. Every parameter, state and rate is a `torch.Tensor` of shape
`(N,)` (or `(N, L)` for soil layers, `(N, A, L)` for SNOMIN organic matter pools) on a chosen
device and dtype. The whole simulation is differentiable: gradients reach crop and soil
parameters (including AFGEN tables) and management actions.

Verification: during development, every scenario recorded from a frozen copy of scalar WOFOST was
reproduced in float64 on CPU, comparing every state, rate and hidden variable of every component
on every day, plus summary, terminal and daily outputs, at rtol = atol = 1e-9. The oracle and its
recordings are no longer part of the repository. `CropBench/tests/` keeps the regression tests
that need no oracle: CUDA graph vs eager, gradients vs finite differences, batch properties,
per-env clocks and resets, weather readers, batch primitives and lint rules.

## Scope

| Supported | Not supported (yet) |
|---|---|
| `Wofost81_PP`, `Wofost81_WLP_CWB`, `Wofost81_NWLP_CWB_CNB` (classic soil) | Other models (WOFOST 7.x, LINTUL, LINGRA, ALCEPAS, winterkill): set aside |
| `Wofost81_WLP_MLWB`, `Wofost81_NWLP_MLWB_CNB`, `Wofost81_NWLP_MLWB_SNOMIN` (layered soil) | Crop rotations (one crop calendar per environment) |
| Per-env parameters (crops, varieties, soils, sites) and management | Environments without a crop calendar (fallow-only) |
| Timed events, state events (crossing detection), crop residues (SNOMIN) | Per-env weather *locations* (one weather provider per batch) |
| Per-field clocks: different start dates/years per field, multi-year weather | Changing a field's crop/variety on reset |
| Partial resets `reset(mask, years=...)`; float32 (default) / float64, CPU / CUDA | |

## Quick start

```python
import torch
from wofost.models import Wofost81_NWLP_CWB_CNB
from wofost import signals

# one ParameterProvider and one agromanagement definition per field (or a single one shared by
# all), one weather provider (one location) shared by all fields; agromanagements may be in
# different years: every field has its own clock
eng = Wofost81_NWLP_CWB_CNB(parameterproviders, weatherdataprovider, agromanagements,
                            device="cuda", dtype=torch.float32)
eng.run_till_terminate()
yield_ = eng.get_variable("TWSO")            # (N,), NaN where no crop is active
summary = eng.get_summary_output()           # list of N lists (one record per finished crop)
per_env = eng.get_output_env(0)              # scalar-WOFOST-like output of field 0
```

### Gradients w.r.t. parameters

```python
tsum1 = torch.full((N,), 1100., dtype=torch.float64, requires_grad=True)
slatb = (x_knots, y_values)                  # AFGEN table as (N, K) tensors; y may require grad
eng = Wofost81_NWLP_CWB_CNB(pps, wdp, agros, dtype=torch.float64,
                            param_overrides={"TSUM1": tsum1, "SLATB": slatb, "SMFCF": smfcf})
eng.run_till_terminate()
eng.get_variable("TWSO").sum().backward()   # tsum1.grad, ...
```

`eng.set_param(name, tensor)` replaces a parameter on a running engine.
`eng.detach_states()` cuts the autograd graph (truncated BPTT).

### Management actions (e.g. from an RL policy)

```python
eng.apply_action(signals.irrigate, amount=irr_cm, efficiency=eff)          # (N,) tensors
eng.apply_action(signals.apply_n, N_amount=n_kg, N_recovery=rec)           # CNB
eng.apply_action(signals.apply_n_snomin, amount=..., application_depth=..., cnratio=...,
                 f_orgmat=..., f_NH4N=..., f_NO3N=..., initial_age=...)    # SNOMIN
eng.run(days=1)
```

Actions are queued and dispatched in the next step after the AgroManager and before the rate
calculation, the same as scheduled events. An amount of 0 is a no-op. Payload tensors may
require gradients. An optional `mask=` restricts an action to some fields. `wofost_gym.WofostEnv`
uses this API.

### Fast steps with few fields: CUDA graph mode

```python
eng = Wofost81_NWLP_CWB_CNB(pps, wdp, agros, device="cuda", cuda_graph=True)   # or eng.enable_cuda_graph()
eng.run(days=1)        # ~2 ms per simulated day at N = 6 (eager: ~21 ms; before round 3: 43 ms)
```

* After two recorded eager steps, one simulated day is captured as a CUDA graph and replayed
  (one launch per day). Results are **bitwise identical** to eager mode, and that's tested for every
  configuration, with actions, partial resets and output-buffer growth.
* Signals are sent every step with masks (static control flow); state tensors get fixed input
  buffers automatically (`wofost/batch/graph.py`), the SimulationObjects are unchanged.
* Actions (`apply_action`) are copied into fixed per-signal buffers; one action per signal and
  step. Resets, `set_param` and `set_variable` re-record and re-capture (about 3 steps of cost).
* Inference only: no gradients through replays (use eager mode for gradients).

### Per-field clocks, multi-year weather and partial resets

```python
eng.day                       # BatchDate: .ord / .doy / .year are (N,) int64 tensors, .dates() on the host
eng.drv.RAIN                  # (N,): each field gets the weather of its own date
eng.reset(done_mask)                          # restart finished fields in random valid years
eng.reset(mask, years=1991)                   # ... in a given year (or a list of N years)
eng.reset(mask, agromanagement=new_defs)      # ... with new definitions (same crop per field)
eng.weatherdataprovider.valid_year_shifts(start, end)   # years with complete weather
```

* At engine setup the weather provider's days (e.g. 1976-1999) are loaded **once** into a device
  table, together with the derived drivers (TEMP, DTEMP and the astronomical quantities DAYL,
  DAYLP, SINLD, COSLD, DIFPP, ATMTR, DSINBE, ANGOT). Each day costs one `index_select`; `drv` is
  one persistent object. Date validity is checked on the host when seasons are set. Works with
  every reader (CABO, CSV, Excel, NASA POWER, AgERA5, Open-Meteo; `tests/test_weather_readers.py`);
  the scalar providers and their on-disk caches are unchanged.
* `reset(mask, ...)` shifts the field's original agromanagement by whole years (29 Feb becomes
  28 Feb). It restores the field's soil, crop, management schedule and clock to the initial
  state, runs that field's start-of-season step, and clears its summary, terminal and daily
  output. The other fields are bit-identical to an engine without the reset (tested). The reset
  costs host work, but the daily loop stays sync-free.
* The capacities fixed at construction (SNOMIN amendment rows, leaf class buffer length) bound
  what a reset may introduce. Reset raises if a new definition needs more.

## Design (short)

* `wofost.batch`: `BatchContext` (N, device, dtype, activity masks, model-check register),
  declaration types (`Float`, `Int`, `Bool`, `Date`, `Enum`, `Tensor`, `Afgen`), batch-safe ops
  (`limit`, `tmin`, `tmax`, `where`, `safe_div`, ...) with the scalar code's exact branch
  semantics, the differentiable `BatchAfgen`, and batched `astro`/`daylength`.
* **Templates**: parameters, states and rates are tensors. Assigning publishes to the kiosk.
  Hidden (non-template) state of each component is declared in `_hidden` and is masked, reset
  and detached together with the states.
* **Masks instead of control flow**: every component has an activity mask (`env`, `crop`,
  `crop_growing`, `vernalisation`). `@prepare_rates` / `@prepare_states` merge results with
  `where(mask, new, old)`. Inactive Float rates are 0, as if zerofied. Value-dependent branches
  use `where`.
* **Crop lifecycle**: the crop is built once for all fields and re-initialised per field on
  CROP_START (`crop.reset(day, mask)`, in the scalar initialisation order). After CROP_FINISH the
  field's crop is inactive rather than deleted. Soil modules use the explicit `crop` /
  `crop_growing` masks instead of kiosk membership tests.
* **Signals** carry tensor payloads and a `mask`. They are sent every step with masks (no
  device-to-host syncs in the daily loop). CROP_START is sent only on steps where the host-known
  calendar has a sowing or emergence.
* **Clocks**: shared step counter, per-field date (`BatchDate`). The Timer keeps host copies of
  the dates (end dates are known), so loop control needs no device sync. The AgroManager compares
  per-field date tensors: crop calendars, timed events as padded `(N, E)` ordinal tables per signal
  group, and state-event windows. `astro`/`daylength`/phenology use the per-field day of year.
* **Outputs**: daily OUTPUT_VARS are written into preallocated device buffers `(T, V, N)` (no
  Python records per day); summary/terminal values are merged into stacked per-group stores.
  `get_output_env(i)` etc. decode on request.
* **Model checks** (water, carbon and N balances, asserts) are recorded per field in
  `eng.ctx.violations`. With `eng.ctx.debug = True` they raise.

## Scalar-WOFOST quirks reproduced on purpose

* `WaterBalanceLayered`: `_RDold = _default_RD` binds both names to one traitlets slot, so after
  harvest the "default" rooting depth is the last crop rooting depth.
* `N_Demand_Uptake`: translocatable N is computed into `NTranslocatable*` (capital T), so the
  declared `Ntranslocatable*` states stay 0.
* `WaterBalanceLayered`: `AVAIL = RINPRE + RIRR - EVW` counts irrigation twice, and the
  equal-potential bisection evaluates `SMfromPF` at soil moisture values.
* `WaterBalanceLayered` with `IFUNRN != 0` fails in scalar WOFOST (no `NINFTB`); the batched
  version raises at initialisation.
