# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
# Batched/tensor version for CropBench (2026).
"""The WOFOST Engine (batched).

One Engine simulates N fields ("environments") at once. All parameters, states and rates are
torch tensors of shape (N,) (or (N, ...)) on a chosen device/dtype, and the whole simulation is
differentiable with respect to parameter and action tensors.

The simulation loop is the same as in scalar WOFOST:

    timer -> integrate (crop, soil) -> zerofy rates -> driving variables -> agromanagement
          -> calc_rates (crop, soil) -> output -> crop finish -> terminate

Differences:

* the crop SimulationObject is built at start for all environments and (re)initialised per
  environment on CROP_START (``crop.reset(day, mask)``); after CROP_FINISH the environment's crop
  is inactive (``kiosk.ctx.masks['crop']``) instead of deleted;
* signals carry tensor payloads plus a ``mask`` of the environments they apply to;
* terminated environments are frozen while the others continue;
* outputs are tensors; ``get_output_env(i)`` etc. give plain per-environment values.
"""

import copy
import datetime as dt
import getpass
import socket
import sys

import torch
from wofost import __version__ as wofost_version
from wofost import exceptions as exc
from wofost import signals
from wofost.base import (
    AncillaryObject,
    BaseEngine,
    BatchParameterProvider,
    BatchWeatherDataProvider,
    ConfigurationLoader,
    ParameterProvider,
    SimulationObject,
    VariableKiosk,
)
from wofost.batch import ops as bops
from wofost.batch.buffers import ActionBuffers, DailyOutputs, MaskedStore
from wofost.batch.context import BatchCalendar, BatchContext
from wofost.batch.traits import decode
from wofost.settings import settings
from wofost.timer import Timer
from wofost.traitlets import Bool, Instance
from wofost.util import check_date


def _is_single_agromanagement(agro):
    """True for one agromanagement definition (list of {date: campaign} dicts or a dict with an
    'AgroManagement' key); False for a list of N such definitions."""
    if isinstance(agro, dict):
        return True
    if isinstance(agro, (list, tuple)) and agro:
        first = agro[0]
        if isinstance(first, dict) and "AgroManagement" not in first:
            k = next(iter(first.keys()))
            return isinstance(k, dt.date)
        return False
    return True


def _copy_provider(pp):
    """Independent ParameterProvider (each env activates its own crop)."""
    cropdata = copy.copy(pp._cropdata)
    new = ParameterProvider(
        sitedata=pp._sitedata, timerdata=dict(pp._timerdata), soildata=dict(pp._soildata), cropdata=cropdata
    )
    new._override.update(pp._override)  # keep the dict object referenced by new._maps
    return new


class Engine(BaseEngine):
    """Batched simulation engine for the combined soil/crop system.

    :param parameterprovider: a ``ParameterProvider`` (shared by all envs) or a list of N
    :param weatherdataprovider: a ``WeatherDataProvider`` shared by all envs (shared weather),
        or a list of N providers on the same calendar
    :param agromanagement: one agromanagement definition (shared) or a list of N
    :param config: model configuration file (see scalar WOFOST)
    :param output_vars, summary_vars, terminal_vars: see scalar WOFOST
    :param n_envs: number of environments when all inputs are shared (default 1 or len of lists)
    :param device: torch device
    :param dtype: torch floating point dtype (default float32; tests use float64)
    :param manual_crop_start: the crop calendar does not sow/emerge the crop on its start date;
        the crop is started by a ``signals.crop_start`` action (``apply_action``, with a mask)
    :param manual_crop_finish: the crop calendar does not harvest on its end date and the crop is
        not removed at maturity (the crop end type becomes "harvest"); the crop is removed by a
        ``signals.crop_finish`` action. ``max_duration`` still ends the crop cycle.
    """

    # system configuration
    mconf = Instance(ConfigurationLoader)
    parameterprovider = Instance(BatchParameterProvider)

    # sub components for simulation
    crop = Instance(SimulationObject)
    soil = Instance(SimulationObject)
    agromanager = Instance(AncillaryObject)
    weatherdataprovider = Instance(BatchWeatherDataProvider)
    drv = None
    ctx = None  # BatchContext
    kiosk = Instance(VariableKiosk)
    timer = Instance(Timer)
    day = None  # BatchDate: per-environment dates

    flag_output = Bool(False)

    def __init__(
        self,
        parameterprovider,
        weatherdataprovider,
        agromanagement,
        config=None,
        output_vars=None,
        summary_vars=None,
        terminal_vars=None,
        n_envs=None,
        device="cpu",
        dtype=torch.float32,
        param_overrides=None,
        cuda_graph=False,
        manual_crop_start=False,
        manual_crop_finish=False,
    ):

        BaseEngine.__init__(self)
        self._init_args = (
            parameterprovider,
            weatherdataprovider,
            agromanagement,
            config,
            output_vars,
            summary_vars,
            terminal_vars,
            n_envs,
            device,
            dtype,
            param_overrides,
            cuda_graph,
            manual_crop_start,
            manual_crop_finish,
        )
        self._graph = None

        # Load the model configuration
        if config is not None:
            self.mconf = ConfigurationLoader(config)
        elif hasattr(self, "config"):
            self.mconf = ConfigurationLoader(self.config)
        else:
            msg = (
                "No model configuration file. Specify model configuration file with "
                "`config=<path_to_config_file>` in the call to Engine()."
            )
            raise exc.WOFOSTError(msg)
        self.mconf.update_output_variable_lists(output_vars, summary_vars, terminal_vars)

        # ---- normalise per-environment inputs
        agro_list = [agromanagement] if _is_single_agromanagement(agromanagement) else list(agromanagement)
        pp_list = list(parameterprovider) if isinstance(parameterprovider, (list, tuple)) else [parameterprovider]
        n = n_envs or max(
            len(agro_list),
            len(pp_list),
            len(weatherdataprovider) if isinstance(weatherdataprovider, (list, tuple)) else 1,
        )
        if len(agro_list) == 1:
            agro_list = agro_list * n
        if len(pp_list) == 1:
            pp_list = [pp_list[0]] * n
        if len(agro_list) != n or len(pp_list) != n:
            raise exc.WOFOSTError("Inconsistent number of environments in the inputs")

        self.ctx = BatchContext(n, device=device, dtype=dtype)
        bops.set_dtype(dtype)
        self.kiosk = VariableKiosk(self.ctx)
        self.kiosk._engine = self

        # per-env flags
        self._flag_terminate = self.ctx.false()
        self._terminated_done = self.ctx.false()
        self._flag_crop_finish = self.ctx.false()

        self._actions = ActionBuffers(self.ctx)  # fixed per-signal action buffers
        # summary / terminal output: per-env stores (one crop per env), decoded on request
        self._summary_set = self.ctx.false()
        self._terminal_set = self.ctx.false()

        self._connect_signal(self._on_CROP_START, signal=signals.crop_start)
        self._connect_signal(self._on_CROP_FINISH, signal=signals.crop_finish)
        self._connect_signal(self._on_OUTPUT, signal=signals.output)
        self._connect_signal(self._on_TERMINATE, signal=signals.terminate)

        # Component for agromanagement
        self.agromanager = self.mconf.AGROMANAGEMENT(self.kiosk, agro_list)
        self.agromanager.manual_crop_start = bool(manual_crop_start)
        self.agromanager.manual_crop_finish = bool(manual_crop_finish)
        start_dates = self.agromanager.start_dates
        end_dates = self.agromanager.end_dates

        # Parameters: one provider per env with its crop activated (no rotations)
        pps = []
        shared = {}
        for i, pp in enumerate(pp_list):
            spec = self.agromanager.crop_spec(i)
            if spec is not None and manual_crop_finish:
                spec = (*spec[:3], "harvest")  # phenology does not end the crop at maturity
            key = (id(pp), spec)
            if key in shared and spec is not None:
                pps.append(shared[key])
                continue
            p = _copy_provider(pp)
            if spec is not None:
                p.set_active_crop(*spec)
            shared[key] = p
            pps.append(p)
        self.parameterprovider = BatchParameterProvider(pps, self.ctx)
        for name, value in (param_overrides or {}).items():
            self.parameterprovider.set_override(name, value, check=False)

        # Weather: all available days loaded once into a device table
        self.weatherdataprovider = BatchWeatherDataProvider(weatherdataprovider, self.ctx)
        wdp = self.weatherdataprovider
        for i, (s0, e0) in enumerate(zip(start_dates, end_dates)):
            if not wdp.available(s0, e0):
                raise exc.WOFOSTError(f"No complete weather for env {i} between {s0} and {e0}")
        first = min([wdp.first] + list(start_dates))
        last = max([wdp.last] + list(end_dates)) + dt.timedelta(days=1)
        self.ctx.calendar = BatchCalendar(first, last, self.ctx.device)

        # Timer: per-environment clocks on a shared step counter
        self.timer = Timer(self.kiosk, start_dates, end_dates, self.mconf, self.ctx.calendar)
        self.day, _ = self.timer()
        self.ctx.day = self.day
        self.drv = self._get_driving_variables(self.day)

        # Component for simulation of soil processes
        if self.mconf.SOIL is not None:
            self.soil = self.mconf.SOIL(self.day, self.kiosk, self.parameterprovider)

        # Crop: built for all environments, inactive until CROP_START
        if self.agromanager.has_crop.any():
            if not bool(self.agromanager.has_crop.all()):
                raise exc.WOFOSTError("Batched WOFOST requires a crop calendar in every environment.")
            self.crop = self.mconf.CROP(self.day, self.kiosk, self.parameterprovider)
            self.crop._mask_key = "crop"

        # daily output: preallocated device buffers (one row per day)
        seasons = [(e - s0).days + 2 for s0, e in zip(start_dates, end_dates)]
        self._outputs = DailyOutputs(self, self.mconf.OUTPUT_VARS, capacity=max(seasons) + 1)
        # summary / terminal stores (stacked per group, merged with masks when crops finish / envs end)
        self._summary_store = MaskedStore(self._resolved(self.mconf.SUMMARY_OUTPUT_VARS))
        self._terminal_store = MaskedStore(self._resolved(self.mconf.TERMINAL_OUTPUT_VARS))
        self._terminal_crop_on = self.ctx.false()

        # initial model state (before any rate calculation): restored for envs that are reset
        self._init_snap = _tree_snapshot(self.soil, self.crop)
        self._init_masks = {k: v.clone() for k, v in self.ctx.masks.items()}
        self._base_defs = list(self.agromanager._agro_defs)
        self._out_from = [0] * n

        # Call AgroManagement module for management actions at initialization
        self.agromanager(self.day, self.drv)

        # Calculate initial rates
        self.calc_rates(self.day, self.drv)

        if cuda_graph:
            self.enable_cuda_graph()

    @property
    def n_envs(self):
        return self.ctx.n

    @property
    def device(self):
        return self.ctx.device

    @property
    def flag_terminate(self):
        """True when all environments have terminated."""
        return bool(self._terminated_done.all())

    @property
    def terminated(self):
        """(N,) bool: environments that have terminated."""
        return self._terminated_done.clone()

    @property
    def crop_active(self):
        return self.ctx.masks["crop"].clone()

    def calc_rates(self, day, drv):
        if self.crop is not None:
            self.crop.calc_rates(day, drv)

        if self.soil is not None:
            self.soil.calc_rates(day, drv)

        if self.flag_output:
            self._save_output(day)

        # crop finish step (masked; no host sync)
        self._finish_cropsimulation(day)

    def integrate(self, day, delt):
        if self.crop is not None:
            self.crop.integrate(day, delt)

        if self.soil is not None:
            self.soil.integrate(day, delt)

        if settings.ZEROFY:
            self.zerofy()

    def zerofy(self):
        if self.crop is not None:
            self.crop.zerofy()
        if self.soil is not None:
            self.soil.zerofy()

    def enable_cuda_graph(self):
        """Replay each simulated day as one captured CUDA graph (inference only: no gradients).

        Signals are then sent every step with masks (static control flow). The first two steps
        after enabling (or after a reset / parameter change) run eagerly to record the state; the
        third is captured. Results are identical to eager mode.
        """
        from wofost.batch.graph import StepGraph

        if self.ctx.device.type != "cuda":
            raise exc.WOFOSTError("CUDA graph mode needs a CUDA device")
        self.timer.static_control = True
        self.agromanager.static_control = True
        self._actions.static = True
        self._graph = StepGraph(self, self._run_eager, skip=(self.weatherdataprovider.provider, self.parameterprovider))
        self._graph_stage = 0  # 0: warm-up step, 1: recorded step, 2: capture, 3: replay

    def disable_cuda_graph(self):
        self._graph = None
        self.timer.static_control = False
        self.agromanager.static_control = False
        self._actions.static = False

    def _graph_dirty(self, rerecord=True):
        """Eager changes (reset, parameters, variables): capture again before the next replay."""
        if self._graph is not None:
            self._graph_stage = 0 if rerecord else min(self._graph_stage, 2)

    def _run(self):
        """Make one time step of the simulation."""
        g = self._graph
        if g is None:
            return self._run_eager()
        if self._graph_stage == 3 and (self._outputs.n >= self._outputs.cap or self._actions.new_signal):
            if self._outputs.n >= self._outputs.cap:
                self._outputs._grow()
            self._graph_stage = 1  # buffers changed: record and capture again
        if self._graph_stage == 0:
            with torch.no_grad():
                self._run_eager()
            self._graph_stage = 1
        elif self._graph_stage == 1:
            with torch.no_grad():
                g.record()
            self._graph_stage = 2
        elif self._graph_stage == 2:
            self._actions.new_signal = False
            self._outputs.grown = False
            g.capture()  # the step's Python ran during capture ...
            g.replay()  # ... and its kernels run now
            self._graph_stage = 3
        else:
            g.replay()
            # host-side bookkeeping of the step (the replay runs no Python)
            t = self.timer
            t._step += 1
            t.day_counter += 1
            self._outputs.n += 1
            self._actions.pending.clear()
            self.day.host = t.ords_host

    def _run_eager(self):
        """Make one time step of the simulation (eager)."""
        bops.set_dtype(self.ctx.dtype)
        self.day, delt = self.timer()
        self.ctx.day = self.day
        self.integrate(self.day, delt)
        self.drv = self._get_driving_variables(self.day)
        self.agromanager(self.day, self.drv)
        self._send_queued_actions()
        self.calc_rates(self.day, self.drv)
        new_term = self._flag_terminate & ~self._terminated_done
        self._terminate_simulation(self.day, new_term)

    def apply_action(self, signal, **payload):
        """Queue a management action (e.g. ``signals.irrigate`` with ``amount``/``efficiency``,
        ``signals.apply_n`` with ``N_amount``/``N_recovery``) for the next time step.

        The signal is sent after the AgroManager and before the rate calculation of the next step,
        i.e. with the same timing as scheduled agromanagement events. Payload tensors (N,) may
        require gradients; an optional ``mask`` restricts the action to some environments
        (default: all, with zero amounts acting as no-ops)."""
        self._actions.set(signal, payload)

    def _send_queued_actions(self):
        # the day of the step is passed along (crop_start/crop_finish handlers need it; other
        # handlers ignore it)
        def send(signal, **payload):
            self._send_signal(signal=signal, day=self.day, **payload)

        self._actions.dispatch(send, static=self.timer.static_control)

    def run(self, days=1):
        """Advances the system state with given number of days"""
        for _ in range(days):
            if not self.timer.any_running():
                break
            self._run()

    def run_till_terminate(self):
        """Runs the system until all environments have terminated."""
        # the end dates are known on the host: no per-day device sync
        while self.timer.any_running():
            self._run()

    def run_till(self, rday):
        """Runs until every environment has reached date ``rday`` (or its end date)."""
        rday = check_date(rday).toordinal()
        while self.timer.any_running() and int(self.timer.ords_host.min()) < rday:
            self._run()

    def _on_CROP_FINISH(self, day, mask=None, finish_type=None, crop_delete=False):
        mask = self.ctx.true() if mask is None else mask
        self._flag_crop_finish = self._flag_crop_finish | mask

    def _on_CROP_START(
        self, day, mask=None, crop_name=None, variety_name=None, crop_start_type=None, crop_end_type=None
    ):
        mask = self.ctx.true() if mask is None else mask
        if self.ctx.debug and bool((mask & self.ctx.masks["crop"]).any()):
            msg = "A CROP_START signal was received for an environment which still has an active crop."
            raise exc.WOFOSTError(msg)
        self.crop.reset(day, mask)
        self.ctx.masks["crop"] = self.ctx.masks["crop"] | mask

    def _on_TERMINATE(self, mask=None):
        mask = self.ctx.true() if mask is None else mask
        self._flag_terminate = self._flag_terminate | mask

    def _on_OUTPUT(self):
        self.flag_output = True

    def _finish_cropsimulation(self, day):
        if self.crop is None:
            return
        m = self._flag_crop_finish & self.ctx.masks["crop"]
        self._flag_crop_finish = self.ctx.false()
        self.crop.finalize(day, m)
        self._save_summary_output(m)
        self.ctx.masks["crop"] = self.ctx.masks["crop"] & ~m

    def _terminate_simulation(self, day, mask):
        if self.soil is not None:
            self.soil.finalize(self.day, mask)
        self._save_terminal_output(mask)
        self._terminated_done = self._terminated_done | mask
        self.ctx.masks["env"] = self.ctx.masks["env"] & ~mask

    def _get_driving_variables(self, day):
        # TEMP, DTEMP and the astronomical drivers are precomputed in the weather table
        return self.weatherdataprovider(day)

    def _lookup(self, varname):
        """(group, template, decl) of a state/rate variable; group is 'soil' or 'crop'."""
        for group in ("soil", "crop"):
            obj = getattr(self, group)
            if obj is not None:
                r = obj.find_decl(varname)
                if r is not None:
                    return group, r[0], r[1]
        return None

    def var_group(self, varname):
        r = self._lookup(varname)
        return None if r is None else r[0]

    def get_variable(self, varname):
        """Value of a state or rate variable as an (N,) tensor.

        Crop variables of environments without an active crop are NaN (scalar WOFOST: None).
        """
        r = self._lookup(varname) or self._lookup(varname.upper())
        if r is None:
            return None
        group, tmpl, _ = r
        name = varname if varname in tmpl._decls else varname.upper()
        v = tmpl.__dict__.get(name)
        if group == "crop" and isinstance(v, torch.Tensor) and v.is_floating_point() and v.ndim == 1:
            v = torch.where(self.ctx.masks["crop"], v, torch.full_like(v, float("nan")))
        return v

    def get_variable_env(self, varname, i):
        """Plain Python value of a variable for environment ``i`` (None if not available)."""
        r = self._lookup(varname)
        if r is None:
            return None
        group, tmpl, decl = r
        if group == "crop" and not bool(self.ctx.masks["crop"][i]):
            return None
        return decode(decl, tmpl.__dict__.get(varname), i)

    def set_param(self, name, value):
        self._graph_dirty()
        return self._set_param(name, value)

    def _set_param(self, name, value):
        """Replace parameter ``name`` in every component that uses it (e.g. with a tensor that
        requires grad). ``value``: scalar, (N,) tensor, or for AFGEN tables a BatchAfgen / flat
        (N, 2K) tensor. Returns the number of components updated."""
        bpp = self.parameterprovider
        bpp.set_override(name, value, check=False)
        count = 0
        for top in (self.soil, self.crop):
            if top is None:
                continue
            stack = [top]
            while stack:
                obj = stack.pop()
                if obj.params is not None and name in obj.params._decls:
                    object.__setattr__(obj.params, name, bpp.batch_value(name, obj.params._decls[name]))
                    count += 1
                stack.extend(obj.subSimObjects)
        return count

    def reset(self, mask=None, years=None, agromanagement=None, generator=None):
        """Restart all or some environments.

        * ``reset()``: full restart with the original inputs (rebuilds the engine).
        * ``reset(mask, ...)``: restart only the envs in ``mask`` ((N,) bool, list or tensor); the
          other envs continue untouched (bit-identical). The restarted envs get a new season:

          - ``agromanagement``: new definitions (list of N, or dict env -> definition), or
          - ``years``: target year(s) of the campaign start (int, or one per env); the original
            agromanagement of the env is shifted by whole years, or
          - neither: a random year with complete weather for the whole (shifted) season
            (``generator``: optional ``torch.Generator``).

          Soil states are re-initialised, the crop is removed (it is re-sown by its calendar),
          the clock restarts at the new campaign start, the summary/terminal outputs and the
          daily output of those envs are cleared.

        Same crop/variety per env and the capacities fixed at construction (SNOMIN amendment rows,
        leaf buffer length) are required.
        """
        if mask is None and years is None and agromanagement is None:
            self.__init__(*self._init_args)
            return
        n = self.ctx.n
        if mask is None:
            mask_host = [True] * n
        elif isinstance(mask, torch.Tensor):
            mask_host = [bool(v) for v in mask.tolist()]
        else:
            mask_host = [bool(v) for v in mask]
        idx = [i for i, v in enumerate(mask_host) if v]
        if not idx:
            return
        new_defs = self._new_definitions(idx, years, agromanagement, generator)

        # schedules and clocks
        self.agromanager.reset_envs(mask_host, new_defs)
        am = self.agromanager
        wdp = self.weatherdataprovider
        for i in idx:
            if not wdp.available(am.start_dates[i], am.end_dates[i]):
                raise exc.WOFOSTError(
                    f"No complete weather for env {i} between {am.start_dates[i]} and {am.end_dates[i]}"
                )
        cal = self.ctx.calendar
        lo, hi = min(am.start_dates), max(am.end_dates) + dt.timedelta(days=1)
        if not (cal.contains(lo) and cal.contains(hi)):
            self.ctx.calendar = cal = BatchCalendar(min(lo, cal.first), max(hi, cal.last), self.ctx.device)
            self.timer.calendar = cal
        self.timer.reset_envs(mask_host, am.start_dates, am.end_dates)

        m = torch.tensor(mask_host, dtype=torch.bool, device=self.ctx.device)
        ctx = self.ctx
        # model state of the reset envs back to the initial state
        _tree_merge(self._init_snap, m)
        for k, v in list(ctx.masks.items()):
            init = self._init_masks.get(k, torch.zeros_like(v))
            ctx.masks[k] = torch.where(m, init, v)
        self._flag_terminate = self._flag_terminate & ~m
        self._terminated_done = self._terminated_done & ~m
        self._flag_crop_finish = self._flag_crop_finish & ~m
        self._summary_set = self._summary_set & ~m
        self._terminal_set = self._terminal_set & ~m
        ctx.violations = {k: v & ~m for k, v in ctx.violations.items()}

        # first day of the new season, for the reset envs only (as in __init__): management at
        # the start date and initial rates; everything else is restored afterwards
        env_after = ctx.masks["env"]
        pre = _tree_snapshot(self.soil, self.crop)
        ctx.masks["env"] = m
        self.day = self.timer.current()
        ctx.day = self.day
        drv = self._get_driving_variables(self.day)
        self.agromanager(self.day, drv)
        for i in idx:
            self._out_from[i] = self._outputs.n
        self.flag_output = self.timer.generate_output
        self.calc_rates(self.day, drv)
        _tree_merge(pre, ~m)
        ctx.masks["env"] = env_after
        self.drv = drv
        self._graph_dirty()

    def _new_definitions(self, idx, years, agromanagement, generator):
        from wofost.agromanager import shift_agromanagement

        out = {}
        if agromanagement is not None:
            for i in idx:
                out[i] = agromanagement[i]
            return out
        for k, i in enumerate(idx):
            b = self._base_defs[i]
            b_start, b_end = self._base_span(i)
            if years is None:
                shifts = self.weatherdataprovider.valid_year_shifts(b_start, b_end)
                if not shifts:
                    raise exc.WOFOSTError(f"No year with complete weather for env {i}")
                j = int(torch.randint(len(shifts), (1,), generator=generator))
                dy = shifts[j]
            else:
                y = (
                    years[i]
                    if isinstance(years, (list, tuple))
                    else (int(years[i]) if isinstance(years, torch.Tensor) else int(years))
                )
                dy = int(y) - b_start.year
            out[i] = shift_agromanagement(b, dy)
        return out

    def _base_span(self, i):
        if not hasattr(self, "_base_spans"):
            self._base_spans = {}
        if i not in self._base_spans:
            from wofost.agromanager import ScalarAgroManager
            from wofost.base import VariableKiosk as _VK

            sam = ScalarAgroManager(_VK(), self._base_defs[i])
            self._base_spans[i] = (sam.start_date, sam.end_date)
        return self._base_spans[i]

    def set_variable(self, varname, value):
        self._graph_dirty()
        increments = {}
        if self.soil is not None:
            self.soil.set_variable(varname, value, increments)
        if self.crop is not None:
            self.crop.set_variable(varname, value, increments)
        return increments

    def detach_states(self):
        """Cut the autograd graph (truncated back-propagation through time)."""
        for obj in (self.soil, self.crop):
            if obj is not None:
                obj.detach_()

    def _save_output(self, day):
        self.flag_output = False
        self._outputs.write(day, self.ctx.masks["env"], self.ctx.masks["crop"])

    def _resolved(self, names):
        """[(var, template)] of the variables that exist (resolved once)."""
        key = id(names)
        cache = self.__dict__.setdefault("_resolved_cache", {})
        if key not in cache:
            cache[key] = [(v, r[1]) for v, r in ((v, self._lookup(v)) for v in names) if r is not None]
        return cache[key]

    def _save_summary_output(self, mask):
        self._summary_store.update(mask)
        self._summary_set = self._summary_set | mask

    def _save_terminal_output(self, mask):
        self._terminal_store.update(mask)
        self._terminal_crop_on = torch.where(mask, self.ctx.masks["crop"], self._terminal_crop_on)
        self._terminal_set = self._terminal_set | mask

    def get_output(self):
        """List (one entry per output day) of dicts {"day": [N dates], var: (N,) tensor}; crop
        variables of environments without an active crop are NaN."""
        o = self._outputs
        out = []
        ords = o.ords[: o.n].cpu().numpy()
        crop = o.flags[: o.n, 1]
        for k in range(o.n):
            d = {"day": [dt.date.fromordinal(int(x)) for x in ords[k]]}
            for var in self.mconf.OUTPUT_VARS:
                t = o.column(var, k)
                if t is not None and o.spec[var][0] == "crop" and t.is_floating_point() and t.ndim == 1:
                    t = torch.where(crop[k], t, torch.full_like(t, float("nan")))
                d[var] = t
            out.append(d)
        return out

    def get_output_env(self, i):
        """Output of environment ``i`` as in scalar WOFOST (list of dicts of plain values; only
        days on which the environment was running, since its last reset)."""
        o = self._outputs
        ords, flags, cols = o.host()
        start = self._out_from[i]
        rows = [k for k in range(start, o.n) if flags[k, 0, i] or k == start]
        out = []
        for k in rows:
            d = {"day": dt.date.fromordinal(int(ords[k, i]))}
            crop_on = bool(flags[k, 1, i])
            for var in self.mconf.OUTPUT_VARS:
                if var not in cols:
                    d[var] = None
                    continue
                group, _, decl = o.spec[var]
                d[var] = None if (group == "crop" and not crop_on) else _date_or_value(decl, cols[var][k], i)
            out.append(d)
        return out

    def get_summary_output(self):
        """List of N lists with the summary output record of each environment (empty if the crop
        did not finish). Decoded from the per-env tensor store (host transfer on request)."""
        out = []
        set_ = self._summary_set.tolist()
        for i in range(self.ctx.n):
            if not set_[i]:
                out.append([])
                continue
            rec = {}
            for var in self.mconf.SUMMARY_OUTPUT_VARS:
                r = self._lookup(var)
                rec[var] = None if r is None else _date_or_value(r[2], self._summary_store.get(var), i)
            out.append([rec])
        return out

    def get_summary_tensor(self, var):
        """Summary variable as an (N,) tensor (NaN where the crop has not finished)."""
        t = self._summary_store.get(var)
        if t is None or not t.is_floating_point():
            return t
        return torch.where(self._summary_set, t, torch.full_like(t, float("nan")))

    def get_terminal_output(self):
        """List of N dicts with the terminal output of each environment ({} if not terminated)."""
        out = []
        set_ = self._terminal_set.tolist()
        for i in range(self.ctx.n):
            if not set_[i]:
                out.append({})
                continue
            rec = {}
            for var in self.mconf.TERMINAL_OUTPUT_VARS:
                r = self._lookup(var)
                if r is None or r[0] == "crop" and not bool(self._terminal_crop_on[i]):
                    rec[var] = None
                else:
                    rec[var] = _date_or_value(r[2], self._terminal_store.get(var), i)
            out.append(rec)
        return out

    def get_annotated_output(self):
        return {
            "versions": {
                "wofost_version": wofost_version,
                "crop_model": str(self.mconf.CROP),
                "soil_model": str(self.mconf.SOIL),
                "configuration": str(self.mconf),
                "n_envs": self.ctx.n,
                "device": str(self.ctx.device),
                "dtype": str(self.ctx.dtype),
            },
            "environment": {
                "host": socket.getfqdn(),
                "user": getpass.getuser(),
                "timestamp": dt.datetime.today().isoformat(),
                "python": sys.version,
            },
            "output": {
                "terminal_output": self.get_terminal_output(),
                "summary_output": self.get_summary_output(),
                "output": [self.get_output_env(i) for i in range(self.ctx.n)],
            },
        }


def _date_or_value(decl, t, i):
    """Like ``decode`` but dates as ``datetime.date`` (scalar WOFOST summary semantics)."""
    if decl.kind == "date":
        if t is None:
            return None
        o = int(t[i])
        return None if o < 0 else dt.date.fromordinal(o)
    return decode(decl, t, i)


def _walk(*tops):
    stack = [t for t in tops if t is not None]
    while stack:
        obj = stack.pop()
        yield obj
        stack.extend(obj.subSimObjects)


def _tree_snapshot(*tops):
    """References to all states, rates and hidden states of the component trees."""
    out = []
    for obj in _walk(*tops):
        out.append(
            (
                obj,
                obj.states.snapshot() if obj.states is not None else None,
                obj.rates.snapshot() if obj.rates is not None else None,
                obj._snapshot_hidden(),
            )
        )
    return out


def _tree_merge(snap, mask):
    """Put the snapshot values back where ``mask`` is True (other envs keep their values)."""
    from wofost.base.states_rates import masked_merge

    for obj, s, r, h in snap:
        for tmpl, vals in ((obj.states, s), (obj.rates, r)):
            if tmpl is None:
                continue
            decls = tmpl._decls
            for name, v in vals.items():
                if decls[name].kind == "object" or not isinstance(v, torch.Tensor):
                    continue
                cur = tmpl.__dict__.get(name)
                if cur is v:
                    continue
                setattr(tmpl, name, masked_merge(mask, v, cur))
        for k, v in h.items():
            cur = obj.__dict__.get(k)
            if cur is v or not isinstance(v, torch.Tensor):
                continue
            obj.__dict__[k] = masked_merge(mask, v, cur)
