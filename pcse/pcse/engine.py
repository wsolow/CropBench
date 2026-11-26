# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
# Batched/tensor version for CropBench (2026).
"""The PCSE Engine (batched).

One Engine simulates N fields ("environments") at once. All parameters, states and rates are
torch tensors of shape (N,) (or (N, ...)) on a chosen device/dtype, and the whole simulation is
differentiable with respect to parameter and action tensors.

The simulation loop is the same as in scalar PCSE:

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
import os
import socket
import sys
import getpass

import torch

from .traitlets import Instance, Bool, List, Dict
from .base import (VariableKiosk, WeatherDataProvider, AncillaryObject, SimulationObject,
                   BaseEngine, ParameterProvider, BatchParameterProvider, BatchWeatherDataProvider)
from .base import ConfigurationLoader
from .batch.context import BatchContext
from .batch.traits import decode
from .batch import ops as bops
from .util import check_date
from .timer import Timer
from . import signals
from . import exceptions as exc
from . import __version__ as pcse_version
from .settings import settings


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
    new = ParameterProvider(sitedata=pp._sitedata, timerdata=dict(pp._timerdata),
                            soildata=dict(pp._soildata), cropdata=cropdata)
    new._override.update(pp._override)   # keep the dict object referenced by new._maps
    return new


class Engine(BaseEngine):
    """Batched simulation engine for the combined soil/crop system.

    :param parameterprovider: a ``ParameterProvider`` (shared by all envs) or a list of N
    :param weatherdataprovider: a ``WeatherDataProvider`` shared by all envs (shared weather),
        or a list of N providers on the same calendar
    :param agromanagement: one agromanagement definition (shared) or a list of N
    :param config: model configuration file (see scalar PCSE)
    :param output_vars, summary_vars, terminal_vars: see scalar PCSE
    :param n_envs: number of environments when all inputs are shared (default 1 or len of lists)
    :param device: torch device
    :param dtype: torch floating point dtype (default float32; tests use float64)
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
    day = Instance(dt.date)

    flag_output = Bool(False)

    # placeholders for variables saved during model execution
    _saved_output = List()
    _saved_summary_output = List()
    _saved_terminal_output = List()

    def __init__(self, parameterprovider, weatherdataprovider, agromanagement, config=None,
                 output_vars=None, summary_vars=None, terminal_vars=None,
                 n_envs=None, device="cpu", dtype=torch.float32, param_overrides=None):

        BaseEngine.__init__(self)
        self._init_args = (parameterprovider, weatherdataprovider, agromanagement, config,
                           output_vars, summary_vars, terminal_vars, n_envs, device, dtype, param_overrides)

        # Load the model configuration
        if config is not None:
            self.mconf = ConfigurationLoader(config)
        elif hasattr(self, "config"):
            self.mconf = ConfigurationLoader(self.config)
        else:
            msg = "No model configuration file. Specify model configuration file with " \
                  "`config=<path_to_config_file>` in the call to Engine()."
            raise exc.PCSEError(msg)
        self.mconf.update_output_variable_lists(output_vars, summary_vars, terminal_vars)

        # ---- normalise per-environment inputs
        agro_list = [agromanagement] if _is_single_agromanagement(agromanagement) else list(agromanagement)
        pp_list = list(parameterprovider) if isinstance(parameterprovider, (list, tuple)) else [parameterprovider]
        n = n_envs or max(len(agro_list), len(pp_list),
                          len(weatherdataprovider) if isinstance(weatherdataprovider, (list, tuple)) else 1)
        if len(agro_list) == 1:
            agro_list = agro_list * n
        if len(pp_list) == 1:
            pp_list = [pp_list[0]] * n
        if len(agro_list) != n or len(pp_list) != n:
            raise exc.PCSEError("Inconsistent number of environments in the inputs")

        self.ctx = BatchContext(n, device=device, dtype=dtype)
        bops.set_dtype(dtype)
        self.kiosk = VariableKiosk(self.ctx)
        self.kiosk._engine = self

        # per-env flags
        self._flag_terminate = self.ctx.false()
        self._terminated_done = self.ctx.false()
        self._flag_crop_finish = self.ctx.false()

        self._queued_actions = []
        self._saved_output = list()
        self._saved_summary_output = [list() for _ in range(n)]
        self._saved_terminal_output = [dict() for _ in range(n)]

        self._connect_signal(self._on_CROP_START, signal=signals.crop_start)
        self._connect_signal(self._on_CROP_FINISH, signal=signals.crop_finish)
        self._connect_signal(self._on_OUTPUT, signal=signals.output)
        self._connect_signal(self._on_TERMINATE, signal=signals.terminate)

        # Component for agromanagement
        self.agromanager = self.mconf.AGROMANAGEMENT(self.kiosk, agro_list)
        start_date = self.agromanager.start_date
        end_dates = self.agromanager.end_dates

        # Parameters: one provider per env with its crop activated (no rotations)
        pps = []
        shared = {}
        for i, pp in enumerate(pp_list):
            spec = self.agromanager.crop_spec(i)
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

        # Timer: starting day, final day and model output
        self.timer = Timer(self.kiosk, start_date, end_dates, self.mconf)
        self.day, delt = self.timer()
        self.ctx.day = self.day

        # Driving variables
        self.weatherdataprovider = BatchWeatherDataProvider(weatherdataprovider, self.ctx)
        self.drv = self._get_driving_variables(self.day)

        # Component for simulation of soil processes
        if self.mconf.SOIL is not None:
            self.soil = self.mconf.SOIL(self.day, self.kiosk, self.parameterprovider)

        # Crop: built for all environments, inactive until CROP_START
        if self.agromanager.has_crop.any():
            if not bool(self.agromanager.has_crop.all()):
                raise exc.PCSEError("Batched PCSE requires a crop calendar in every environment.")
            self.crop = self.mconf.CROP(self.day, self.kiosk, self.parameterprovider)
            self.crop._mask_key = "crop"

        # Call AgroManagement module for management actions at initialization
        self.agromanager(self.day, self.drv)

        # Calculate initial rates
        self.calc_rates(self.day, self.drv)

    # ------------------------------------------------------------------ loop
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

        if bool(self._flag_crop_finish.any()):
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

    def _run(self):
        """Make one time step of the simulation."""
        bops.set_dtype(self.ctx.dtype)
        self.day, delt = self.timer()
        self.ctx.day = self.day
        self.integrate(self.day, delt)
        self.drv = self._get_driving_variables(self.day)
        self.agromanager(self.day, self.drv)
        self._send_queued_actions()
        self.calc_rates(self.day, self.drv)
        new_term = self._flag_terminate & ~self._terminated_done
        if bool(new_term.any()):
            self._terminate_simulation(self.day, new_term)

    def apply_action(self, signal, **payload):
        """Queue a management action (e.g. ``signals.irrigate`` with ``amount``/``efficiency``,
        ``signals.apply_n`` with ``N_amount``/``N_recovery``) for the next time step.

        The signal is sent after the AgroManager and before the rate calculation of the next step,
        i.e. with the same timing as scheduled agromanagement events. Payload tensors (N,) may
        require gradients; an optional ``mask`` restricts the action to some environments
        (default: all, with zero amounts acting as no-ops)."""
        self._queued_actions.append((signal, payload))

    def _send_queued_actions(self):
        q, self._queued_actions = self._queued_actions, []
        for signal, payload in q:
            self._send_signal(signal=signal, **payload)

    def run(self, days=1):
        """Advances the system state with given number of days"""
        days_done = 0
        while (days_done < days) and not self.flag_terminate:
            days_done += 1
            self._run()

    def run_till_terminate(self):
        """Runs the system until all environments have terminated."""
        while not self.flag_terminate:
            self._run()

    def run_till(self, rday):
        """Runs the system until rday is reached."""
        try:
            rday = check_date(rday)
        except KeyError:
            print("run_till() function needs a date object as input")
            return
        if rday <= self.day:
            print("date argument for run_till() function before current model date.")
            return
        while not self.flag_terminate and self.day < rday:
            self._run()

    # ------------------------------------------------------------------ signal handlers
    def _on_CROP_FINISH(self, day, mask=None, finish_type=None, crop_delete=False):
        mask = self.ctx.true() if mask is None else mask
        self._flag_crop_finish = self._flag_crop_finish | mask

    def _on_CROP_START(self, day, mask=None, crop_name=None, variety_name=None,
                       crop_start_type=None, crop_end_type=None):
        mask = self.ctx.true() if mask is None else mask
        if bool((mask & self.ctx.masks["crop"]).any()):
            msg = ("A CROP_START signal was received for an environment which still has an "
                   "active crop.")
            raise exc.PCSEError(msg)
        self.crop.reset(day, mask)
        self.ctx.masks["crop"] = self.ctx.masks["crop"] | mask

    def _on_TERMINATE(self, mask=None):
        mask = self.ctx.true() if mask is None else mask
        self._flag_terminate = self._flag_terminate | mask

    def _on_OUTPUT(self):
        self.flag_output = True

    def _finish_cropsimulation(self, day):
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
        drv = self.weatherdataprovider(day)
        if not hasattr(drv, "TEMP"):
            drv.add_variable("TEMP", (drv.TMIN + drv.TMAX) / 2., "Celcius")
        if not hasattr(drv, "DTEMP"):
            drv.add_variable("DTEMP", (drv.TEMP + drv.TMAX) / 2., "Celcius")
        return drv

    # ------------------------------------------------------------------ variables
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

        Crop variables of environments without an active crop are NaN (scalar PCSE: None).
        """
        r = self._lookup(varname) or self._lookup(varname.upper())
        if r is None:
            return None
        group, tmpl, decl = r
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

    def reset(self, mask=None):
        """Restart the simulation. With a shared calendar only a full reset (all environments)
        is possible; per-environment resets require per-environment clocks (planned)."""
        if mask is not None and not bool(torch.as_tensor(mask).all()):
            raise NotImplementedError("Per-environment reset needs per-environment clocks "
                                      "(shared calendar in this version); reset all environments.")
        args = self._init_args
        self.__init__(*args)

    def set_variable(self, varname, value):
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

    # ------------------------------------------------------------------ outputs
    def _save_output(self, day):
        self.flag_output = False
        states = {"day": day, "_crop": self.ctx.masks["crop"].clone()}
        for var in self.mconf.OUTPUT_VARS:
            r = self._lookup(var)
            states[var] = None if r is None else (r[0], r[2], r[1].__dict__.get(var))
        self._saved_output.append(states)

    def _save_summary_output(self, mask):
        idx = torch.nonzero(mask).flatten().tolist()
        for i in idx:
            states = {}
            for var in self.mconf.SUMMARY_OUTPUT_VARS:
                r = self._lookup(var)
                states[var] = None if r is None else _date_or_value(r[2], r[1].__dict__.get(var), i)
            self._saved_summary_output[i].append(states)

    def _save_terminal_output(self, mask):
        idx = torch.nonzero(mask).flatten().tolist()
        for i in idx:
            for var in self.mconf.TERMINAL_OUTPUT_VARS:
                r = self._lookup(var)
                if r is None or (r[0] == "crop" and not bool(self.ctx.masks["crop"][i])):
                    self._saved_terminal_output[i][var] = None
                else:
                    self._saved_terminal_output[i][var] = _date_or_value(r[2], r[1].__dict__.get(var), i)

    def get_output(self):
        """List (one entry per output day) of dicts {var: (N,) tensor}; crop variables of
        environments without an active crop are NaN."""
        out = []
        for rec in self._saved_output:
            d = {"day": rec["day"]}
            for var in self.mconf.OUTPUT_VARS:
                v = rec.get(var)
                if v is None:
                    d[var] = None
                    continue
                group, decl, t = v
                if group == "crop" and isinstance(t, torch.Tensor) and t.is_floating_point() and t.ndim == 1:
                    t = torch.where(rec["_crop"], t, torch.full_like(t, float("nan")))
                d[var] = t
            out.append(d)
        return out

    def get_output_env(self, i):
        """Output of environment ``i`` as in scalar PCSE (list of dicts of plain values)."""
        out = []
        for rec in self._saved_output:
            d = {"day": rec["day"]}
            crop_on = bool(rec["_crop"][i])
            for var in self.mconf.OUTPUT_VARS:
                v = rec.get(var)
                if v is None:
                    d[var] = None
                    continue
                group, decl, t = v
                d[var] = None if (group == "crop" and not crop_on) else _date_or_value(decl, t, i)
            out.append(d)
        return out

    def get_summary_output(self):
        """List of N lists with the summary output records of each environment."""
        return self._saved_summary_output

    def get_terminal_output(self):
        """List of N dicts with the terminal output of each environment."""
        return self._saved_terminal_output

    def get_annotated_output(self):
        return dict(
            versions=dict(pcse_version=pcse_version, crop_model=str(self.mconf.CROP),
                          soil_model=str(self.mconf.SOIL), configuration=str(self.mconf),
                          n_envs=self.ctx.n, device=str(self.ctx.device), dtype=str(self.ctx.dtype)),
            environment=dict(host=socket.getfqdn(), user=getpass.getuser(),
                             timestamp=dt.datetime.today().isoformat(), python=sys.version),
            output=dict(terminal_output=self._saved_terminal_output,
                        summary_output=self._saved_summary_output,
                        output=[self.get_output_env(i) for i in range(self.ctx.n)]))


def _date_or_value(decl, t, i):
    """Like ``decode`` but dates as ``datetime.date`` (scalar PCSE summary semantics)."""
    if decl.kind == "date":
        if t is None:
            return None
        o = int(t[i])
        return None if o < 0 else dt.date.fromordinal(o)
    return decode(decl, t, i)


class CGMSEngine(Engine):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("CGMSEngine is not available in batched PCSE")
