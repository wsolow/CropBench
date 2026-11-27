# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
import types
import logging

import torch
from datetime import date

from pcse.base.dispatcher import DispatcherObject
from pcse.traitlets import (HasTraits, List, Float, Int, Instance, Dict, Bool, All)
from pcse import exceptions as exc
from pcse.base.variablekiosk import VariableKiosk
from pcse.base.states_rates import StatesTemplate, RatesTemplate, ParamTemplate



class SimulationObject(HasTraits, DispatcherObject):
    """Base class for PCSE simulation objects (batched: all values are (N,) tensors).

    :param day: start date of the simulation
    :param kiosk: variable kiosk of this PCSE instance (carries the BatchContext as kiosk.ctx)

    Batched additions:

    * ``_hidden``: names of hidden (non-template) state attributes. They are tensors, masked by
      the decorators and reset together with the states.
    * ``_mask_key``: key of the activity mask in ``kiosk.ctx.masks`` (None = environment active).
    * ``reset(day, mask)``: re-initialise this component (and its children) for the envs in
      ``mask``; uses ``_init_states(day)`` which returns initial values of states and hidden
      attributes. ``_reset_order`` lists child names (and 'self') when the order matters.
    """

    # Placeholders for logger, params, states, rates and variable kiosk
    states = Instance(StatesTemplate)
    rates = Instance(RatesTemplate)
    params = Instance(ParamTemplate)
    kiosk = Instance(VariableKiosk)

    _hidden = ()
    _reset_order = None

    # Placeholder for variables that are to be set during finalizing.
    _for_finalize = Dict()

    def __init__(self, day, kiosk, *args, **kwargs):
        HasTraits.__init__(self, *args, **kwargs)

        # Check that day variable is specified
        if not (isinstance(day, date) or hasattr(day, "ord")):   # date or BatchDate
            this = "%s.%s" % (self.__class__.__module__, self.__class__.__name__)
            msg = ("%s should be instantiated with the simulation start " +
                   "day as first argument!")
            raise exc.PCSEError(msg % this)

        # Check that kiosk variable is specified and assign to self
        if not isinstance(kiosk, VariableKiosk):
            this = "%s.%s" % (self.__class__.__module__, self.__class__.__name__)
            msg = ("%s should be instantiated with the VariableKiosk " +
                   "as second argument!")
            raise exc.PCSEError(msg % this)
        self.kiosk = kiosk
        self._mask_key = getattr(type(self), "_default_mask_key", None)
        self.initialize(day, kiosk, *args, **kwargs)
        self.logger.debug("Component successfully initialized on %s!" % day)

    def initialize(self, *args, **kwargs):
        msg = "`initialize` method not yet implemented on %s" % self.__class__.__name__
        raise NotImplementedError(msg)

    @property
    def logger(self):
        loggername = "%s.%s" % (self.__class__.__module__,
                                self.__class__.__name__)
        return logging.getLogger(loggername)

    @property
    def ctx(self):
        return self.kiosk.ctx

    def integrate(self, *args, **kwargs):
        msg = "`integrate` method not yet implemented on %s" % self.__class__.__name__
        raise NotImplementedError(msg)

    def calc_rates(self, *args, **kwargs):
        msg = "`calc_rates` method not yet implemented on %s" % self.__class__.__name__
        raise NotImplementedError(msg)

    def __setattr__(self, attr, value):
        # Attributes starting with '_', functions, declared traits and declared hidden state
        # can be assigned; everything else is prevented (as in scalar PCSE).
        if attr in type(self)._hidden:
            if isinstance(value, torch.Tensor) and value.is_floating_point() and \
                    value.dtype != self.kiosk.ctx.dtype:
                value = value.to(self.kiosk.ctx.dtype)
            object.__setattr__(self, attr, value)
        elif attr.startswith("_") or type(value) is types.FunctionType:
            HasTraits.__setattr__(self, attr, value)
        elif attr in type(self)._hidden:
            if isinstance(value, torch.Tensor) and value.is_floating_point() and \
                    value.dtype != self.kiosk.ctx.dtype:
                value = value.to(self.kiosk.ctx.dtype)
            object.__setattr__(self, attr, value)
        elif hasattr(self, attr):
            HasTraits.__setattr__(self, attr, value)
        else:
            msg = "Assignment to non-existing attribute '%s' prevented." % attr
            raise AttributeError(msg)

    # ------------------------------------------------------------------ masks / hidden state
    def _get_mask(self):
        return self.kiosk.ctx.mask(self._mask_key)

    def _snapshot_hidden(self):
        d = self.__dict__
        return {k: d.get(k) for k in type(self)._hidden}

    def _apply_hidden_mask(self, mask, old):
        if not old:
            return
        from pcse.base.states_rates import masked_merge
        d = self.__dict__
        for k, o in old.items():
            new = d.get(k)
            if new is o or not isinstance(new, torch.Tensor):
                continue
            d[k] = masked_merge(mask, new, o if isinstance(o, torch.Tensor) else None)

    def _as_tensor(self, v):
        """Python scalars -> (N,) tensors in the batch dtype (bools -> torch.bool)."""
        ctx = self.kiosk.ctx
        if isinstance(v, torch.Tensor):
            return v
        if isinstance(v, bool):
            return ctx.full(v, torch.bool)
        return ctx.full(float(v))

    # ------------------------------------------------------------------ reset
    def reset(self, day, mask):
        """Re-initialise this component and its children for the envs in ``mask``."""
        order = self._reset_order
        if order is None:
            order = ["self"] + [name for name, _ in self._children()]
        for item in order:
            if item == "self":
                self._reset_self(day, mask)
            else:
                child = getattr(self, item)
                if child is not None:
                    child.reset(day, mask)

    def _reset_self(self, day, mask):
        from pcse.base.states_rates import masked_merge
        if hasattr(self, "_init_states"):
            vals = dict(self._init_states(day))
            hidden = {k: vals.pop(k) for k in list(vals) if k in type(self)._hidden}
            if self.states is not None:
                self.states.reset(mask, vals)
            for k, v in hidden.items():
                cur = self.__dict__.get(k)
                v = self._as_tensor(v)
                self.__dict__[k] = masked_merge(mask, v, cur) if isinstance(cur, torch.Tensor) else v
        if self.rates is not None:
            self.rates.reset(mask)

    def _children(self):
        out = []
        for name, attr in self.__dict__["_trait_values"].items():
            if isinstance(attr, SimulationObject):
                out.append((name, attr))
        return out

    # ------------------------------------------------------------------ variables
    def get_variable(self, varname):
        """ Return the value (tensor) of the specified state, rate or hidden variable.
        """
        value = None
        if self.states is not None and varname in self.states._decls:
            value = getattr(self.states, varname)
        elif self.rates is not None and varname in self.rates._decls:
            value = getattr(self.rates, varname)
        elif varname in type(self)._hidden:
            value = self.__dict__.get(varname)
        else:
            for simobj in self.subSimObjects:
                value = simobj.get_variable(varname)
                if value is not None:
                    break
        return value

    def find_decl(self, varname):
        """(owner template, declaration) for a state/rate variable in this subtree."""
        for t in (self.states, self.rates):
            if t is not None and varname in t._decls:
                return t, t._decls[varname]
        for simobj in self.subSimObjects:
            r = simobj.find_decl(varname)
            if r is not None:
                return r
        return None

    def set_variable(self, varname, value, incr):
        """ Sets the value of the specified state or rate variable (see scalar PCSE).
        """
        method_name = "_set_variable_%s" % varname.strip()
        try:
            method_obj = getattr(self, method_name)
            rv = method_obj(value)
            if not isinstance(rv, dict):
                msg = ("Method %s on '%s' should return a dict with the increment of the " +
                       "updated state variables!") % (method_name, self.__class__.__name__)
                raise exc.PCSEError(msg)
            incr.update(rv)
        except AttributeError:  # method is not present: just continue
            pass
        except TypeError:  # method is present but is not callable: error!
            msg = ("Method '%s' on '%s' could not be called by 'set_variable()': " +
                   "check your code!") % (method_name, self.__class__.__name__)
            raise exc.PCSEError(msg)

        for simobj in self.subSimObjects:
            simobj.set_variable(varname, value, incr)

    def _delete(self):
        """ Runs the _delete() methods on the states/rates objects and recurses
        trough the list of subSimObjects.
        """
        if self.states is not None:
            self.states._delete()
            self.states = None
        if self.rates is not None:
            self.rates._delete()
            self.rates = None
        for obj in self.subSimObjects:
            obj._delete()

    @property
    def subSimObjects(self):
        """ Return SimulationObjects embedded within self (in construction order).
        """
        return [o for _, o in self._children()]

    def finalize(self, day, mask=None):
        """ Run the finalize call on sub-simulation objects (for the envs in ``mask``).
        """
        for simobj in self.subSimObjects:
            simobj.finalize(day, mask)

    def touch(self):
        """Re-publish all published state variables of this and sub-SimulationObjects."""
        if self.states is not None:
            self.states.touch()
        for simobj in self.subSimObjects:
            simobj.touch()

    def zerofy(self):
        """Zerofy the value of all rate variables of this and any sub-SimulationObjects.
        """
        if self.rates is not None:
            self.rates.zerofy()
        for simobj in self.subSimObjects:
            simobj.zerofy()

    def detach_(self):
        """Detach states, rates and hidden tensors from the autograd graph."""
        for t in (self.states, self.rates):
            if t is not None:
                t.detach_()
        d = self.__dict__
        for k in type(self)._hidden:
            v = d.get(k)
            if isinstance(v, torch.Tensor):
                d[k] = v.detach()
        for simobj in self.subSimObjects:
            simobj.detach_()


class AncillaryObject(HasTraits, DispatcherObject):
    """Base class for PCSE ancillary objects.

    Ancillary objects do not carry out simulation, but often are useful for
    wrapper objects. Still to have some aspects in common with SimulationObjects
    such as the existence of self.logger and self.kiosk, the locked
    behaviour requiring you to define the class attributes and the possibility
    to send/receive signals.
    """

    # Placeholders for logger, variable kiosk and parameters
    kiosk = Instance(VariableKiosk)
    params = Instance(ParamTemplate)

    def __init__(self, kiosk, *args, **kwargs):
        HasTraits.__init__(self, *args, **kwargs)

        # Check that kiosk variable is specified and assign to self
        if not isinstance(kiosk, VariableKiosk):
            this = "%s.%s" % (self.__class__.__module__, self.__class__.__name__)
            msg = "%s should be instantiated with the VariableKiosk " \
                  "as second argument!"
            raise RuntimeError(msg % this)

        self.kiosk = kiosk
        self.initialize(kiosk, *args, **kwargs)
        self.logger.debug("Component successfully initialized!")

    @property
    def logger(self):
        loggername = "%s.%s" % (self.__class__.__module__,
                                self.__class__.__name__)
        return logging.getLogger(loggername)

    def __setattr__(self, attr, value):
        if attr.startswith("_"):
            HasTraits.__setattr__(self, attr, value)
        elif hasattr(self, attr):
            HasTraits.__setattr__(self, attr, value)
        else:
            msg = "Assignment to non-existing attribute '%s' prevented." % attr
            raise AttributeError(msg)
