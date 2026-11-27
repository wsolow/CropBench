# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
# Batched/tensor version for CropBench (2026): every variable is a torch tensor of shape (N,)
# or (N, ...). Declarations keep the original syntax (``DVS = Float(-99.)``).
import logging

import torch

from pcse import exceptions as exc
from pcse.batch.traits import collect_decls, coerce, zero_value, decode
from pcse.base.variablekiosk import VariableKiosk


class ParamTemplate(object):
    """Template for storing parameter values as per-env tensors.

    ``parvalues`` must be a ``BatchParameterProvider`` (see pcse.base.parameter_providers).
    Parameter tensors may carry gradients (overrides set by the user).
    """

    def __init__(self, parvalues):
        decls = collect_decls(type(self))
        object.__setattr__(self, "_decls", decls)
        for parname, decl in decls.items():
            if parname not in parvalues:
                msg = "Value for parameter %s missing." % parname
                raise exc.ParameterError(msg)
            object.__setattr__(self, parname, parvalues.batch_value(parname, decl))

    def __setattr__(self, attr, value):
        if attr.startswith("_") or attr in self._decls:
            object.__setattr__(self, attr, value)
        else:
            msg = "Assignment to non-existing attribute '%s' prevented." % attr
            raise AttributeError(msg)

    def trait_names(self):
        return list(self._decls)


def check_publish(publish):
    """ Convert the list of published variables to a set with unique elements.
    """
    if publish is None:
        publish = []
    elif isinstance(publish, str):
        publish = [publish]
    elif isinstance(publish, (list, tuple)):
        pass
    else:
        msg = "The publish keyword should specify a string or a list of strings"
        raise RuntimeError(msg)
    return set(publish)


def _bmask(mask, t):
    """Reshape an (N,) mask to broadcast against t (N, ...)."""
    if t.ndim <= 1:
        return mask
    return mask.reshape(mask.shape[0], *([1] * (t.ndim - 1)))


def masked_merge(mask, new, old):
    """where(mask, new, old) for tensors of any trailing shape; None-safe."""
    if new is old:
        return new
    if new is None:
        return old
    if old is None:
        if new.is_floating_point():
            old = torch.full_like(new, float("nan"))
        else:
            old = torch.zeros_like(new)
    if old.shape != new.shape:
        old = old.expand_as(new) if old.ndim == new.ndim else old
        if old.shape != new.shape:  # e.g. buffer grew: take new where active
            return new
    return torch.where(_bmask(mask, new), new, old)


class StatesRatesCommon(object):
    _vartype = None

    def __init__(self, kiosk=None, publish=None):
        if not isinstance(kiosk, VariableKiosk):
            msg = ("Variable Kiosk must be provided when instantiating rate " +
                   "or state variables.")
            raise RuntimeError(msg)
        d = self.__dict__
        d["_kiosk"] = kiosk
        d["_ctx"] = kiosk.ctx
        d["_decls"] = collect_decls(type(self))
        publish = check_publish(publish)
        unknown = publish - set(d["_decls"])
        if unknown:
            msg = ("Unknown variable(s) specified with the publish " +
                   "keyword: %s") % unknown
            raise exc.PCSEError(msg)
        d["_published"] = publish
        for attr in d["_decls"]:
            kiosk.register_variable(id(self), attr, type=self._vartype, publish=attr in publish)

    # ------------------------------------------------------------------ attribute access
    def __setattr__(self, name, value):
        d = self.__dict__
        decl = d["_decls"].get(name)
        if decl is not None:
            v = coerce(decl, value, d["_ctx"])
            d[name] = v
            if name in d["_published"]:
                d["_kiosk"].set_variable(id(self), name, v)
        else:
            d[name] = value

    @property
    def _valid_vars(self):
        return set(self._decls)

    def trait_names(self):
        return list(self._decls)

    # ------------------------------------------------------------------ batch helpers
    def snapshot(self):
        d = self.__dict__
        return {k: d.get(k) for k in d["_decls"]}

    def _publish_all(self):
        d = self.__dict__
        for name in d["_published"]:
            if name in d:
                d["_kiosk"].set_variable(id(self), name, d[name])

    def decode(self, name, i):
        return decode(self._decls[name], self.__dict__.get(name), i)

    def detach_(self):
        """Detach all tensors from the autograd graph (truncated BPTT)."""
        d = self.__dict__
        for k in d["_decls"]:
            v = d.get(k)
            if isinstance(v, torch.Tensor):
                d[k] = v.detach()
        self._publish_all()

    def unlock(self):
        pass

    def lock(self):
        pass

    def _delete(self):
        for attr in self._decls:
            self._kiosk.deregister_variable(id(self), attr)

    @property
    def logger(self):
        loggername = "%s.%s" % (self.__class__.__module__,
                                self.__class__.__name__)
        return logging.getLogger(loggername)


class StatesTemplate(StatesRatesCommon):
    """Takes care of assigning initial values to state variables, registering
    variables in the kiosk and publishing assignments to published variables.

    Initial values are given as keywords; Python scalars are broadcast to (N,).
    """
    _vartype = "S"

    def __init__(self, kiosk=None, publish=None, **kwargs):
        StatesRatesCommon.__init__(self, kiosk, publish)
        for attr in self._decls:
            if attr in kwargs:
                setattr(self, attr, kwargs.pop(attr))
            else:
                msg = "Initial value for state %s missing." % attr
                raise exc.PCSEError(msg)
        if len(kwargs) > 0:
            msg = ("Initial value given for unknown state variable(s): " +
                   "%s") % kwargs.keys()
            self.logger.warning(msg)

    def touch(self):
        """Re-publish every published state in the kiosk."""
        self._publish_all()

    def apply_mask(self, mask, old):
        """Keep ``old`` values where ``mask`` is False."""
        d = self.__dict__
        for name, decl in d["_decls"].items():
            if decl.kind == "object":
                continue
            new = d.get(name)
            o = old.get(name)
            if new is o:
                continue
            setattr(self, name, masked_merge(mask, new, o))

    def reset(self, mask, values):
        """Set states to ``values`` (dict) where ``mask`` is True."""
        d = self.__dict__
        ctx = d["_ctx"]
        for name, v in values.items():
            decl = d["_decls"].get(name)
            if decl is None:
                continue
            if decl.kind == "object":
                setattr(self, name, v)
                continue
            new = coerce(decl, v, ctx)
            setattr(self, name, masked_merge(mask, new, d.get(name)))


class RatesTemplate(StatesRatesCommon):
    """Rate variables; Float/Int/Bool rates start at zero and are zeroed by ``zerofy()``.
    Tensor-valued rates keep their value (like array rates in scalar PCSE) and start as None.
    """
    _vartype = "R"

    def __init__(self, kiosk=None, publish=None):
        StatesRatesCommon.__init__(self, kiosk, publish)
        self.__dict__["_zeros"] = {}   # name -> zero tensor set by zerofy (identity marks "untouched")
        for name, decl in self._decls.items():
            self.__dict__[name] = zero_value(decl, self._ctx)
        self.zerofy()

    def zerofy(self):
        d = self.__dict__
        ctx = d["_ctx"]
        for name, decl in d["_decls"].items():
            if decl.kind in ("float", "int", "bool"):
                z = zero_value(decl, ctx)
                d[name] = z
                d["_zeros"][name] = z
                if name in d["_published"]:
                    d["_kiosk"].set_variable(id(self), name, z)

    def apply_mask(self, mask, old):
        """Inactive envs: Float/Int/Bool rates are 0 (as if zerofied and not computed),
        tensor rates keep their previous value."""
        d = self.__dict__
        ctx = d["_ctx"]
        zeros = d["_zeros"]
        for name, decl in d["_decls"].items():
            new = d.get(name)
            if decl.kind in ("float", "int", "bool"):
                if new is zeros.get(name):      # untouched since zerofy: still zero everywhere
                    continue
                z = zero_value(decl, ctx)
                setattr(self, name, torch.where(mask, new, z))
            elif decl.kind == "tensor":
                o = old.get(name)
                if new is o:
                    continue
                setattr(self, name, masked_merge(mask, new, o))

    def reset(self, mask):
        """Fresh rates (zero / None->NaN for tensor rates) where ``mask`` is True."""
        d = self.__dict__
        ctx = d["_ctx"]
        for name, decl in d["_decls"].items():
            v = d.get(name)
            if decl.kind in ("float", "int", "bool"):
                setattr(self, name, torch.where(mask, zero_value(decl, ctx), v))
            elif decl.kind == "tensor" and v is not None:
                fill = torch.full_like(v, float("nan")) if v.is_floating_point() else torch.zeros_like(v)
                setattr(self, name, torch.where(_bmask(mask, v), fill, v))
