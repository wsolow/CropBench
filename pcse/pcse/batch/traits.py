"""Declaration types for batched parameters, states and rates.

They keep the familiar PCSE declaration syntax (``DVS = Float(-99.)``) but carry no traitlets
machinery: values are torch tensors of shape (N,) or (N, ...).

Storage per kind:

========  =====================================  ==========================================
kind      storage                                 notes
========  =====================================  ==========================================
float     ctx.dtype, (N,)                         ``None`` becomes NaN
int       ctx.dtype, (N,)                         integer valued counters (DSOS, IDWST, ...)
bool      torch.bool, (N,)
date      torch.int64, (N,)                       proleptic ordinal, -1 = None
enum      torch.int64, (N,)                       index into ``values``, -1 = None
tensor    ctx.dtype, (N, ...)                     buffers, layer profiles; may be ``None``
object    any                                     e.g. namedtuple of tensors
========  =====================================  ==========================================
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
import torch


class Decl:
    kind = "float"

    def __init__(self, default=None, *args, **kwargs):
        self.default = default
        self.values = None

    def __repr__(self):
        return f"{type(self).__name__}({self.default!r})"


class Float(Decl):
    kind = "float"


class Int(Decl):
    kind = "int"


class Bool(Decl):
    kind = "bool"


class Date(Decl):
    kind = "date"


class Enum(Decl):
    kind = "enum"

    def __init__(self, values, default=None, **kwargs):
        super().__init__(default)
        self.values = list(values)


class Tensor(Decl):
    """A per-env tensor of shape (N, ...). Not reset by zerofy (like PCSE array rates)."""
    kind = "tensor"


class Object(Decl):
    kind = "object"


def Instance(klass=None, *args, **kwargs):
    """Compatibility shim for ``Instance(date)``, ``Instance(np.ndarray)`` declarations."""
    if klass is dt.date:
        return Date()
    if klass in (np.ndarray, list) or getattr(klass, "__name__", "") == "array":
        return Tensor()
    return Object()


def Unicode(*args, values=None, **kwargs):
    if values is None:
        return Object()
    return Enum(values)


# ----------------------------------------------------------------------------- coercion
def coerce(decl, value, ctx):
    """Convert ``value`` to the storage representation of ``decl``."""
    k = decl.kind
    n, dev = ctx.n, ctx.device
    if k in ("float", "int"):
        if value is None:
            return torch.full((n,), math.nan, dtype=ctx.dtype, device=dev)
        if isinstance(value, torch.Tensor):
            t = value
            if t.dtype != ctx.dtype:
                t = t.to(ctx.dtype)
            if t.device != dev:
                t = t.to(dev)
            if t.ndim == 0:
                t = t.expand(n)
            return t
        if isinstance(value, np.ndarray):
            return coerce(decl, torch.as_tensor(value), ctx)
        return torch.full((n,), float(value), dtype=ctx.dtype, device=dev)
    if k == "bool":
        if isinstance(value, torch.Tensor):
            t = value if (value.dtype == torch.bool and value.device == dev) else value.to(device=dev, dtype=torch.bool)
            return t.expand(n) if t.ndim == 0 else t
        return torch.full((n,), bool(value), dtype=torch.bool, device=dev)
    if k == "date":
        if isinstance(value, torch.Tensor):
            t = value if (value.dtype == torch.int64 and value.device == dev) else value.to(device=dev, dtype=torch.int64)
            return t.expand(n) if t.ndim == 0 else t
        o = -1 if value is None else value.toordinal()
        return torch.full((n,), o, dtype=torch.int64, device=dev)
    if k == "enum":
        if isinstance(value, torch.Tensor):
            t = value if (value.dtype == torch.int64 and value.device == dev) else value.to(device=dev, dtype=torch.int64)
            return t.expand(n) if t.ndim == 0 else t
        if value is None:
            idx = -1
        elif isinstance(value, str):
            idx = decl.values.index(value)
        else:
            idx = int(value)
        return torch.full((n,), idx, dtype=torch.int64, device=dev)
    if k == "tensor":
        if value is None:
            return None
        t = torch.as_tensor(value)
        if t.is_floating_point() and t.dtype != ctx.dtype:
            t = t.to(ctx.dtype)
        if t.device != dev:
            t = t.to(dev)
        return t
    return value


_ZEROS = {}


def zero_value(decl, ctx, like=None):
    """Shared all-zero (N,) tensor of the declaration's kind (created once per context; never
    modified in place, so it can be shared by every rate)."""
    k = decl.kind
    if k in ("float", "int", "bool"):
        dt = torch.bool if k == "bool" else ctx.dtype
        key = (ctx.n, dt, ctx.device)
        z = _ZEROS.get(key)
        if z is None:
            z = _ZEROS[key] = torch.zeros(ctx.n, dtype=dt, device=ctx.device)
        return z
    return None


# ----------------------------------------------------------------------------- decoding
def decode(decl, value, i):
    """Value of env ``i`` as plain Python data (for traces and outputs)."""
    k = decl.kind
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        value = value.detach()
    if k == "float":
        return float(value[i])
    if k == "int":
        v = float(value[i])
        return None if math.isnan(v) else int(round(v))
    if k == "bool":
        return bool(value[i])
    if k == "date":
        o = int(value[i])
        return None if o < 0 else dt.date.fromordinal(o).isoformat()
    if k == "enum":
        o = int(value[i])
        return None if o < 0 else decl.values[o]
    if k == "tensor":
        v = value[i]
        if v.is_floating_point() and bool(torch.isnan(v).all()):
            return None   # never computed (scalar PCSE: None)
        return v.detach().cpu().double().tolist()
    return value


class Afgen(Decl):
    """An AFGEN table parameter (becomes a ``BatchAfgen``)."""
    kind = "afgen"


def from_traitlet(tr_obj):
    """Map a (pcse) traitlets declaration to a batch declaration (for unconverted syntax)."""
    import traitlets_pcse as tr
    name = type(tr_obj).__name__
    if name == "AfgenTrait":
        return Afgen()
    if isinstance(tr_obj, tr.Bool):
        return Bool(tr_obj.default_value)
    if isinstance(tr_obj, tr.Int):
        return Int(tr_obj.default_value)
    if isinstance(tr_obj, tr.Float):
        return Float(tr_obj.default_value)
    if isinstance(tr_obj, tr.Enum):
        return Enum(tr_obj.values, tr_obj.default_value)
    if isinstance(tr_obj, tr.Instance):
        return Instance(tr_obj.klass)
    if isinstance(tr_obj, tr.List):
        return Tensor()
    return Object()


def collect_decls(cls):
    """Declared variables of a template class (batch Decl or traitlets), MRO-merged."""
    import traitlets_pcse as tr
    out = {}
    for klass in reversed(cls.__mro__):
        for name, v in vars(klass).items():
            if name.startswith("_") or name.startswith("trait"):
                continue
            if isinstance(v, Decl):
                out[name] = v
            elif isinstance(v, tr.TraitType):
                out[name] = from_traitlet(v)
    return out
