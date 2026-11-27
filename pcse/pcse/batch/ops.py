"""Batch-safe replacements for the scalar math used in PCSE modules.

All functions accept Python numbers or tensors (broadcasting). They reproduce the exact branch
semantics of the scalar originals (ties, strict vs. non-strict comparisons), so gradients follow
the branch the scalar code would take (exact-only policy, plan §1).
"""
from __future__ import annotations

import math

import torch

Tensor = torch.Tensor

# dtype used when an op has only Python-number operands (set by the Engine to the batch dtype)
_DTYPE = [torch.float64]


def set_dtype(dtype):
    _DTYPE[0] = dtype


def _is_t(*xs):
    return any(isinstance(x, Tensor) for x in xs)


# 0-d device constants for Python-number operands, created once per (value, dtype, device).
# A Python scalar passed to torch.where is materialised on the device on every call (a fill kernel);
# a cached constant costs nothing (measured: 20 us -> 10 us per where on CUDA at N = 6).
_CONST = {}


def const(v, like):
    """Cached 0-d tensor with value ``v`` and the dtype/device of ``like`` (bool ``like`` ->
    the batch float dtype)."""
    if isinstance(v, bool):
        dt = torch.bool
    elif like.is_floating_point():
        dt = like.dtype
    elif isinstance(v, int) and like.dtype != torch.bool:
        dt = like.dtype
    else:
        dt = _DTYPE[0]
    key = (v, type(v), dt, like.device)
    c = _CONST.get(key)
    if c is None:
        c = _CONST[key] = torch.full((), v, dtype=dt, device=like.device)   # device fill, no host copy
    return c


def as_t(x, ref):
    """Tensor version of x (shape/dtype/device of ref), created on the device (no host copy)."""
    if isinstance(x, Tensor):
        return x
    dt = ref.dtype if ref.is_floating_point() else _DTYPE[0]
    return torch.full_like(ref, x, dtype=dt)


def where(cond, a, b):
    """torch.where accepting Python numbers for a/b (as cached device constants) and Python
    bools for cond."""
    if not isinstance(cond, Tensor):
        return a if cond else b
    if not isinstance(a, Tensor):
        a = const(a, b if isinstance(b, Tensor) else cond)
    if not isinstance(b, Tensor):
        b = const(b, a)
    return torch.where(cond, a, b)


def limit(vmin, vmax, v):
    """Scalar ``limit``: vmin if v < vmin, v if v < vmax, else vmax."""
    if not isinstance(v, Tensor) and not _is_t(vmin, vmax):
        if vmin > vmax:
            raise RuntimeError("Min value (%f) larger than max (%f)" % (vmin, vmax))
        return vmin if v < vmin else (v if v < vmax else vmax)
    return where(v < vmin, vmin, where(v < vmax, v, vmax))


def tmin(*xs):
    """Builtin ``min`` semantics (first minimal element wins on ties)."""
    out = xs[0]
    for x in xs[1:]:
        if isinstance(out, Tensor) or isinstance(x, Tensor):
            out = where(x < out, x, out)
        else:
            out = x if x < out else out
    return out


def tmax(*xs):
    """Builtin ``max`` semantics (first maximal element wins on ties)."""
    out = xs[0]
    for x in xs[1:]:
        if isinstance(out, Tensor) or isinstance(x, Tensor):
            out = where(x > out, x, out)
        else:
            out = x if x > out else out
    return out


def safe_div(a, b, fill=0.0):
    """a / b where b != 0, else ``fill``; the gradient stays finite where b == 0."""
    if not isinstance(b, Tensor):
        if not isinstance(a, Tensor):
            return fill if b == 0 else a / b
        return torch.full_like(a, fill) if b == 0 else a / b
    bz = b == 0
    return where(bz, fill, a / where(bz, 1.0, b))


def _f(tfun, mfun):
    def fn(x):
        if isinstance(x, Tensor):
            return tfun(x)
        return mfun(x)
    fn.__name__ = mfun.__name__
    return fn


exp = _f(torch.exp, math.exp)
sqrt = _f(torch.sqrt, math.sqrt)
cos = _f(torch.cos, math.cos)
sin = _f(torch.sin, math.sin)
asin = _f(torch.asin, math.asin)
log = _f(torch.log, math.log)
log10 = _f(torch.log10, math.log10)


def safe_sqrt(x):
    """sqrt with a finite gradient at 0 (and 0 for negative inputs)."""
    if not isinstance(x, Tensor):
        return math.sqrt(x) if x > 0 else 0.0
    pos = x > 0
    return where(pos, torch.sqrt(where(pos, x, 1.0)), 0.0)


def pow10(x):
    if isinstance(x, Tensor):
        return torch.pow(10.0, x)
    return 10.0 ** x


def tsum(xs):
    """Sequential (left fold) sum, matching Python's builtin ``sum`` rounding."""
    out = 0.0
    for x in xs:
        out = out + x
    return out


def seq_sum(t, dim=-1, mask=None):
    """Sum along ``dim`` in index order (0 first): a plain sequential fold.

    Implemented with ``cumsum`` (sequential on CPU, a parallel scan on CUDA). Used for sums that
    feed discrete decisions in scalar PCSE (leaf class removal), to stay as close as possible to
    the scalar rounding. (Python >= 3.12 ``sum()`` over floats is compensated, so bitwise equality
    with the scalar code is not guaranteed; differences are at the 1e-16 level.) ``mask`` excludes
    padded entries (adding 0.0 does not change a sum).
    """
    if mask is not None:
        t = torch.where(mask, t, const(0., t))
    return torch.cumsum(t, dim=dim).select(dim, -1)
