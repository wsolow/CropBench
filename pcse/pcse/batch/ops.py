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


def _ref(*xs):
    for x in xs:
        if isinstance(x, Tensor):
            return x
    return None


def as_t(x, ref):
    if isinstance(x, Tensor):
        return x
    return torch.as_tensor(x, dtype=ref.dtype if ref.is_floating_point() else _DTYPE[0],
                           device=ref.device)


def where(cond, a, b):
    """torch.where that accepts Python numbers for a/b and Python bools for cond."""
    if not isinstance(cond, Tensor):
        return a if cond else b
    ref = _ref(a, b)
    if ref is None:
        dt = _DTYPE[0]
        return torch.where(cond, torch.as_tensor(a, dtype=dt, device=cond.device),
                           torch.as_tensor(b, dtype=dt, device=cond.device))
    return torch.where(cond, as_t(a, ref), as_t(b, ref))


def limit(vmin, vmax, v):
    """Scalar ``limit``: vmin if v < vmin, v if v < vmax, else vmax."""
    if not _is_t(vmin, vmax, v):
        if vmin > vmax:
            raise RuntimeError("Min value (%f) larger than max (%f)" % (vmin, vmax))
        return vmin if v < vmin else (v if v < vmax else vmax)
    return where(v < vmin, vmin, where(v < vmax, v, vmax))


def tmin(*xs):
    """Builtin ``min`` semantics (first minimal element wins on ties)."""
    out = xs[0]
    for x in xs[1:]:
        if _is_t(out, x):
            out = where(x < out, x, out)
        else:
            out = x if x < out else out
    return out


def tmax(*xs):
    """Builtin ``max`` semantics (first maximal element wins on ties)."""
    out = xs[0]
    for x in xs[1:]:
        if _is_t(out, x):
            out = where(x > out, x, out)
        else:
            out = x if x > out else out
    return out


def safe_div(a, b, fill=0.0):
    """a / b where b != 0, else ``fill``; the gradient stays finite where b == 0."""
    if not _is_t(a, b):
        return fill if b == 0 else a / b
    bz = (b == 0) if isinstance(b, Tensor) else torch.as_tensor(b == 0)
    bs = where(bz, 1.0, b)
    return where(bz, fill, a / bs)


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
        t = torch.where(mask, t, torch.zeros((), dtype=t.dtype, device=t.device))
    return torch.cumsum(t, dim=dim).select(dim, -1)
