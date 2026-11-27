"""Differentiable, batched AFGEN interpolation tables (plan §3.10).

``BatchAfgen`` holds one table per environment (or per environment and soil layer): tensors
``x`` and ``y`` of shape (*B, K), padded to a common length K by repeating the last valid point,
plus ``n_valid`` (*B,). Evaluation reproduces ``pcse.util.Afgen`` exactly:

* below the first x: the first y; at or above the last valid x: the last y;
* inside: segment i = bisect_left(x, q) - 1, value ``y[i] + slope[i] * (q - x[i])`` with
  ``slope = (y[i+1] - y[i]) / (x[i+1] - x[i])``.

The slope is computed on the fly from the tensors, so gradients flow to the y values, to the
x knots and to the query q. Segment indices are discrete (no gradient), matching the
exact-only policy.
"""
from __future__ import annotations

import torch


def check_x_ascending(tbl_xy):
    """Same logic as ``pcse.util.Afgen._check_x_ascending`` (incl. trailing (0,0) truncation)."""
    x_list = list(tbl_xy[0::2])
    y_list = list(tbl_xy[1::2])
    n = len(x_list)
    rng = list(range(1, n))
    x_asc = [True if (x_list[i] > x_list[i - 1]) else False for i in rng]
    sum_break = sum([1 if (x0 ^ x1) else 0 for x0, x1 in zip(x_asc, x_asc[1:])])
    if sum_break == 0:
        x, y = x_list, y_list
    elif sum_break == 1:
        x, y = [x_list[0]], [y_list[0]]
        for i, p in zip(rng, x_asc):
            if p is True:
                x.append(x_list[i])
                y.append(y_list[i])
    else:
        raise ValueError("X values for AFGEN input list not strictly ascending: %s" % x_list)
    return [float(v) for v in x], [float(v) for v in y]


def _shape_of(tables):
    """Leading shape of a nested list of flat tables."""
    shape = []
    t = tables
    while isinstance(t, (list, tuple)) and t and isinstance(t[0], (list, tuple)):
        shape.append(len(t))
        t = t[0]
    return shape


def _flatten(tables, depth):
    if depth == 0:
        return [tables]
    out = []
    for t in tables:
        out.extend(_flatten(t, depth - 1))
    return out


class BatchAfgen:
    def __init__(self, x, y, n_valid):
        self.x = x
        self.y = y
        self.n_valid = n_valid
        K = x.shape[-1]
        idx = torch.arange(K, device=x.device)
        self._valid = idx < n_valid.unsqueeze(-1)
        self._x_search = torch.where(self._valid, x.detach(),
                                     torch.full((), float("inf"), dtype=x.dtype, device=x.device)).contiguous()
        self._last = (n_valid - 1).clamp(min=0).unsqueeze(-1)
        # precomputed per table (same arithmetic as the per-call formulas of pcse.util.Afgen):
        # segment slopes, first/last points, and a stacked (x, y, slope) table for one gather
        if K > 1:
            dx = x[..., 1:] - x[..., :-1]
            dy = y[..., 1:] - y[..., :-1]
            zero = dx == 0
            slope = torch.where(zero, torch.zeros_like(dx), dy / torch.where(zero, torch.ones_like(dx), dx))
            slope = torch.cat([slope, torch.zeros_like(slope[..., :1])], dim=-1)
        else:
            slope = torch.zeros_like(x)
        self._seg = torch.stack([x, y, slope], dim=-1).contiguous()          # (*B, K, 3)
        self._imax = (self._last - 1).clamp(min=0)
        self._imin = torch.zeros((), dtype=self._imax.dtype, device=x.device)
        self._x_first, self._y_first = x[..., 0], y[..., 0]
        self._x_last = torch.gather(x, -1, self._last).squeeze(-1)
        self._y_last = torch.gather(y, -1, self._last).squeeze(-1)
        self._memo_q = self._memo_v = None

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_tables(cls, tables, dtype=torch.float64, device="cpu", requires_grad=False):
        """``tables``: nested lists ending in flat [x0, y0, x1, y1, ...] tables, e.g. N tables
        (shape (N, K)) or N x L tables (shape (N, L, K))."""
        lead = _shape_of(tables)
        flat = _flatten(tables, len(lead))
        xs, ys = zip(*[check_x_ascending(t) for t in flat])
        K = max(len(x) for x in xs)
        X = [x + [x[-1]] * (K - len(x)) for x in xs]
        Y = [y + [y[-1]] * (K - len(y)) for y in ys]
        x = torch.tensor(X, dtype=dtype, device=device).reshape(*lead, K)
        y = torch.tensor(Y, dtype=dtype, device=device).reshape(*lead, K)
        n = torch.tensor([len(v) for v in xs], dtype=torch.int64, device=device).reshape(lead)
        if requires_grad:
            y.requires_grad_(True)
        return cls(x, y, n)

    @classmethod
    def from_tensor(cls, flat=None, x=None, y=None):
        """Build from a flat (*B, 2K) tensor in PCSE layout, or from x and y tensors (*B, K).

        All K points are taken as valid (no trailing-zero truncation); the x values must be
        strictly ascending. Gradients flow to the given tensors."""
        if flat is not None:
            x, y = flat[..., 0::2], flat[..., 1::2]
        n = torch.full(x.shape[:-1], x.shape[-1], dtype=torch.int64, device=x.device)
        return cls(x, y, n)

    # ------------------------------------------------------------------ evaluation
    def __call__(self, q):
        """Value at q (tensor of shape ``*B`` or broadcastable, or a number); ~11 kernels."""
        if q is self._memo_q:          # same argument object (e.g. a parameter): cached result
            return self._memo_v
        x_first = self._x_first
        lead = x_first.shape
        q_in = q
        if not isinstance(q, torch.Tensor):
            q = torch.full(lead, float(q), dtype=x_first.dtype, device=x_first.device)
        elif q.shape != lead:
            q = q.expand(lead)
        # below the first knot: evaluate at the first knot (= y_first exactly, zero gradient in q)
        qc = torch.where(q <= x_first, x_first, q)
        j = torch.searchsorted(self._x_search, qc.detach().unsqueeze(-1), right=False)
        i = torch.clamp(j - 1, min=self._imin, max=self._imax)
        x0, y0, slope = torch.gather(self._seg, -2, i.unsqueeze(-1).expand(*lead, 1, 3)).squeeze(-2).unbind(-1)
        v = y0 + slope * (qc - x0)
        out = torch.where(q >= self._x_last, self._y_last, v)
        if isinstance(q_in, torch.Tensor):
            self._memo_q, self._memo_v = q_in, out
        return out

    def inverted(self):
        """Table with x and y swapped and reversed (``SoilLayer._invert_pF``)."""
        K = self.x.shape[-1]
        idx = torch.arange(K, device=self.x.device)
        # reverse the valid part of each table: position k <- last - k
        src = (self._last - idx).clamp(min=0)
        src = torch.where(self._valid, src, self._last.expand_as(src))
        nx = torch.gather(self.y, -1, src)
        ny = torch.gather(self.x, -1, src)
        return BatchAfgen(nx, ny, self.n_valid)

    def to(self, dtype=None, device=None):
        return BatchAfgen(self.x.to(dtype=dtype or self.x.dtype, device=device or self.x.device),
                          self.y.to(dtype=dtype or self.y.dtype, device=device or self.y.device),
                          self.n_valid.to(device or self.x.device))

    def __repr__(self):
        return f"BatchAfgen(shape={tuple(self.x.shape)})"
