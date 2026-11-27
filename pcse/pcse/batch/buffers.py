"""Preallocated device buffers for the daily output and for management actions.

Both are written in place every step, so a simulated day creates no Python records and no new
output tensors, and both work unchanged inside a captured CUDA graph.
"""

from __future__ import annotations

import torch


class DailyOutputs:
    """Daily OUTPUT_VARS in buffers of shape (T, V, N, *trailing) per (dtype, trailing shape)
    group, plus the per-env date (T, N) and the env/crop activity flags (T, 2, N).

    ``write`` appends one row at the device row counter (``index_copy_``), ``n`` counts rows on the
    host. Values are detached (the output is a record, not part of the autograd graph). Capacity
    doubles when full (``grown`` tells a CUDA-graph engine to re-capture).
    """

    def __init__(self, engine, names, capacity=400):
        self.ctx = ctx = engine.ctx
        self.names = list(dict.fromkeys(names))
        self.n = 0
        self.cap = max(int(capacity), 8)
        self.grown = False
        self.row = torch.zeros(1, dtype=torch.int64, device=ctx.device)
        self.ords = torch.full((self.cap, ctx.n), -1, dtype=torch.int64, device=ctx.device)
        self.flags = torch.zeros((self.cap, 2, ctx.n), dtype=torch.bool, device=ctx.device)
        self.spec = {}  # name -> (group, template, decl)
        self.groups = {}  # key -> [names, buffer, nan_fill]
        self.where = {}  # name -> (key, index in group)
        self.late = []  # names whose value does not exist yet (shape unknown)
        for name in self.names:
            r = engine._lookup(name)
            if r is None:
                continue
            group, tmpl, decl = r
            self.spec[name] = (group, tmpl, decl)
            self._place(name)

    def _value(self, name):
        _, tmpl, _ = self.spec[name]
        return tmpl.__dict__.get(name)

    def _place(self, name):
        v = self._value(name)
        if not isinstance(v, torch.Tensor):
            self.late.append(name)
            return
        key = (v.dtype, tuple(v.shape[1:]))
        g = self.groups.get(key)
        if g is None:
            fill = torch.full(v.shape, float("nan") if v.is_floating_point() else 0, dtype=v.dtype, device=v.device)
            g = self.groups[key] = [[], None, fill]
        g[0].append(name)
        self.where[name] = (key, len(g[0]) - 1)
        g[1] = torch.zeros((self.cap, len(g[0])) + tuple(v.shape), dtype=v.dtype, device=v.device)
        if self.n:
            raise RuntimeError(f"output variable {name} appeared after output was recorded")

    def _grow(self):
        self.cap *= 2
        pad = lambda b: torch.cat([b, torch.zeros_like(b)], dim=0)
        self.ords = torch.cat([self.ords, torch.full_like(self.ords, -1)], dim=0)
        self.flags = pad(self.flags)
        for g in self.groups.values():
            g[1] = pad(g[1])
        self.grown = True

    def write(self, day, env, crop):
        if self.late:
            names, self.late = self.late, []
            for name in names:
                self._place(name)
        if self.n >= self.cap:
            self._grow()
        row = self.row
        for names, buf, fill in self.groups.values():
            vals = [self._value(nm) for nm in names]
            vals = torch.stack([fill if v is None else v.detach() for v in vals])
            buf.index_copy_(0, row, vals.unsqueeze(0))
        self.ords.index_copy_(0, row, day.ord.unsqueeze(0))
        self.flags.index_copy_(0, row, torch.stack([env, crop]).unsqueeze(0))
        row.add_(1)
        self.n += 1

    def column(self, name, rows=None):
        """(rows, N, ...) tensor of one variable (device), or None."""
        w = self.where.get(name)
        if w is None:
            return None
        _, buf, _ = self.groups[w[0]]
        rows = slice(0, self.n) if rows is None else rows
        return buf[rows, w[1]]

    def host(self):
        """Everything recorded so far, on the host: (ords, flags, {name: array})."""
        n = self.n
        cols = {name: self.column(name).detach().cpu() for name in self.where}
        return self.ords[:n].cpu().numpy(), self.flags[:n].cpu().numpy(), cols


class ActionBuffers:
    """Management actions queued for the next step.

    CUDA graph mode (``static``): fixed per-signal payload buffers ((N,) each) plus a mask; ``set``
    copies an action into them and the captured step sends every registered signal with its mask
    and clears the mask. Eager mode: the given tensors are dispatched directly (they may require
    gradients, and autograd may save them, so they are not copied into reused buffers).
    """

    def __init__(self, ctx):
        self.ctx = ctx
        self.sigs = {}  # signal -> (mask, {key: buffer})
        self.pending = set()
        self.direct = []
        self.new_signal = False
        self.static = False  # CUDA graph mode: everything goes through the buffers

    def register(self, signal, payload):
        """Buffers for the keys of ``payload`` (a dict of values, or an iterable of keys). A buffer
        is float (ctx.dtype) unless the value is an integer/bool tensor (e.g. finish_type)."""
        ctx = self.ctx
        if not isinstance(payload, dict):
            payload = dict.fromkeys(payload)

        def buf(v):
            dt = v.dtype if isinstance(v, torch.Tensor) and not v.is_floating_point() else ctx.dtype
            return torch.zeros(ctx.n, dtype=dt, device=ctx.device)

        if signal in self.sigs:
            _, bufs = self.sigs[signal]
            for k, v in payload.items():
                if k not in bufs:
                    bufs[k] = buf(v)
                    self.new_signal = True
            return
        self.sigs[signal] = (
            torch.zeros(ctx.n, dtype=torch.bool, device=ctx.device),
            {k: buf(v) for k, v in payload.items()},
        )
        self.new_signal = True

    def set(self, signal, payload):
        payload = dict(payload)
        mask = payload.pop("mask", None)
        if self.static:
            if signal in self.pending:
                raise RuntimeError(f"CUDA graph mode: one action per signal and step ({signal})")
        else:
            # eager mode: dispatch the given tensors directly (autograd may save them, so they must
            # not be overwritten in place later)
            if mask is not None:
                payload["mask"] = mask
            self.direct.append((signal, payload))
            return
        self.register(signal, payload)
        m, bufs = self.sigs[signal]
        if mask is None:
            m.fill_(True)
        else:
            m.copy_(torch.as_tensor(mask, device=m.device).expand_as(m))
        for k, v in payload.items():
            b = bufs[k]
            if isinstance(v, torch.Tensor):
                b.copy_(v.detach().expand_as(b))
            else:
                b.fill_(float(v))
        self.pending.add(signal)

    def dispatch(self, send, static=False):
        for signal, (m, bufs) in self.sigs.items():
            if static or signal in self.pending:
                send(signal=signal, mask=m, **bufs)
                m.fill_(False)
        self.pending.clear()
        if self.direct:
            q, self.direct = self.direct, []
            for signal, payload in q:
                send(signal=signal, **payload)


class MaskedStore:
    """Per-env record of a set of variables (summary / terminal output), merged with a mask:
    ``store = where(mask, current values, store)``. Variables are stacked per (dtype, trailing
    shape) group, so one merge costs two kernels per group instead of one per variable. Values
    keep their autograd graph (gradients through summary values work in eager mode)."""

    def __init__(self, names_templates):
        self.groups = {}  # key -> (names, templates)
        self.data = {}  # key -> (V, N, ...) tensor
        self.index = {}  # name -> (key, i)
        for name, tmpl in names_templates:
            v = tmpl.__dict__.get(name)
            if not isinstance(v, torch.Tensor):
                continue
            key = (v.dtype, tuple(v.shape))
            names, tmpls = self.groups.setdefault(key, ([], []))
            self.index[name] = (key, len(names))
            names.append(name)
            tmpls.append(tmpl)
        for key, (names, tmpls) in self.groups.items():
            self.data[key] = torch.zeros(
                (len(names),) + key[1], dtype=key[0], device=tmpls[0].__dict__[names[0]].device
            )

    def update(self, mask):
        for key, (names, tmpls) in self.groups.items():
            old = self.data[key]
            vals = torch.stack(
                [
                    t.__dict__.get(nm, None) if t.__dict__.get(nm, None) is not None else old[i]
                    for i, (nm, t) in enumerate(zip(names, tmpls))
                ]
            )
            m = mask.reshape((1, -1) + (1,) * (vals.ndim - 2))
            self.data[key] = torch.where(m, vals, old)

    def get(self, name):
        w = self.index.get(name)
        return None if w is None else self.data[w[0]][w[1]]
