"""Batch context: number of environments, device, dtype and the named activity masks."""
from __future__ import annotations

import datetime as dt

import torch


class BatchContext:
    """Shared by all components of one Engine (reachable as ``kiosk.ctx``).

    :param n_envs: number of fields simulated in parallel (N)
    :param device: torch device for all tensors
    :param dtype: floating point dtype (float32 by default, float64 for validation)

    Masks are bool tensors of shape (N,):

    * ``env``: environment not terminated
    * ``crop``: a crop exists (between CROP_START and CROP_FINISH)
    * ``crop_growing``: crop exists and has emerged (the sub-models beyond phenology run)
    * further keys may be set by components (e.g. ``vernalisation``)
    """

    def __init__(self, n_envs: int, device="cpu", dtype=torch.float32):
        if n_envs < 1:
            raise ValueError("n_envs must be >= 1")
        self.n = int(n_envs)
        # the concrete device (e.g. cuda:0), so that comparisons with tensor.device hold
        self.device = torch.empty(0, device=device).device
        self.dtype = dtype
        self.masks = {"env": torch.ones(self.n, dtype=torch.bool, device=self.device),
                      "crop": torch.zeros(self.n, dtype=torch.bool, device=self.device)}
        self.masks["crop_growing"] = self.masks["crop"].clone()
        self.day = None
        self.debug = False
        self.violations = {}

    def check(self, ok, name):
        """Record a per-env model check (e.g. a balance that must close). ``ok`` is an (N,)
        bool tensor; failing envs are accumulated in ``self.violations[name]``. With
        ``debug=True`` a failing check raises immediately (host sync)."""
        if not isinstance(ok, torch.Tensor):
            ok = torch.as_tensor(ok, device=self.device).expand(self.n)
        bad = ~ok & self.masks["env"]
        prev = self.violations.get(name)
        self.violations[name] = bad if prev is None else (prev | bad)
        if self.debug and bool(bad.any()):
            from pcse.exceptions import PCSEError
            raise PCSEError("Model check '%s' failed for environments %s on %s" %
                            (name, torch.nonzero(bad).flatten().tolist(), self.day))

    # ------------------------------------------------------------------ helpers
    def full(self, value, dtype=None):
        return torch.full((self.n,), value, dtype=dtype or self.dtype, device=self.device)

    def zeros(self, *shape, dtype=None):
        return torch.zeros((self.n, *shape), dtype=dtype or self.dtype, device=self.device)

    def ones(self, *shape, dtype=None):
        return torch.ones((self.n, *shape), dtype=dtype or self.dtype, device=self.device)

    def true(self):
        return torch.ones(self.n, dtype=torch.bool, device=self.device)

    def false(self):
        return torch.zeros(self.n, dtype=torch.bool, device=self.device)

    def tensor(self, values, dtype=None):
        """Build a tensor from per-env values (list of length N or a scalar)."""
        dtype = dtype or self.dtype
        if isinstance(values, torch.Tensor):
            t = values.to(device=self.device)
            if t.is_floating_point() and dtype.is_floating_point:
                t = t.to(dtype)
            if t.ndim == 0:
                t = t.expand(self.n)
            return t
        if isinstance(values, (list, tuple)):
            return torch.tensor(values, dtype=dtype, device=self.device)
        return self.full(values, dtype)

    def mask(self, key):
        """The activity mask for ``key`` (None -> 'env'), always combined with 'env'."""
        if key is None or key == "env":
            return self.masks["env"]
        return self.masks[key] & self.masks["env"]


def date_to_ord(d):
    return -1 if d is None else d.toordinal()


def ord_to_date(o):
    o = int(o)
    return None if o < 0 else dt.date.fromordinal(o)


class BatchCalendar:
    """Day-of-year and year lookup tables for an ordinal range (built once at engine setup), so
    that per-environment dates can be decoded on the device without host transfers."""

    def __init__(self, first, last, device):
        self.base = first.toordinal()
        n = last.toordinal() - self.base + 1
        days = [dt.date.fromordinal(self.base + i) for i in range(n)]
        self.doy = torch.tensor([d.timetuple().tm_yday for d in days], dtype=torch.int64, device=device)
        self.year = torch.tensor([d.year for d in days], dtype=torch.int64, device=device)
        self.first, self.last = first, last

    def contains(self, d):
        return self.first <= d <= self.last


class BatchDate:
    """Per-environment dates (one calendar day per env), passed as ``day`` to all components.

    * ``ord``: proleptic ordinals (int64 tensor (N,))
    * ``doy``: day of year (int64 (N,)), ``year`` (int64 (N,))
    * ``dates()``: Python dates (host transfer; for outputs and messages only)
    """

    def __init__(self, ords, calendar, host=None):
        self.ord = ords
        self.host = host          # NumPy array of the same ordinals on the host (from the Timer)
        self._cal = calendar
        idx = (ords - calendar.base).clamp(0, calendar.doy.shape[0] - 1)
        self.doy = calendar.doy[idx]
        self.year = calendar.year[idx]

    def dates(self):
        ords = self.host if self.host is not None else self.ord.tolist()
        return [dt.date.fromordinal(int(o)) for o in ords]

    def toordinal(self):
        return self.ord

    def __add__(self, days):
        return BatchDate(self.ord + int(days), self._cal, None if self.host is None else self.host + int(days))

    def __repr__(self):
        ds = self.dates()
        return "BatchDate(%s .. %s, N=%i)" % (min(ds), max(ds), len(ds))
