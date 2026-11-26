"""Value and trace comparison with tolerances."""
from __future__ import annotations

import datetime as dt
import math
from collections import deque

import numpy as np

try:  # tensors are optional (the oracle has none)
    import torch
except Exception:  # pragma: no cover
    torch = None


def _to_np(x):
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().double().numpy()
    return x


def diff(a, b, rtol=0.0, atol=0.0, path=""):
    """Return a list of (path, a, b, reason) mismatches between two values."""
    a, b = _to_np(a), _to_np(b)
    out = []
    if isinstance(a, (np.generic,)):
        a = a.item()
    if isinstance(b, (np.generic,)):
        b = b.item()
    if a is None or b is None:
        if not (a is None and b is None):
            # NaN is accepted as an encoding of None (batched outputs)
            other = b if a is None else a
            if not (isinstance(other, float) and math.isnan(other)):
                out.append((path, a, b, "none"))
        return out
    if isinstance(a, bool) or isinstance(b, bool):
        if bool(a) != bool(b) or type(a) is not type(b) and not isinstance(a, (int, float)):
            out.append((path, a, b, "bool"))
        return out
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return out
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=atol) if (rtol or atol) else a != b:
            out.append((path, a, b, "value"))
        return out
    if isinstance(a, (str, dt.date)) or isinstance(b, (str, dt.date)):
        if a != b:
            out.append((path, a, b, "exact"))
        return out
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a.shape != b.shape:
            out.append((path, a.shape, b.shape, "shape"))
        elif not np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True) if (rtol or atol) \
                else not np.array_equal(a, b, equal_nan=True):
            i = int(np.argmax(np.abs(np.nan_to_num(a - b))))
            out.append((f"{path}[{i}]", a.flat[i], b.flat[i], "array"))
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append((f"{path}.{k}", a.get(k, "<missing>"), b.get(k, "<missing>"), "key"))
            else:
                out.extend(diff(a[k], b[k], rtol, atol, f"{path}.{k}"))
        return out
    # scalar vs array: broadcast (scalar PCSE sometimes holds a 0-d zero before the first update)
    if isinstance(a, (int, float)) and isinstance(b, (list, tuple, deque)) and not isinstance(a, bool):
        for j, y in enumerate(b):
            out.extend(diff(a, y, rtol, atol, f"{path}[{j}]"))
        return out
    if isinstance(b, (int, float)) and isinstance(a, (list, tuple, deque)) and not isinstance(b, bool):
        for j, x in enumerate(a):
            out.extend(diff(x, b, rtol, atol, f"{path}[{j}]"))
        return out
    if isinstance(a, (list, tuple, deque)) and isinstance(b, (list, tuple, deque)):
        if len(a) != len(b):
            out.append((path, len(a), len(b), "len"))
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(diff(x, y, rtol, atol, f"{path}[{i}]"))
        return out
    if a != b:
        out.append((path, a, b, f"type {type(a).__name__}/{type(b).__name__}"))
    return out


def compare_traces(df_a, df_b, rtol=0.0, atol=0.0, columns=None, max_report=20):
    """Compare two trace DataFrames column by column.

    Returns a dict with ``ok`` (bool), ``missing`` (columns only in one side) and
    ``mismatches``: {column: (first_day, a, b, n_bad_days)}.
    """
    cols_a, cols_b = set(df_a.columns), set(df_b.columns)
    cols = sorted((cols_a & cols_b) if columns is None else columns)
    res = {"missing_in_b": sorted(cols_a - cols_b), "missing_in_a": sorted(cols_b - cols_a),
           "mismatches": {}}
    if len(df_a) != len(df_b):
        res["length"] = (len(df_a), len(df_b))
    n = min(len(df_a), len(df_b))
    for c in cols:
        bad = []
        va, vb = df_a[c].tolist(), df_b[c].tolist()
        for i in range(n):
            d = diff(va[i], vb[i], rtol, atol)
            if d:
                bad.append((i, d[0]))
        if bad:
            i, d = bad[0]
            res["mismatches"][c] = (df_a["day"].iloc[i] if "day" in df_a else i, d, len(bad))
            if len(res["mismatches"]) >= max_report:
                break
    res["ok"] = not res["mismatches"] and not res.get("length") and \
        (columns is not None or (not res["missing_in_a"] and not res["missing_in_b"]))
    return res
