"""Run batched PCSE on a batch group and compare full traces with the oracle golden data.

A *batch group* = all golden scenarios of one (config, group): shared calendar and weather,
heterogeneous crops/varieties/soils/sites/parameters/management (one env per scenario).
"""
from __future__ import annotations

import datetime as dt
import json
import math

import pandas as pd
import torch

from . import GOLDEN_DIR
from .compare import compare_traces, diff
from .inputs import build_inputs
from .recorder import load_golden
from .scenarios import batch_groups, SCENARIOS

LIB = "pcse"

# Oracle trace columns that are not compared, with the reason.
SKIP_SUFFIXES = {
    "|H|_for_finalize": "deferred-finalize helper dict (batched code sets DOF/DOH/FINISH_TYPE directly; "
                        "values covered by summary output)",
    "|H|_increments_W": "only used by set_variable(), not exercised",
    "|H|NINFTB": "constant table",
}
SKIP_COLUMNS = {
    # engine bookkeeping flags (batched engine keeps per-env flags with different semantics)
    "engine|flag_crop_start", "engine|flag_crop_delete", "engine|flag_summary_output",
    "engine|flag_output", "engine|flag_crop_finish", "engine|flag_terminate",
    "drv|DAY",
}


def _walk(engine):
    """(path, obj) of the soil and crop trees (same naming as the oracle recorder)."""
    def rec(obj, path):
        yield path, obj
        for name, child in obj._children():
            yield from rec(child, f"{path}.{name}")
    for top in ("soil", "crop"):
        o = getattr(engine, top, None)
        if o is not None:
            yield from rec(o, top)


def _decode_hidden(v, i):
    if v is None:
        return None
    if isinstance(v, torch.Tensor):
        if v.ndim == 1:
            x = v[i]
            if v.dtype == torch.bool:
                return bool(x)
            if v.dtype == torch.int64:
                return int(x)
            return float(x)
        return v[i].detach().cpu().double().tolist()
    return v


def snapshot(engine):
    """One trace row per environment for the current day."""
    from pcse.batch.traits import decode
    ctx = engine.ctx
    n = ctx.n
    dates = engine.day.dates()        # per-environment dates
    rows = [{"day": dates[i].isoformat()} for i in range(n)]
    crop_on = ctx.masks["crop"].tolist()
    idsl = None
    for path, obj in _walk(engine):
        is_crop = path.startswith("crop")
        for i in range(n):
            if is_crop and not crop_on[i]:
                continue
            if path.endswith("vernalisation"):
                if idsl is None:
                    idsl = engine.crop.pheno.params.IDSL.tolist()
                if idsl[i] < 2:
                    continue
            row = rows[i]
            tv = getattr(obj, "trace_value", None)
            for kind, tmpl in (("S", obj.states), ("R", obj.rates)):
                if tmpl is None:
                    continue
                for name, decl in tmpl._decls.items():
                    v = tv(kind, name, i) if tv else None
                    if v is None:
                        if decl.kind == "object":
                            if name == "PF":   # namedtuple -> list in the oracle trace
                                s = obj.states
                                v = [float(getattr(s, f)[i]) for f in ("FR", "FL", "FS", "FO")]
                        else:
                            v = decode(decl, tmpl.__dict__.get(name), i)
                    row[f"{path}|{kind}|{name}"] = v
            for name in type(obj)._hidden:
                v = tv("H", name, i) if tv else None
                if v is None:
                    v = _decode_hidden(obj.__dict__.get(name), i)
                row[f"{path}|H|{name}"] = v
            for name in ("soil_profile", "soiln_profile"):
                if hasattr(obj, name) or hasattr(obj, "_" + name):
                    v = tv("H", name, i) if tv else None
                    if v is None and getattr(engine.soil, "waterbalance", None) is not None and \
                            hasattr(engine.soil.waterbalance, "trace_value"):
                        v = engine.soil.waterbalance.trace_value("H", "soil_profile", i)
                    if v is not None:
                        row[f"{path}|H|{name}"] = v
    drv = engine.drv
    for k, v in drv.variables().items():
        for i in range(n):
            rows[i][f"drv|{k}"] = float(v[i]) if isinstance(v, torch.Tensor) else v
    for i in range(n):
        rows[i]["drv|DAY"] = dates[i].isoformat()
    return rows


def run_group(config, group, dtype=torch.float64, device="cpu", record=True, scenarios=None):
    """Run one batch group; returns (engine, scenarios, per-scenario trace DataFrames)."""
    scs = scenarios or batch_groups()[(config, group)]
    built = [build_inputs(sc, LIB) for sc in scs]
    M = built[0][0]
    eng = M([b[1] for b in built], built[0][2], [b[3] for b in built], dtype=dtype, device=device)
    traces = [[] for _ in scs]
    if record:
        for i, r in enumerate(snapshot(eng)):
            traces[i].append(r)
    while eng.timer.any_running():
        done_before = eng.terminated.tolist()
        eng._run()
        if record:
            for i, r in enumerate(snapshot(eng)):
                if not done_before[i]:          # rows up to and including the env's terminate day
                    traces[i].append(r)
    dfs = [pd.DataFrame(t) for t in traces] if record else None
    return eng, scs, dfs


def _strip_hash(v):
    if isinstance(v, list):
        return [_strip_hash(x) for x in v]
    if isinstance(v, dict):
        return {k: _strip_hash(x) for k, x in v.items() if k != "_hash"}
    return v


def compare_scenario(name, df_batch, rtol=1e-9, atol=1e-9, golden_dir=GOLDEN_DIR):
    """Compare the batched trace of one scenario with its golden trace.

    Returns a dict with ``ok``, the compared/skipped/missing columns and the first divergence.
    """
    df_gold, meta, _ = load_golden(name, golden_dir)
    cols = []
    skipped = []
    for c in df_gold.columns:
        if c in SKIP_COLUMNS or any(c.endswith(sfx) for sfx in SKIP_SUFFIXES):
            skipped.append(c)
            continue
        cols.append(c)
    missing = [c for c in cols if c not in df_batch.columns]
    cols = [c for c in cols if c in df_batch.columns]
    for c in cols:
        if c.endswith("|H|soil_profile") or c.endswith("|H|soiln_profile"):
            df_gold[c] = df_gold[c].map(_strip_hash)
    # Leaf classes with negligible weight (< 1e-12 kg/ha) are dropped from LV/SLA/LVAGE in both
    # traces: whether such a remnant class survives depends on the last bit of the death rate
    # (the scalar loop leaves e.g. a 1e-16 class), and it has no measurable effect on any state.
    lvc = "crop.lv_dynamics|S|LV"
    if lvc in cols:
        for df in (df_gold, df_batch):
            lvs = df[lvc].tolist()
            for c in (lvc, "crop.lv_dynamics|S|SLA", "crop.lv_dynamics|S|LVAGE"):
                vals = df[c].tolist()
                df[c] = [v if not isinstance(lv, list) else
                         [x for x, w in zip(v, lv) if abs(w) >= 1e-12] for v, lv in zip(vals, lvs)]

    # Unset hidden traits read as None in the oracle (traitlets defaults are created lazily);
    # the batched code holds the declared default (0 / False) from the start.
    for c in cols:
        if "|H|" in c:
            g = df_gold[c].tolist()
            b = df_batch[c].tolist()
            unset = lambda v: v is None or (isinstance(v, float) and math.isnan(v))
            df_gold[c] = [bv if (unset(gv) and bv in (0, 0.0, False)) else gv for gv, bv in zip(g, b)]
    res = compare_traces(df_gold, df_batch, rtol=rtol, atol=atol, columns=cols, max_report=10 ** 6)
    first = None
    for c, (day, d, nbad) in res["mismatches"].items():
        if first is None or day < first[0]:
            first = (day, c, d, nbad)
    res["first"] = first
    res["missing"] = missing
    res["skipped"] = skipped
    res["n_compared"] = len(cols)
    res["ok"] = res["ok"] and not missing
    return res


def compare_outputs(name, eng, i, rtol=1e-9, atol=1e-9, golden_dir=GOLDEN_DIR):
    """Compare summary, terminal and daily OUTPUT_VARS of env i with the golden meta."""
    from .recorder import to_plain
    _, meta, _ = load_golden(name, golden_dir)
    out = {}
    out["summary"] = diff(meta["summary_output"], to_plain(eng.get_summary_output()[i]), rtol, atol, "summary")
    out["terminal"] = diff(meta["terminal_output"], to_plain(eng.get_terminal_output()[i]), rtol, atol, "terminal")
    out["output"] = diff(meta["output_vars"], to_plain(eng.get_output_env(i)), rtol, atol, "output")[:10]
    return out
