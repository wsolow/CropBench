"""Full-trace recorder for the frozen oracle ``pcse_ref``.

Instruments ``pcse_ref`` at runtime by wrapping methods; no source files are touched.
Produces, per scenario:

* **trace**: one row per simulated day (plus the init row). Columns are
  ``<path>|<S|R|H>|<var>`` for the states, rates and hidden attributes of every
  SimulationObject, plus ``drv|<var>`` and ``engine|<flag>``.
* **calls**: one record per module call (``calc_rates``, ``integrate``, ``__call__``,
  ``finalize``) with the kiosk values the module *read*, the membership checks it made
  (``"X" in kiosk``), its return value, and its own rates/states/hidden values right after
  the call. This feeds the per-module replay harness.
* **signals**: every dispatched signal with its keyword payload and day.
* **meta**: scenario definition, summary/terminal output, versions.

"Hidden" = any attribute that is not a state, rate, parameter, kiosk or child
SimulationObject: extra traits (``_WLV_REALLOC``), plain instance attributes (``RINold``,
``_TMNSAV``), and so on. These are exactly the things the batched version must turn into
registered tensors (PLAN §2, item 7).
"""
from __future__ import annotations

import datetime as dt
import importlib
import inspect
import json
import pkgutil
from collections import deque
from dataclasses import asdict

import numpy as np

from . import CROP_PARAM_DIR

LIB = "pcse_ref"
SKIP = object()
_TRAIT_INTERNALS = {"_trait_values", "_trait_notifiers", "_trait_validators",
                    "_cross_validation_lock", "_trait_dyn_inits", "_static_immutable_initial_values"}
_WRAP_METHODS = ("initialize", "calc_rates", "integrate", "__call__", "finalize")


class Recorder:
    def __init__(self):
        self.day = None
        self.frames: list[dict] = []   # call stack
        self.calls: list[dict] = []
        self.signals: list[dict] = []
        self.kiosk_contains: list[dict] = []
        self.id2path: dict[int, str] = {}
        self.engine = None
        self.active = False
        self.seq = 0

    def reset(self):
        self.__init__()


REC = Recorder()
_INSTRUMENTED = False


# ----------------------------------------------------------------------------- serialization
def to_plain(v, _lib=None):
    """Convert a value to plain JSON-able Python data. Model objects are skipped."""
    lib = _lib or _libmods()
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (lib["SimulationObject"], lib["VariableKiosk"], lib["ParameterProvider"],
                      lib["Afgen"], lib["AncillaryObject"])):
        return SKIP
    if isinstance(v, dict):
        out = {str(k): to_plain(x, lib) for k, x in v.items()}
        return {k: x for k, x in out.items() if x is not SKIP}
    if isinstance(v, (list, tuple, deque)):
        out = [to_plain(x, lib) for x in v]
        return [x for x in out if x is not SKIP]
    if isinstance(v, lib["HasTraits"]):   # e.g. SoilLayer
        d = {}
        for k, x in v._trait_values.items():
            px = to_plain(x, lib)
            if px is not SKIP:
                d[k] = px
        for k, x in vars(v).items():
            if k in _TRAIT_INTERNALS or k.startswith("_trait") or callable(x):
                continue
            px = to_plain(x, lib)
            if px is not SKIP:
                d[k] = px
        return d
    if hasattr(v, "_fields"):  # namedtuple
        return {f: to_plain(getattr(v, f), lib) for f in v._fields}
    if callable(v):
        return SKIP
    return f"<{type(v).__name__}>"



def snap(v, _lib=None):
    """Typed deep snapshot for call records: keeps numpy arrays, dates and containers;
    replaces model objects (SimulationObject, kiosk, ParameterProvider, Afgen) by SKIP and
    HasTraits helpers (SoilLayer) by a dict of their values."""
    lib = _lib or _libmods()
    if v is None or isinstance(v, (bool, int, float, str, dt.date, np.generic)):
        return v
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, (lib["SimulationObject"], lib["VariableKiosk"], lib["ParameterProvider"],
                      lib["Afgen"], lib["AncillaryObject"])):
        return SKIP
    if isinstance(v, dict):
        out = {k: snap(x, lib) for k, x in v.items()}
        return {k: x for k, x in out.items() if x is not SKIP}
    if isinstance(v, deque):
        return deque(x for x in (snap(y, lib) for y in v) if x is not SKIP)
    if isinstance(v, (list, tuple)) and not hasattr(v, "_fields"):
        out = [x for x in (snap(y, lib) for y in v) if x is not SKIP]
        return out if isinstance(v, list) else tuple(out)
    if hasattr(v, "_fields"):  # namedtuple
        return {f: snap(getattr(v, f), lib) for f in v._fields}
    if isinstance(v, lib["HasTraits"]):
        d = {}
        for k, x in v._trait_values.items():
            px = snap(x, lib)
            if px is not SKIP:
                d[k] = px
        for k, x in vars(v).items():
            if k in _TRAIT_INTERNALS or k.startswith("_trait") or callable(x):
                continue
            px = snap(x, lib)
            if px is not SKIP:
                d[k] = px
        return d
    if callable(v):
        return SKIP
    return f"<{type(v).__name__}>"


def _snap_or_none(v):
    r = snap(v)
    return None if r is SKIP else r


def template_snap(t):
    if t is None:
        return {}
    return {name: _snap_or_none(getattr(t, name)) for name in sorted(t._valid_vars)}


def hidden_snap(obj):
    lib = _libmods()
    out = {}
    for k, v in obj._trait_values.items():
        if k in ("states", "rates", "params", "kiosk") or isinstance(v, lib["SimulationObject"]):
            continue
        pv = snap(v)
        if pv is not SKIP:
            out[k] = pv
    for k, v in vars(obj).items():
        if k in _TRAIT_INTERNALS or k.startswith("_trait") or callable(v):
            continue
        pv = snap(v)
        if pv is not SKIP:
            out[k] = pv
    return out

_LIBMODS = None


def _libmods():
    global _LIBMODS
    if _LIBMODS is None:
        base = importlib.import_module(f"{LIB}.base")
        util = importlib.import_module(f"{LIB}.util")
        tr = importlib.import_module(f"{LIB}.traitlets")
        _LIBMODS = dict(SimulationObject=base.SimulationObject, AncillaryObject=base.AncillaryObject,
                        VariableKiosk=base.VariableKiosk, ParameterProvider=base.ParameterProvider,
                        Afgen=util.Afgen, HasTraits=tr.HasTraits)
    return _LIBMODS


def template_values(t):
    if t is None:
        return {}
    out = {}
    for name in sorted(t._valid_vars):
        out[name] = to_plain(getattr(t, name))
    return out


def hidden_values(obj):
    """All attributes of a SimulationObject that are not states/rates/params/kiosk/children."""
    lib = _libmods()
    out = {}
    for k, v in obj._trait_values.items():
        if k in ("states", "rates", "params", "kiosk") or isinstance(v, lib["SimulationObject"]):
            continue
        pv = to_plain(v)
        if pv is not SKIP:
            out[k] = pv
    for k, v in vars(obj).items():
        if k in _TRAIT_INTERNALS or k.startswith("_trait") or callable(v):
            continue
        pv = to_plain(v)
        if pv is not SKIP:
            out[k] = pv
    return out


# ----------------------------------------------------------------------------- tree walking
def walk(engine):
    """Yield (path, SimulationObject) for the soil and crop trees of an engine."""
    lib = _libmods()

    def rec(obj, path):
        yield path, obj
        for name, child in sorted(obj._trait_values.items()):
            if isinstance(child, lib["SimulationObject"]):
                yield from rec(child, f"{path}.{name}")

    for top in ("soil", "crop"):
        o = getattr(engine, top, None)
        if o is not None:
            yield from rec(o, top)


def refresh_paths(engine):
    for path, obj in walk(engine):
        REC.id2path[id(obj)] = path


# ----------------------------------------------------------------------------- instrumentation
def _all_subclasses(cls):
    out, todo = set(), [cls]
    while todo:
        c = todo.pop()
        for s in c.__subclasses__():
            if s not in out:
                out.add(s)
                todo.append(s)
    return out


HOOK = None  # replay hook: object with enter(obj, meth, args, kwargs) and exit(obj, meth, ret, exc)


def _plain_args(args):
    out = []
    for a in args:
        if type(a).__name__ == "WeatherDataContainer":
            out.append("<DRV>")
        else:
            out.append(_snap_or_none(a))
    return out


def _wrap(fn, meth):
    if getattr(fn, "_rec_wrapped", False):
        return fn
    sig = inspect.signature(fn)
    var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    names = set(sig.parameters)

    def wrapper(self, *args, **kwargs):
        # pydispatcher passes every signal kwarg to receivers that accept **kwargs; filter to
        # the original signature so the wrapped handler behaves exactly as before.
        if not var_kw:
            kwargs = {k: v for k, v in kwargs.items() if k in names}
        if HOOK is not None:
            HOOK.enter(self, meth, args, kwargs)
            try:
                ret = fn(self, *args, **kwargs)
            except BaseException as e:
                HOOK.exit(self, meth, None, e)
                raise
            HOOK.exit(self, meth, ret, None)
            return ret
        if not REC.active:
            return fn(self, *args, **kwargs)
        REC.seq += 1
        frame = {"seq": REC.seq, "parent_seq": REC.frames[-1]["seq"] if REC.frames else None,
                 "oid": id(self), "cls": type(self).__name__, "module": type(self).__module__,
                 "meth": meth, "day": REC.day, "args": _plain_args(args), "kwargs": snap(kwargs),
                 "reads": {}, "contains": {}}
        # the SoilProfile created by the layered water balance is shared (mutable) between
        # WaterBalanceLayered.soil_profile, EvapotranspirationCO2Layered.soil_profile and
        # SNOMIN.soiln_profile
        sp = getattr(self, "soil_profile", None) or getattr(self, "soiln_profile", None)
        if sp is None and meth == "initialize":
            # the layered ET module picks the shared profile up from the ParameterProvider
            for a in args:
                if isinstance(a, _libmods()["ParameterProvider"]):
                    sp = a._soildata.get("soil_profile")
        if sp is not None:
            frame["soil_profile_in"] = snap(sp)
        REC.frames.append(frame)
        try:
            ret = fn(self, *args, **kwargs)
        finally:
            REC.frames.pop()
        frame["ret"] = _snap_or_none(ret)
        frame["rates"] = template_snap(getattr(self, "rates", None))
        frame["states"] = template_snap(getattr(self, "states", None))
        frame["hidden"] = hidden_snap(self)
        REC.calls.append(frame)
        return ret

    wrapper._rec_wrapped = True
    wrapper._orig = fn
    wrapper.__name__ = getattr(fn, "__name__", meth)
    return wrapper


def instrument():
    """Install the wrappers into pcse_ref (idempotent)."""
    global _INSTRUMENTED
    if _INSTRUMENTED:
        return
    pkg = importlib.import_module(LIB)
    # import every submodule in scope so all SimulationObject subclasses exist
    for sub in ("crop", "soil"):
        m = importlib.import_module(f"{LIB}.{sub}")
        for info in pkgutil.walk_packages(m.__path__, f"{LIB}.{sub}."):
            try:
                importlib.import_module(info.name)
            except Exception:
                pass
    base = importlib.import_module(f"{LIB}.base")
    decorators = importlib.import_module(f"{LIB}.decorators")
    kiosk_cls = base.VariableKiosk

    for cls in _all_subclasses(base.SimulationObject):
        meths = list(_WRAP_METHODS) + [m for m in cls.__dict__ if m.startswith("_on_")]
        for meth in meths:
            if meth not in cls.__dict__:
                continue
            attr = cls.__dict__[meth]
            if isinstance(attr, decorators.descript):
                attr.f = _wrap(attr.f, meth)
            elif callable(attr):
                setattr(cls, meth, _wrap(attr, meth))

    # Engine-level zerofy of all rates after integration is part of the model semantics:
    # modules rely on rates being reset to 0 (conditional rate assignments, one-day
    # fertilizer supply). Record it so the replay can reproduce it.
    zf = base.SimulationObject.__dict__["zerofy"]
    if not getattr(zf, "_rec_wrapped", False):
        base.SimulationObject.zerofy = _wrap(zf, "zerofy")

    # kiosk reads and membership checks
    orig_getattr = kiosk_cls.__getattr__
    orig_contains = kiosk_cls.__contains__

    def k_getattr(self, item):
        v = orig_getattr(self, item)
        if REC.active and REC.frames and not item.startswith("_"):
            REC.frames[-1]["reads"][item] = _snap_or_none(v)
        return v

    def k_getitem(self, item):
        v = dict.__getitem__(self, item)
        if REC.active and REC.frames:
            REC.frames[-1]["reads"][item] = _snap_or_none(v)
        return v

    def k_contains(self, item):
        r = orig_contains(self, item)
        if REC.active:
            who = REC.frames[-1]["cls"] if REC.frames else None
            if REC.frames:
                REC.frames[-1]["contains"][item] = r
            REC.kiosk_contains.append({"day": REC.day, "cls": who, "var": item, "result": r})
        return r

    kiosk_cls.__getattr__ = k_getattr
    kiosk_cls.__getitem__ = k_getitem
    kiosk_cls.__contains__ = k_contains

    # signals
    disp = importlib.import_module(f"{LIB}.base.dispatcher")
    orig_send = disp.DispatcherObject._send_signal

    def send(self, signal, *args, **kwargs):
        if REC.active:
            REC.signals.append({"day": REC.day, "sender": type(self).__name__, "signal": signal,
                                "kwargs": to_plain({k: v for k, v in kwargs.items()})})
        return orig_send(self, signal, *args, **kwargs)

    disp.DispatcherObject._send_signal = send

    # current day from the timer
    timer_mod = importlib.import_module(f"{LIB}.timer")
    orig_timer_call = timer_mod.Timer.__call__

    def timer_call(self):
        # set the day *before* the timer runs: it sends OUTPUT/TERMINATE for the new day
        nxt = self.current_date if self.first_call else self.current_date + self.time_step
        REC.day = nxt.isoformat()
        return orig_timer_call(self)

    timer_mod.Timer.__call__ = timer_call
    _INSTRUMENTED = True


# ----------------------------------------------------------------------------- running
def _snapshot_row(engine):
    row = {"day": engine.day.isoformat()}
    for path, obj in walk(engine):
        for k, v in template_values(obj.states).items():
            row[f"{path}|S|{k}"] = v
        for k, v in template_values(obj.rates).items():
            row[f"{path}|R|{k}"] = v
        for k, v in hidden_values(obj).items():
            row[f"{path}|H|{k}"] = v
    drv = engine.drv
    names = [k for k in drv.__slots__ if hasattr(drv, k)] + sorted(getattr(drv, "__dict__", {}))
    for k in names:  # slots plus derived variables added via add_variable (TEMP/DTEMP)
        row[f"drv|{k}"] = to_plain(getattr(drv, k))
    for f in ("flag_terminate", "flag_crop_finish", "flag_crop_start", "flag_crop_delete",
              "flag_output", "flag_summary_output"):
        row[f"engine|{f}"] = getattr(engine, f)
    return row


def run_scenario(sc):
    """Run one scenario on the oracle with full recording."""
    from .inputs import build_inputs

    instrument()
    REC.reset()
    model_cls, params, wdp, agro = build_inputs(sc, LIB)
    REC.active = True
    engine = model_cls(params, wdp, agro)
    REC.engine = engine
    refresh_paths(engine)
    rows = [_snapshot_row(engine)]
    while not engine.flag_terminate:
        engine._run()
        refresh_paths(engine)
        rows.append(_snapshot_row(engine))
    REC.active = False
    REC.engine = None

    for c in REC.calls:
        c["path"] = REC.id2path.get(c.pop("oid"), "?")
    pcse_ref = importlib.import_module(LIB)
    meta = {
        "scenario": to_plain(asdict(sc)),
        "summary_output": to_plain(engine.get_summary_output()),
        "terminal_output": to_plain(engine.get_terminal_output()),
        "output_vars": to_plain(engine.get_output()),
        "signals": REC.signals,
        "kiosk_contains": _dedupe_contains(REC.kiosk_contains),
        "versions": {"pcse_ref": pcse_ref.__version__, "numpy": np.__version__,
                     "crop_params": (CROP_PARAM_DIR / "SOURCE.txt").read_text().splitlines()[1]},
        "n_days": len(rows),
    }
    calls = list(REC.calls)
    del engine
    import gc
    gc.collect()
    return rows, calls, meta


def _dedupe_contains(entries):
    """Summarize kiosk membership checks: (cls, var) -> {result: [first_day, last_day, count]}."""
    out = {}
    for e in entries:
        key = f"{e['cls']}|{e['var']}"
        d = out.setdefault(key, {})
        r = str(e["result"])
        if r not in d:
            d[r] = [e["day"], e["day"], 0]
        d[r][1] = e["day"]
        d[r][2] += 1
    return out


# ----------------------------------------------------------------------------- storage
def _encode_trace(rows):
    """Rows -> DataFrame. Non-scalar columns (lists/dicts) are JSON-encoded strings and their
    names listed in df.attrs['json_cols'] (also stored in meta)."""
    import pandas as pd
    df = pd.DataFrame(rows)
    json_cols = []
    for c in df.columns:
        if df[c].map(lambda x: isinstance(x, (list, dict))).any():
            df[c] = df[c].map(lambda x: json.dumps(x))
            json_cols.append(c)
    return df, json_cols


def save_golden(sc, rows, calls, meta, golden_dir):
    import gzip
    import pickle
    d = golden_dir / sc.name
    d.mkdir(parents=True, exist_ok=True)
    df, json_cols = _encode_trace(rows)
    meta = dict(meta, json_cols=json_cols)
    df.to_parquet(d / "trace.parquet", index=False)
    with gzip.open(d / "calls.pkl.gz", "wb", compresslevel=6) as f:
        pickle.dump(calls, f, protocol=pickle.HIGHEST_PROTOCOL)
    (d / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return d


def load_golden(name, golden_dir, calls=False):
    """Return (trace DataFrame with JSON columns decoded, meta, calls|None)."""
    import gzip
    import pickle
    import pandas as pd
    d = golden_dir / name
    meta = json.loads((d / "meta.json").read_text())
    df = pd.read_parquet(d / "trace.parquet")
    for c in meta["json_cols"]:
        df[c] = df[c].map(lambda x: None if x is None else json.loads(x))
    cl = None
    if calls:
        with gzip.open(d / "calls.pkl.gz", "rb") as f:
            cl = pickle.load(f)
    return df, meta, cl
