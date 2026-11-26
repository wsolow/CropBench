"""Per-module replay harness.

Rebuilds a subtree of the model (a single module such as ``crop.lv_dynamics``, or a whole
tree such as ``crop``) in isolation and drives it with the inputs recorded from the oracle:

* the kiosk only serves values the module *read* in the recorded call (an unrecorded read
  raises, which flags a new dependency);
* ``drv`` is rebuilt from the recorded weather for that day;
* top-level calls (calls coming from outside the subtree: parent ``calc_rates``, signals
  from the AgroManager, ...) are re-issued with their recorded arguments;
* nested calls inside the subtree must happen in the recorded order (cls + method);
* after every call the module's rates, states, hidden attributes and return value are
  compared with the recording.

Replaying the oracle's own modules (``lib="pcse_ref"``, zero tolerance) proves the golden
data captures every input of every module. Later phases replay the batched modules.
"""
from __future__ import annotations

import copy
import gc
import importlib
from collections import defaultdict
from types import SimpleNamespace

from . import GOLDEN_DIR
from . import recorder as R
from .compare import diff
from .scenarios import LAYERED, SCENARIOS


class ReplayMismatch(AssertionError):
    pass


class _Hook:
    def __init__(self, sub_children, rtol, atol, max_mismatch):
        self.sub_children = sub_children      # seq -> [in-subtree child frames]
        self.ptr = defaultdict(int)
        self.stack = []
        self.expect = None
        self.rtol, self.atol = rtol, atol
        self.mismatches = []
        self.max_mismatch = max_mismatch
        self.n_checked = 0
        self.restore_profile = None

    def current(self):
        return self.stack[-1] if self.stack else None

    def enter(self, obj, meth, args, kwargs):
        if self.expect is not None:
            frame, self.expect = self.expect, None
        else:
            parent = self.current()
            if parent is None:
                raise ReplayMismatch(f"unexpected top-level call {type(obj).__name__}.{meth}")
            kids = self.sub_children[parent["seq"]]
            i = self.ptr[parent["seq"]]
            if i >= len(kids):
                raise ReplayMismatch(f"extra call {type(obj).__name__}.{meth} inside "
                                     f"{parent['path']}.{parent['meth']} on {parent['day']}")
            frame = kids[i]
            self.ptr[parent["seq"]] = i + 1
            if frame["cls"] != type(obj).__name__ or frame["meth"] != meth:
                raise ReplayMismatch(f"call order differs on {frame['day']}: expected "
                                     f"{frame['cls']}.{frame['meth']}, got {type(obj).__name__}.{meth}")
        if "soil_profile_in" in frame and self.restore_profile is not None:
            self.restore_profile(obj, frame["soil_profile_in"])
        self.stack.append(frame)

    def exit(self, obj, meth, ret, exc):
        frame = self.stack.pop()
        if exc is not None:
            return
        kids = self.sub_children[frame["seq"]]
        if self.ptr[frame["seq"]] != len(kids):
            missing = kids[self.ptr[frame["seq"]]]
            self._add(frame, "missing_call", f"{missing['cls']}.{missing['meth']}", None)
        got = {"rates": R.template_snap(getattr(obj, "rates", None)),
               "states": R.template_snap(getattr(obj, "states", None)),
               "hidden": R.hidden_snap(obj),
               "ret": R._snap_or_none(ret)}
        for key in ("rates", "states", "hidden", "ret"):
            for d in diff(frame[key], got[key], self.rtol, self.atol, key):
                self._add(frame, *d[:3])
        self.n_checked += 1

    def _add(self, frame, what, expected, got):
        if len(self.mismatches) < self.max_mismatch:
            self.mismatches.append({"day": frame["day"], "path": frame["path"], "meth": frame["meth"],
                                    "what": what, "expected": expected, "got": got})


def _make_replay_kiosk(lib, hook):
    base = importlib.import_module(f"{lib}.base")

    class ReplayKiosk(base.VariableKiosk):
        def _frame(self):
            return hook.current()

        def __getattr__(self, item):
            if item.startswith("_"):
                raise AttributeError(item)
            return self[item]

        def __getitem__(self, item):
            f = hook.current()
            if f is not None and item in f["reads"]:
                return copy.deepcopy(f["reads"][item])
            raise KeyError(f"unrecorded kiosk read '{item}' in "
                           f"{f['path'] if f else '?'}.{f['meth'] if f else '?'}")

        def __contains__(self, item):
            f = hook.current()
            if f is not None and item in f["contains"]:
                return f["contains"][item]
            if f is not None and item in f["reads"]:
                return True
            raise KeyError(f"unrecorded kiosk membership check '{item}'")

    return ReplayKiosk()


def _drv_for_day(trace_rows_by_day, day):
    row = trace_rows_by_day[day.isoformat() if hasattr(day, "isoformat") else day]
    return SimpleNamespace(**{k.split("|", 1)[1]: v for k, v in row.items() if k.startswith("drv|")})


def _restore_profile_factory(params):
    def restore(obj, snapshot):
        sp = getattr(obj, "soil_profile", None) or getattr(obj, "soiln_profile", None)
        if sp is None:  # during initialize: the shared profile lives in the ParameterProvider
            sp = params._soildata.get("soil_profile")
        if sp is None:
            return
        for layer, d in zip(sp, snapshot):
            for k, v in d.items():
                if isinstance(v, (int, float, str, bool)) or v is None:
                    try:
                        setattr(layer, k, v)
                    except Exception:
                        pass
    return restore


def replay(name, root, lib="pcse_ref", golden_dir=GOLDEN_DIR, rtol=0.0, atol=0.0, max_mismatch=50,
           _cache={}):
    """Replay subtree ``root`` of scenario ``name``. Returns a report dict."""
    key = (str(golden_dir), name)
    if key not in _cache:
        _cache.clear()
        _cache[key] = R.load_golden(name, golden_dir, calls=True)
    trace, meta, calls = _cache[key]
    sc = SCENARIOS[name]
    R.instrument() if lib == R.LIB else None

    def in_sub(p):
        return p == root or p.startswith(root + ".")

    by_seq = {c["seq"]: c for c in calls}
    sub_children = defaultdict(list)
    top = []
    for c in sorted(calls, key=lambda c: c["seq"]):
        if not in_sub(c["path"]):
            continue
        parent = by_seq.get(c["parent_seq"])
        if parent is not None and in_sub(parent["path"]):
            sub_children[parent["seq"]].append(c)
        else:
            top.append(c)
    if not top:
        return {"ok": False, "error": f"no frames for {root}", "n_checked": 0}

    rows_by_day = {r["day"]: r for r in trace.to_dict("records")}
    hook = _Hook(sub_children, rtol, atol, max_mismatch)
    kiosk = _make_replay_kiosk(lib, hook)

    # parameters as the module saw them
    from .inputs import build_inputs
    _, params, _, _ = build_inputs(sc, lib)
    hook.restore_profile = _restore_profile_factory(params)
    if root.startswith("crop"):
        c = sc.crop
        params.set_active_crop(c.crop, c.variety, c.start_type, c.end_type)
    if sc.config in LAYERED and root not in ("soil", "soil.waterbalance"):
        # the shared SoilProfile is normally created by the layered water balance
        sp_mod = importlib.import_module(f"{lib}.soil.soil_profile")
        params._soildata["soil_profile"] = sp_mod.SoilProfile(params)

    objs = {}
    gc.collect()
    R.HOOK = hook
    try:
        for f in top:
            day = f["args"][0] if f["args"] else None
            if f["meth"] == "initialize":
                mod = importlib.import_module(f["module"].replace(R.LIB, lib, 1))
                cls = getattr(mod, f["cls"])
                hook.expect = f
                obj = cls(day, kiosk, params)
                for p, o in _walk_sub(obj, f["path"], lib):
                    objs[p] = o
                continue
            obj = objs.get(f["path"])
            if obj is None:
                raise ReplayMismatch(f"object {f['path']} not built before {f['meth']} on {f['day']}")
            args = [(_drv_for_day(rows_by_day, f["day"]) if a == "<DRV>" else copy.deepcopy(a))
                    for a in f["args"]]
            hook.expect = f
            if f["meth"] == "__call__":
                obj(*args, **copy.deepcopy(f["kwargs"]))
            else:
                getattr(obj, f["meth"])(*args, **copy.deepcopy(f["kwargs"]))
    except ReplayMismatch as e:
        return {"ok": False, "error": str(e), "n_checked": hook.n_checked, "mismatches": hook.mismatches}
    finally:
        R.HOOK = None
        objs.clear()
        gc.collect()
    return {"ok": not hook.mismatches, "n_checked": hook.n_checked, "n_top": len(top),
            "mismatches": hook.mismatches}


def _walk_sub(obj, path, lib):
    so = importlib.import_module(f"{lib}.base").SimulationObject
    yield path, obj
    for name, child in sorted(obj._trait_values.items()):
        if isinstance(child, so):
            yield from _walk_sub(child, f"{path}.{name}", lib)


def module_paths(name, golden_dir=GOLDEN_DIR):
    """All SimulationObject paths recorded for a scenario."""
    _, meta, calls = R.load_golden(name, golden_dir, calls=True)
    return sorted({c["path"] for c in calls})
