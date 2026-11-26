"""Phase 0 audit: hidden state, kiosk-membership checks and batching-hostile code patterns.

Combines runtime evidence from the golden recordings with a static AST scan of the classes
actually used by the six WOFOST 8.1 configs. Writes ``harness/AUDIT.md``.

Usage: python -m harness.audit
"""
from __future__ import annotations

import ast
import importlib
import inspect
import json
import textwrap
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import GOLDEN_DIR
from .recorder import load_golden
from .scenarios import SCENARIOS

HERE = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------- runtime part
def _kind(v):
    if isinstance(v, np.ndarray):
        return f"ndarray{list(v.shape)}"
    if isinstance(v, (list, tuple)):
        return f"{type(v).__name__}[{len(v)}]"
    return type(v).__name__


def _same(a, b):
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(np.asarray(a, dtype=object), np.asarray(b, dtype=object))
        return a == b
    except Exception:
        return repr(a) == repr(b)


def runtime_audit():
    hidden = defaultdict(lambda: defaultdict(lambda: {"kinds": set(), "dynamic": False, "first": None,
                                                     "configs": set(), "n": 0, "latch": False}))
    nframes = defaultdict(int)
    reads = defaultdict(set)
    contains = defaultdict(lambda: defaultdict(set))   # cls -> var -> {results}
    classes = {}
    for name, sc in SCENARIOS.items():
        _, meta, calls = load_golden(name, GOLDEN_DIR, calls=True)
        nf_s = defaultdict(int)
        seen_s = defaultdict(lambda: defaultdict(int))
        first_s = {}     # (cls, attr) -> first value in THIS scenario (dynamic = changes within a run)
        for c in calls:
            classes[c["cls"]] = c["module"]
            nf_s[c["cls"]] += 1
            for k, v in c["hidden"].items():
                seen_s[c["cls"]][k] += 1
                h = hidden[c["cls"]][k]
                h["kinds"].add(_kind(v))
                h["configs"].add(sc.config)
                key = (c["cls"], k)
                if key not in first_s:
                    first_s[key] = v
                elif not h["dynamic"] and not _same(first_s[key], v):
                    h["dynamic"] = True
            reads[c["cls"]].update(c["reads"])
            for var, r in c["contains"].items():
                contains[c["cls"]][var].add(bool(r))
        # attributes that are absent (unset trait, e.g. Float(None)) in some frames and set in
        # others are one-shot latches: dynamic state.
        for cls, keys in seen_s.items():
            for k, cnt in keys.items():
                if cnt < nf_s[cls]:
                    hidden[cls][k]["dynamic"] = True
                    hidden[cls][k]["latch"] = True
        for key, d in meta["kiosk_contains"].items():
            cls, var = key.split("|", 1)
            for r in d:
                contains[cls][var].add(r == "True")
    return hidden, reads, contains, classes


# ----------------------------------------------------------------------------- static part
PATTERNS = {
    "if/while/ternary on values": "branch",
    "builtin min/max/abs/sum": "builtin",
    "math.* / np.* scalar math": "math",
    "limit()": "limit",
    "Afgen call (*TB(...))": "afgen",
    "augmented assignment (+= etc.)": "augassign",
    "subscript assignment": "subassign",
    "container mutation (.append/.pop/...)": "mutate",
    "assert / raise": "assert",
    "string compare / string state": "string",
    "date logic": "date",
    "kiosk membership (`in kiosk`)": "contains",
    "float()/int() cast": "cast",
    "self.<attr> assignment outside templates": "selfattr",
}
_MUTATORS = {"append", "appendleft", "pop", "popleft", "extend", "insert", "remove", "clear", "update"}


class _Scanner(ast.NodeVisitor):
    def __init__(self, lines, offset):
        self.hits = defaultdict(list)
        self.lines = lines
        self.offset = offset
        self.func = None

    def _hit(self, kind, node):
        ln = node.lineno + self.offset
        src = self.lines[node.lineno - 1].strip() if node.lineno - 1 < len(self.lines) else ""
        self.hits[kind].append((ln, self.func, src[:110]))

    def visit_FunctionDef(self, node):
        prev, self.func = self.func, node.name
        self.generic_visit(node)
        self.func = prev

    def visit_If(self, node):
        self._hit("branch", node)
        self.generic_visit(node)

    def visit_While(self, node):
        self._hit("branch", node)
        self.generic_visit(node)

    def visit_IfExp(self, node):
        self._hit("branch", node)
        self.generic_visit(node)

    def visit_Call(self, node):
        f = node.func
        if isinstance(f, ast.Name):
            if f.id in ("min", "max", "abs", "sum"):
                self._hit("builtin", node)
            elif f.id == "limit":
                self._hit("limit", node)
            elif f.id in ("float", "int"):
                self._hit("cast", node)
            elif f.id in ("sqrt", "exp", "log", "cos", "sin", "asin", "acos", "tan", "atan", "log10"):
                self._hit("math", node)
        elif isinstance(f, ast.Attribute):
            if isinstance(f.value, ast.Name) and f.value.id in ("math", "np", "numpy"):
                self._hit("math", node)
            elif f.attr.endswith("TB") or f.attr.endswith("FTB") or f.attr in ("NINFTB",):
                self._hit("afgen", node)
            elif f.attr in _MUTATORS:
                self._hit("mutate", node)
            elif f.attr in ("SMfromPF", "CONDfromPF", "PFfromSM", "MFPfromPF"):
                self._hit("afgen", node)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        self._hit("augassign", node)
        self.generic_visit(node)

    def visit_Assign(self, node):
        for t in node.targets:
            if isinstance(t, ast.Subscript):
                self._hit("subassign", node)
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self" \
                    and t.attr not in ("states", "rates", "params", "kiosk") and self.func != "initialize":
                self._hit("selfattr", node)
        self.generic_visit(node)

    def visit_Assert(self, node):
        self._hit("assert", node)
        self.generic_visit(node)

    def visit_Raise(self, node):
        self._hit("assert", node)
        self.generic_visit(node)

    def visit_Compare(self, node):
        consts = [c for c in [node.left, *node.comparators] if isinstance(c, ast.Constant)]
        if any(isinstance(c.value, str) for c in consts):
            self._hit("string", node)
        for op, c in zip(node.ops, node.comparators):
            if isinstance(op, (ast.In, ast.NotIn)):
                src = ast.unparse(c)
                if "kiosk" in src or src in ("k", "self.kiosk") or "parvalues" in src:
                    self._hit("contains", node)
        self.generic_visit(node)

    def visit_Name(self, node):
        if node.id in ("date", "datetime", "timedelta"):
            self._hit("date", node)
        self.generic_visit(node)


def static_audit(class_modules: dict[str, str]):
    """Scan each used class (and the module-level helper functions of its module)."""
    out = {}
    helpers_done = set()
    for cls_name, mod_name in sorted(class_modules.items(), key=lambda kv: (kv[1], kv[0])):
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)
        src, start = inspect.getsourcelines(cls)
        tree = ast.parse(textwrap.dedent("".join(src)))
        sc = _Scanner([l.rstrip("\n") for l in src], start - 1)
        sc.visit(tree)
        out[(mod_name, cls_name)] = sc.hits
        if mod_name not in helpers_done:
            helpers_done.add(mod_name)
            msrc = inspect.getsource(mod)
            mtree = ast.parse(msrc)
            lines = msrc.splitlines()
            for node in mtree.body:
                if isinstance(node, ast.FunctionDef):
                    s2 = _Scanner(lines, 0)
                    s2.visit(node)
                    if s2.hits:
                        out[(mod_name, f"def {node.name}()")] = s2.hits
    return out


# ----------------------------------------------------------------------------- report
def write_report(path=HERE / "AUDIT.md"):
    hidden, reads, contains, classes = runtime_audit()
    # also scan helper modules used by the 8.1 stack
    extra = {"SoilProfile": "pcse_ref.soil.soil_profile", "SoilLayer": "pcse_ref.soil.soil_profile"}
    static = static_audit({**classes, **extra})
    util_hits = static_audit({}) or {}
    L = ["# Phase 0 audit: hidden state, kiosk membership, batching hazards", "",
         "Generated by `python -m harness.audit` from the golden recordings of all "
         f"{len(SCENARIOS)} scenarios plus a static AST scan of the {len(classes)} SimulationObject classes "
         "the six WOFOST 8.1 configs actually instantiate.", ""]

    # 1. hidden state
    L += ["## 1. Hidden state (outside the state/rate templates)", "",
          "Every attribute below must become a registered tensor (plan §2, item 7). "
          "**dynamic** = its value changed within at least one run (true state); "
          "**static** = constant after initialize (derived parameter/config, still per-env).", ""]
    L += ["| Class | Attribute | Kind | Dynamic | Configs |", "|---|---|---|---|---|"]
    n_dyn = 0
    for cls in sorted(hidden):
        for k in sorted(hidden[cls]):
            h = hidden[cls][k]
            n_dyn += h["dynamic"]
            cfg = "all" if len(h["configs"]) == 6 else ", ".join(sorted(c.replace("Wofost81_", "") for c in h["configs"]))
            dyn = ("**dynamic** (latch: unset→set)" if h["latch"] else "**dynamic**") if h["dynamic"] else "static"
            L.append(f"| {cls} | `{k}` | {', '.join(sorted(h['kinds']))} | {dyn} | {cfg} |")
    L += ["", f"Total: {sum(len(v) for v in hidden.values())} hidden attributes, {n_dyn} dynamic.", ""]

    # 2. kiosk membership
    L += ["## 2. Kiosk membership checks (`\"X\" in kiosk`)", "",
          "A check that returned **both True and False** depends on whether the crop currently exists: "
          "it must become an explicit `crop_active` mask (plan §2, item 9). A check with one constant result is "
          "structural (config-level) and can stay a Python-level decision.", "",
          "| Class | Variable | Results seen | Classification |", "|---|---|---|---|"]
    engine_checks = contains.pop(None, {}) or contains.pop("None", {})
    for cls in sorted(contains, key=str):
        for var in sorted(contains[cls]):
            r = contains[cls][var]
            klass = "**presence → mask**" if len(r) == 2 else "structural"
            L.append(f"| {cls} | `{var}` | {sorted(r)} | {klass} |")
    L += ["", "Engine-level checks made outside any module (output collection through "
          "`Engine.get_variable`, which tests kiosk membership before searching the tree): "
          f"{len(engine_checks)} variables. Not model logic; the batched output collection reads from "
          "registered tensors with an explicit crop-active mask. Presence-dependent among them: "
          + ", ".join(f"`{v}`" for v, r in sorted(engine_checks.items()) if len(r) == 2) + ".", ""]

    # 3. static hazards summary
    L += ["## 3. Static scan: batching hazards per class", "",
          "Counts per pattern (see plan §2). Line numbers refer to `reference/pcse_ref` (identical to "
          "`pcse/pcse` at freeze time).", ""]
    kinds = list(PATTERNS.values())
    L += ["| Module | Class/function | " + " | ".join(kinds) + " |",
          "|---|---|" + "---|" * len(kinds)]
    totals = defaultdict(int)
    for (mod, cls), hits in sorted(static.items()):
        row = []
        for k in kinds:
            row.append(str(len(hits.get(k, []))) if hits.get(k) else "")
            totals[k] += len(hits.get(k, []))
        L.append(f"| {mod.replace('pcse_ref.', '')} | {cls} | " + " | ".join(row) + " |")
    L.append("| **total** | | " + " | ".join(str(totals[k]) for k in kinds) + " |")
    L += ["", "Legend: " + "; ".join(f"`{v}` = {k}" for k, v in PATTERNS.items()), ""]

    # 4. detailed listings for the critical kinds
    L += ["## 4. Detailed listings", ""]
    for kind, title in [("selfattr", "Assignments to `self.<attr>` outside `initialize` (hidden-state mutation)"),
                        ("contains", "Membership checks in source"),
                        ("augassign", "Augmented assignments (in place on tensors; must be rewritten)"),
                        ("subassign", "Subscript assignments (in place; must be rewritten)"),
                        ("mutate", "Container mutation"),
                        ("assert", "assert / raise (become per-env violation masks)"),
                        ("string", "String comparisons / string states"),
                        ("date", "Date logic")]:
        L += [f"### {title}", ""]
        any_hit = False
        for (mod, cls), hits in sorted(static.items()):
            for ln, fn, src in hits.get(kind, []):
                any_hit = True
                L.append(f"- `{mod.replace('pcse_ref.', '')}:{ln}` {cls}.{fn}: `{src}`")
        if not any_hit:
            L.append("- (none)")
        L.append("")

    # 5. kiosk reads per class (dependency map)
    L += ["## 5. Kiosk reads per class (inter-module dependency map)", ""]
    for cls in sorted(reads):
        L.append(f"- **{cls}**: {', '.join(sorted(reads[cls])) or '(none)'}")
    L.append("")
    path.write_text("\n".join(L))
    return path, hidden, contains, static


if __name__ == "__main__":
    p, hidden, contains, static = write_report()
    print("wrote", p)
