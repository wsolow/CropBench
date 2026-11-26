"""AST lint rules for the converted (batched) PCSE components (plan §2 items 2, 7, 12).

* no augmented assignment (``x += y`` mutates tensors in place: breaks autograd and aliasing)
* no subscript assignment outside ``initialize`` (in-place writes)
* no builtin ``min``/``max`` (wrong on tensors; use ops.tmin/tmax)
* no ``float()``/``int()``/``.item()`` on model values in the simulation methods
* no ``math.*`` on model values (use torch / pcse.batch.ops)
* no assignment of unregistered ``self.<attr>`` outside ``initialize``: hidden state must be
  declared in ``_hidden`` (so it is masked, reset and detached)
"""
import ast
import importlib
import inspect
import textwrap

import pytest

import harness  # noqa: F401

CONVERTED = {
    "pcse.crop.wofost81": ["Wofost81"],
    "pcse.crop.wofost.phenology": ["Vernalisation", "DVS_Phenology"],
    "pcse.crop.wofost.partitioning": ["DVS_Partitioning_N"],
    "pcse.crop.wofost.respiration": ["WOFOST_Maintenance_Respiration"],
    "pcse.crop.wofost.stem_dynamics": ["WOFOST_Stem_Dynamics"],
    "pcse.crop.wofost.storage_organ_dynamics": ["WOFOST_Storage_Organ_Dynamics"],
    "pcse.crop.wofost.root_dynamics": ["WOFOST_Root_Dynamics"],
    "pcse.crop.wofost.leaf_dynamics": ["WOFOST_Leaf_Dynamics_N"],
    "pcse.crop.wofost.assimilation": ["WOFOST81_Assimilation", "assim8_batch", "totass8_batch"],
    "pcse.crop.wofost.evapotranspiration": ["EvapotranspirationWrapper", "EvapotranspirationCO2",
                                            "EvapotranspirationCO2Layered", "SWEAF_batch"],
    "pcse.crop.wofost.n_dynamics": ["N_Crop_Dynamics"],
    "pcse.crop.wofost.n_demand_uptake": ["N_Demand_Uptake"],
    "pcse.crop.wofost.n_stress": ["N_Stress"],
    "pcse.soil.classic_waterbalance": ["WaterbalancePP", "WaterbalanceFD"],
    "pcse.soil.n_soil_dynamics": ["N_PotentialProduction", "N_Soil_Dynamics"],
    "pcse.soil.multilayer_waterbalance": ["WaterBalanceLayered"],
    "pcse.soil.snomin": ["SNOMIN"],
    "pcse.soil.soil_profile": ["BatchSoilProfile"],
}
# methods allowed to use Python scalars / casts (construction, decoding)
EXEMPT_CAST = {"initialize", "trace_value", "layer_dicts", "__init__", "_mfp_curve", "validate_max_rooting_depth"}
MODEL_ROOTS = {"p", "k", "s", "r", "drv", "kk", "rates", "states", "params", "self"}

ITEMS = [(m, c) for m, cs in CONVERTED.items() for c in cs]


def _tree(mod, name):
    obj = getattr(importlib.import_module(mod), name)
    src = textwrap.dedent(inspect.getsource(obj))
    return obj, ast.parse(src)


def _root(node):
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.value if not isinstance(node, ast.Call) else node.func
    return node.id if isinstance(node, ast.Name) else None


def _functions(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            yield node


@pytest.mark.parametrize("mod,name", ITEMS)
def test_no_augmented_assignment(mod, name):
    _, tree = _tree(mod, name)
    bad = [ast.unparse(n)[:80] for n in ast.walk(tree) if isinstance(n, ast.AugAssign)]
    assert not bad, bad


@pytest.mark.parametrize("mod,name", ITEMS)
def test_no_subscript_assignment_outside_initialize(mod, name):
    _, tree = _tree(mod, name)
    bad = []
    for fn in _functions(tree):
        if fn.name in ("initialize", "__init__"):
            continue
        # local Python containers (lists of per-layer tensors, dicts) may be filled by index
        local_containers = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign) and isinstance(n.value, (ast.List, ast.ListComp, ast.Dict, ast.DictComp)) \
                    or isinstance(n, ast.Assign) and isinstance(n.value, ast.BinOp) and isinstance(n.value.left, ast.List) \
                    or isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) \
                    and n.value.func.id == "dict":
                for t in n.targets:
                    for tt in (t.elts if isinstance(t, ast.Tuple) else [t]):
                        if isinstance(tt, ast.Name):
                            local_containers.add(tt.id)
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Subscript) for t in n.targets):
                base = n.targets[0]
                while isinstance(base, ast.Subscript):
                    base = base.value
                if isinstance(base, ast.Name) and base.id in local_containers:
                    continue
                tgt = ast.unparse(n.targets[0])
                if tgt.startswith("ctx.masks[") or tgt.startswith("self.ctx.masks["):
                    continue   # mask dictionary update (not a tensor write)
                bad.append(f"{fn.name}: {ast.unparse(n)[:80]}")
    assert not bad, bad


@pytest.mark.parametrize("mod,name", ITEMS)
def test_no_builtin_min_max(mod, name):
    _, tree = _tree(mod, name)
    bad = [ast.unparse(n)[:80] for n in ast.walk(tree)
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("min", "max")]
    assert not bad, bad


@pytest.mark.parametrize("mod,name", ITEMS)
def test_no_casts_or_item_on_model_values(mod, name):
    _, tree = _tree(mod, name)
    bad = []
    for fn in _functions(tree):
        if fn.name in EXEMPT_CAST:
            continue
        for n in ast.walk(fn):
            if isinstance(n, ast.Call):
                if isinstance(n.func, ast.Attribute) and n.func.attr == "item":
                    bad.append(f"{fn.name}: {ast.unparse(n)[:80]}")
                if isinstance(n.func, ast.Name) and n.func.id in ("float", "int") and n.args:
                    roots = {_root(a) for a in n.args}
                    if roots & MODEL_ROOTS:
                        bad.append(f"{fn.name}: {ast.unparse(n)[:80]}")
    assert not bad, bad


@pytest.mark.parametrize("mod,name", ITEMS)
def test_no_math_on_model_values(mod, name):
    _, tree = _tree(mod, name)
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and \
                isinstance(n.func.value, ast.Name) and n.func.value.id in ("math", "np", "numpy"):
            roots = {_root(a) for a in n.args}
            names = {x.id for a in n.args for x in ast.walk(a) if isinstance(x, ast.Name)}
            if roots & MODEL_ROOTS or names - {"SCV", "pi", "IDAY", "DEC", "RAD", "ANGLE", "angle"}:
                bad.append(ast.unparse(n)[:80])
    assert not bad, bad


@pytest.mark.parametrize("mod,name", [i for i in ITEMS if not i[1].endswith("_batch")
                                      and i[1] != "BatchSoilProfile"])
def test_hidden_state_is_registered(mod, name):
    cls, tree = _tree(mod, name)
    hidden = set(getattr(cls, "_hidden", ()))
    allowed = hidden | {"_mask_key"}
    bad = []
    for fn in _functions(tree):
        if fn.name in ("initialize", "__init__"):
            continue
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    targets = t.elts if isinstance(t, ast.Tuple) else [t]
                    for tt in targets:
                        if isinstance(tt, ast.Attribute) and isinstance(tt.value, ast.Name) and \
                                tt.value.id == "self" and tt.attr not in allowed:
                            bad.append(f"{fn.name}: self.{tt.attr}")
    assert not bad, bad


def test_audit_hidden_attributes_are_covered():
    """Every hidden (non-template) attribute recorded from the oracle exists as registered tensor
    state (or is explicitly covered) in the batched component of the same class."""
    import harness.audit as A
    hidden, _, _, classes = A.runtime_audit()
    covered_elsewhere = {
        # deferred-finalize dicts: replaced by direct masked updates in the CROP_FINISH handlers
        "_for_finalize",
        # shared SoilProfile object: static properties in BatchSoilProfile, dynamic rooting
        # status / weights are WaterBalanceLayered._status/_Wtop/_Wpot/_Wund
        "soil_profile", "soiln_profile",
        # only used by set_variable()
        "_increments_W",
        # WaterBalanceLayered._default_RD aliases _RDold in scalar PCSE (see class note)
        "_default_RD",
    }
    import pcse.crop.wofost81, pcse.soil.snomin  # noqa
    from pcse.base import SimulationObject

    def all_subclasses(c):
        out = set(c.__subclasses__())
        for s in list(out):
            out |= all_subclasses(s)
        return out
    batched = {(c.__module__, c.__name__): c for c in all_subclasses(SimulationObject)}
    missing = []
    for cls_name, attrs in hidden.items():
        cls = batched[(classes[cls_name].replace("pcse_ref", "pcse", 1), cls_name)]
        for a in attrs:
            if a in covered_elsewhere:
                continue
            if a not in getattr(cls, "_hidden", ()):
                missing.append(f"{cls_name}.{a}")
    assert not missing, missing
