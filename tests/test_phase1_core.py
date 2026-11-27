"""Phase 1: batched core infrastructure (templates, kiosk, masks, ops, BatchAfgen, astro).

Always N >= 2 (N = 1 would hide builtin min/max and ``if`` bugs).
"""
import datetime as dt
import math
import random

import pytest
import torch

import harness  # noqa: F401  (sys.path fix)
from harness import CROP_PARAM_DIR

import pcse_ref.util as putil   # scalar reference helpers (oracle)
from pcse.base import VariableKiosk, StatesTemplate, RatesTemplate, ParamTemplate, SimulationObject
from pcse.base.parameter_providers import ParameterProvider, BatchParameterProvider
from pcse.batch import BatchContext, BatchAfgen, ops
from pcse.batch.traits import Float, Int, Bool, Date, Enum, Tensor, Afgen
from pcse.batch.astro import astro as astro_b, daylength as daylength_b
from pcse.decorators import prepare_rates, prepare_states

DT = torch.float64


def ctx(n=3):
    return BatchContext(n, dtype=DT)


# ----------------------------------------------------------------------------- templates
class _S(StatesTemplate):
    A = Float(-99.)
    B = Int(0)
    C = Bool(False)
    D = Date()
    E = Enum(["x", "y"])
    T = Tensor()


class _R(RatesTemplate):
    RA = Float(-99.)
    RT = Tensor()


def test_states_broadcast_and_kinds():
    c = ctx(3)
    k = VariableKiosk(c)
    s = _S(k, publish=["A"], A=1.5, B=2, C=True, D=dt.date(2000, 1, 2), E="y",
           T=torch.zeros(3, 4, dtype=DT))
    assert s.A.shape == (3,) and s.A.dtype == DT and torch.all(s.A == 1.5)
    assert s.C.dtype == torch.bool and bool(s.C.all())
    assert s.D.dtype == torch.int64 and int(s.D[0]) == dt.date(2000, 1, 2).toordinal()
    assert int(s.E[1]) == 1
    assert torch.equal(k["A"], s.A)              # published
    s.A = torch.tensor([1., 2., 3.], dtype=DT)
    assert torch.equal(k["A"], s.A)              # republished on assignment
    assert s.decode("D", 0) == "2000-01-02" and s.decode("E", 2) == "y"


def test_states_missing_initial_value_raises():
    with pytest.raises(Exception):
        _S(VariableKiosk(ctx()), A=1.)


def test_kiosk_rejects_duplicates():
    k = VariableKiosk(ctx())
    _S(k, A=1, B=1, C=False, D=None, E=None, T=None)
    with pytest.raises(Exception):
        _S(k, A=1, B=1, C=False, D=None, E=None, T=None)


def test_rates_zerofy_and_mask():
    c = ctx(3)
    r = _R(VariableKiosk(c), publish=["RA"])
    assert torch.all(r.RA == 0) and r.RT is None
    old = r.snapshot()
    r.RA = torch.tensor([1., 2., 3.], dtype=DT)
    r.RT = torch.ones(3, 2, dtype=DT)
    m = torch.tensor([True, False, True])
    r.apply_mask(m, old)
    assert r.RA.tolist() == [1., 0., 3.]               # inactive float rates -> 0
    assert torch.isnan(r.RT[1]).all() and r.RT[0].eq(1).all()  # tensor rates keep old (None -> NaN)
    r.zerofy()
    assert torch.all(r.RA == 0) and r.RT is not None    # tensor rates not zerofied


def test_states_reset_masked():
    c = ctx(3)
    s = _S(VariableKiosk(c), A=1., B=0, C=False, D=None, E="x", T=torch.zeros(3, 2, dtype=DT))
    s.A = torch.tensor([5., 6., 7.], dtype=DT)
    s.reset(torch.tensor([False, True, False]), {"A": 0., "E": "y"})
    assert s.A.tolist() == [5., 0., 7.] and s.E.tolist() == [0, 1, 0]


# ----------------------------------------------------------------------------- decorator masks
class _Obj(SimulationObject):
    _hidden = ("H",)

    class StateVariables(StatesTemplate):
        X = Float(0.)

    class RateVariables(RatesTemplate):
        RX = Float(0.)

    def initialize(self, day, kiosk):
        self.states = self.StateVariables(kiosk, X=0.)
        self.rates = self.RateVariables(kiosk)
        self.H = self._as_tensor(0.)
        self._mask_key = "test"

    @prepare_rates
    def calc_rates(self, day, drv):
        self.rates.RX = self.rates.RX + 1.
        self.H = self.H + 10.

    @prepare_states
    def integrate(self, day, delt=1.):
        self.states.X = self.states.X + self.rates.RX


def test_decorators_apply_activity_mask():
    c = ctx(4)
    c.masks["test"] = torch.tensor([True, False, True, False])
    o = _Obj(dt.date(2000, 1, 1), VariableKiosk(c))
    o.calc_rates(None, None)
    o.integrate(None)
    assert o.rates.RX.tolist() == [1, 0, 1, 0]
    assert o.states.X.tolist() == [1, 0, 1, 0]
    assert o.H.tolist() == [10, 0, 10, 0]           # hidden state masked too
    c.masks["env"] = torch.tensor([True, True, False, True])  # terminated env frozen
    c.masks["test"] = torch.ones(4, dtype=torch.bool)
    o.calc_rates(None, None)
    o.integrate(None)
    assert o.states.X.tolist() == [3, 1, 1, 1]   # env 2 terminated: frozen


# ----------------------------------------------------------------------------- ops
@pytest.mark.parametrize("vals", [(1., 2.), (2., 1.), (1., 1.), (-0., 0.)])
def test_tmin_tmax_tie_semantics(vals):
    a, b = vals
    ta, tb = torch.tensor([a, a], dtype=DT), torch.tensor([b, b], dtype=DT)
    assert ops.tmin(ta, tb)[0].item() == min(a, b) and math.copysign(1, ops.tmin(ta, tb)[0].item()) == math.copysign(1, min(a, b))
    assert ops.tmax(ta, tb)[0].item() == max(a, b) and math.copysign(1, ops.tmax(ta, tb)[0].item()) == math.copysign(1, max(a, b))


@pytest.mark.parametrize("v", [-1., 0., 0.5, 1., 2.])
def test_limit_matches_scalar(v):
    t = torch.tensor([v, v], dtype=DT)
    assert ops.limit(0., 1., t)[0].item() == putil.limit(0., 1., v)


def test_safe_ops_finite_gradients():
    x = torch.tensor([0., 4.], dtype=DT, requires_grad=True)
    y = ops.safe_sqrt(x).sum() + ops.safe_div(torch.ones(2, dtype=DT), x).sum()
    (g,) = torch.autograd.grad(y, x)
    assert torch.isfinite(g).all()


def test_seq_sum_is_sequential_fold():
    # NB: Python >= 3.12 builtin sum() of floats is compensated (Neumaier), not a plain fold
    import functools, operator
    rnd = random.Random(1)
    vals = [rnd.uniform(-1, 1) * 10 ** rnd.randint(-8, 8) for _ in range(300)]
    t = torch.tensor([vals, vals[::-1]], dtype=DT)
    assert ops.seq_sum(t, dim=1)[0].item() == functools.reduce(operator.add, vals, 0.0)
    assert ops.seq_sum(t, dim=1)[1].item() == functools.reduce(operator.add, vals[::-1], 0.0)


# ----------------------------------------------------------------------------- BatchAfgen
def _crop_tables():
    import yaml
    out = []
    for f in sorted(CROP_PARAM_DIR.glob("*.yaml")):
        if f.name == "crops.yaml":
            continue
        d = yaml.safe_load(f.read_text())
        for vname, var in d["CropParameters"]["Varieties"].items():
            for pname, pv in var.items():
                if pname.endswith("TB") and isinstance(pv, list) and isinstance(pv[0], list):
                    out.append((f"{f.stem}.{vname}.{pname}", pv[0]))
    return out


def test_afgen_matches_scalar_on_all_crop_tables():
    tables = _crop_tables()
    assert len(tables) > 1000
    rnd = random.Random(0)
    for start in range(0, len(tables), 200):
        chunk = tables[start:start + 200]
        b = BatchAfgen.from_tables([t for _, t in chunk], dtype=DT)
        scal = [putil.Afgen(t) for _, t in chunk]
        for _ in range(6):
            q = []
            for s in scal:
                xs = s.x_list
                choice = rnd.random()
                if choice < 0.3:
                    q.append(rnd.choice(xs))                      # exactly at a knot
                elif choice < 0.4:
                    q.append(xs[0] - rnd.uniform(0, 10))           # below range
                elif choice < 0.5:
                    q.append(xs[-1] + rnd.uniform(0, 10))          # above range
                else:
                    q.append(rnd.uniform(xs[0], xs[-1]))
            out = b(torch.tensor(q, dtype=DT))
            for i, (s, qq) in enumerate(zip(scal, q)):
                assert out[i].item() == s(qq), (chunk[i][0], qq)


def test_afgen_heterogeneous_lengths_and_padding():
    b = BatchAfgen.from_tables([[0, 0, 1, 1], [0, 0, 1, 2, 2, 3, 3, 3.5]], dtype=DT)
    out = b(torch.tensor([10., 2.5], dtype=DT))
    assert out.tolist() == [1., putil.Afgen([0, 0, 1, 2, 2, 3, 3, 3.5])(2.5)]


def test_afgen_gradcheck():
    x = torch.tensor([[0., 1., 2., 4.], [0., 0.5, 3., 5.]], dtype=DT, requires_grad=True)
    y = torch.tensor([[0., 2., 1., 3.], [1., 1., 2., 0.]], dtype=DT, requires_grad=True)
    q = torch.tensor([1.3, 4.1], dtype=DT, requires_grad=True)

    def f(x, y, q):
        return BatchAfgen(x, y, torch.tensor([4, 4]))(q)
    assert torch.autograd.gradcheck(f, (x, y, q))


def test_afgen_override_from_flat_tensor():
    flat = torch.tensor([[0., 0., 2., 4.], [0., 1., 2., 1.]], dtype=DT, requires_grad=True)
    v = BatchAfgen.from_tensor(flat=flat)(torch.tensor([1., 1.], dtype=DT))
    assert v.tolist() == [2., 1.]
    (g,) = torch.autograd.grad(v.sum(), flat)
    assert g.abs().sum() > 0


# ----------------------------------------------------------------------------- astro
@pytest.mark.parametrize("day", [dt.date(1985, 1, 1), dt.date(1985, 6, 21), dt.date(1976, 9, 30)])
def test_astro_matches_scalar(day):
    lats = [51.97, -33.5, 0.0, 66.0]
    rad = [8e6, 2.5e7, 1.2e7, 3e6]
    a = astro_b(day, torch.tensor(lats, dtype=DT), torch.tensor(rad, dtype=DT))
    for i, (lat, r) in enumerate(zip(lats, rad)):
        s = putil.astro(day, lat, r)
        for k in s._fields:
            assert getattr(a, k)[i].item() == pytest.approx(getattr(s, k), rel=1e-12, abs=1e-12), (k, lat)
        assert daylength_b(day, torch.tensor(lats, dtype=DT))[i].item() == pytest.approx(
            putil.daylength(day, lat), rel=1e-12)


# ----------------------------------------------------------------------------- parameters
def test_batch_parameter_provider_values_and_override_grad():
    c = ctx(2)
    pps = [ParameterProvider(sitedata={"A": 1.0, "TB": [0, 0, 1, 1]}),
           ParameterProvider(sitedata={"A": 2.0, "TB": [0, 1, 1, 2]})]
    bpp = BatchParameterProvider(pps, c)

    class P(ParamTemplate):
        A = Float()
        TB = Afgen()
    p = P(bpp)
    assert p.A.tolist() == [1., 2.]
    assert p.TB(torch.tensor([0.5, 0.5], dtype=DT)).tolist() == [0.5, 1.5]
    t = torch.tensor([3., 4.], dtype=DT, requires_grad=True)
    bpp.set_override("A", t)
    p2 = P(bpp)
    assert p2.A is t or p2.A.grad_fn is not None or p2.A.requires_grad
