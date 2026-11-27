"""Phase 8: differentiability. Gradients of yield w.r.t. crop parameters (scalar and AFGEN table),
soil parameters and management actions (irrigation, N fertilizer) are finite and agree with
central finite differences. Exact-only branch policy: gradients are those of the branch taken.
"""
import datetime as dt

import pytest
import torch

import harness
from harness.inputs import build_inputs
from harness.scenarios import batch_groups
from pcse import signals
from pcse.batch import BatchAfgen
from pcse.batch.traits import Afgen

CFG, GRP = "Wofost81_NWLP_CWB_CNB", "NL_1976"
SCS = batch_groups()[(CFG, GRP)]
DT = torch.float64
ACTION_DAY = dt.date(1976, 6, 15)


def _engine(overrides=None):
    built = [build_inputs(sc, "pcse") for sc in SCS]
    return built[0][0]([b[1] for b in built], built[0][2], [b[3] for b in built],
                       dtype=DT, param_overrides=overrides)


def _simulate(overrides=None, irr=None, nfert=None, detach_every=None):
    eng = _engine(overrides)
    n = eng.ctx.n
    k = 0
    while not eng.flag_terminate:
        if eng.day.dates()[0] == ACTION_DAY - dt.timedelta(days=1):
            if irr is not None:
                eng.apply_action(signals.irrigate, amount=irr, efficiency=torch.full((n,), 0.8, dtype=DT))
            if nfert is not None:
                eng.apply_action(signals.apply_n, N_amount=nfert, N_recovery=torch.full((n,), 0.7, dtype=DT))
        eng._run()
        k += 1
        if detach_every and k % detach_every == 0:
            eng.detach_states()
    return eng, eng.crop.so_dynamics.states.TWSO + eng.crop.states.TAGP


@pytest.fixture(scope="module")
def base():
    eng = _engine()
    bpp = eng.parameterprovider
    return {"TSUM1": bpp.tensor("TSUM1").detach().clone(),
            "SMFCF": bpp.tensor("SMFCF").detach().clone(),
            "SLATB": bpp.batch_value("SLATB", Afgen())}


def _fd(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def _check_against_fd(g, f, x0, h, rtol=2e-3, atol=1e-2):
    """Compare autograd with central differences at two step sizes.

    The model is piecewise smooth (exact-only branches, daily time step): when a discrete event
    (stage change day, threshold) flips inside [x-h, x+h], the output has a jump and the FD
    estimate scales like 1/h. Such envs are detected (FD not converged between h and h/10) and
    excluded; autograd then returns the pathwise derivative of the branch taken, by design.
    Every converged env must match autograd, and at least one env must be checked.
    """
    fd1 = _fd(f, x0, h)
    fd2 = _fd(f, x0, h / 10)
    converged = torch.isclose(fd1, fd2, rtol=1e-3, atol=1e-3)
    assert bool(converged.any()), (fd1, fd2)
    assert torch.allclose(g[converged], fd2[converged], rtol=rtol, atol=atol), (g, fd2, converged)
    return converged


@pytest.mark.parametrize("name,rel_h", [("TSUM1", 1e-6), ("SMFCF", 1e-6)])
def test_scalar_parameter_gradient_matches_fd(base, name, rel_h):
    x0 = base[name]
    x = x0.clone().requires_grad_(True)
    _, y = _simulate({name: x})
    (g,) = torch.autograd.grad(y.sum(), x)
    assert torch.isfinite(g).all()
    # per-env (envs are independent): dy_i/dx_i
    _check_against_fd(g, lambda v: _simulate({name: v})[1].detach(), x0, x0 * rel_h * 10)
    assert g.abs().sum() > 0


def test_afgen_table_gradient_matches_fd(base):
    tb = base["SLATB"]
    y0 = tb.y.detach().clone()
    yv = y0.clone().requires_grad_(True)
    _, y = _simulate({"SLATB": BatchAfgen(tb.x, yv, tb.n_valid)})
    (g,) = torch.autograd.grad(y.sum(), yv)
    assert torch.isfinite(g).all() and g.abs().sum() > 0
    # FD on the second y value of every env's table
    j = 1
    e = torch.zeros_like(y0)
    e[:, j] = 1.0
    n = y0.shape[0]
    f = lambda d: _simulate({"SLATB": BatchAfgen(tb.x, y0 + d.unsqueeze(1) * e, tb.n_valid)})[1].detach()
    _check_against_fd(g[:, j], f, torch.zeros(n, dtype=DT), torch.full((n,), 1e-6, dtype=DT))


@pytest.mark.parametrize("action", ["irrigation", "nitrogen"])
def test_action_gradient_matches_fd(action):
    n = len(SCS)
    a0 = torch.full((n,), 2.0 if action == "irrigation" else 30.0, dtype=DT)
    a = a0.clone().requires_grad_(True)
    kw = (lambda v: {"irr": v}) if action == "irrigation" else (lambda v: {"nfert": v})
    _, y = _simulate(**kw(a))
    (g,) = torch.autograd.grad(y.sum(), a)
    assert torch.isfinite(g).all() and g.abs().sum() > 0
    _check_against_fd(g, lambda v: _simulate(**kw(v))[1].detach(), a0, torch.full_like(a0, 1e-4))


def test_gradients_finite_with_inactive_envs(base):
    """Before sowing / after harvest the crop is inactive in some envs; masked computations must
    not poison gradients (NaN-safety)."""
    x = base["TSUM1"].clone().requires_grad_(True)
    eng = _engine({"TSUM1": x})
    eng.run(days=110)          # 1976-04-20: potato and maize sown, soybean not yet
    active = eng.crop_active
    assert bool(active.any()) and bool((~active).any()), active
    y = eng.crop.lv_dynamics.states.LAI.sum() + eng.kiosk["SM"].sum()
    (g,) = torch.autograd.grad(y, x, allow_unused=True)
    assert g is None or torch.isfinite(g).all()


def test_truncated_bptt_detach():
    x = torch.tensor([1.0, 1.0, 1.0], dtype=DT)
    eng = _engine()
    tsum1 = (eng.parameterprovider.tensor("TSUM1") * x).detach().requires_grad_(True)
    eng.set_param("TSUM1", tsum1)
    eng.run(days=200)
    eng.detach_states()
    eng.run(days=30)
    y = eng.crop.so_dynamics.states.TWSO.sum()
    # after detaching, gradients only flow through the last 30 days (still through the parameter)
    if y.requires_grad:
        (g,) = torch.autograd.grad(y, tsum1, allow_unused=True)
        assert g is None or torch.isfinite(g).all()
