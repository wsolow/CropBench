"""Batch properties: permutation invariance, environment independence, duplicates, dtype and
device. All runs use N >= 2."""
import pytest
import torch

import harness
from harness.batch_trace import run_group, compare_scenario
from harness.inputs import build_inputs
from harness.scenarios import batch_groups

CFG, GRP = "Wofost81_NWLP_CWB_CNB", "NL_1976"
SCS = batch_groups()[(CFG, GRP)]


def _run(scs, dtype=torch.float64, device="cpu", overrides=None):
    built = [build_inputs(sc, "pcse") for sc in scs]
    eng = built[0][0]([b[1] for b in built], built[0][2], [b[3] for b in built],
                      dtype=dtype, device=device, param_overrides=overrides)
    traj = []
    while not eng.flag_terminate:
        eng._run()
        traj.append(torch.stack([eng.kiosk["SM"], eng.crop.so_dynamics.states.TWSO,
                                 eng.crop.lv_dynamics.states.LAI]).cpu())
    return eng, torch.stack(traj)          # (T, 3, N)


def test_permutation_invariance():
    _, a = _run(SCS)
    perm = [2, 0, 1]
    _, b = _run([SCS[i] for i in perm])
    for j, i in enumerate(perm):
        assert torch.equal(a[:, :, i], b[:, :, j])


def test_environment_independence():
    """Changing env 0's parameters leaves the other envs bit-identical."""
    eng0, a = _run(SCS)
    tsum1 = eng0.parameterprovider.tensor("TSUM1").clone()
    tsum1[0] = tsum1[0] * 1.1
    _, b = _run(SCS, overrides={"TSUM1": tsum1})
    assert not torch.equal(a[:, :, 0], b[:, :, 0])
    assert torch.equal(a[:, :, 1:], b[:, :, 1:])


def test_duplicate_envs_identical_and_n_independent():
    _, a = _run([SCS[0], SCS[0]])
    assert torch.equal(a[:, :, 0], a[:, :, 1])
    _, b = _run([SCS[0], SCS[1], SCS[0]])
    assert torch.equal(a[:, :, 0], b[:, :, 0])


def test_float32_default_close_to_oracle():
    eng, _ = _run(SCS, dtype=torch.float32)
    assert eng.ctx.dtype == torch.float32
    assert eng.crop.so_dynamics.states.TWSO.dtype == torch.float32
    import harness.recorder as R
    for i, sc in enumerate(SCS):
        _, meta, _ = R.load_golden(sc.name, harness.GOLDEN_DIR)
        gold = meta["output_vars"][-1]
        got = eng.get_output_env(i)[-1]
        for k in ("TAGP", "LAI", "SM"):
            if gold.get(k) is not None:
                assert got[k] == pytest.approx(gold[k], rel=2e-3, abs=1e-3), (sc.name, k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_matches_oracle_float64():
    eng, scs, dfs = run_group(CFG, GRP, dtype=torch.float64, device="cuda")
    assert eng.kiosk["SM"].device.type == "cuda"
    for sc, df in zip(scs, dfs):
        r = compare_scenario(sc.name, df)
        assert r["ok"], (sc.name, r["first"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_cpu_parity_float32():
    _, a = _run(SCS, dtype=torch.float32)
    _, b = _run(SCS, dtype=torch.float32, device="cuda")
    assert torch.allclose(a, b, rtol=1e-4, atol=1e-4)
