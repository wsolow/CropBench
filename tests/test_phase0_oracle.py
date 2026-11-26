"""Phase 0: the frozen oracle and the golden data are trustworthy.

Fast by default; ``pytest --full`` adds exhaustive replay of every module of every scenario.
"""
import hashlib
import json
import subprocess
import sys
from collections import Counter

import pytest

import harness
from harness import GOLDEN_DIR, ROOT
from harness.compare import compare_traces
from harness.recorder import load_golden, run_scenario, _encode_trace
from harness.replay import module_paths, replay
from harness.scenarios import CONFIGS, SCENARIOS, batch_groups

ONE_PER_CONFIG = [f"{c}__NL_8485__ww103" for c in CONFIGS]


def test_oracle_is_unmodified():
    """pcse_ref matches the SHA-256 manifest taken at freeze time."""
    root = ROOT / "reference" / "pcse_ref"
    man = json.loads((ROOT / "reference" / "MANIFEST.sha256.json").read_text())
    now = {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
           for f in sorted(root.rglob("*"))
           if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc"}
    assert now == man


def test_oracle_is_importable_separately():
    import pcse_ref
    assert "reference/pcse_ref" in pcse_ref.__file__


def test_golden_complete():
    for name in SCENARIOS:
        d = GOLDEN_DIR / name
        for f in ("trace.parquet", "calls.pkl.gz", "meta.json"):
            assert (d / f).exists(), f"{name}/{f} missing; run python -m harness.gen_golden"


def test_scenario_coverage():
    """The matrix exercises every lifecycle and management path we must reproduce."""
    finish, starts, signals, state_ev = Counter(), Counter(), Counter(), 0
    for name, sc in SCENARIOS.items():
        _, meta, _ = load_golden(name, GOLDEN_DIR)
        starts[sc.crop.start_type] += 1
        fin = [s for s in meta["signals"] if s["signal"] == "CROP_FINISH"]
        finish[fin[0]["kwargs"].get("finish_type") if fin else "unfinished"] += 1
        for s in meta["signals"]:
            signals[s["signal"]] += 1
            state_ev += s["sender"] == "StateEventsDispatcher"
    assert {"maturity", "harvest", "max_duration", "unfinished"} <= set(finish), finish
    assert {"sowing", "emergence"} <= set(starts)
    for sig in ("CROP_START", "CROP_EMERGED", "CROP_FINISH", "TERMINATE", "IRRIGATE", "APPLY_N",
                "APPLY_N_SNOMIN"):
        assert signals[sig] > 0, sig
    assert state_ev > 0, "no StateEvents fired"
    # every (config, group) batch has >= 2 envs, so batch tests always use N >= 2
    for key, scs in batch_groups().items():
        assert len(scs) >= 2, key


@pytest.mark.parametrize("name", ONE_PER_CONFIG)
def test_golden_deterministic(name):
    """Re-running the recorder reproduces the stored trace bit for bit."""
    rows, calls, meta = run_scenario(SCENARIOS[name])
    df_new, _ = _encode_trace(rows)
    df_old, meta_old, _ = load_golden(name, GOLDEN_DIR)
    for c in meta_old["json_cols"]:
        df_new[c] = df_new[c].map(lambda x: None if x is None else json.loads(x))
    res = compare_traces(df_old, df_new)
    assert res["ok"], res
    assert meta["summary_output"] == meta_old["summary_output"]
    assert meta["terminal_output"] == meta_old["terminal_output"]


@pytest.mark.parametrize("name", ONE_PER_CONFIG)
def test_instrumentation_is_transparent(name):
    """An uninstrumented oracle run (fresh process) gives exactly the recorded outputs."""
    code = f"""
import json, logging, sys
logging.disable(logging.WARNING)
sys.path.insert(0, {str(ROOT / 'tests' / '_path')!r})
import harness
from harness.scenarios import SCENARIOS
from harness.inputs import build_inputs
from harness.recorder import to_plain
M, p, w, a = build_inputs(SCENARIOS[{name!r}])
e = M(p, w, a); e.run_till_terminate()
print(json.dumps({{"out": to_plain(e.get_output()), "summary": to_plain(e.get_summary_output()),
                   "terminal": to_plain(e.get_terminal_output())}}))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd="/tmp")
    assert r.returncode == 0, r.stderr[-2000:]
    plain = json.loads(r.stdout.strip().splitlines()[-1])
    _, meta, _ = load_golden(name, GOLDEN_DIR)
    assert plain["out"] == meta["output_vars"]
    assert plain["summary"] == meta["summary_output"]
    assert plain["terminal"] == meta["terminal_output"]


@pytest.mark.parametrize("name", ONE_PER_CONFIG)
def test_replay_every_module_exact(name):
    """Each module, replayed alone from its recorded inputs, reproduces its recorded outputs
    exactly. This proves the golden data captures every module input (kiosk reads, drv,
    signals, zerofy, shared soil profile, hidden state)."""
    failures = {}
    for path in module_paths(name, GOLDEN_DIR) + ["crop", "soil"]:
        r = replay(name, path)
        if not r["ok"]:
            failures[path] = (r.get("error"), r.get("mismatches", [])[:3])
    assert not failures, failures


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_replay_all_scenarios(name):
    failures = {}
    for path in module_paths(name, GOLDEN_DIR):
        r = replay(name, path)
        if not r["ok"]:
            failures[path] = (r.get("error"), r.get("mismatches", [])[:3])
    assert not failures, failures
