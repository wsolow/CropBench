"""Phases 3-7: batched PCSE reproduces the oracle on all golden scenarios.

Each (config, group) batch group runs as ONE heterogeneous batch (one env per scenario: different
crops/varieties, soils, sites, parameter overrides and management; shared calendar and weather).
For every scenario the full daily trace (every state, rate and hidden variable of every
component), the daily OUTPUT_VARS, the summary and the terminal output must match the oracle at
rtol = atol = 1e-9 (float64, CPU).

Documented comparison rules (harness/batch_trace.py): skipped bookkeeping columns, unset traits
(None) vs declared defaults, leaf classes < 1e-12 kg/ha, and knife-edge scenarios which may follow
the oracle's alternate trajectory (harness/scenarios.py: KNIFE_EDGE).
"""
import pytest
import torch

import harness
from harness import GOLDEN_DIR
from harness.batch_trace import run_group, compare_scenario, compare_outputs
from harness.scenarios import batch_groups, KNIFE_EDGE

GROUPS = sorted(batch_groups())


@pytest.mark.parametrize("key", GROUPS, ids=[f"{c}-{g}" for c, g in GROUPS])
def test_batch_group_matches_oracle(key):
    config, group = key
    eng, scs, dfs = run_group(config, group, dtype=torch.float64)
    assert len(scs) >= 2
    failures = {}
    for i, (sc, df) in enumerate(zip(scs, dfs)):
        res = compare_scenario(sc.name, df)
        outs = compare_outputs(sc.name, eng, i)
        ok = res["ok"] and not any(outs.values())
        if not ok and sc.name in KNIFE_EDGE:
            alt = GOLDEN_DIR / "_alt"
            res = compare_scenario(sc.name, df, golden_dir=alt)
            outs = compare_outputs(sc.name, eng, i, golden_dir=alt)
            ok = res["ok"] and not any(outs.values())
        if not ok:
            failures[sc.name] = (res["first"], res["missing"][:5], {k: v[:2] for k, v in outs.items() if v})
        assert res["n_compared"] > 150
    viol = {k: v.nonzero().flatten().tolist() for k, v in eng.ctx.violations.items() if bool(v.any())}
    assert not failures, failures
    assert not viol, viol
