"""The benchmark score: 0 = doing nothing, 1 = the best-known schedule.

    score = (agent - do_nothing) / (best_known - do_nothing), at least 0

per scenario, in USD per hectare, then averaged over the scenarios. The penalties are so large that
one washed-off kg of N would swamp any plain average, so a run that hits one scores 0, and broken
rules are counted next to the score. A score above 1 means the agent beat the search; the
best-known schedule should then be updated.

    python -m cropbench.score               # the test set, from results/<scenario>/<agent>.json
    python -m cropbench.score --per-scenario
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # CropBench
# ./wofost and ./wofost_gym in the repository root would shadow the installed packages.
sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT]

from wofost_gym import load_config  # noqa: E402

from cropbench.catalog import resolve, test_ids  # noqa: E402

RESULTS = ROOT / "results"
MIN_ROOM = 1.0  # USD/ha between doing nothing and best known; with less there is nothing to score


def score(reward: float, do_nothing: float, best_known: float) -> float | None:
    if best_known - do_nothing < MIN_ROOM:
        return None
    return max(0.0, (reward - do_nothing) / (best_known - do_nothing))


def violations(run: dict, reward_cfg) -> dict:
    """Rules broken in a run: kg N/ha applied over the season limit, kg N/ha washed off (losses under a gram count as none).

    Read from the logged actions and rewards. Without a penalty a week's reward is never below minus
    the cost of its inputs (yield doesn't shrink), so anything lower is the runoff penalty."""
    rc, total, over, runoff = reward_cfg, 0.0, 0.0, 0.0
    for w in run["weeks"]:
        kind, _, x = w["action"].partition(":")
        n = float(x) if kind == "fertilization" else 0.0
        cost = rc.fertilizer_cost * n + rc.irrigation_cost * (float(x) if kind == "irrigation" else 0.0)
        total += n
        expected = -cost
        if n and total > rc.max_n:
            over += n
            expected = -rc.threshold_penalty * n
        # a runoff week replaces the reward, including the N limit's penalty
        if rc.runoff_penalty > 0 and w["reward"] < -cost - 0.01 and abs(w["reward"] - expected) > 0.01:
            runoff += -w["reward"] / rc.runoff_penalty
    return {"n_over_limit": round(over, 3), "n_runoff": round(runoff, 3)}


def load(sid: str) -> dict[str, dict]:
    runs = (json.loads(p.read_text()) for p in sorted((RESULTS / sid).glob("*.json")))
    return {r["agent"]: r for r in runs if "total_reward" in r}


def table(sids: list[str]) -> dict[str, dict[str, dict]]:
    """{agent: {scenario: {reward, score, n_over_limit, n_runoff}}}"""
    out: dict[str, dict[str, dict]] = {}
    for sid in sids:
        runs = load(sid)
        if not {"do_nothing", "best_known"} <= set(runs):
            continue
        floor, top = runs["do_nothing"]["total_reward"], runs["best_known"]["total_reward"]
        rc = load_config(resolve(sid)[1]).reward
        for agent, run in runs.items():
            r = run["total_reward"]
            out.setdefault(agent, {})[sid] = {"reward": r, "score": score(r, floor, top), "worse": r < floor - 0.01, **violations(run, rc)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-scenario", action="store_true")
    a = ap.parse_args(argv)
    groups = {g: set(test_ids(g)) for g in ("seen", "held_out_region", "held_out_crop")}
    ids = test_ids()
    rows = table(ids)
    ready = len(rows.get("best_known", {}))
    print(f"{ready} of {len(ids)} test scenarios have a best-known schedule")
    print(f"{'agent':<42}{'runs':>5}{'score':>8}{'seen':>8}{'regions':>8}{'crops':>8}{'< nothing':>11}{'over N limit':>14}{'N runoff':>10}")

    def mean(rs):
        s = [r["score"] for r in rs if r["score"] is not None]
        return f"{sum(s) / len(s):.3f}" if s else "-"

    # an agent that ran only part of the test set is listed last: its mean is over other scenarios
    for agent, per in sorted(rows.items(), key=lambda kv: (len(kv[1]) < ready, -float(mean(kv[1].values()).replace("-", "0")))):
        cells = [mean(r for sid, r in per.items() if sid in g) for g in groups.values()]
        v = per.values()
        print(f"{agent:<42}{len(per):>5}{mean(v):>8}" + "".join(f"{c:>8}" for c in cells)
              + f"{sum(r['worse'] for r in v):>11}{sum(r['n_over_limit'] > 0 for r in v):>14}{sum(r['n_runoff'] > 0 for r in v):>10}")
        if a.per_scenario:
            for sid, r in per.items():
                print(f"    {sid:<30}{r['reward']:>12,.0f}  {'-' if r['score'] is None else format(r['score'], '.2f')}")


if __name__ == "__main__":
    main()
