"""Run one agent on one scenario for one season and write the episode log.

Usage (from the repository root)::

    python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent standard_practice
    python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent do_nothing

The scenario is a wofost_gym YAML config (one field, weekly steps, prices as reward weights). The
season's year comes from ``--year`` (default: the scenario's file name suffix, e.g. 2016). The log
goes to ``results/<scenario>/<agent>.json``: one entry per week with date, observation, action and
reward, plus the season total, which is the score in USD per hectare.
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

import torch  # noqa: E402
from wofost_gym import WofostEnv, load_config  # noqa: E402

from cropbench.agents import AGENTS  # noqa: E402


def run_episode(env: WofostEnv, agent, year: int) -> dict:
    agent.reset()
    obs, _ = env.reset(options={"years": year})
    names = [v.name for v in env.cfg.observation.variables]
    weeks, total = [], 0.0
    while True:
        date = env.engine.day.dates()[0]
        seen = [round(float(x), 3) for x in obs[0]]  # what the agent saw this week
        a = agent.act(obs[0], date, env)
        obs, reward, term, trunc, info = env.step(torch.tensor([a]))
        r = float(reward[0])
        total += r
        weeks.append({"week": len(weeks), "date": date.isoformat(), "obs": dict(zip(names, seen)),
                      "action": env.action_names[a], "reward": round(r, 2)})
        if bool(term[0] or trunc[0]):
            break
    return {"year": year, "weeks": weeks, "total_reward": round(total, 2), "final_yield_kg_ha": round(float(env._prev_yield[0]), 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True, help="scenario YAML (wofost_gym config)")
    ap.add_argument("--agent", required=True, choices=sorted(AGENTS))
    ap.add_argument("--year", type=int, default=None, help="campaign start year; default: from the scenario name")
    ap.add_argument("--out", default=None, help="default: results/<scenario>/<agent>.json")
    a = ap.parse_args(argv)

    scenario = Path(a.scenario)
    year = a.year if a.year is not None else int(scenario.stem.rsplit("_", 1)[-1])
    env = WofostEnv(load_config(scenario))
    assert env.num_envs == 1, "a scenario is one field"
    result = run_episode(env, AGENTS[a.agent](), year)
    result = {"scenario": scenario.stem, "agent": a.agent, **result}

    out = Path(a.out) if a.out else ROOT / "results" / scenario.stem / f"{a.agent}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    acted = [w for w in result["weeks"] if w["action"] != "noop"]
    print(f"{a.agent} on {scenario.stem}: {len(result['weeks'])} weeks, yield {result['final_yield_kg_ha']:,.0f} kg/ha, "
          f"reward {result['total_reward']:,.2f} USD/ha")
    for w in acted:
        print(f"  {w['date']}  {w['action']:<20} DVS {w['obs']['DVS']:.2f}")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
