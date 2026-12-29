"""Run one agent on one scenario for one season and write the episode log.

Usage (from the repository root)::

    python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent standard_practice
    python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent do_nothing
    python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent llm --model nvidia/nvidia/nemotron-3.5-super-vl

The scenario is an id such as ``rice_it_2009`` (crop, region and start year; see cropbench/catalog.py)
or a wofost_gym YAML config (one field, weekly steps, prices as reward weights). ``--year`` overrides
the year in the name. The log
goes to ``results/<scenario>/<agent>.json`` (``llm_<model>.json`` for LLM runs): one entry per week
with date, observation, action and reward (plus prompt and reply for LLM runs), and the season
total, which is the score in USD per hectare. Each week also gets ``reward_vs_no_inputs``, the
CropGym-style reward against a crop that got no N and no water (see cropbench/baseline.py).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # CropBench
# ./wofost and ./wofost_gym in the repository root would shadow the installed packages.
sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT]

import torch  # noqa: E402
from wofost_gym import WofostEnv, load_config  # noqa: E402

from cropbench.agents import AGENTS, practice_for  # noqa: E402
from cropbench.baseline import NoInputsReward  # noqa: E402
from cropbench.catalog import resolve  # noqa: E402


def run_episode(env: WofostEnv, agent, year: int, vs: NoInputsReward | None = None) -> dict:
    """``vs``: also log each week's reward against the zero-input baseline (cropbench.baseline)."""
    agent.reset()
    if vs:
        vs.reset(year)
    total_vs = 0.0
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
        entry = {"week": len(weeks), "date": date.isoformat(), "obs": dict(zip(names, seen)),
                 "action": env.action_names[a], "reward": round(r, 2)}
        if vs:
            r_vs = vs.step(len(weeks), r, bool(term[0] or trunc[0]))
            total_vs += r_vs
            entry["reward_vs_no_inputs"] = round(r_vs, 2)
        if getattr(agent, "last_info", None):
            entry.update(agent.last_info)
        weeks.append(entry)
        if bool(term[0] or trunc[0]):
            break
    out = {"year": year, "weeks": weeks, "total_reward": round(total, 2), "final_yield_kg_ha": round(float(env._prev_yield[0]), 1)}
    if vs:
        out["total_reward_vs_no_inputs"] = round(total_vs, 2)
    if getattr(agent, "usage", None):
        out["usage"] = dict(agent.usage)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True, help="scenario id (maize_us_ne_2012, see cropbench.catalog) or YAML path")
    ap.add_argument("--agent", required=True, choices=sorted(AGENTS))
    ap.add_argument("--year", type=int, default=None, help="campaign start year; default: from the scenario name")
    ap.add_argument("--model", default=None, help="llm: model id at the endpoint")
    ap.add_argument("--base-url", default=None, help="llm: OpenAI-compatible endpoint (default: NVIDIA Inference)")
    ap.add_argument("--out", default=None, help="default: results/<scenario>/<agent>.json")
    a = ap.parse_args(argv)

    sid, scenario, year = resolve(a.scenario, a.year)
    env = WofostEnv(load_config(scenario))
    assert env.num_envs == 1, "a scenario is one field"
    if a.agent == "llm":
        if not a.model:
            ap.error("--agent llm needs --model")
        agent, tag = AGENTS["llm"](a.model, scenario, base_url=a.base_url), "llm_" + re.sub(r"[^A-Za-z0-9.-]+", "_", a.model)
    else:
        agent, tag = AGENTS[a.agent](practice_for(scenario)), a.agent
    vs = NoInputsReward(scenario, env.cfg.reward.yield_weight)
    result = run_episode(env, agent, year, vs)
    result = {"scenario": sid, "agent": tag, **({"model": a.model} if a.model else {}), **result}

    out = Path(a.out) if a.out else ROOT / "results" / sid / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    acted = [w for w in result["weeks"] if w["action"] != "noop"]
    print(f"{tag} on {sid}: {len(result['weeks'])} weeks, yield {result['final_yield_kg_ha']:,.0f} kg/ha, "
          f"reward {result['total_reward']:,.2f} USD/ha, "
          f"vs no inputs {result['total_reward_vs_no_inputs']:,.2f}")
    for w in acted:
        print(f"  {w['date']}  {w['action']:<20} DVS {w['obs']['DVS']:.2f}")
    print("wrote", out.relative_to(ROOT) if out.is_relative_to(ROOT) else out)


if __name__ == "__main__":
    main()
