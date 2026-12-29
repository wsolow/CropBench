"""Best-known schedule for a scenario by batched search (the ceiling of the score).

Usage (from the repository root)::

    python -m cropbench.search --scenario cropbench/scenarios/wheat_nl_2016.yaml --device cuda --pop 65536

Searches directly over open-loop schedules: one discrete action per week for the whole season. The
cross-entropy method keeps a categorical distribution per week over the scenario's actions, samples
``pop`` schedules per generation, runs them all at once as a batch of fields in ``wofost_gym``, and
moves the distribution toward the best ``elite_frac`` of them. This is repeated for several seeds
and from two starting points (few inputs; frequent irrigation), because a single one can settle on
too little or too much water. The best schedule over all of them is replayed through ``cropbench.run.run_episode`` and saved
as ``results/<scenario>/best_known.json`` in the same format as the agent logs.

The result is a lower bound on the true optimum, not a proof of it: the search is stochastic and
only covers open-loop schedules (the same actions regardless of weather, which is fine here since
a scenario has one fixed weather year). Agreement between the seeds and starts is a check, not a guarantee: both seeds of one
start can settle on the same poor schedule.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # CropBench
sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT]

import torch  # noqa: E402
from wofost_gym import WofostEnv, load_config  # noqa: E402

from cropbench.agents import Agent  # noqa: E402
from cropbench.baseline import NoInputsReward  # noqa: E402
from cropbench.catalog import resolve  # noqa: E402
from cropbench.run import run_episode  # noqa: E402

STARTS = ("idle", "wet")
HORIZON = 60  # weeks; the season ends by the calendar before this (52/53 weeks)


class Scheduled(Agent):
    """Replays a fixed list of action indices, one per week; noop once the list runs out."""

    name = "scheduled"

    def __init__(self, schedule: list[int]):
        self.schedule = schedule

    def reset(self):
        self.t = 0

    def act(self, obs, date, env):
        a = self.schedule[self.t] if self.t < len(self.schedule) else 0
        self.t += 1
        return a


def rollout(env: WofostEnv, seqs: torch.Tensor, year: int) -> tuple[torch.Tensor, int]:
    """Season total reward of each schedule in ``seqs`` (pop, HORIZON) and the number of weeks run."""
    env.reset(options={"years": year})
    total = torch.zeros(seqs.shape[0], dtype=torch.float64, device=env.device)
    for t in range(seqs.shape[1]):
        _, reward, term, trunc, _ = env.step(seqs[:, t])
        total += reward.double()
        if bool((term | trunc).all()):
            return total, t + 1
    return total, seqs.shape[1]


class Schedules:
    """Distribution over open-loop schedules: one planting week, one harvest week (or none, the
    calendar then ends the crop), and one input action per week (noop, irrigation or N levels).
    Sampling plant/harvest as single weeks instead of per-week coin flips matters: a 5 % chance
    of harvesting in each week kills the crop early in most samples and the search stalls."""

    def __init__(self, action_names: list[str], horizon: int, start: str = "idle"):
        self.plant, self.harvest = action_names.index("plant"), action_names.index("harvest")
        self.inputs = [i for i, n in enumerate(action_names) if n not in ("plant", "harvest")]
        self.h = horizon
        self.p_plant = torch.full((horizon,), 1.0 / horizon)
        self.p_harvest = torch.full((horizon + 1,), 1.0 / (horizon + 1))  # index h = never
        # N is rare in both starts: with equal odds for every action nearly all schedules break the N
        # limit, and half the generations go into getting back under it.
        #   idle: nothing 80 %, the rest shared by the irrigation and N levels
        #   wet:  N 10 %, the rest shared by nothing and the irrigation levels
        kinds = [action_names[i].split(":")[0] for i in self.inputs]
        n_fert = kinds.count("fertilization")
        if start == "idle":
            p = [0.8 if k == "noop" else 0.2 / (len(kinds) - 1) for k in kinds]
        else:
            p = [0.1 / n_fert if k == "fertilization" else (0.9 if n_fert else 1.0) / (len(kinds) - n_fert) for k in kinds]
        self.p_input = torch.tensor(p).repeat(horizon, 1)

    def sample(self, n: int, g: torch.Generator) -> torch.Tensor:
        plant = torch.multinomial(self.p_plant, n, replacement=True, generator=g)
        harvest = torch.multinomial(self.p_harvest, n, replacement=True, generator=g)
        harvest = torch.where(harvest <= plant, torch.full_like(harvest, self.h), harvest)
        inputs = torch.multinomial(self.p_input, n, replacement=True, generator=g).T  # (n, h)
        seqs = torch.tensor(self.inputs)[inputs]
        rows = torch.arange(n)
        seqs[rows, plant] = self.plant
        pad = torch.cat([seqs, torch.zeros(n, 1, dtype=seqs.dtype)], 1)  # column h absorbs "never"
        pad[rows, harvest] = self.harvest
        return pad[:, : self.h]

    def update(self, elite: torch.Tensor, smoothing: float) -> None:
        k, inv = elite.shape[0], {a: j for j, a in enumerate(self.inputs)}
        plant = (elite == self.plant).float().argmax(1)
        has_h = (elite == self.harvest).any(1)
        harvest = torch.where(has_h, (elite == self.harvest).float().argmax(1), torch.full_like(plant, self.h))
        inp = elite.clone()
        inp[elite == self.plant] = self.inputs[0]
        inp[elite == self.harvest] = self.inputs[0]
        inp = inp.apply_(lambda a: inv[a])
        f_plant = torch.bincount(plant, minlength=self.h).float() / k
        f_harvest = torch.bincount(harvest, minlength=self.h + 1).float() / k
        f_input = torch.stack([torch.bincount(inp[:, t], minlength=len(self.inputs)) for t in range(self.h)]).float() / k
        self.p_plant = smoothing * self.p_plant + (1 - smoothing) * f_plant
        self.p_harvest = smoothing * self.p_harvest + (1 - smoothing) * f_harvest
        self.p_input = smoothing * self.p_input + (1 - smoothing) * f_input

    def concentration(self, weeks: int) -> float:
        return float(torch.cat([self.p_plant.max()[None], self.p_harvest.max()[None],
                                self.p_input[:weeks].max(dim=1).values]).mean())


def cem(env, year, action_names, gens, elite_frac, smoothing, seed, log, start="idle"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pop = env.num_envs
    dist = Schedules(action_names, HORIZON, start)
    best_score, best_seq, history = -float("inf"), None, []
    for gen in range(gens):
        seqs = dist.sample(pop, g)
        if best_seq is not None:
            seqs[0] = best_seq  # keep the incumbent in the population
        t0 = time.time()
        scores, weeks = rollout(env, seqs.to(env.device), year)
        scores = scores.cpu()
        k = max(1, int(elite_frac * pop))
        top = torch.topk(scores, k).indices
        if float(scores[top[0]]) > best_score:
            best_score, best_seq = float(scores[top[0]]), seqs[top[0]].clone()
        dist.update(seqs[top], smoothing)
        history.append({"gen": gen, "best": round(best_score, 2), "gen_best": round(float(scores[top[0]]), 2),
                        "elite_mean": round(float(scores[top].mean()), 2), "mean": round(float(scores.mean()), 2),
                        "frac_negative": round(float((scores < 0).float().mean()), 3),
                        "concentration": round(dist.concentration(weeks), 3)})
        h = history[-1]
        log(f"  {start} seed {seed} gen {gen:3d}  best {best_score:9.2f}  elite mean {h['elite_mean']:9.2f}  "
            f"pop mean {h['mean']:9.2f}  neg {h['frac_negative']:.2f}  conc {h['concentration']:.2f}  "
            f"({weeks} weeks, {time.time() - t0:.1f}s)")
    return best_score, best_seq[:weeks].tolist(), history


def polish(env, seq: list[int], score: float, year: int, n_actions: int, log) -> tuple[list[int], float, list[dict]]:
    """Hill-climb over single-week changes until none improves: every (week, other action) variant
    of the schedule is scored in one batch; the best is adopted if it beats the incumbent. The
    returned schedule is a verified 1-opt local optimum: no single-week change scores higher."""
    weeks, steps = len(seq), []
    while True:
        base = torch.tensor(seq)
        variants = [base]
        for t in range(weeks):
            for a in range(n_actions):
                if a != seq[t]:
                    v = base.clone(); v[t] = a; variants.append(v)
        pop = env.num_envs
        scores = []
        for i in range(0, len(variants), pop):
            chunk = variants[i:i + pop]
            batch = torch.stack(chunk + [base] * (pop - len(chunk)))
            s, _ = rollout(env, batch.to(env.device), year)
            scores.append(s.cpu()[: len(chunk)])
        scores = torch.cat(scores)
        j = int(scores.argmax())
        gain = float(scores[j]) - score
        steps.append({"variants": len(variants) - 1, "best_gain": round(gain, 2)})
        log(f"  1-opt check: {len(variants) - 1} single-week changes, best gain {gain:+.2f} USD/ha")
        if gain <= 1e-6:
            return seq, score, steps
        seq, score = variants[j].tolist(), float(scores[j])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--year", type=int, default=None, help="default: from the scenario name")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pop", type=int, default=1024, help="schedules per generation (fields in the batch)")
    ap.add_argument("--generations", type=int, default=25)
    ap.add_argument("--elite-frac", type=float, default=0.05)
    ap.add_argument("--smoothing", type=float, default=0.7, help="weight kept on the old distribution")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--starts", nargs="+", default=list(STARTS), choices=STARTS)
    ap.add_argument("--out", default=None, help="default: results/<scenario>/best_known.json")
    a = ap.parse_args(argv)

    sid, scenario, year = resolve(a.scenario, a.year)
    env = WofostEnv(load_config(scenario, overrides=[f"n_envs={a.pop}", f"device={a.device}"]))
    n_actions = len(env.action_names)
    print(f"{sid}: {a.pop} schedules x {a.generations} generations x {len(a.seeds)} seeds x {len(a.starts)} starts on {a.device}, "
          f"{n_actions} actions/week")

    t0 = time.time()
    runs = []
    for start, seed in [(st, sd) for st in a.starts for sd in a.seeds]:
        score, seq, history = cem(env, year, env.action_names, a.generations, a.elite_frac, a.smoothing, seed, print, start)
        runs.append({"start": start, "seed": seed, "score": round(score, 2), "schedule": seq, "history": history})
        print(f"{start} seed {seed}: best {score:,.2f} USD/ha")
    best = max(runs, key=lambda r: r["score"])
    seq, score, polish_steps = polish(env, best["schedule"], best["score"], year, n_actions, print)
    best = {"seed": best["seed"], "score": round(score, 2), "schedule": seq}
    search_s = time.time() - t0

    # replay the winner as a single field through the standard runner, so the log matches the agents'
    env1 = WofostEnv(load_config(scenario))
    replay = run_episode(env1, Scheduled(best["schedule"]), year, NoInputsReward(scenario, env1.cfg.reward.yield_weight))
    assert abs(replay["total_reward"] - best["score"]) < 1.0, (replay["total_reward"], best["score"])

    result = {
        "scenario": sid, "agent": "best_known", **replay,
        "search": {"method": "cross-entropy over open-loop schedules: planting week, harvest week, one input action per week", "device": a.device, "pop": a.pop,
                   "generations": a.generations, "elite_frac": a.elite_frac, "smoothing": a.smoothing,
                   "seconds": round(search_s, 1), "per_seed": [{k: r[k] for k in ("start", "seed", "score")} for r in runs],
                   "one_opt": polish_steps, "runs": runs},
    }
    out = Path(a.out) if a.out else ROOT / "results" / sid / "best_known.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))

    print(f"\nbest known on {sid}: yield {replay['final_yield_kg_ha']:,.0f} kg/ha, "
          f"reward {replay['total_reward']:,.2f} USD/ha  (seeds: {[r['score'] for r in runs]}, 1-opt steps {len(polish_steps) - 1}, {search_s:.0f}s)")
    for w in replay["weeks"]:
        if w["action"] != "noop":
            print(f"  {w['date']}  {w['action']:<20} DVS {w['obs']['DVS']:.2f}")
    print("wrote", out.relative_to(ROOT) if out.is_relative_to(ROOT) else out)


if __name__ == "__main__":
    main()
