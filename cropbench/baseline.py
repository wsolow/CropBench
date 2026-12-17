"""Zero-input baseline and the CropGym-style reward measured against it.

The crop grows whether or not the farmer does anything, so CropGym (Overweg et al. 2021,
arXiv:2104.04326, section 3, "Reward") rewards only the growth an agent adds over a crop that got
no fertilizer:

    r_t = yield_weight * (dTWSO_t - dTWSO*_t) - fertilizer_cost * kg N_t - irrigation_cost * cm_t

where TWSO* is the grain of the same field, same weather, with no inputs. Our agents also choose
when to sow and harvest, so the baseline field is the ``do_nothing`` agent: sown in the
standard window (cropbench.agents.PRACTICES), then left alone, with no N, no water and no
harvest (the grain is kept). It does not depend on
the agent's actions, so over a season it only subtracts a fixed amount per weather year: the
best schedule and the ranking of agents stay the same as with plain profit. What changes is the
weekly signal, which now says whether this week's inputs paid off. Profit stays the reported
score.

The baseline is simulated once for every weather year the scenario's location has, in one batch,
and cached in ``results/<scenario>/no_inputs_baseline.json`` (grain at the end of each week, per
year). The cache is rebuilt when the scenario config (or a file it extends) changes.

    python -m cropbench.baseline --scenario cropbench/scenarios/wheat_nl_2016.yaml
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # CropBench
sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT]

import torch  # noqa: E402
from wofost_gym import WofostEnv, load_config  # noqa: E402

from cropbench.agents import practice_for  # noqa: E402

FIRST_YEAR = 1984  # NASA POWER daily weather starts in 1984


def cache_path(scenario: Path) -> Path:
    return ROOT / "results" / scenario.stem / "no_inputs_baseline.json"


def weather_years(scenario: Path) -> list[int]:
    """Campaign start years with complete weather at the scenario's location."""
    env = WofostEnv(load_config(scenario))
    years = []
    for y in range(FIRST_YEAR, dt.date.today().year):
        try:
            env.reset(options={"years": y})
            years.append(y)
        except Exception:  # noqa: BLE001  (WOFOSTError: incomplete weather for that season)
            pass
    return years


def simulate(scenario: Path, years: list[int]) -> dict[int, list[float]]:
    """Grain (TWSO, kg DM/ha) at the end of each week of the do_nothing crop, one field per year."""
    cfg = load_config(scenario)
    cfg.n_envs = len(years)
    env = WofostEnv(cfg)
    noop, plant = env.action_names.index("noop"), env.action_names.index("plant")
    practice = practice_for(scenario)
    env.reset(options={"years": years})
    planted = torch.zeros(len(years), dtype=torch.bool)
    ended = torch.zeros(len(years), dtype=torch.bool)
    curves = [[] for _ in years]
    while True:
        sow = torch.tensor([practice.sowing_week(d) for d in env.engine.day.dates()])
        a = torch.where(sow & ~planted, plant, noop)
        planted |= sow
        running = ~ended
        _, _, term, trunc, _ = env.step(a)
        for i, y in enumerate(env._prev_yield.tolist()):
            if running[i]:
                curves[i].append(round(y, 2))
        ended |= term | trunc
        if bool(ended.all()):
            break
    return dict(zip(years, curves))


def load(scenario: Path) -> dict[int, list[float]]:
    """The cached baseline for a scenario, rebuilt if missing or out of date."""
    scenario = Path(scenario)
    # config (incl. extended files) and sowing date
    digest = hashlib.sha256((repr(load_config(scenario)) + repr(practice_for(scenario).sow_from)).encode()).hexdigest()[:16]
    path = cache_path(scenario)
    if path.exists():
        data = json.loads(path.read_text())
        if data.get("config_sha256") == digest:
            return {int(y): c for y, c in data["twso_by_week"].items()}
    years = weather_years(scenario)
    curves = simulate(scenario, years)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "scenario": scenario.stem, "config_sha256": digest,
        "what": "TWSO (kg DM/ha) at the end of each week of the do_nothing crop: sown in the standard window, no N, no water, no harvest",
        "twso_by_week": {str(y): c for y, c in curves.items()}}))
    return curves


class NoInputsReward:
    """Turns a season's weekly profit rewards into rewards against the zero-input baseline.

    ``step(t, reward, done)`` returns ``reward - yield_weight * (B_t - B_{t-1})`` for week ``t``
    of the season, where B is the baseline's grain. On the last step it also subtracts whatever
    baseline growth is left, so the season total is always ``profit - yield_weight * B_final``,
    however long the episode ran.
    """

    def __init__(self, scenario: Path, yield_weight: float):
        self.curves, self.w = load(scenario), yield_weight

    def reset(self, year: int):
        self.curve = self.curves[year]

    def step(self, t: int, reward: float, done: bool) -> float:
        prev = self.curve[t - 1] if t > 0 else 0.0
        now = self.curve[-1] if done else self.curve[min(t, len(self.curve) - 1)]
        return reward - self.w * (now - prev)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True)
    a = ap.parse_args(argv)
    curves = load(Path(a.scenario))
    finals = {y: c[-1] for y, c in curves.items()}
    print(f"{len(curves)} years ({min(curves)}..{max(curves)}), no-input yield kg DM/ha:")
    for y, v in finals.items():
        print(f"  {y}/{(y + 1) % 100:02d}  {v:8,.0f}")
    print("wrote", cache_path(Path(a.scenario)).relative_to(ROOT))


if __name__ == "__main__":
    main()
