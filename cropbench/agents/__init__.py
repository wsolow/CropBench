"""Agents map one week's observation to one discrete action index.

An agent has ``reset()`` (start of a season) and ``act(obs, date, env) -> int``, where ``obs`` is
the observation row of the single field (1-D tensor, in the order of the scenario's observation
variables, DVS first), ``date`` is the simulated date at the start of the week and ``env`` gives
``action_names`` (``"noop"``, ``"irrigation:1"``, ``"fertilization:60"``, ``"plant"``, ...).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

AGENTS: dict[str, type] = {}


def register(cls):
    AGENTS[cls.name] = cls
    return cls


class Agent:
    name = ""

    def reset(self) -> None:
        pass

    def act(self, obs, date: dt.date, env) -> int:
        raise NotImplementedError

    @staticmethod
    def index(env, name: str) -> int:
        return env.action_names.index(name)


@dataclass(frozen=True)
class Practice:
    """A crop's standard sowing date and input schedule in one region.

    ``sow_from``: (month, day); the crop is sown in the first week starting on or after it.
    ``inputs``: (when, action) pairs done in order, one per week, each in the first week on or
    after ``when``: a number of weeks after sowing, or a (month, day) date after sowing.
    The crop is harvested at maturity (DVS >= 2).
    """

    sow_from: tuple[int, int]
    inputs: tuple[tuple[int | tuple[int, int], str], ...] = ()

    def sowing_week(self, date: dt.date) -> bool:
        return (date.month, date.day) >= self.sow_from

    def due(self, when, sown: dt.date, date: dt.date) -> bool:
        if isinstance(when, int):
            return date >= sown + dt.timedelta(weeks=when)
        target = dt.date(sown.year, *when)
        if target < sown:
            target = target.replace(year=sown.year + 1)
        return date >= target


def weekly(start: tuple[int, int], n: int, action: str) -> tuple:
    """``n`` weekly inputs from a (month, day) date."""
    d0 = dt.date(2001, *start)
    return tuple((((d0 + dt.timedelta(weeks=i)).month, (d0 + dt.timedelta(weeks=i)).day), action) for i in range(n))


# Standard practice per scenario family (scenario file name up to the year). Sources and caveats
# are in each scenario YAML.
PRACTICES: dict[str, Practice] = {
    # Dutch winter wheat: sow from 15 Oct, 3 x 60 kg N in early Feb, Mar and Apr.
    "wheat_nl": Practice((10, 15), (((2, 1), "fertilization:60"), ((3, 1), "fertilization:60"), ((4, 1), "fertilization:60"))),
    # Irrigated maize, central Nebraska: sow from 25 Apr, 90 kg N a week after sowing and 90 kg in
    # mid-June (side-dress around V6), 2 cm of water a week in July and August.
    "maize_us_ne": Practice((4, 25), ((1, "fertilization:90"), ((6, 15), "fertilization:90")) + weekly((7, 1), 9, "irrigation:2")),
    # Ware potato, Flevoland: plant from 10 Apr, 90 kg N a week after planting and 90 kg in mid-June,
    # 2 cm of water every two weeks from mid-June to early August.
    "potato_nl": Practice((4, 10), ((1, "fertilization:90"), ((6, 15), "fertilization:90"),
                                    ((6, 22), "irrigation:2"), ((7, 6), "irrigation:2"), ((7, 20), "irrigation:2"), ((8, 3), "irrigation:2"))),
    # Rain-fed soybean, central Iowa: sow from 10 May, no N (it fixes its own), no water.
    "soybean_us_ia": Practice((5, 10)),
    # Pearl millet, western Niger: sow from 15 Jun (start of the rains), 20 kg N three weeks later
    # (micro-dosing), no irrigation.
    "millet_niger": Practice((6, 15), ((3, "fertilization:20"),)),
    # Rain-fed winter wheat, western Kansas: sow from 20 Sep, 30 kg N a week after sowing and 30 kg
    # top-dressed in early March.
    "wheat_us_ks": Practice((9, 20), ((1, "fertilization:30"), ((3, 1), "fertilization:30"))),
}


def practice_for(scenario: str) -> Practice:
    """The practice of a scenario (id or file name): the longest family name in PRACTICES it starts
    with, else its crop x region pair in cropbench/catalog.yaml."""
    from cropbench import catalog

    stem = Path(scenario).stem
    keys = [k for k in PRACTICES if (stem + "_").startswith(k + "_")]
    if keys:
        return PRACTICES[max(keys, key=len)]
    for pair in (stem, stem.rpartition("_")[0]):
        if pair in catalog.pairs():
            return catalog.practice(pair)
    raise KeyError(f"no standard practice for scenario {stem!r}; add it to PRACTICES or catalog.yaml")


@register
class DoNothing(Agent):
    """Sows on the standard date and then leaves the crop alone: no N, no water, no harvest (the
    grain is kept anyway). Like WOFOSTGym's default envs, where the crop calendar sows and the
    crop grows on its own. This is the floor, and the baseline of cropbench.baseline."""

    name = "do_nothing"

    def __init__(self, practice: Practice = PRACTICES["wheat_nl"]):
        self.practice = practice

    def reset(self):
        self.planted = False

    def act(self, obs, date, env):
        if not self.planted and self.practice.sowing_week(date):
            self.planted = True
            return self.index(env, "plant")
        return self.index(env, "noop")


@register
class StandardPractice(Agent):
    """The region's usual schedule (see PRACTICES): sow on the standard date, apply the usual N and
    water, harvest at maturity (DVS >= 2), and nothing once the crop is gone. Defines the
    reference score of 1.0."""

    name = "standard_practice"

    def __init__(self, practice: Practice = PRACTICES["wheat_nl"]):
        self.practice = practice

    def reset(self):
        self.sown: dt.date | None = None
        self.harvested = False
        self.todo = list(self.practice.inputs)

    def act(self, obs, date, env):
        dvs = float(obs[0])
        if self.sown is None:
            if self.practice.sowing_week(date):
                self.sown = date
                return self.index(env, "plant")
            return self.index(env, "noop")
        if self.harvested or not bool(env.engine.crop_active[0]):  # harvested, or ended at maturity
            self.harvested = True
            return self.index(env, "noop")
        if dvs >= 2.0:
            self.harvested = True
            return self.index(env, "harvest")
        if self.todo and self.practice.due(self.todo[0][0], self.sown, date):
            return self.index(env, self.todo.pop(0)[1])
        return self.index(env, "noop")


from . import llm  # noqa: E402,F401  (registers the "llm" agent)
