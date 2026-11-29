"""Agents map one week's observation to one discrete action index.

An agent has ``reset()`` (start of a season) and ``act(obs, date, env) -> int``, where ``obs`` is
the observation row of the single field (1-D tensor, in the order of the scenario's observation
variables, DVS first), ``date`` is the simulated date at the start of the week and ``env`` gives
``action_names`` (``"noop"``, ``"irrigation:1"``, ``"fertilization:60"``, ``"plant"``, ...).
"""

from __future__ import annotations

import datetime as dt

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


@register
class DoNothing(Agent):
    """Never acts. Nothing is planted, so the season's reward is zero: the floor."""

    name = "do_nothing"

    def act(self, obs, date, env):
        return self.index(env, "noop")


@register
class StandardPractice(Agent):
    """Dutch winter-wheat practice: sow in the second half of October, 180 kg N/ha as three
    60 kg applications in the first week of February, March and April, no irrigation, harvest at
    maturity (DVS >= 2). Defines the reference score of 1.0."""

    name = "standard_practice"

    def reset(self):
        self.planted = False
        self.fertilized_months: set[int] = set()

    def act(self, obs, date, env):
        dvs = float(obs[0])
        if not self.planted:
            if (date.month == 10 and date.day >= 15) or date.month in (11, 12):
                self.planted = True
                return self.index(env, "plant")
            return self.index(env, "noop")
        if dvs >= 2.0:
            return self.index(env, "harvest")
        if date.month in (2, 3, 4) and date.month not in self.fertilized_months:
            self.fertilized_months.add(date.month)
            return self.index(env, "fertilization:60")
        return self.index(env, "noop")


from . import llm  # noqa: E402,F401  (registers the "llm" agent)
