"""Adapter from WofostEnv to the rsl_rl ``VecEnv`` interface (rsl_rl >= 3, TensorDict observations).

rsl_rl's runners expect:

* ``get_observations()`` -> ``TensorDict`` with observation groups (here a single "policy" group);
* ``step(actions)`` -> ``(obs, rewards, dones, extras)`` with ``extras["time_outs"]`` and
  ``extras["log"]``, and finished envs already reset (autoreset);
* ``num_envs``, ``num_actions``, ``max_episode_length``, ``episode_length_buf``, ``device``, ``cfg``.

WofostEnv has autoreset disabled; this adapter resets finished envs with
``reset(options={"reset_mask": dones})``, i.e. a new season in a random year with complete weather.

Action spaces:

* discrete mode: ``num_actions`` is the number of discrete actions (use the policy's
  ``action_type: multi_discrete``; one branch). Actions arrive as ``(N, 1)`` indices.
* continuous mode: ``num_actions`` is the action dimension (``action_type: continuous``).
"""

from __future__ import annotations

import torch
from gymnasium import spaces
from tensordict import TensorDict
from wofost_gym.config import config_to_dict
from wofost_gym.wofost_env import WofostEnv

try:  # rsl_rl is optional for wofost_gym; subclass its VecEnv when it is installed
    from rsl_rl.env import VecEnv as _Base
except ImportError:  # pragma: no cover
    _Base = object


class RslRlVecEnv(_Base):
    """rsl_rl view of a WofostEnv.

    :param env: the WofostEnv (all its envs are trained on)
    :param randomize_years: start every env in a random year (with complete weather) instead of
        the year of its agromanagement file, so the envs do not all see the same season
    :param reward_scale: multiplies the env reward (the default reward, kg/ha of TWSO per step,
        sums to several thousand per season)
    """

    def __init__(
        self, env: WofostEnv, randomize_years: bool = True, reward_scale: float = 1.0, seed: int | None = None
    ):
        self.env = env
        self.num_envs = env.num_envs
        self.device = env.device
        self.cfg = config_to_dict(env.cfg)
        self.reward_scale = float(reward_scale)
        self.randomize_years = randomize_years
        self.seed = seed

        space = env.single_action_space
        if isinstance(space, spaces.Discrete):
            self.discrete = True
            self.num_actions = int(space.n)
        else:
            self.discrete = False
            self.num_actions = int(space.shape[0])

        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._obs = self.reset()

    @property
    def max_episode_length(self) -> int:
        """Longest season in env steps (or ``max_steps`` if that is shorter)."""
        am = self.env.engine.agromanager
        days = max((e - s).days + 1 for s, e in zip(am.start_dates, am.end_dates))
        steps = -(-days // self.env.cfg.intervention_interval)
        return min(steps, self.env.cfg.max_steps) if self.env.cfg.max_steps else steps

    def _wrap(self, obs: torch.Tensor) -> TensorDict:
        return TensorDict({"policy": obs.float()}, batch_size=[self.num_envs], device=self.device)

    def reset(self) -> TensorDict:
        obs, _ = self.env.reset(seed=self.seed)
        if self.randomize_years:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            obs, _ = self.env.reset(options={"reset_mask": mask})
        self.episode_length_buf.zero_()
        self._obs = self._wrap(obs)
        return self._obs

    def get_observations(self) -> TensorDict:
        return self._obs

    def step(self, actions: torch.Tensor):
        actions = actions.to(self.device)
        if self.discrete:
            actions = actions.reshape(self.num_envs, -1)[:, 0].round().long()
        else:
            actions = actions.reshape(self.num_envs, self.num_actions)
        obs, reward, terminated, truncated, info = self.env.step(actions)
        self.episode_length_buf += 1
        dones = terminated | truncated

        extras = {"time_outs": truncated.float(), "log": self._episode_log(dones, info)}
        if bool(dones.any()):  # autoreset: a new season in a random year
            obs, _ = self.env.reset(options={"reset_mask": dones})
            self.episode_length_buf[dones] = 0
        self._obs = self._wrap(obs)
        return self._obs, (reward * self.reward_scale).float(), dones.long(), extras

    def _episode_log(self, dones: torch.Tensor, info: dict) -> dict:
        """Per-episode metrics of the envs that finished this step (empty tensors otherwise; the
        runner concatenates them over the iteration). The keys are the same every step."""
        log = {
            "/episode/yield": self.env._prev_yield[dones].float(),  # yield var at the end of the season
            "/episode/length": self.episode_length_buf[dones].float(),
        }
        for k in ("planted", "harvested"):
            if k in info:
                log[f"/step/{k}"] = info[k].float().mean()
        return log

    def close(self):
        self.env.close()
