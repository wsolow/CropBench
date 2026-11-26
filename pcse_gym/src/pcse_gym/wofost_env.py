"""WofostEnv: a batched (vectorized) Gymnasium environment around the tensor WOFOST engine.

One env object holds N fields simulated by one batched engine. Every quantity exchanged
with the engine is a ``torch.Tensor`` of shape ``(N,)`` on the engine's device, and the
env returns tensors too:

    obs          (N, n_obs)  float
    reward       (N,)        float
    terminated   (N,)        bool   engine says the field's simulation ended
    truncated    (N,)        bool   max_steps reached

The spaces are standard Gymnasium spaces (numpy-based) and describe shapes and bounds only;
the env does not convert to numpy, so no host copies happen and, in continuous mode, the
reward stays differentiable with respect to the action amounts (gradients flow through the
engine to irrigation/fertilizer actions).

Autoreset is disabled. Reset finished envs with
``env.reset(options={"reset_mask": mask})``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from gymnasium import spaces
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from .config import WofostEnvConfig
from .engine import (BatchedEngine, EngineFactory, send_fertilization, send_harvest, send_irrigation,
                     send_planting)


class WofostEnv(VectorEnv):
    metadata = {"autoreset_mode": AutoresetMode.DISABLED, "render_modes": []}

    def __init__(self, config: WofostEnvConfig, engine_factory: EngineFactory):
        self.cfg = config
        self.engine_factory = engine_factory
        self.num_envs = config.n_envs
        self.device = torch.device(config.device)
        self.dtype = config.dtype
        self.engine: BatchedEngine | None = None

        self._build_observation_space()
        self._build_action_space()

        n = self.num_envs
        self._steps = torch.zeros(n, dtype=torch.long, device=self.device)
        self._prev_yield = torch.zeros(n, dtype=self.dtype, device=self.device)

    # ------------------------------------------------------------------ spaces
    def _build_observation_space(self):
        ov = list(self.cfg.observation.variables)
        self._obs_vars = ov
        low = np.array([v.low for v in ov], dtype=np.float32)
        high = np.array([v.high for v in ov], dtype=np.float32)
        self.single_observation_space = spaces.Box(low, high, dtype=np.float32)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self._obs_fill = torch.tensor([v.fill for v in ov], dtype=self.dtype, device=self.device)

    def _build_action_space(self):
        a = self.cfg.action
        if a.calendar.planting or a.calendar.harvesting:
            raise NotImplementedError("planting/harvesting actions are not supported yet")
        kinds = []
        if a.irrigation.enabled:
            kinds.append(("irrigation", a.irrigation))
        if a.fertilization.enabled:
            kinds.append(("fertilization", a.fertilization))
        self._kinds = [k for k, _ in kinds]

        if a.mode == "discrete":
            # index 0 = no-op, then each level of each enabled action kind
            table = {k: [0.0] for k in self._kinds}
            for kind, cfg in kinds:
                for lvl in cfg.levels:
                    for k in self._kinds:
                        table[k].append(float(lvl) if k == kind else 0.0)
            self._action_table = {k: torch.tensor(v, dtype=self.dtype, device=self.device)
                                  for k, v in table.items()}
            n_actions = 1 + sum(len(cfg.levels) for _, cfg in kinds)
            self.single_action_space = spaces.Discrete(n_actions)
        elif a.mode == "continuous":
            high = np.array([cfg.max_amount for _, cfg in kinds], dtype=np.float32)
            self._action_high = torch.tensor(high, dtype=self.dtype, device=self.device)
            self.single_action_space = spaces.Box(np.zeros_like(high), high, dtype=np.float32)
        else:
            raise ValueError(a.mode)
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        options = options or {}
        if seed is not None:
            torch.manual_seed(seed)
        mask = options.get("reset_mask")
        if mask is None or self.engine is None:
            self.engine = self.engine_factory(self.cfg)
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
            self.engine.reset(mask)
        self._steps = torch.where(mask, torch.zeros_like(self._steps), self._steps)
        y = self._read_yield()
        self._prev_yield = torch.where(mask, y, self._prev_yield)
        return self._observe(), {"reset_mask": mask}

    def step(self, actions):
        eng = self._require_engine()
        active = ~eng.terminated
        amounts = self._decode_actions(actions, active)

        if "irrigation" in amounts:
            eff = torch.full_like(amounts["irrigation"], self.cfg.action.irrigation.efficiency)
            send_irrigation(eng, amounts["irrigation"], eff)
        if "fertilization" in amounts:
            send_fertilization(eng, amounts["fertilization"], self.cfg.action.fertilization)

        eng.run(days=self.cfg.intervention_interval)
        self._steps = self._steps + active.long()

        obs = self._observe()
        reward = self._reward(amounts, active)
        terminated = eng.terminated.clone()
        if self.cfg.max_steps is None:
            truncated = torch.zeros_like(terminated)
        else:
            truncated = (self._steps >= self.cfg.max_steps) & ~terminated
        info = {"amounts": amounts, "active": active}
        return obs, reward, terminated, truncated, info

    def close(self, **kwargs):
        self.engine = None

    # ------------------------------------------------------------------ helpers
    def _require_engine(self) -> BatchedEngine:
        if self.engine is None:
            raise RuntimeError("call reset() before step()")
        return self.engine

    def _decode_actions(self, actions, active: torch.Tensor) -> dict[str, torch.Tensor]:
        """Map actions to per-kind amounts (N,). Finished envs get 0 (no-op)."""
        if self.cfg.action.mode == "discrete":
            idx = torch.as_tensor(actions, device=self.device).long().reshape(self.num_envs)
            out = {k: tbl[idx] for k, tbl in self._action_table.items()}
        else:
            a = actions if isinstance(actions, torch.Tensor) else torch.as_tensor(actions)
            a = a.to(device=self.device, dtype=self.dtype).reshape(self.num_envs, len(self._kinds))
            # clamp keeps gradients for amounts inside [0, max]
            a = torch.minimum(torch.clamp(a, min=0.0), self._action_high)
            out = {k: a[:, i] for i, k in enumerate(self._kinds)}
        return {k: torch.where(active, v, torch.zeros_like(v)) for k, v in out.items()}

    def _observe(self) -> torch.Tensor:
        eng = self._require_engine()
        cols = []
        for v in self._obs_vars:
            if v.source == "engine":
                x = eng.get_variable(v.name)
            else:
                x = getattr(eng.drv, v.name)
            x = torch.as_tensor(x, dtype=self.dtype, device=self.device)
            cols.append(torch.broadcast_to(x, (self.num_envs,)))
        obs = torch.stack(cols, dim=1)
        return torch.where(torch.isnan(obs), self._obs_fill.expand_as(obs), obs)

    def _read_yield(self) -> torch.Tensor:
        y = self._require_engine().get_variable(self.cfg.reward.yield_var).to(self.dtype)
        # crop variables are NaN before sowing/after the crop is removed: keep the last value
        return torch.where(torch.isnan(y), self._prev_yield, y)

    def _reward(self, amounts: dict[str, torch.Tensor], active: torch.Tensor) -> torch.Tensor:
        rc = self.cfg.reward
        y = self._read_yield()
        r = rc.yield_weight * (y - self._prev_yield)
        self._prev_yield = y
        if "irrigation" in amounts:
            r = r - rc.irrigation_cost * amounts["irrigation"]
        if "fertilization" in amounts:
            r = r - rc.fertilizer_cost * amounts["fertilization"]
        return torch.where(active, r, torch.zeros_like(r))
