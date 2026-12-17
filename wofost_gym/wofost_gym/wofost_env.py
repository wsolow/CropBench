"""WofostEnv: a batched (vectorized) Gymnasium environment around the tensor WOFOST engine.

One env object holds N fields simulated by one batched ``wofost.engine.Engine``, built in
``__init__`` from the config: ``model_config`` picks one of the six WOFOST 8.1 configurations, and
the crop, soil, site and agromanagement files (folders in ``config.data``) and the weather
source define the inputs (``wofost_gym.inputs.build_inputs``). Every quantity exchanged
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

Actions: irrigation and N fertilization amounts, and (``action.calendar``, on by default)
planting and harvesting. A plant action sends ``signals.crop_start`` and a harvest action
``signals.crop_finish`` (finish type "harvest") to the engine for the envs concerned; the engine
is then built with ``manual_crop_start`` / ``manual_crop_finish``, so the crop calendar does not
sow or harvest by itself.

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
from wofost import signals
from wofost.engine import Engine
from wofost_gym.config import FertilizationConfig, WofostEnvConfig, load_config
from wofost_gym.inputs import build_inputs

CROP_FINISH_HARVEST = signals.FINISH_TYPES.index("harvest")


class WofostEnv(VectorEnv):
    metadata = {"autoreset_mode": AutoresetMode.DISABLED, "render_modes": []}

    def __init__(self, config: WofostEnvConfig):
        self.cfg = config
        self.num_envs = config.n_envs
        self.device = torch.device(config.device)
        self.dtype = config.dtype

        self._build_observation_space()
        self._build_action_space()

        self.engine: Engine | None = self._build_engine()
        self._fresh = True  # the engine has not been stepped since it was built
        self._reset_called = False

        n = self.num_envs
        self._steps = torch.zeros(n, dtype=torch.long, device=self.device)
        self._prev_yield = torch.zeros(n, dtype=self.dtype, device=self.device)
        self._planted = torch.zeros(n, dtype=torch.bool, device=self.device)  # plant action taken
        self._total_n = torch.zeros(n, dtype=self.dtype, device=self.device)  # season totals applied
        self._total_irrigation = torch.zeros(n, dtype=self.dtype, device=self.device)
        self._prev_runoff = torch.zeros(n, dtype=self.dtype, device=self.device)  # TOTN_RUNOFF last step

    @classmethod
    def from_yaml(cls, path, overrides=()) -> WofostEnv:
        """WofostEnv from a YAML config (``wofost_gym.load_config``; e.g. the files in CropBench/_config),
        with optional OmegaConf dotlist overrides such as ``["n_envs=64", "device=cuda"]``."""
        return cls(load_config(path, overrides))

    def _build_engine(self) -> Engine:
        """Load the inputs named in the config (wofost_gym.inputs) and build the wofost Engine."""
        cfg = self.cfg
        cls, params, weather, agro = build_inputs(cfg)
        return cls(
            params,
            weather,
            agro,
            n_envs=cfg.n_envs,
            device=cfg.device,
            dtype=cfg.dtype,
            cuda_graph=cfg.cuda_graph,
            manual_crop_start=cfg.action.calendar.planting,
            manual_crop_finish=cfg.action.calendar.harvesting and not cfg.action.calendar.finish_at_maturity,
            **cfg.engine_kwargs,
        )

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
        kinds = []
        if a.irrigation.enabled:
            kinds.append(("irrigation", a.irrigation))
        if a.fertilization.enabled:
            kinds.append(("fertilization", a.fertilization))
        self._kinds = [k for k, _ in kinds]
        # crop calendar actions (flags, not amounts)
        self._flags = [k for k, on in (("plant", a.calendar.planting), ("harvest", a.calendar.harvesting)) if on]

        if a.mode == "discrete":
            # index 0 = no-op, then each level of each enabled amount kind, then each flag
            rows = [{}]
            for kind, cfg in kinds:
                rows += [{kind: float(lvl)} for lvl in cfg.levels]
            rows += [{flag: 1.0} for flag in self._flags]
            self._action_table = {
                k: torch.tensor([r.get(k, 0.0) for r in rows], dtype=self.dtype, device=self.device)
                for k in self._kinds + self._flags
            }
            self._action_names = ["noop"] + [f"{kind}:{lvl:g}" for kind, cfg in kinds for lvl in cfg.levels]
            self._action_names += self._flags
            self.single_action_space = spaces.Discrete(len(rows))
        elif a.mode == "continuous":
            high = np.array([cfg.max_amount for _, cfg in kinds] + [1.0] * len(self._flags), dtype=np.float32)
            self._action_high = torch.tensor(high, dtype=self.dtype, device=self.device)
            self._action_names = self._kinds + self._flags
            self.single_action_space = spaces.Box(np.zeros_like(high), high, dtype=np.float32)
        else:
            raise ValueError(a.mode)
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    @property
    def action_names(self) -> list[str]:
        """Discrete mode: the meaning of each action index ("noop", "irrigation:0.5", ...,
        "plant", "harvest"). Continuous mode: the meaning of each action column."""
        return list(self._action_names)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """Reset options:

        * none: every env restarts with the original inputs (as built from the config);
        * ``reset_mask``: only the envs in the (N,) bool mask restart, the others continue
          untouched. Without ``years`` they restart in a random year with complete weather
          (``seed`` / ``torch.manual_seed`` make the choice reproducible);
        * ``years``: campaign start year(s) (int or one per env) for the restarted envs (all envs
          if no mask is given): the env's agromanagement shifted by whole years.
        """
        options = options or {}
        if seed is not None:
            torch.manual_seed(seed)
        mask, years = options.get("reset_mask"), options.get("years")
        if self.engine is None:  # after close()
            self.engine, self._fresh = self._build_engine(), True
        if years is not None:
            mask = torch.ones(self.num_envs, dtype=torch.bool) if mask is None else mask
            mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
            self.engine.reset(mask, years=years)
        elif mask is None or not self._reset_called:
            if not self._fresh:
                self.engine.reset()
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
            self.engine.reset(mask)
        self._reset_called = True
        self._steps = torch.where(mask, torch.zeros_like(self._steps), self._steps)
        self._planted = self._planted & ~mask
        self._total_n = torch.where(mask, torch.zeros_like(self._total_n), self._total_n)
        self._total_irrigation = torch.where(mask, torch.zeros_like(self._total_irrigation), self._total_irrigation)
        if self.cfg.reward.runoff_penalty > 0:
            ro = torch.nan_to_num(self.engine.get_variable("TOTN_RUNOFF").to(self.dtype), nan=0.0)
            self._prev_runoff = torch.where(mask, ro, self._prev_runoff)
        # a restarted env starts from no crop: 0, not the previous season's final yield (which
        # _read_yield keeps while the crop variable is NaN, and the first growth step would pay back)
        y = self._require_engine().get_variable(self.cfg.reward.yield_var).to(self.dtype)
        self._prev_yield = torch.where(mask, torch.nan_to_num(y, nan=0.0), self._prev_yield)
        return self._observe(), {"reset_mask": mask}

    def step(self, actions):
        eng = self._require_engine()
        active = ~eng.terminated
        amounts = self._decode_actions(actions, active)
        flags = {k: amounts.pop(k) > 0.5 for k in self._flags}

        if "irrigation" in amounts:
            self._irrigate(amounts["irrigation"])
        if "fertilization" in amounts:
            self._fertilize(amounts["fertilization"], self.cfg.action.fertilization)
        planted = harvested = None
        if "plant" in flags:
            # one crop per season: only envs that have not planted yet
            planted = flags["plant"] & ~self._planted
            self._planted = self._planted | planted
            self._send_flag(signals.crop_start, planted)
        if "harvest" in flags:
            # only envs with a crop in the field (a crop_finish without a crop would end the season)
            harvested = flags["harvest"] & eng.crop_active
            self._send_flag(
                signals.crop_finish,
                harvested,
                finish_type=torch.full_like(self._steps, CROP_FINISH_HARVEST),
                crop_delete=True,
            )

        eng.run(days=self.cfg.intervention_interval)
        self._fresh = False
        self._steps = self._steps + active.long()

        obs = self._observe()
        reward = self._reward(amounts, active)
        terminated = eng.terminated.clone()
        if self.cfg.max_steps is None:
            truncated = torch.zeros_like(terminated)
        else:
            truncated = (self._steps >= self.cfg.max_steps) & ~terminated
        info = {"amounts": amounts, "active": active}
        if planted is not None:
            info["planted"] = planted
        if harvested is not None:
            info["harvested"] = harvested
        return obs, reward, terminated, truncated, info

    def close(self, **kwargs):
        """Drop the engine (frees device memory); a later reset() builds a new one."""
        self.engine = None
        self._reset_called = False

    def _require_engine(self) -> Engine:
        if self.engine is None or not self._reset_called:
            raise RuntimeError("call reset() before step()")
        return self.engine

    # Actions are queued with Engine.apply_action: they are dispatched during the next simulated
    # day (after the AgroManager, before the rates), like scheduled agromanagement events. An
    # amount of 0 is a no-op for that env.
    def _irrigate(self, amount: torch.Tensor) -> None:
        eff = torch.full_like(amount, self.cfg.action.irrigation.efficiency)
        self.engine.apply_action(signals.irrigate, amount=amount, efficiency=eff)

    def _fertilize(self, amount: torch.Tensor, cfg: FertilizationConfig) -> None:
        if cfg.signal == "apply_n":
            self.engine.apply_action(signals.apply_n, N_amount=amount, N_recovery=torch.full_like(amount, cfg.recovery))
        else:
            kw = {k: torch.full_like(amount, v) for k, v in cfg.snomin_kwargs.items()}
            self.engine.apply_action(signals.apply_n_snomin, amount=amount, **kw)

    def _send_flag(self, signal, mask: torch.Tensor, **payload) -> None:
        """Queue a crop calendar signal for the envs in ``mask``. Eager mode skips steps where no
        env acts (a crop_start re-initialises the crop state of the masked envs: not free); in
        CUDA graph mode every registered signal is sent each step anyway."""
        if self.cfg.cuda_graph or bool(mask.any()):
            self.engine.apply_action(signal, mask=mask, **payload)

    def _decode_actions(self, actions, active: torch.Tensor) -> dict[str, torch.Tensor]:
        """Map actions to per-kind amounts (N,) (flags: 1 = act). Finished envs get 0 (no-op)."""
        if self.cfg.action.mode == "discrete":
            idx = torch.as_tensor(actions, device=self.device).long().reshape(self.num_envs)
            out = {k: tbl[idx] for k, tbl in self._action_table.items()}
        else:
            a = actions if isinstance(actions, torch.Tensor) else torch.as_tensor(actions)
            names = self._kinds + self._flags
            a = a.to(device=self.device, dtype=self.dtype).reshape(self.num_envs, len(names))
            # clamp keeps gradients for amounts inside [0, max]
            a = torch.minimum(torch.clamp(a, min=0.0), self._action_high)
            out = {k: a[:, i] for i, k in enumerate(names)}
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
            if x.ndim == 2:  # per-layer variable (N, n_layers)
                if v.layer is not None:
                    x = x[:, v.layer]
                elif v.reduce in ("min", "max"):
                    x = getattr(torch, v.reduce)(x, dim=1).values
                else:
                    x = getattr(torch, v.reduce)(x, dim=1)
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
        # hard limits (WOFOSTGym RewardFertilizationThresholdWrapper): applying more once the
        # season total is over the limit replaces the reward with a large penalty
        if "irrigation" in amounts:
            w = amounts["irrigation"]
            self._total_irrigation = self._total_irrigation + w
            over = (self._total_irrigation > rc.max_irrigation) & (w > 0)
            r = torch.where(over, -rc.threshold_penalty * w, r)
        if "fertilization" in amounts:
            n = amounts["fertilization"]
            self._total_n = self._total_n + n
            over = (self._total_n > rc.max_n) & (n > 0)
            r = torch.where(over, -rc.threshold_penalty * n, r)
        # N runoff (WOFOSTGym RewardLimitedRunoffWrapper): any runoff this step replaces the reward
        if rc.runoff_penalty > 0:
            ro = torch.nan_to_num(self._require_engine().get_variable("TOTN_RUNOFF").to(self.dtype), nan=0.0)
            lost = ro - self._prev_runoff
            self._prev_runoff = ro
            r = torch.where(lost > 0, -rc.runoff_penalty * lost, r)
        return torch.where(active, r, torch.zeros_like(r))
