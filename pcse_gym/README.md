# pcse_gym

Gymnasium environments around the **batched (tensor, CPU/GPU) PCSE/WOFOST 8.1 engine** of CropBench (`../pcse/BATCHED.md`, `../PLAN_batched_pcse.md`).

One `WofostEnv` simulates N fields with one batched engine. Everything is a `torch.Tensor` of shape `(N,)` on the engine's device, and the env returns tensors directly (no numpy round trip):

| `step()` output | shape | meaning |
|---|---|---|
| `obs` | `(N, n_obs)` | configured engine variables and weather drivers |
| `reward` | `(N,)` | increase of the yield variable minus water/fertilizer costs |
| `terminated` | `(N,)` bool | the engine ended that field's simulation |
| `truncated` | `(N,)` bool | `max_steps` reached |

In continuous action mode the reward is differentiable with respect to the action amounts: gradients flow through the engine back to the irrigation and fertilizer actions.

## Status

The env talks to the engine only through the `BatchedEngine` protocol in `engine.py` (`run`, `get_variable`, `drv`, `terminated`, `reset(mask)`, `apply_action`). The batched `pcse.engine.Engine` implements it (actions are queued with `apply_action` so they take effect with the timing of scheduled agromanagement events). `tests/test_real_engine.py` runs the env on the real engine. `pcse_gym.testing.MockBatchedEngine` implements the protocol with toy dynamics for fast tests. Partial resets (`reset_mask`) need per-env clocks, which the batched engine does not have yet (shared calendar); full resets work.

| Action | Status |
|---|---|
| Irrigation (`irrigate` signal: amount, efficiency) | supported |
| N fertilization (`apply_n`, or `apply_n_snomin` for SNOMIN) | supported |
| Planting / harvesting | config placeholder (`CropCalendarActionConfig`); needs per-env crop start/finish entry points in the engine |

## Configuration

Spaces are built from dataclasses (`config.py`):

```python
import torch
from pcse_gym import WofostEnv, WofostEnvConfig, ActionConfig, RewardConfig

cfg = WofostEnvConfig(
    n_envs=1024, device="cuda", dtype=torch.float32,
    model_config="Wofost81_NWLP_CWB_CNB",
    intervention_interval=7,                    # days per step
    action=ActionConfig(mode="discrete"),       # Discrete: no-op + each irrigation/N level
    reward=RewardConfig(irrigation_cost=10.0, fertilizer_cost=1.0),
)
env = WofostEnv(cfg, engine_factory=my_factory)  # factory: cfg -> batched engine
obs, info = env.reset()
obs, r, term, trunc, info = env.step(torch.zeros(1024, dtype=torch.long))
env.reset(options={"reset_mask": term | trunc})  # per-env reset (autoreset is disabled)
```

- **Discrete mode:** one `Discrete(K)` action per env. Index 0 is the no-op, followed by each level of each enabled action kind.
- **Continuous mode:** a `Box` per env with one amount per enabled kind, clamped to `[0, max_amount]`.
- **Finished envs:** they receive no-op actions and zero reward.

## Install and test

```bash
pip install -e ".[test]"
python -m pytest
```

The `src/` layout keeps this folder from shadowing the installed package when Python runs from the CropBench root.
