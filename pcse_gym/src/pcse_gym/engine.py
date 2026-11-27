"""The interface WofostEnv expects from the batched PCSE engine (PLAN_batched_pcse.md §3.4, §3.8).

The batched engine is still being built, so the env talks to it only through this protocol.
Every value is a tensor of shape ``(N,)`` on the engine's device.
"""
from __future__ import annotations

from typing import Any, Callable, Protocol, runtime_checkable

import torch

from .config import WofostEnvConfig


@runtime_checkable
class BatchedEngine(Protocol):
    n_envs: int
    device: torch.device

    def run(self, days: int = 1) -> None:
        """Advance every env that is still active by ``days``."""

    def get_variable(self, varname: str) -> torch.Tensor:
        """State/rate for all envs, shape (N,). NaN where undefined (e.g. no crop)."""

    @property
    def drv(self) -> Any:
        """Driving variables of the current day; attributes broadcast to (N,)."""

    @property
    def terminated(self) -> torch.Tensor:
        """Bool (N,): the simulation of that env has ended (per-env flag_terminate)."""

    def reset(self, mask: torch.Tensor) -> None:
        """Re-initialize the envs where ``mask`` is True (the others continue untouched). The
        batched PCSE engine restarts them in a random year with complete weather (per-field
        clocks; ``torch.manual_seed`` makes the choice reproducible)."""

    def apply_action(self, signal: str, **kwargs: Any) -> None:
        """Queue a management signal (tensor payloads) for the next step; it is dispatched after
        the AgroManager and before the rate calculation, like scheduled events."""

    def _send_signal(self, signal: str, **kwargs: Any) -> None:
        """Dispatch a signal with tensor payloads to the engine's components."""


EngineFactory = Callable[[WofostEnvConfig], BatchedEngine]

try:  # signal names are plain strings defined in pcse.signals
    from pcse import signals as _sig
    IRRIGATE, APPLY_N, APPLY_N_SNOMIN = _sig.irrigate, _sig.apply_n, _sig.apply_n_snomin
except Exception:  # pragma: no cover - pcse not importable (e.g. tests with a mock engine)
    IRRIGATE, APPLY_N, APPLY_N_SNOMIN = "IRRIGATE", "APPLY_N", "APPLY_N_SNOMIN"


def _dispatch(engine, signal, **kw):
    """Queue the action (batched PCSE: ``apply_action``) or send it directly (mock engines).

    Queuing matters: an action sent directly before ``run()`` would be applied before the next
    integration, and rate-type effects (e.g. the one-day fertilizer N supply) would be zeroed by
    the engine's zerofy before they are used."""
    if hasattr(engine, "apply_action"):
        engine.apply_action(signal, **kw)
    else:
        engine._send_signal(signal=signal, **kw)


def send_irrigation(engine: BatchedEngine, amount: torch.Tensor, efficiency: torch.Tensor) -> None:
    """Irrigation for all envs; amount 0 is a no-op for that env (masked tensor event)."""
    _dispatch(engine, IRRIGATE, amount=amount, efficiency=efficiency)


def send_fertilization(engine: BatchedEngine, amount: torch.Tensor, cfg) -> None:
    if cfg.signal == "apply_n":
        recovery = torch.full_like(amount, cfg.recovery)
        _dispatch(engine, APPLY_N, N_amount=amount, N_recovery=recovery)
    else:
        kw = {k: torch.full_like(amount, v) for k, v in cfg.snomin_kwargs.items()}
        _dispatch(engine, APPLY_N_SNOMIN, amount=amount, **kw)


def send_planting(engine: BatchedEngine, mask: torch.Tensor, cfg) -> None:
    raise NotImplementedError("planting needs a per-env crop_start entry point in the batched engine")


def send_harvest(engine: BatchedEngine, mask: torch.Tensor, cfg) -> None:
    raise NotImplementedError("harvesting needs a per-env crop_finish entry point in the batched engine")
