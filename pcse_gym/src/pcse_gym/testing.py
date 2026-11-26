"""A toy engine that implements the BatchedEngine protocol, for testing WofostEnv before the
real batched WOFOST engine exists. The dynamics are made up but differentiable."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from .engine import APPLY_N, APPLY_N_SNOMIN, IRRIGATE


class MockBatchedEngine:
    def __init__(self, n_envs=2, device="cpu", dtype=torch.float32, season_length=150):
        self.n_envs, self.device, self.dtype = n_envs, torch.device(device), dtype
        self.season_length = season_length
        self.signals: list[tuple[str, dict]] = []
        self._state = {}
        self.reset(torch.ones(n_envs, dtype=torch.bool, device=self.device))

    def _z(self):
        return torch.zeros(self.n_envs, dtype=self.dtype, device=self.device)

    def reset(self, mask):
        init = {"day": self._z(), "DVS": self._z(), "LAI": self._z() + 0.1, "TAGP": self._z(),
                "TWSO": self._z(), "SM": self._z() + 0.3, "NAVAIL": self._z() + 20.0}
        for k, v in init.items():
            self._state[k] = torch.where(mask, v, self._state[k]) if k in self._state else v
        self._pending_w = self._z()
        self._pending_n = self._z()

    def _send_signal(self, signal, **kw):
        self.signals.append((signal, kw))
        if signal == IRRIGATE:
            self._pending_w = self._pending_w + kw["amount"] * kw["efficiency"]
        elif signal == APPLY_N:
            self._pending_n = self._pending_n + kw["N_amount"] * kw["N_recovery"]
        elif signal == APPLY_N_SNOMIN:
            self._pending_n = self._pending_n + 0.27 * kw["amount"]

    @property
    def terminated(self):
        return self._state["day"] >= self.season_length

    @property
    def drv(self):
        d = self._state["day"]
        return SimpleNamespace(TMIN=5 + 5 * torch.sin(d / 30), TMAX=15 + 5 * torch.sin(d / 30),
                               RAIN=torch.full_like(d, 0.1), IRRAD=torch.full_like(d, 1.5e7))

    def run(self, days=1):
        for _ in range(days):
            s, act = self._state, ~self.terminated
            sm = torch.clamp(s["SM"] - 0.01 + 0.02 * self._pending_w, 0.05, 0.45)
            navail = s["NAVAIL"] + self._pending_n
            growth = 50 * torch.tanh(sm / 0.25) * torch.tanh(navail / 30)
            new = {"day": s["day"] + 1, "DVS": s["DVS"] + 2.0 / self.season_length, "SM": sm,
                   "NAVAIL": navail * 0.98, "TAGP": s["TAGP"] + growth,
                   "TWSO": s["TWSO"] + growth * (s["DVS"] > 1.0), "LAI": s["LAI"] + growth / 2000}
            self._state = {k: torch.where(act, new[k], s[k]) for k in s}
            self._pending_w, self._pending_n = self._z(), self._z()

    def get_variable(self, name):
        return self._state[name]
