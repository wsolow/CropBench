# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
# Batched version (CropBench 2026): the decorators apply the component's activity mask.
"""Decorators for the calc_rates / integrate sections of SimulationObjects.

In batched PCSE every component computes all N environments, and afterwards the results are
merged with the previous values according to the component's activity mask
(``SimulationObject._get_mask()``):

* ``prepare_rates``: inactive envs get zero Float/Int/Bool rates (as if the component was not
  called and the rates were zerofied), tensor rates, states and hidden states keep their
  previous values.
* ``prepare_states``: inactive envs keep their previous states and hidden states.
"""
from functools import wraps


def prepare_rates(f):
    @wraps(f)
    def wrapper(self, *args, **kwargs):
        mask = self._get_mask()
        st, rt = self.states, self.rates
        snap_s = st.snapshot() if st is not None else None
        snap_r = rt.snapshot() if rt is not None else None
        snap_h = self._snapshot_hidden()
        ret = f(self, *args, **kwargs)
        if rt is not None:
            rt.apply_mask(mask, snap_r)
        if st is not None:
            st.apply_mask(mask, snap_s)
        self._apply_hidden_mask(mask, snap_h)
        return ret
    return wrapper


def prepare_states(f):
    @wraps(f)
    def wrapper(self, *args, **kwargs):
        mask = self._get_mask()
        st = self.states
        snap_s = st.snapshot() if st is not None else None
        snap_h = self._snapshot_hidden()
        ret = f(self, *args, **kwargs)
        if st is not None:
            st.apply_mask(mask, snap_s)
        self._apply_hidden_mask(mask, snap_h)
        return ret
    return wrapper
