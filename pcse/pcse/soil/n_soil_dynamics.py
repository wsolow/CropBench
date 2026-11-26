# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
# Batched/tensor version for CropBench (2026).
from pcse.batch.traits import Float
from pcse.batch.ops import where, tmax, tmin
from pcse.decorators import prepare_rates, prepare_states
from pcse.base import ParamTemplate, StatesTemplate, RatesTemplate, \
    SimulationObject
from pcse import signals


class N_PotentialProduction(SimulationObject):
    """Provides unlimited soil N for potential production simulations.

    NAVAIL just remains 100 kg/ha whatever the crop takes.
    """

    class StateVariables(StatesTemplate):
        NAVAIL = Float(-99.)  # total mineral N from soil and fertiliser  kg N ha-1

    def initialize(self, day, kiosk, parvalues):
        self.states = self.StateVariables(kiosk, publish=["NAVAIL"], NAVAIL=100.)

    def calc_rates(self, day, drv):
        pass

    @prepare_states
    def integrate(self, day, delt=1.0):
        self.touch()


class N_Soil_Dynamics(SimulationObject):
    """Simple soil N balance (classic N balance of WOFOST 8.1), batched.

    "RNuptake in kiosk" (scalar) == crop growing this step (``ctx.masks['crop_growing']``).
    ``_on_APPLY_N`` accepts tensor amounts (actions) and a mask.
    """
    _hidden = ("NSOILI",)

    class Parameters(ParamTemplate):
        NSOILBASE = Float(-99.)  # total mineral soil N available at start of growth period [kg N/ha]
        NSOILBASE_FR = Float(-99.)  # fraction of soil mineral N coming available per day [day-1]
        NAVAILI = Float()
        BG_N_SUPPLY = Float()

    class StateVariables(StatesTemplate):
        NSOIL = Float(-99.)  # mineral N available from soil for crop    kg N ha-1
        NAVAIL = Float(-99.)  # total mineral N from soil and fertiliser  kg N ha-1

    class RateVariables(RatesTemplate):
        RNSOIL = Float(-99.)
        RNAVAIL = Float(-99.)
        # Rate of fertilizer supply for N [kg/ha/day]
        FERT_N_SUPPLY = Float()

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk)
        self.kiosk = kiosk

        # INITIAL STATES
        p = self.params
        self.NSOILI = p.NSOILBASE
        self.states = self.StateVariables(kiosk,
            publish=["NAVAIL"], NSOIL=p.NSOILBASE, NAVAIL=p.NAVAILI)
        self._connect_signal(self._on_APPLY_N, signals.apply_n)

    @prepare_rates
    def calc_rates(self, day, drv):
        r = self.rates
        s = self.states
        p = self.params
        k = self.kiosk

        r.RNSOIL = -tmax(0., tmin(p.NSOILBASE_FR * self.NSOILI, s.NSOIL))

        # Check uptake rates from crop, if a crop is actually growing
        RNuptake = where(self.ctx.masks["crop_growing"], k.RNuptake, 0.)
        r.RNAVAIL = r.FERT_N_SUPPLY + p.BG_N_SUPPLY - RNuptake - r.RNSOIL

    @prepare_states
    def integrate(self, day, delt=1.0):
        rates = self.rates
        states = self.states

        # mineral N amount in the soil
        states.NSOIL = states.NSOIL + rates.RNSOIL * delt

        # total (soil + fertilizer) N amount in soil
        states.NAVAIL = states.NAVAIL + rates.RNAVAIL * delt

    def _on_APPLY_N(self, N_amount=None, N_recovery=None, mask=None):
        mask = self.ctx.true() if mask is None else mask
        r = self.rates
        r.FERT_N_SUPPLY = where(mask, N_amount * N_recovery, r.FERT_N_SUPPLY)
