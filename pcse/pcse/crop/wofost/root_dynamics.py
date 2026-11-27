# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
from pcse.decorators import prepare_rates, prepare_states
from pcse.base import ParamTemplate, StatesTemplate, RatesTemplate, SimulationObject
from pcse.batch.traits import Float as BFloat, Afgen as BAfgen
from pcse.batch.ops import tmin, tmax, where


class WOFOST_Root_Dynamics(SimulationObject):
    """Root biomass dynamics and rooting depth (batched)."""

    class Parameters(ParamTemplate):
        RDI    = BFloat(-99.)
        RRI    = BFloat(-99.)
        RDMCR  = BFloat(-99.)
        RDMSOL = BFloat(-99.)
        TDWI   = BFloat(-99.)
        IAIRDU = BFloat(-99)
        RDRRTB = BAfgen()

    class RateVariables(RatesTemplate):
        RR   = BFloat(-99.)
        GRRT = BFloat(-99.)
        DRRT = BFloat(-99.)
        GWRT = BFloat(-99.)

    class StateVariables(StatesTemplate):
        RD   = BFloat(-99.)
        RDM  = BFloat(-99.)
        WRT  = BFloat(-99.)
        DWRT = BFloat(-99.)
        TWRT = BFloat(-99.)

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk, publish=["DRRT", "GRRT"])
        self.kiosk = kiosk
        self.states = self.StateVariables(kiosk, publish=["RD","WRT", "TWRT"],
                                          **self._init_states(day))

    def _init_states(self, day):
        params = self.params
        rdmax = tmax(params.RDI, tmin(params.RDMCR, params.RDMSOL))
        RDM = rdmax
        RD = params.RDI
        WRT  = params.TDWI * self.kiosk.FR
        DWRT = 0.
        TWRT = WRT + DWRT
        return dict(RD=RD, RDM=RDM, WRT=WRT, DWRT=DWRT, TWRT=TWRT)

    @prepare_rates
    def calc_rates(self, day, drv):
        p = self.params
        r = self.rates
        s = self.states
        k = self.kiosk

        # Increase in root biomass
        r.GRRT = k.FR * k.DMI
        r.DRRT = s.WRT * p.RDRRTB(k.DVS)
        r.GWRT = r.GRRT - r.DRRT

        # Increase in root depth
        r.RR = tmin((s.RDM - s.RD), p.RRI)
        # Do not let the roots growth if partioning to the roots
        # (variable FR) is zero.
        r.RR = where(k.FR == 0., 0., r.RR)

    @prepare_states
    def integrate(self, day, delt=1.0):
        rates = self.rates
        states = self.states

        # Dry weight of living roots
        states.WRT = states.WRT + rates.GWRT
        # Dry weight of dead roots
        states.DWRT = states.DWRT + rates.DRRT
        # Total weight dry + living roots
        states.TWRT = states.WRT + states.DWRT

        # New root depth
        states.RD = states.RD + rates.RR
