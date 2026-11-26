# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl) and Herman Berghuijs (herman.berghuijs@wur.nl), April 2024

from pcse.traitlets import Float, Int, Instance
from pcse.decorators import prepare_rates, prepare_states
from pcse.util import limit, AfgenTrait
from pcse.base import ParamTemplate, StatesTemplate, RatesTemplate, \
    SimulationObject, VariableKiosk
# ---- batched PCSE (CropBench 2026)
from pcse.batch.traits import Float as BFloat, Int as BInt, Bool as BBool, Date as BDate, \
    Enum as BEnum, Tensor as BTensor, Object as BObject, Afgen as BAfgen
from pcse.batch.ops import limit as blimit, tmin, tmax, where, safe_div, safe_sqrt
from pcse.batch import ops as bops
import torch

class WOFOST_Stem_Dynamics(SimulationObject):
    """Implementation of stem biomass dynamics (batched)."""

    class Parameters(ParamTemplate):
        RDRSTB = BAfgen()
        SSATB  = BAfgen()
        TDWI   = BFloat(-99.)

    class StateVariables(StatesTemplate):
        WST  = BFloat(-99.)
        DWST = BFloat(-99.)
        TWST = BFloat(-99.)
        SAI  = BFloat(-99.) # Stem Area Index

    class RateVariables(RatesTemplate):
        GRST = BFloat(-99.)
        DRST = BFloat(-99.)
        GWST = BFloat(-99.)

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self.rates  = self.RateVariables(kiosk, publish=["DRST", "GRST"])
        self.kiosk  = kiosk
        self.states = self.StateVariables(kiosk, publish=["TWST","WST","SAI"],
                                          **self._init_states(day))

    def _init_states(self, day):
        params = self.params
        FS = self.kiosk["FS"]
        FR = self.kiosk["FR"]
        WST  = (params.TDWI * (1-FR)) * FS
        DWST = 0.
        TWST = WST + DWST
        DVS = self.kiosk["DVS"]
        SAI = WST * params.SSATB(DVS)
        return dict(WST=WST, DWST=DWST, TWST=TWST, SAI=SAI)

    @prepare_rates
    def calc_rates(self, day, drv):
        rates  = self.rates
        states = self.states
        params = self.params
        k = self.kiosk

        DVS = self.kiosk["DVS"]
        FS = self.kiosk["FS"]
        ADMI = self.kiosk["ADMI"]

        # Growth/death rate stems
        rates.GRST = ADMI * FS
        rates.DRST = params.RDRSTB(DVS) * states.WST
        rates.GWST = rates.GRST - rates.DRST - k.REALLOC_ST

    @prepare_states
    def integrate(self, day, delt=1.0):
        params = self.params
        rates = self.rates
        states = self.states

        # Stem biomass (living, dead, total)
        states.WST = states.WST + rates.GWST
        states.DWST = states.DWST + rates.DRST
        states.TWST = states.WST + states.DWST

        # Calculate Stem Area Index (SAI)
        DVS = self.kiosk["DVS"]
        states.SAI = states.WST * params.SSATB(DVS)


