# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl) and Herman Berghuijs, January 2024

from pcse.traitlets import Float, Int, Instance
from pcse.decorators import prepare_rates, prepare_states
from pcse.util import limit
from pcse.base import ParamTemplate, StatesTemplate, RatesTemplate, \
    SimulationObject, VariableKiosk
# ---- batched PCSE (CropBench 2026)
from pcse.batch.traits import Float as BFloat, Int as BInt, Bool as BBool, Date as BDate, \
    Enum as BEnum, Tensor as BTensor, Object as BObject, Afgen as BAfgen
from pcse.batch.ops import limit as blimit, tmin, tmax, where, safe_div, safe_sqrt
from pcse.batch import ops as bops
import torch

class WOFOST_Storage_Organ_Dynamics(SimulationObject):
    """Implementation of storage organ dynamics (batched)."""

    class Parameters(ParamTemplate):
        SPA  = BFloat(-99.)
        TDWI = BFloat(-99.)

    class StateVariables(StatesTemplate):
        WSO  = BFloat(-99.) # Weight living storage organs
        DWSO = BFloat(-99.) # Weight dead storage organs
        TWSO = BFloat(-99.) # Total weight storage organs
        PAI  = BFloat(-99.) # Pod Area Index

    class RateVariables(RatesTemplate):
        GRSO = BFloat(-99.)
        DRSO = BFloat(-99.)
        GWSO = BFloat(-99.)

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self.rates  = self.RateVariables(kiosk, publish = ["GRSO"])
        self.kiosk = kiosk
        self.states = self.StateVariables(kiosk, publish=["TWSO","WSO","PAI"],
                                          **self._init_states(day))

    def _init_states(self, day):
        params = self.params
        FO = self.kiosk["FO"]
        FR = self.kiosk["FR"]
        WSO  = (params.TDWI * (1-FR)) * FO
        DWSO = 0.
        TWSO = WSO + DWSO
        PAI = WSO * params.SPA
        return dict(WSO=WSO, DWSO=DWSO, TWSO=TWSO, PAI=PAI)

    @prepare_rates
    def calc_rates(self, day, drv):
        rates  = self.rates
        k = self.kiosk

        FO = self.kiosk["FO"]
        ADMI = self.kiosk["ADMI"]

        # Growth/death rate organs
        rates.GRSO = ADMI * FO
        rates.DRSO = 0.0
        rates.GWSO = rates.GRSO - rates.DRSO + k.REALLOC_SO

    @prepare_states
    def integrate(self, day, delt=1.0):
        params = self.params
        rates = self.rates
        states = self.states

        # Stem biomass (living, dead, total)
        states.WSO = states.WSO + rates.GWSO
        states.DWSO = states.DWSO + rates.DRSO
        states.TWSO = states.WSO + states.DWSO

        # Calculate Pod Area Index (SAI)
        states.PAI = states.WSO * params.SPA


