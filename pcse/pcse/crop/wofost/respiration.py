# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
from pcse.traitlets import Float, Int, Instance, Dict
from pcse.decorators import prepare_rates, prepare_states
from pcse.base import ParamTemplate, SimulationObject, RatesTemplate
from pcse.util import AfgenTrait
# ---- batched PCSE (CropBench 2026)
from pcse.batch.traits import Float as BFloat, Int as BInt, Bool as BBool, Date as BDate, \
    Enum as BEnum, Tensor as BTensor, Object as BObject, Afgen as BAfgen
from pcse.batch.ops import limit as blimit, tmin, tmax, where, safe_div, safe_sqrt
from pcse.batch import ops as bops
import torch

class WOFOST_Maintenance_Respiration(SimulationObject):
    """Maintenance respiration in WOFOST (batched)."""

    class Parameters(ParamTemplate):
        Q10 = BFloat(-99.)
        RMR = BFloat(-99.)
        RML = BFloat(-99.)
        RMS = BFloat(-99.)
        RMO = BFloat(-99.)
        RFSETB = BAfgen()

    class RateVariables(RatesTemplate):
        PMRES = BFloat(-99.)

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk)
        self.kiosk = kiosk

    @prepare_rates
    def __call__(self, day, drv):
        p = self.params
        kk = self.kiosk

        RMRES = (p.RMR * kk["WRT"] +
                 p.RML * kk["WLV"] +
                 p.RMS * kk["WST"] +
                 p.RMO * kk["WSO"])
        RMRES = RMRES * p.RFSETB(kk["DVS"])
        TEFF = p.Q10**((drv.TEMP-25.)/10.)
        self.rates.PMRES = RMRES * TEFF
        return self.rates.PMRES


