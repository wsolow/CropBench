# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
"""
Class to calculate nitrogen stress factors:

"""

from pcse.traitlets import Float
from pcse.util import limit, AfgenTrait
from pcse.base import ParamTemplate, SimulationObject, RatesTemplate
from pcse.decorators import prepare_rates
# ---- batched PCSE (CropBench 2026)
from pcse.batch.traits import Float as BFloat, Int as BInt, Bool as BBool, Date as BDate, \
    Enum as BEnum, Tensor as BTensor, Object as BObject, Afgen as BAfgen
from pcse.batch.ops import limit as blimit, tmin, tmax, where, safe_div, safe_sqrt
from pcse.batch import ops as bops
import torch

class N_Stress(SimulationObject):
    """Implementation of N stress calculation through nitrogen nutrition index (batched)."""

    class Parameters(ParamTemplate):
        NMAXLV_TB = BAfgen()
        NSLLV_TB = BAfgen()
        NMAXRT_FR = BFloat(-99.)
        NMAXST_FR = BFloat(-99.)
        NRESIDLV = BFloat(-99.)
        NRESIDST = BFloat(-99.)
        NMAXSO = BFloat(-99.)
        RGRLAI_MIN = BFloat(-99.)
        RGRLAI = BFloat(-99.)

    class RateVariables(RatesTemplate):
        NSLLV = BFloat()
        RFRGRL = BFloat()

    def initialize(self, day, kiosk, parvalues):
        self.kiosk = kiosk
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk, publish = ["NSLLV", "RFRGRL"])

    @prepare_rates
    def __call__(self, day, drv):
        p = self.params
        r = self.rates
        k = self.kiosk

        # Maximum N concentrations in leaves (kg N kg-1 DM)
        NMAXLV = p.NMAXLV_TB(k.DVS)

        # Maximum N concentrations in stems and roots (kg N kg-1 DM)
        NMAXST = p.NMAXST_FR * NMAXLV

        # Total vegetative living above-ground biomass (kg DM ha-1)
        NamountABG = k.NamountLV + k.NamountST + k.NamountSO
        NamountABGMX = k.WLV * NMAXLV + k.WST * NMAXST + k.WSO * p.NMAXSO

        ratio = safe_div(NamountABGMX, NamountABG)
        NstressIndexDLV = where(ratio <= 1, 1., where(ratio > 2, 2., ratio))
        r.NSLLV = p.NSLLV_TB(NstressIndexDLV)

        # Nitrogen concentration in leaves
        NconcentrationLV = where(k.WLV > 0, safe_div(k.NamountLV, k.WLV), 0.)

        NstressIndexRGRLAI = tmax(0, tmin(1, (NconcentrationLV - 0.9 * NMAXLV) / (NMAXLV - 0.9 * NMAXLV)))
        r.RFRGRL = 1 - (1.-NstressIndexRGRLAI)*(p.RGRLAI-p.RGRLAI_MIN) / p.RGRLAI


