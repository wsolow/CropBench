# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
from wofost.base import ParamTemplate, RatesTemplate, SimulationObject
from wofost.batch.ops import safe_div, tmax, tmin, where
from wofost.batch.traits import Afgen as BAfgen
from wofost.batch.traits import Float as BFloat
from wofost.decorators import prepare_rates

"""
Class to calculate nitrogen stress factors:

"""


class N_Stress(SimulationObject):
    """Implementation of N stress calculation through nitrogen nutrition index (batched)."""

    class Parameters(ParamTemplate):
        NMAXLV_TB = BAfgen()
        NSLLV_TB = BAfgen()
        NMAXRT_FR = BFloat(-99.0)
        NMAXST_FR = BFloat(-99.0)
        NRESIDLV = BFloat(-99.0)
        NRESIDST = BFloat(-99.0)
        NMAXSO = BFloat(-99.0)
        RGRLAI_MIN = BFloat(-99.0)
        RGRLAI = BFloat(-99.0)

    class RateVariables(RatesTemplate):
        NSLLV = BFloat()
        RFRGRL = BFloat()

    def initialize(self, day, kiosk, parvalues):
        self.kiosk = kiosk
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk, publish=["NSLLV", "RFRGRL"])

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
        NstressIndexDLV = where(ratio <= 1, 1.0, where(ratio > 2, 2.0, ratio))
        r.NSLLV = p.NSLLV_TB(NstressIndexDLV)

        # Nitrogen concentration in leaves
        NconcentrationLV = where(k.WLV > 0, safe_div(k.NamountLV, k.WLV), 0.0)

        NstressIndexRGRLAI = tmax(0, tmin(1, (NconcentrationLV - 0.9 * NMAXLV) / (NMAXLV - 0.9 * NMAXLV)))
        r.RFRGRL = 1 - (1.0 - NstressIndexRGRLAI) * (p.RGRLAI - p.RGRLAI_MIN) / p.RGRLAI
