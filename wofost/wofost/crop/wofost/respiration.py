# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
from wofost.base import ParamTemplate, RatesTemplate, SimulationObject
from wofost.batch.traits import Afgen as BAfgen
from wofost.batch.traits import Float as BFloat
from wofost.decorators import prepare_rates


class WOFOST_Maintenance_Respiration(SimulationObject):
    """Maintenance respiration in WOFOST (batched)."""

    class Parameters(ParamTemplate):
        Q10 = BFloat(-99.0)
        RMR = BFloat(-99.0)
        RML = BFloat(-99.0)
        RMS = BFloat(-99.0)
        RMO = BFloat(-99.0)
        RFSETB = BAfgen()

    class RateVariables(RatesTemplate):
        PMRES = BFloat(-99.0)

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk)
        self.kiosk = kiosk

    @prepare_rates
    def __call__(self, day, drv):
        p = self.params
        kk = self.kiosk

        RMRES = p.RMR * kk["WRT"] + p.RML * kk["WLV"] + p.RMS * kk["WST"] + p.RMO * kk["WSO"]
        RMRES = RMRES * p.RFSETB(kk["DVS"])
        TEFF = p.Q10 ** ((drv.TEMP - 25.0) / 10.0)
        self.rates.PMRES = RMRES * TEFF
        return self.rates.PMRES
