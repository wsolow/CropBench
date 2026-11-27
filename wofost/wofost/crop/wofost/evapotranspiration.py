# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
import torch
from wofost.base import ParamTemplate, RatesTemplate, SimulationObject, StatesTemplate
from wofost.batch.ops import limit as blimit
from wofost.batch.ops import tmax, tmin, where
from wofost.batch.traits import Afgen as BAfgen
from wofost.batch.traits import Bool as BBool
from wofost.batch.traits import Float as BFloat
from wofost.batch.traits import Int as BInt
from wofost.batch.traits import Tensor as BTensor
from wofost.decorators import prepare_rates
from wofost.traitlets import Instance


def SWEAF_batch(ET0, DEPNR):
    """Batched SWEAF (same formula as ``SWEAF``)."""
    A = 0.76
    B = 1.5
    sweaf = 1.0 / (A + B * ET0) - (5.0 - DEPNR) * 0.10
    sweaf = where(DEPNR < 3.0, sweaf + (ET0 - 0.6) / (DEPNR * (DEPNR + 3.0)), sweaf)
    return blimit(0.10, 0.95, sweaf)


class EvapotranspirationWrapper(SimulationObject):
    """Selects the evapotranspiration module (structural choice, same for all envs):
    layered soil -> EvapotranspirationCO2Layered, otherwise EvapotranspirationCO2."""

    etmodule = Instance(SimulationObject)

    def initialize(self, day, kiosk, parvalues):
        if "soil_profile" in parvalues:
            self.etmodule = EvapotranspirationCO2Layered(day, kiosk, parvalues)
        elif "CO2" in parvalues and "CO2TRATB" in parvalues:
            self.etmodule = EvapotranspirationCO2(day, kiosk, parvalues)
        else:
            raise NotImplementedError("Batched WOFOST supports EvapotranspirationCO2(Layered) only")

    def __call__(self, day, drv):
        r = self.etmodule(day, drv)
        return r


class EvapotranspirationCO2(SimulationObject):
    """Potential evaporation and crop transpiration with CO2 effect on TRAMX (batched)."""

    _hidden = ("_IDWST", "_IDOST")

    class Parameters(ParamTemplate):
        CFET = BFloat(-99.0)
        DEPNR = BFloat(-99.0)
        KDIFTB = BAfgen()
        IAIRDU = BFloat(-99.0)
        IOX = BFloat(-99.0)
        CRAIRC = BFloat(-99.0)
        SM0 = BFloat(-99.0)
        SMW = BFloat(-99.0)
        SMFCF = BFloat(-99.0)
        CO2 = BFloat(-99.0)
        CO2TRATB = BAfgen()

    class RateVariables(RatesTemplate):
        EVWMX = BFloat(-99.0)
        EVSMX = BFloat(-99.0)
        TRAMX = BFloat(-99.0)
        TRA = BFloat(-99.0)
        TRALY = BTensor()
        IDOS = BBool(False)
        IDWS = BBool(False)
        RFWS = BFloat(-99.0)
        RFOS = BFloat(-99.0)
        RFTRA = BFloat(-99.0)

    class StateVariables(StatesTemplate):
        IDOST = BInt(-99)
        IDWST = BInt(-99)

    def initialize(self, day, kiosk, parvalues):
        self.kiosk = kiosk
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk, publish=["EVWMX", "EVSMX", "TRAMX", "TRA", "TRALY", "RFTRA"])
        vals = self._init_states(day)
        self._IDWST = self._as_tensor(vals.pop("_IDWST"))
        self._IDOST = self._as_tensor(vals.pop("_IDOST"))
        self.states = self.StateVariables(kiosk, **vals)

    def _init_states(self, day):
        return {"IDOST": -999, "IDWST": -999, "_IDWST": 0.0, "_IDOST": 0.0}

    @prepare_rates
    def __call__(self, day, drv):
        p = self.params
        r = self.rates
        k = self.kiosk

        # Reduction factor for CO2 on TRAMX
        RF_TRAMX_CO2 = p.CO2TRATB(p.CO2)

        # crop specific correction on potential transpiration rate
        ET0_CROP = tmax(0.0, p.CFET * drv.ET0)

        # maximum evaporation and transpiration rates
        KGLOB = 0.75 * p.KDIFTB(k.DVS)
        EKL = torch.exp(-KGLOB * k.LAI)
        r.EVWMX = drv.E0 * EKL
        r.EVSMX = tmax(0.0, drv.ES0 * EKL)
        r.TRAMX = ET0_CROP * (1.0 - EKL) * RF_TRAMX_CO2

        # Critical soil moisture
        SWDEP = SWEAF_batch(ET0_CROP, p.DEPNR)
        SMCR = (1.0 - SWDEP) * (p.SMFCF - p.SMW) + p.SMW

        # Reduction factor for transpiration in case of water shortage (RFWS)
        r.RFWS = blimit(0.0, 1.0, (k.SM - p.SMW) / (SMCR - p.SMW))

        # reduction in transpiration in case of oxygen shortage (RFOS)
        ox = (p.IAIRDU == 0) & (p.IOX == 1)
        RFOSMX = blimit(0.0, 1.0, (p.SM0 - k.SM) / p.CRAIRC)
        r.RFOS = where(ox, RFOSMX + (1.0 - tmin(k.DSOS, 4) / 4.0) * (1.0 - RFOSMX), 1.0)

        # Transpiration rate multiplied with reduction factors for oxygen and water
        r.RFTRA = r.RFOS * r.RFWS
        r.TRA = r.TRAMX * r.RFTRA

        # Counting stress days
        ws = r.RFWS < 1.0
        r.IDWS = ws
        self._IDWST = self._IDWST + ws.to(self._IDWST.dtype)
        os_ = r.RFOS < 1.0
        r.IDOS = os_
        self._IDOST = self._IDOST + os_.to(self._IDOST.dtype)

        return r.TRA, r.TRAMX

    def finalize(self, day, mask=None):
        mask = self.ctx.true() if mask is None else mask
        self.states.IDWST = where(mask, self._IDWST, self.states.IDWST)
        self.states.IDOST = where(mask, self._IDOST, self.states.IDOST)
        SimulationObject.finalize(self, day, mask)


class EvapotranspirationCO2Layered(SimulationObject):
    """Evapotranspiration with CO2 effect for the multi-layer water balance (batched).

    Per-layer quantities have shape (N, L). The soil layer properties come from the batched
    soil profile owned by the layered water balance (``parvalues['soil_profile']``).
    """

    _hidden = ("_IDWST", "_IDOST")
    soil_profile = None

    class Parameters(ParamTemplate):
        CFET = BFloat(-99.0)
        DEPNR = BFloat(-99.0)
        KDIFTB = BAfgen()
        IAIRDU = BFloat(-99.0)
        IOX = BFloat(-99.0)
        OMEGAC = BFloat(-99.0)
        CO2 = BFloat(-99.0)
        CO2TRATB = BAfgen()

    class RateVariables(RatesTemplate):
        EVWMX = BFloat(-99.0)
        EVSMX = BFloat(-99.0)
        TRAMX = BFloat(-99.0)
        TRA = BFloat(-99.0)
        TRALY = BTensor()
        IDOS = BBool(False)
        IDWS = BBool(False)
        RFWS = BTensor()
        RFOS = BTensor()
        RFTRALY = BTensor()
        RFTRA = BFloat(-99.0)

    class StateVariables(StatesTemplate):
        IDOST = BInt(-99)
        IDWST = BInt(-99)

    def initialize(self, day, kiosk, parvalues):
        self._soil_profile = parvalues["soil_profile"]
        self.kiosk = kiosk
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk, publish=["EVWMX", "EVSMX", "TRAMX", "TRA", "TRALY", "RFTRA"])
        vals = self._init_states(day)
        self._IDWST = self._as_tensor(vals.pop("_IDWST"))
        self._IDOST = self._as_tensor(vals.pop("_IDOST"))
        self.states = self.StateVariables(kiosk, **vals)

    def _init_states(self, day):
        return {"IDOST": -999, "IDWST": -999, "_IDWST": 0.0, "_IDOST": 0.0}

    @prepare_rates
    def __call__(self, day, drv):
        p = self.params
        r = self.rates
        k = self.kiosk
        sp = self._soil_profile

        # Reduction factor for CO2 on TRAMX
        RF_TRAMX_CO2 = p.CO2TRATB(p.CO2)

        # crop specific correction on potential transpiration rate
        ET0_CROP = tmax(0.0, p.CFET * drv.ET0)

        # maximum evaporation and transpiration rates
        KGLOB = 0.75 * p.KDIFTB(k.DVS)
        EKL = torch.exp(-KGLOB * k.LAI)
        r.EVWMX = drv.E0 * EKL
        r.EVSMX = tmax(0.0, drv.ES0 * EKL)
        r.TRAMX = ET0_CROP * (1.0 - EKL) * RF_TRAMX_CO2

        # Critical soil moisture
        SWDEP = SWEAF_batch(ET0_CROP, p.DEPNR).unsqueeze(1)

        SM = k.SM
        SMCR = (1.0 - SWDEP) * (sp.SMFCF - sp.SMW) + sp.SMW
        RFWS = blimit(0.0, 1.0, (SM - sp.SMW) / (SMCR - sp.SMW))
        ox = ((p.IAIRDU == 0) & (p.IOX == 1)).unsqueeze(1)
        RFOSMX = blimit(0.0, 1.0, (sp.SM0 - SM) / sp.CRAIRC)
        RFOS = where(ox, RFOSMX + (1.0 - k.DSOS.unsqueeze(1) / 4.0) * (1.0 - RFOSMX), 1.0)
        RD = k.RD.unsqueeze(1)
        depth = sp.depth_top
        root_fraction = tmax(0.0, (tmin(RD, depth + sp.Thickness) - depth)) / RD
        TRALY = r.TRAMX.unsqueeze(1) * RFWS * root_fraction

        # total transpiration rate and transpiration reduction factor without compensation
        TRA = TRALY.sum(dim=1)
        pos = r.TRAMX > 0.0
        RFTRA = where(pos, TRA / where(pos, r.TRAMX, 1.0), 1.0)

        # transpiration rate per layer with root water uptake compensation
        nz = (TRA != 0.0).unsqueeze(1)
        comp = tmin(1.0 / where(nz.squeeze(1), RFTRA, 1.0), 1.0 / p.OMEGAC).unsqueeze(1)
        TRALYC_layer = RFOS * TRALY * comp
        cap = (SM - sp.SMW) * sp.Thickness
        TRALYC = where(nz, where(TRALYC_layer <= cap, TRALYC_layer, cap), 0.0)

        # Counting stress days
        ws = (RFWS < 1.0).any(dim=1)
        r.IDWS = ws
        self._IDWST = self._IDWST + ws.to(self._IDWST.dtype)
        os_ = (RFOS < 1.0).any(dim=1)
        r.IDOS = os_
        self._IDOST = self._IDOST + os_.to(self._IDOST.dtype)

        # total transpiration rate and transpiration reduction factor with compensation
        TRAC = TRALYC.sum(dim=1)
        RFTRAC = where(pos, TRAC / where(pos, r.TRAMX, 1.0), 1.0)
        r.TRA = TRAC
        r.TRALY = TRALYC
        r.RFTRA = RFTRAC
        r.RFOS = RFOS
        r.RFWS = RFWS

    def finalize(self, day, mask=None):
        mask = self.ctx.true() if mask is None else mask
        self.states.IDWST = where(mask, self._IDWST, self.states.IDWST)
        self.states.IDOST = where(mask, self._IDOST, self.states.IDOST)
        SimulationObject.finalize(self, day, mask)
