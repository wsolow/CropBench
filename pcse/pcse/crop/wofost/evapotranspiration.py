# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
from math import exp

import array
import numpy as np

from pcse.traitlets import Float, Int, Instance, Bool, Instance
from pcse.decorators import prepare_rates, prepare_states
from pcse.base import ParamTemplate, StatesTemplate, RatesTemplate, \
                         SimulationObject
from pcse.util import limit, AfgenTrait
# ---- batched PCSE (CropBench 2026)
import torch
from pcse.batch.traits import Float as BFloat, Int as BInt, Bool as BBool, Tensor as BTensor, \
    Afgen as BAfgen
from pcse.batch.ops import limit as blimit, tmin, tmax, where, safe_div
from pcse.batch import ops as bops


def SWEAF_batch(ET0, DEPNR):
    """Batched SWEAF (same formula as ``SWEAF``)."""
    A = 0.76
    B = 1.5
    sweaf = 1./(A+B*ET0) - (5.-DEPNR)*0.10
    sweaf = where(DEPNR < 3., sweaf + (ET0-0.6)/(DEPNR*(DEPNR+3.)), sweaf)
    return blimit(0.10, 0.95, sweaf)


def SWEAF(ET0, DEPNR):
    """Calculates the Soil Water Easily Available Fraction (SWEAF).

    :param ET0: The evapotranpiration from a reference crop.
    :param DEPNR: The crop dependency number.
    
    The fraction of easily available soil water between field capacity and
    wilting point is a function of the potential evapotranspiration rate
    (for a closed canopy) in cm/day, ET0, and the crop group number, DEPNR
    (from 1 (=drought-sensitive) to 5 (=drought-resistent)). The function
    SWEAF describes this relationship given in tabular form by Doorenbos &
    Kassam (1979) and by Van Keulen & Wolf (1986; p.108, table 20)
    http://edepot.wur.nl/168025.
    """
    A = 0.76
    B = 1.5
    # curve for CGNR 5, and other curves at fixed distance below it
    sweaf = 1./(A+B*ET0) - (5.-DEPNR)*0.10

    # Correction for lower curves (CGNR less than 3)
    if (DEPNR < 3.):
        sweaf += (ET0-0.6)/(DEPNR*(DEPNR+3.))

    return limit(0.10, 0.95, sweaf)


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
            raise NotImplementedError("Batched PCSE supports EvapotranspirationCO2(Layered) only")

    def __call__(self, day, drv):
        r = self.etmodule(day, drv)
        return r


class Evapotranspiration(SimulationObject):
    """Calculation of potential evaporation (water and soil) rates and actual
    crop transpiration rate.
        
    *Simulation parameters*:
    
    =======  ============================================= =======  ============
     Name     Description                                   Type     Unit
    =======  ============================================= =======  ============
    CFET     Correction factor for potential transpiration   SCr       -
             rate.
    DEPNR    Dependency number for crop sensitivity to       SCr       -
             soil moisture stress.
    KDIFTB   Extinction coefficient for diffuse visible      TCr       -
             as function of DVS.
    IOX      Switch oxygen stress on (1) or off (0)          SCr       -
    IAIRDU   Switch airducts on (1) or off (0)               SCr       -
    CRAIRC   Critical air content for root aeration          SSo       -
    SM0      Soil porosity                                   SSo       -
    SMW      Volumetric soil moisture content at wilting     SSo       -
             point
    SMCFC    Volumetric soil moisture content at field       SSo       -
             capacity
    SM0      Soil porosity                                   SSo       -
    =======  ============================================= =======  ============
    

    *State variables*
    
    Note that these state variables are only assigned after finalize() has been
    run.

    =======  ================================================= ==== ============
     Name     Description                                      Pbl      Unit
    =======  ================================================= ==== ============
    IDWST     Nr of days with water stress.                      N    -
    IDOST     Nr of days with oxygen stress.                     N    -
    =======  ================================================= ==== ============
    
    
    *Rate variables*

    =======  ================================================= ==== ============
     Name     Description                                      Pbl      Unit
    =======  ================================================= ==== ============
    EVWMX    Maximum evaporation rate from an open water        Y    |cm day-1|
             surface.
    EVSMX    Maximum evaporation rate from a wet soil surface.  Y    |cm day-1|
    TRAMX    Maximum transpiration rate from the plant canopy   Y    |cm day-1|
    TRA      Actual transpiration rate from the plant canopy    Y    |cm day-1|
    IDOS     Indicates oxygen stress on this day (True|False)   N     -
    IDWS     Indicates water stress on this day (True|False)    N     -
    RFWS     Reduction factor for water stress                  N     -
    RFOS     Reduction factor for oxygen stress                 N     -
    RFTRA    Reduction factor for transpiration (wat & ox)      Y     -
    =======  ================================================= ==== ============
    
    *Signals send or handled*
    
    None
    
    *External dependencies:*
    
    =======  =================================== =================  ============
     Name     Description                         Provided by         Unit
    =======  =================================== =================  ============
    DVS      Crop development stage              DVS_Phenology       -
    LAI      Leaf area index                     Leaf_dynamics       -
    SM       Volumetric soil moisture content    Waterbalance        -
    =======  =================================== =================  ============
    """

    # helper variable for Counting total days with water and oxygen
    # stress (IDWST, IDOST)
    _IDWST = Int(0)
    _IDOST = Int(0)

    class Parameters(ParamTemplate):
        CFET = Float(-99.)
        DEPNR = Float(-99.)
        KDIFTB = AfgenTrait()
        IAIRDU = Float(-99.)
        IOX = Float(-99.)
        CRAIRC = Float(-99.)
        SM0 = Float(-99.)
        SMW = Float(-99.)
        SMFCF = Float(-99.)

    class RateVariables(RatesTemplate):
        EVWMX = Float(-99.)
        EVSMX = Float(-99.)
        TRAMX = Float(-99.)
        TRA = Float(-99.)
        IDOS = Bool(False)
        IDWS = Bool(False)
        RFWS = Float(-99.)
        RFOS = Float(-99.)
        RFTRA = Float(-99.)

    class StateVariables(StatesTemplate):
        IDOST = Int(-99)
        IDWST = Int(-99)

    def initialize(self, day, kiosk, parvalues):
        """
        :param day: start date of the simulation
        :param kiosk: variable kiosk of this PCSE  instance
        :param parvalues: `ParameterProvider` object providing parameters as
                key/value pairs
        """

        self.kiosk = kiosk
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk, publish=["EVWMX", "EVSMX", "TRAMX", "TRA", "RFTRA"])
        self.states = self.StateVariables(kiosk, IDOST=-999, IDWST=-999)

    @prepare_rates
    def __call__(self, day, drv):
        p = self.params
        r = self.rates
        k = self.kiosk
        
        KGLOB = 0.75 * p.KDIFTB(k.DVS)
  
        # crop specific correction on potential transpiration rate
        ET0_CROP = max(0., p.CFET * drv.ET0)
  
        # maximum evaporation and transpiration rates
        EKL = exp(-KGLOB * k.LAI)
        r.EVWMX = drv.E0 * EKL
        r.EVSMX = max(0., drv.ES0 * EKL)
        r.TRAMX = ET0_CROP * (1.-EKL)
                
        # Critical soil moisture
        SWDEP = SWEAF(ET0_CROP, p.DEPNR)
        SMCR = (1.-SWDEP)*(p.SMFCF-p.SMW) + p.SMW

        # Reduction factor for transpiration in case of water shortage (RFWS)
        r.RFWS = limit(0., 1., (k.SM - p.SMW)/(SMCR - p.SMW))

        # reduction in transpiration in case of oxygen shortage (RFOS)
        # for non-rice crops, and possibly deficient land drainage
        r.RFOS = 1.
        if p.IAIRDU == 0 and p.IOX == 1:
            RFOSMX = limit(0., 1., (p.SM0 - k.SM)/p.CRAIRC)
            # maximum reduction reached after 4 days
            r.RFOS = RFOSMX + (1. - min(k.DSOS, 4)/4.)*(1.-RFOSMX)

        # Transpiration rate multiplied with reduction factors for oxygen and water
        r.RFTRA = r.RFOS * r.RFWS
        r.TRA = r.TRAMX * r.RFTRA

        # Counting stress days
        if r.RFWS < 1.:
            r.IDWS = True
            self._IDWST += 1
        if r.RFOS < 1.:
            r.IDOS = True
            self._IDOST += 1

        return r.TRA, r.TRAMX
        
    @prepare_states
    def finalize(self, day):

        self.states.IDWST = self._IDWST
        self.states.IDOST = self._IDOST
        
        SimulationObject.finalize(self, day)


class EvapotranspirationCO2(SimulationObject):
    """Potential evaporation and crop transpiration with CO2 effect on TRAMX (batched)."""
    _hidden = ("_IDWST", "_IDOST")

    class Parameters(ParamTemplate):
        CFET    = BFloat(-99.)
        DEPNR   = BFloat(-99.)
        KDIFTB  = BAfgen()
        IAIRDU  = BFloat(-99.)
        IOX     = BFloat(-99.)
        CRAIRC  = BFloat(-99.)
        SM0     = BFloat(-99.)
        SMW     = BFloat(-99.)
        SMFCF   = BFloat(-99.)
        CO2     = BFloat(-99.)
        CO2TRATB = BAfgen()

    class RateVariables(RatesTemplate):
        EVWMX = BFloat(-99.)
        EVSMX = BFloat(-99.)
        TRAMX = BFloat(-99.)
        TRA   = BFloat(-99.)
        TRALY = BTensor()
        IDOS  = BBool(False)
        IDWS  = BBool(False)
        RFWS = BFloat(-99.)
        RFOS = BFloat(-99.)
        RFTRA = BFloat(-99.)

    class StateVariables(StatesTemplate):
        IDOST  = BInt(-99)
        IDWST  = BInt(-99)

    def initialize(self, day, kiosk, parvalues):
        self.kiosk = kiosk
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk, publish=["EVWMX","EVSMX", "TRAMX","TRA","TRALY", "RFTRA"])
        vals = self._init_states(day)
        self._IDWST = self._as_tensor(vals.pop("_IDWST"))
        self._IDOST = self._as_tensor(vals.pop("_IDOST"))
        self.states = self.StateVariables(kiosk, **vals)

    def _init_states(self, day):
        return dict(IDOST=-999, IDWST=-999, _IDWST=0., _IDOST=0.)

    @prepare_rates
    def __call__(self, day, drv):
        p = self.params
        r = self.rates
        k = self.kiosk

        # Reduction factor for CO2 on TRAMX
        RF_TRAMX_CO2 = p.CO2TRATB(p.CO2)

        # crop specific correction on potential transpiration rate
        ET0_CROP = tmax(0., p.CFET * drv.ET0)

        # maximum evaporation and transpiration rates
        KGLOB = 0.75*p.KDIFTB(k.DVS)
        EKL = torch.exp(-KGLOB * k.LAI)
        r.EVWMX = drv.E0 * EKL
        r.EVSMX = tmax(0., drv.ES0 * EKL)
        r.TRAMX = ET0_CROP * (1.-EKL) * RF_TRAMX_CO2

        # Critical soil moisture
        SWDEP = SWEAF_batch(ET0_CROP, p.DEPNR)
        SMCR = (1.-SWDEP)*(p.SMFCF-p.SMW) + p.SMW

        # Reduction factor for transpiration in case of water shortage (RFWS)
        r.RFWS = blimit(0., 1., (k.SM-p.SMW)/(SMCR-p.SMW))

        # reduction in transpiration in case of oxygen shortage (RFOS)
        ox = (p.IAIRDU == 0) & (p.IOX == 1)
        RFOSMX = blimit(0., 1., (p.SM0 - k.SM)/p.CRAIRC)
        r.RFOS = where(ox, RFOSMX + (1. - tmin(k.DSOS, 4)/4.)*(1.-RFOSMX), 1.)

        # Transpiration rate multiplied with reduction factors for oxygen and water
        r.RFTRA = r.RFOS * r.RFWS
        r.TRA = r.TRAMX * r.RFTRA

        # Counting stress days
        ws = r.RFWS < 1.
        r.IDWS = ws
        self._IDWST = self._IDWST + ws.to(self._IDWST.dtype)
        os_ = r.RFOS < 1.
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
        CFET    = BFloat(-99.)
        DEPNR   = BFloat(-99.)
        KDIFTB  = BAfgen()
        IAIRDU  = BFloat(-99.)
        IOX     = BFloat(-99.)
        OMEGAC  = BFloat(-99.)
        CO2     = BFloat(-99.)
        CO2TRATB = BAfgen()

    class RateVariables(RatesTemplate):
        EVWMX = BFloat(-99.)
        EVSMX = BFloat(-99.)
        TRAMX = BFloat(-99.)
        TRA   = BFloat(-99.)
        TRALY = BTensor()
        IDOS  = BBool(False)
        IDWS  = BBool(False)
        RFWS = BTensor()
        RFOS = BTensor()
        RFTRALY = BTensor()
        RFTRA = BFloat(-99.)

    class StateVariables(StatesTemplate):
        IDOST  = BInt(-99)
        IDWST  = BInt(-99)

    def initialize(self, day, kiosk, parvalues):
        self._soil_profile = parvalues["soil_profile"]
        self.kiosk = kiosk
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk, publish=["EVWMX","EVSMX", "TRAMX","TRA","TRALY", "RFTRA"])
        vals = self._init_states(day)
        self._IDWST = self._as_tensor(vals.pop("_IDWST"))
        self._IDOST = self._as_tensor(vals.pop("_IDOST"))
        self.states = self.StateVariables(kiosk, **vals)

    def _init_states(self, day):
        return dict(IDOST=-999, IDWST=-999, _IDWST=0., _IDOST=0.)

    @prepare_rates
    def __call__(self, day, drv):
        p = self.params
        r = self.rates
        k = self.kiosk
        sp = self._soil_profile

        # Reduction factor for CO2 on TRAMX
        RF_TRAMX_CO2 = p.CO2TRATB(p.CO2)

        # crop specific correction on potential transpiration rate
        ET0_CROP = tmax(0., p.CFET * drv.ET0)

        # maximum evaporation and transpiration rates
        KGLOB = 0.75*p.KDIFTB(k.DVS)
        EKL = torch.exp(-KGLOB * k.LAI)
        r.EVWMX = drv.E0 * EKL
        r.EVSMX = tmax(0., drv.ES0 * EKL)
        r.TRAMX = ET0_CROP * (1.-EKL) * RF_TRAMX_CO2

        # Critical soil moisture
        SWDEP = SWEAF_batch(ET0_CROP, p.DEPNR).unsqueeze(1)

        SM = k.SM
        SMCR = (1.-SWDEP)*(sp.SMFCF - sp.SMW) + sp.SMW
        RFWS = blimit(0., 1., (SM - sp.SMW)/(SMCR - sp.SMW))
        ox = ((p.IAIRDU == 0) & (p.IOX == 1)).unsqueeze(1)
        RFOSMX = blimit(0., 1., (sp.SM0 - SM)/sp.CRAIRC)
        RFOS = where(ox, RFOSMX + (1. - k.DSOS.unsqueeze(1)/4.)*(1.-RFOSMX), 1.)
        RD = k.RD.unsqueeze(1)
        depth = sp.depth_top
        root_fraction = tmax(0.0, (tmin(RD, depth + sp.Thickness) - depth)) / RD
        TRALY = r.TRAMX.unsqueeze(1) * RFWS * root_fraction

        # total transpiration rate and transpiration reduction factor without compensation
        TRA = TRALY.sum(dim=1)
        pos = r.TRAMX > 0.
        RFTRA = where(pos, TRA / where(pos, r.TRAMX, 1.), 1.)

        # transpiration rate per layer with root water uptake compensation
        nz = (TRA != 0.).unsqueeze(1)
        comp = tmin(1. / where(nz.squeeze(1), RFTRA, 1.), 1. / p.OMEGAC).unsqueeze(1)
        TRALYC_layer = RFOS * TRALY * comp
        cap = (SM - sp.SMW) * sp.Thickness
        TRALYC = where(nz, where(TRALYC_layer <= cap, TRALYC_layer, cap), 0.)

        # Counting stress days
        ws = (RFWS < 1.).any(dim=1)
        r.IDWS = ws
        self._IDWST = self._IDWST + ws.to(self._IDWST.dtype)
        os_ = (RFOS < 1.).any(dim=1)
        r.IDOS = os_
        self._IDOST = self._IDOST + os_.to(self._IDOST.dtype)

        # total transpiration rate and transpiration reduction factor with compensation
        TRAC = TRALYC.sum(dim=1)
        RFTRAC = where(pos, TRAC / where(pos, r.TRAMX, 1.), 1.)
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


class Simple_Evapotranspiration(SimulationObject):
    """Calculation of evaporation (water and soil) and transpiration rates.
    
    simplified compared to the WOFOST model such that the parameters are not
    needed to calculate the ET. Parameters such as KDIF, CFET, DEPNR have been
    hardcoded and taken from a typical cereal crop. Also the oxygen stress has
    been switched off.
    
    *Simulation parameters* (To be provided in soildata dictionary):
    
    =======  ============================================= =======  ============
     Name     Description                                   Type     Unit
    =======  ============================================= =======  ============
    SMW      Volumetric soil moisture content at wilting     S       -
             point
    SMCFC    Volumetric soil moisture content at field       S       -
             capacity
    SM0      Soil porosity                                   S       -
    =======  ============================================= =======  ============
    

    *State variables*
    
    None
    
    *Rate variables*

    =======  ================================================= ==== ============
     Name     Description                                      Pbl      Unit
    =======  ================================================= ==== ============
    EVWMX    Maximum evaporation rate from an open water        Y    |cm day-1|
             surface.
    EVSMX    Maximum evaporation rate from a wet soil surface.  Y    |cm day-1|
    TRAMX    Maximum transpiration rate from the plant canopy   Y    |cm day-1|
    TRA      Actual transpiration rate from the plant canopy    Y    |cm day-1|
    =======  ================================================= ==== ============
    
    *Signals send or handled*
    
    None
    
    *External dependencies:*
    
    =======  =================================== =================  ============
     Name     Description                         Provided by         Unit
    =======  =================================== =================  ============
    LAI      Leaf area index                     Leaf_dynamics       -
    SM       Volumetric soil moisture content    Waterbalance        -
    =======  =================================== =================  ============
    """

    class Parameters(ParamTemplate):
        SM0    = Float(-99.)
        SMW    = Float(-99.)
        SMFCF  = Float(-99.)
        CFET = Float(-99.)
        DEPNR = Float(-99.)

    class RateVariables(RatesTemplate):
        EVWMX = Float(-99.)
        EVSMX = Float(-99.)
        TRAMX = Float(-99.)
        TRA   = Float(-99.)

    def initialize(self, day, kiosk, parvalues):
        """
        :param day: start date of the simulation
        :param kiosk: variable kiosk of this PCSE  instance
        :param soildata: dictionary with WOFOST soildata key/value pairs
        """

        self.kiosk = kiosk
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk, publish=["EVWMX","EVSMX",
                                                        "TRAMX","TRA"])

    @prepare_rates
    def __call__(self, day, drv):
        p = self.params
        r = self.rates
        
        LAI = self.kiosk["LAI"]
        SM  = self.kiosk["SM"]
        
        # value for KDIF taken for maize
        KDIF = 0.6
        KGLOB = 0.75*KDIF
  
        # crop specific correction on potential transpiration rate
        ET0 = p.CFET * drv.ET0
  
        # maximum evaporation and transpiration rates
        EKL = exp(-KGLOB * LAI)
        r.EVWMX = drv.E0 * EKL
        r.EVSMX = max(0., drv.ES0 * EKL)
        r.TRAMX = max(0.000001, ET0 * (1.-EKL))
        
        # Critical soil moisture
        SWDEP = SWEAF(ET0, p.DEPNR)
        
        SMCR = (1.-SWDEP)*(p.SMFCF-p.SMW) + p.SMW

        # Reduction factor for transpiration in case of water shortage (RFWS)
        RFWS = limit(0., 1., (SM-p.SMW)/(SMCR-p.SMW))
        
        # Reduction factor for oxygen stress set to 1.
        RFOS = 1.0

        # Transpiration rate multiplied with reduction factors for oxygen and
        # water
        r.TRA = r.TRAMX * RFOS * RFWS

        return (r.TRA, r.TRAMX)