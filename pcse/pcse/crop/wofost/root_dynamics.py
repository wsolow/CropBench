# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
from copy import deepcopy

from pcse.traitlets import Float, Int, Instance
from pcse.decorators import prepare_rates, prepare_states
from pcse.util import AfgenTrait
from pcse.base import ParamTemplate, StatesTemplate, RatesTemplate, \
    SimulationObject, VariableKiosk
# ---- batched PCSE (CropBench 2026)
from pcse.batch.traits import Float as BFloat, Int as BInt, Bool as BBool, Date as BDate, \
    Enum as BEnum, Tensor as BTensor, Object as BObject, Afgen as BAfgen
from pcse.batch.ops import limit as blimit, tmin, tmax, where, safe_div, safe_sqrt
from pcse.batch import ops as bops
import torch
    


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


class Simple_Root_Dynamics(SimulationObject):
    """Simple class for linear root growth.
    
    Increase in root depth is a simple linear expansion over time until the
    maximum rooting depth (`RDM`) is reached.
    
    **Simulation parameters**
    
    =======  ============================================= =======  ============
     Name     Description                                   Type     Unit
    =======  ============================================= =======  ============
    RDI      Initial rooting depth                          SCr      cm
    RRI      Daily increase in rooting depth                SCr      |cm day-1|
    RDMCR    Maximum rooting depth of the crop              SCR      cm
    RDMSOL   Maximum rooting depth of the soil              SSo      cm
    =======  ============================================= =======  ============
    

    **State variables**

    =======  ================================================= ==== ============
     Name     Description                                      Pbl      Unit
    =======  ================================================= ==== ============
    RD       Current rooting depth                              Y     cm
    RDM      Maximum attainable rooting depth at the minimum    N     cm
             of the soil and crop maximum rooting depth
    =======  ================================================= ==== ============

    **Rate variables**

    =======  ================================================= ==== ============
     Name     Description                                      Pbl      Unit
    =======  ================================================= ==== ============
    RR       Growth rate root depth                             N    cm
    =======  ================================================= ==== ============
    
    **Signals send or handled**
    
    None
    
    **External dependencies:**
    
    None
    """

    class Parameters(ParamTemplate):
        """Traits-based class for storing rooting depth parameters
        """
        RDI    = Float(-99.)    
        RRI    = Float(-99.)
        RDMCR  = Float(-99.)
        RDMSOL = Float(-99.)
                    
    class RateVariables(RatesTemplate):
        RR   = Float(-99.)

    class StateVariables(StatesTemplate):
        RD   = Float(-99.)
        RDM  = Float(-99.)
        
    def initialize(self, day, kiosk, parameters):
        """
        :param day: start date of the simulation
        :param kiosk: variable kiosk of this PCSE  instance
        :param parameters: ParameterProvider object with key/value pairs
        """

        self.params = self.Parameters(parameters)
        self.rates = self.RateVariables(kiosk)
        self.kiosk = kiosk
        
        # INITIAL STATES
        params = self.params

        # Initial root depth states
        rdmax = max(params.RDI, min(params.RDMCR, params.RDMSOL))
        RDM = rdmax
        RD = params.RDI

        self.states = self.StateVariables(kiosk, publish=["RD"],
                                          RD=RD, RDM=RDM)
    @prepare_rates
    def calc_rates(self, day, drv):
        params = self.params
        rates = self.rates
        states = self.states
        
        # Increase in root depth
        rates.RR = min((states.RDM - states.RD), params.RRI)
    
    @prepare_states
    def integrate(self, day, delt=1.0):
        rates = self.rates
        states = self.states

        # New root depth
        states.RD += rates.RR
