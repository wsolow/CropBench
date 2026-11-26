# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl) and Herman Berghuijs (herman.berghuijs@wur.nl), April 2014
from math import exp
from collections import deque
from array import array
import numpy as np

from pcse.traitlets import Float, Int, Instance
from pcse.decorators import prepare_rates, prepare_states
from pcse.util import limit, AfgenTrait
from pcse.base import ParamTemplate, StatesTemplate, RatesTemplate, \
     SimulationObject
from pcse import signals
# ---- batched PCSE (CropBench 2026)
from pcse.batch.traits import Float as BFloat, Int as BInt, Bool as BBool, Date as BDate, \
    Enum as BEnum, Tensor as BTensor, Object as BObject, Afgen as BAfgen
from pcse.batch.ops import limit as blimit, tmin, tmax, where, safe_div, safe_sqrt, seq_sum
from pcse.batch import ops as bops
import torch

class WOFOST_Leaf_Dynamics(SimulationObject):
    """Leaf dynamics for the WOFOST crop model.
    
    Implementation of biomass partitioning to leaves, growth and senenscence
    of leaves. WOFOST keeps track of the biomass that has been partitioned to
    the leaves for each day (variable `LV`), which is called a leaf class).
    For each leaf class the leaf age (variable 'LVAGE') and specific leaf area
    (variable `SLA`) are also registered. Total living leaf biomass is
    calculated by summing the biomass values for all leaf classes. Similarly,
    leaf area is calculated by summing leaf biomass times specific leaf area
    (`LV` * `SLA`).
    
    Senescense of the leaves can occur as a result of physiological age,
    drought stress or self-shading.
       
    *Simulation parameters* (provide in cropdata dictionary)
    
    =======  ============================================= =======  ============
     Name     Description                                   Type     Unit
    =======  ============================================= =======  ============
    RGRLAI   Maximum relative increase in LAI.              SCr     ha ha-1 d-1
    SPAN     Life span of leaves growing at 35 Celsius      SCr     |d|
    TBASE    Lower threshold temp. for ageing of leaves     SCr     |C|
    PERDL    Max. relative death rate of leaves due to      SCr
             water stress
    TDWI     Initial total crop dry weight                  SCr     |kg ha-1|
    KDIFTB   Extinction coefficient for diffuse visible     TCr
             light as function of DVS
    SLATB    Specific leaf area as a function of DVS        TCr     |ha kg-1|
    =======  ============================================= =======  ============

    *State variables*

    =======  ================================================= ==== ============
     Name     Description                                      Pbl      Unit
    =======  ================================================= ==== ============
    LV       Leaf biomass per leaf class                        N    |kg ha-1|
    SLA      Specific leaf area per leaf class                  N    |ha kg-1|
    LVAGE    Leaf age per leaf class                            N    |d|
    LVSUM    Sum of LV                                          N    |kg ha-1|
    LAIEM    LAI at emergence                                   N    -
    LASUM    Total leaf area as sum of LV*SLA,                  N    -
             not including stem and pod area                    N
    LAIEXP   LAI value under theoretical exponential growth     N    -
    LAIMAX   Maximum LAI reached during growth cycle            N    -
    LAI      Leaf area index, including stem and pod area       Y    -
    WLV      Dry weight of living leaves                        Y    |kg ha-1|
    DWLV     Dry weight of dead leaves                          N    |kg ha-1|
    TWLV     Dry weight of total leaves (living + dead)         Y    |kg ha-1|
    =======  ================================================= ==== ============


    *Rate variables*

    =======  ================================================= ==== ============
     Name     Description                                      Pbl      Unit
    =======  ================================================= ==== ============
    GRLV     Growth rate leaves                                 N   |kg ha-1 d-1|
    DSLV1    Death rate leaves due to water stress              N   |kg ha-1 d-1|
    DSLV2    Death rate leaves due to self-shading              N   |kg ha-1 d-1|
    DSLV3    Death rate leaves due to frost kill                N   |kg ha-1 d-1|
    DSLV     Maximum of DLSV1, DSLV2, DSLV3                     N   |kg ha-1 d-1|
    DALV     Death rate leaves due to aging.                    N   |kg ha-1 d-1|
    DRLV     Death rate leaves as a combination of DSLV and     N   |kg ha-1 d-1|
             DALV
    SLAT     Specific leaf area for current time step,          N   |ha kg-1|
             adjusted for source/sink limited leaf expansion
             rate.
    FYSAGE   Increase in physiological leaf age                 N   -
    GLAIEX   Sink-limited leaf expansion rate (exponential      N   |ha ha-1 d-1|
             curve) 
    GLASOL   Source-limited leaf expansion rate (biomass        N   |ha ha-1 d-1|
             increase)
    =======  ================================================= ==== ============

    
    *External dependencies:*
    
    ======== ============================== =============================== ===========
     Name     Description                         Provided by               Unit
    ======== ============================== =============================== ===========
    DVS      Crop development stage         DVS_Phenology                    - 
    FL       Fraction biomass to leaves     DVS_Partitioning                 -
    FR       Fraction biomass to roots      DVS_Partitioning                 -
    SAI      Stem area index                WOFOST_Stem_Dynamics             -
    PAI      Pod area index                 WOFOST_Storage_Organ_Dynamics    -
    TRA      Transpiration rate             Evapotranspiration              |cm day-1|
    TRAMX    Maximum transpiration rate     Evapotranspiration              |cm day-1| 
    ADMI     Above-ground dry matter        CropSimulation                  |kg ha-1 d-1|
             increase
    RF_FROST Reduction factor frost kill    FROSTOL                          -
    ======== ============================== =============================== ===========
    """

    class Parameters(ParamTemplate):
        RGRLAI = Float(-99.)
        SPAN   = Float(-99.)
        TBASE  = Float(-99.)
        PERDL  = Float(-99.)
        TDWI   = Float(-99.)
        SLATB  = AfgenTrait()
        KDIFTB = AfgenTrait()

    class StateVariables(StatesTemplate):
        LV     = Instance(deque)
        SLA    = Instance(deque)
        LVAGE  = Instance(deque)
        LAIEM  = Float(-99.)
        LASUM  = Float(-99.)
        LAIEXP = Float(-99.)
        LAIMAX = Float(-99.)
        LAI    = Float(-99.)
        WLV    = Float(-99.)
        DWLV   = Float(-99.)
        TWLV   = Float(-99.)

    class RateVariables(RatesTemplate):
        GRLV  = Float(-99.)
        DSLV1 = Float(-99.)
        DSLV2 = Float(-99.)
        DSLV3 = Float(-99.)
        DSLV  = Float(-99.)
        DALV  = Float(-99.)
        DRLV  = Float(-99.)
        SLAT  = Float(-99.)
        FYSAGE = Float(-99.)
        GLAIEX = Float(-99.)
        GLASOL = Float(-99.)

    def initialize(self, day, kiosk, parvalues):
        """
        :param day: start date of the simulation
        :param kiosk: variable kiosk of this PCSE  instance
        :param parvalues: `ParameterProvider` object providing parameters as
                key/value pairs
        """

        self.kiosk  = kiosk
        self.params = self.Parameters(parvalues)
        self.rates  = self.RateVariables(kiosk)

        # CALCULATE INITIAL STATE VARIABLES
        params = self.params
        FL  = self.kiosk["FL"]
        FR  = self.kiosk["FR"]
        DVS = self.kiosk["DVS"]

        # Initial leaf biomass
        WLV  = (params.TDWI * (1-FR)) * FL
        DWLV = 0.
        TWLV = WLV + DWLV

        # First leaf class (SLA, age and weight)
        SLA   = deque([params.SLATB(DVS)])
        LVAGE = deque([0.])
        LV    = deque([WLV])

        # Initial values for leaf area
        LAIEM  = LV[0] * SLA[0]
        LASUM  = LAIEM
        LAIEXP = LAIEM
        LAIMAX = LAIEM
        LAI    = LASUM + self.kiosk["SAI"] + self.kiosk["PAI"]

        # Initialize StateVariables object
        self.states = self.StateVariables(kiosk, publish=["LAI","TWLV","WLV"],
                                          LV=LV, SLA=SLA, LVAGE=LVAGE, LAIEM=LAIEM,
                                          LASUM=LASUM, LAIEXP=LAIEXP, LAIMAX=LAIMAX,
                                          LAI=LAI, WLV=WLV, DWLV=DWLV, TWLV=TWLV)

    def _calc_LAI(self):
        # Total leaf area Index as sum of leaf, pod and stem area
        SAI = self.kiosk["SAI"]
        PAI = self.kiosk["PAI"]
        return self.states.LASUM + SAI + PAI

    @prepare_rates
    def calc_rates(self, day, drv):
        r = self.rates
        s = self.states
        p = self.params
        k = self.kiosk

        # Growth rate leaves
        # weight of new leaves
        r.GRLV = k.ADMI * k.FL

        # death of leaves due to water/oxygen stress
        r.DSLV1 = s.WLV * (1. - k.RFTRA) * p.PERDL

        # death due to self shading cause by high LAI
        DVS = self.kiosk["DVS"]
        LAICR = 3.2/p.KDIFTB(DVS)
        r.DSLV2 = s.WLV * limit(0., 0.03, 0.03*(s.LAI-LAICR)/LAICR)

        # Death of leaves due to frost damage as determined by
        # Reduction Factor Frost "RF_FROST"
        if "RF_FROST" in self.kiosk:
            r.DSLV3 = s.WLV * k.RF_FROST
        else:
            r.DSLV3 = 0.

        # leaf death equals maximum of water stress, shading and frost
        r.DSLV = max(r.DSLV1, r.DSLV2, r.DSLV3)

        # Determine how much leaf biomass classes have to die in states.LV,
        # given the a life span > SPAN, these classes will be accumulated
        # in DALV.
        # Note that the actual leaf death is imposed on the array LV during the
        # state integration step.
        DALV = 0.0
        for lv, lvage in zip(s.LV, s.LVAGE):
            if lvage > p.SPAN:
                DALV += lv
        r.DALV = DALV

        # Total death rate leaves
        r.DRLV = max(r.DSLV, r.DALV)

        # physiologic ageing of leaves per time step
        r.FYSAGE = max(0., (drv.TEMP - p.TBASE)/(35. - p.TBASE))

        # specific leaf area of leaves per time step
        r.SLAT = p.SLATB(DVS)

        # leaf area not to exceed exponential growth curve
        if s.LAIEXP < 6.:
            DTEFF = max(0., drv.TEMP-p.TBASE)
            r.GLAIEX = s.LAIEXP * p.RGRLAI * DTEFF
            # source-limited increase in leaf area
            r.GLASOL = r.GRLV * r.SLAT
            # sink-limited increase in leaf area
            GLA = min(r.GLAIEX, r.GLASOL)
            # adjustment of specific leaf area of youngest leaf class
            if r.GRLV > 0.:
                r.SLAT = GLA/r.GRLV

    @prepare_states
    def integrate(self, day, delt=1.0):
        params = self.params
        r = self.rates
        s = self.states
        k = self.kiosk

        # --------- leave death ---------
        tLV = array('d', s.LV)
        tSLA = array('d', s.SLA)
        tLVAGE = array('d', s.LVAGE)
        tDRLV = r.DRLV

        # leaf death is imposed on leaves by removing leave classes from the
        # right side of the deque. 
        for LVweigth in reversed(s.LV):
            if tDRLV > 0.:
                if tDRLV >= LVweigth: # remove complete leaf class from deque
                    tDRLV -= LVweigth
                    tLV.pop()
                    tLVAGE.pop()
                    tSLA.pop()
                else: # Decrease value of oldest (rightmost) leave class
                    tLV[-1] -= tDRLV
                    tDRLV = 0.
            else:
                break

        # Integration of physiological age
        tLVAGE = deque([age + r.FYSAGE for age in tLVAGE])

        # Uniformly reduce leaf biomass in case of reallocation
        if k.REALLOC_LV > 0:
            sumLV = sum(tLV)
            if k.REALLOC_LV < sumLV:
                ReductionFactorLV = (sumLV - k.REALLOC_LV)/sumLV
                tLV = np.array(tLV) * ReductionFactorLV

        tLV = deque(tLV)
        tSLA = deque(tSLA)

        # --------- leave growth ---------
        # new leaves in class 1
        tLV.appendleft(r.GRLV)
        tSLA.appendleft(r.SLAT)
        tLVAGE.appendleft(0.)

        # calculation of new leaf area
        s.LASUM = sum([lv*sla for lv, sla in zip(tLV, tSLA)])
        s.LAI = self._calc_LAI()
        s.LAIMAX = max(s.LAI, s.LAIMAX)

        # exponential growth curve
        s.LAIEXP += r.GLAIEX

        # Update leaf biomass states
        s.WLV  = sum(tLV)
        s.DWLV += r.DRLV
        s.TWLV = s.WLV + s.DWLV

        # Store final leaf biomass deques
        self.states.LV = tLV
        self.states.SLA = tSLA
        self.states.LVAGE = tLVAGE

    @prepare_states
    def _set_variable_LAI(self, nLAI):
        """Updates the value of LAI to to the new value provided as input.

        Related state variables will be updated as well and the increments
        to all adjusted state variables will be returned as a dict.
        """
        states = self.states

        # Store old values of states
        oWLV = states.WLV
        oLAI = states.LAI
        oTWLV = states.TWLV
        oLASUM = states.LASUM

        # Reduce oLAI for pod and stem area. SAI and PAI will not be adjusted
        # because this is often only a small component of the total leaf
        # area. For all current crop files in WOFOST SPA and SSA are zero
        # anyway
        SAI = self.kiosk["SAI"]
        PAI = self.kiosk["PAI"]
        adj_nLAI = max(nLAI - SAI - PAI, 0.)
        adj_oLAI = max(oLAI - SAI - PAI, 0.)

        # LAI Adjustment factor for leaf biomass LV (rLAI)
        if adj_oLAI > 0:
            rLAI = adj_nLAI/adj_oLAI
            LV = [lv*rLAI for lv in states.LV]
        # If adj_oLAI == 0 then add the leave biomass directly to the
        # youngest leave age class (LV[0])
        else:
            LV = [nLAI/states.SLA[0]]

        states.LASUM = sum([lv*sla for lv, sla in zip(LV, states.SLA)])
        states.LV = deque(LV)
        states.LAI = self._calc_LAI()
        states.WLV = sum(states.LV)
        states.TWLV = states.WLV + states.DWLV

        increments = {"LAI": states.LAI - oLAI,
                      "LAISUM":states.LASUM - oLASUM,
                      "WLV": states.WLV - oWLV,
                      "TWLV": states.TWLV - oTWLV}
        return increments

class CSDM_Leaf_Dynamics(SimulationObject):
    """Leaf dynamics according to the Canopy Structure Dynamic Model.
    
    The only difference is that in the real CSDM the temperature sum is the
    driving variable, while in this case it is simply the day number since \
    the start of the model.
    
    Reference:
    Koetz et al. 2005. Use of coupled canopy structure dynamic and radiative
    transfer models to estimate biophysical canopy characteristics.
    Remote Sensing of Environment. Volume 95, Issue 1, 15 March 2005,
    Pages 115-124. http://dx.doi.org/10.1016/j.rse.2004.11.017

        
    For plotting the CSDM model with GNUPLOT the following example code can be used:

        td = 150
        CSDM_MAX = 5.
        CSDM_MIN = 0.15
        CSDM_A = 0.085
        CSDM_B = 0.045
        CSDM_T1 = int(td/3.)
        CSDM_T2 = td

        set xrange [0:200]
        set yrange [-1:8]
        plot CSDM_MIN + CSDM_MAX*(1./(1. + exp(-CSDM_B*(x - CSDM_T1)))**2 - exp(CSDM_A*(x - CSDM_T2)))
    
    """

    class Parameters(ParamTemplate):
        CSDM_MAX = Float()
        CSDM_MIN = Float()
        CSDM_A = Float()
        CSDM_B = Float()
        CSDM_T1 = Float()
        CSDM_T2 = Float()

    class StateVariable(StatesTemplate):
        LAI = Float()
        DAYNR = Int()
        LAIMAX = Float()

    def _CSDM(self, daynr):
        """Returns the LAI value depending on the day number (daynr)
        and the parameters of the CSDM model.
        """
        p = self.params

        LAI_growth = 1./(1. + exp(-p.CSDM_B*(daynr - p.CSDM_T1)))**2
        LAI_senescence = -exp(p.CSDM_A*(daynr - p.CSDM_T2))
        LAI = p.CSDM_MIN + p.CSDM_MAX*(LAI_growth + LAI_senescence)

        # do not allow LAI lower then CSDM_MIN
        if LAI < p.CSDM_MIN:
            msg = ("LAI of CSDM model smaller then lower LAI limit "+
                   "(CSDM_MIN)! Adjusting LAI to CSDM_MIN.")
            self.logger.warn(msg)
            LAI = max(p.CSDM_MIN, LAI)

        return LAI

    def initialize(self, day, kiosk, parvalues):
        """
        :param day: start date of the simulation
        :param kiosk: variable kiosk of this PCSE  instance
        :param parvalues: `ParameterProvider` object providing parameters as
                key/value pairs
        """

        self.params = self.Parameters(parvalues)

        # calculate LAI on day 1 from CSDM
        LAI = self._CSDM(1)
        self.states = self.StateVariable(kiosk, LAI=LAI, DAYNR=1,
                                         LAIMAX=self.params.CSDM_MIN,
                                         publish="LAI")

    @prepare_rates
    def calc_rates(self, day, drv):
        pass

    @prepare_states
    def integrate(self, day, delt=1.0):

        self.states.DAYNR += 1
        self.states.LAI = self._CSDM(self.states.DAYNR)
        if self.states.LAI > self.states.LAIMAX:
            self.states.LAIMAX = self.states.LAI

        if self.states.DAYNR > self.params.CSDM_T2:
            self._send_signal(signal=signals.crop_finish, day=day,
                              finish_type="Canopy died according to CSDM leaf model.",
                              crop_delete=True)


class WOFOST_Leaf_Dynamics_N(SimulationObject):
    """Leaf dynamics for the WOFOST crop model including leaf response to N stress (batched).

    The leaf classes (scalar: deques LV, SLA, LVAGE growing by one class per day) are stored
    in fixed-size buffers of shape (N, M) with M = simulation length + 2; index 0 is the youngest
    class. ``_NLV`` holds the number of valid classes per environment.
    """
    _hidden = ("_NLV",)

    class Parameters(ParamTemplate):
        RGRLAI = BFloat(-99.)
        SPAN = BFloat(-99.)
        TBASE = BFloat(-99.)
        PERDL = BFloat(-99.)
        TDWI = BFloat(-99.)
        SLATB = BAfgen()
        KDIFTB = BAfgen()

    class StateVariables(StatesTemplate):
        LV = BTensor()
        SLA = BTensor()
        LVAGE = BTensor()
        LAIEM = BFloat(-99.)
        LASUM = BFloat(-99.)
        LAIEXP = BFloat(-99.)
        LAIMAX = BFloat(-99.)
        LAI = BFloat(-99.)
        WLV = BFloat(-99.)
        DWLV = BFloat(-99.)
        TWLV = BFloat(-99.)

    class RateVariables(RatesTemplate):
        GRLV = BFloat(-99.)
        DSLV1 = BFloat(-99.)
        DSLV2 = BFloat(-99.)
        DSLV3 = BFloat(-99.)
        DSLV4 = BFloat(-99.)
        DSLV = BFloat(-99.)
        DALV = BFloat(-99.)
        DRLV = BFloat(-99.)
        SLAT = BFloat(-99.)
        FYSAGE = BFloat(-99.)
        GLAIEX = BFloat(-99.)
        GLASOL = BFloat(-99.)

    def initialize(self, day, kiosk, cropdata):
        self.kiosk = kiosk
        self.params = self.Parameters(cropdata)
        self.rates = self.RateVariables(kiosk, publish=["DRLV", "GRLV"])
        self._M = int(getattr(kiosk.ctx, "max_days", 400))
        vals = self._init_states(day)
        self._NLV = vals.pop("_NLV")
        self.states = self.StateVariables(kiosk, publish=["LAI", "TWLV", "WLV"], **vals)

    def _init_states(self, day):
        p = self.params
        k = self.kiosk
        ctx = self.ctx
        WLV = (p.TDWI * (1-k.FR)) * k.FL
        DWLV = 0.
        TWLV = WLV + DWLV
        SLA0 = p.SLATB(k.DVS)
        pad = torch.zeros((ctx.n, self._M - 1), dtype=ctx.dtype, device=ctx.device)
        LV = torch.cat([WLV.unsqueeze(1), pad], dim=1)
        SLA = torch.cat([SLA0.unsqueeze(1), pad], dim=1)
        LVAGE = torch.zeros((ctx.n, self._M), dtype=ctx.dtype, device=ctx.device)
        LAIEM = WLV * SLA0
        LASUM = LAIEM
        LAI = LASUM + k.SAI + k.PAI
        return dict(LV=LV, SLA=SLA, LVAGE=LVAGE, LAIEM=LAIEM, LASUM=LASUM, LAIEXP=LAIEM,
                    LAIMAX=LAIEM, LAI=LAI, WLV=WLV, DWLV=DWLV, TWLV=TWLV,
                    _NLV=torch.ones(ctx.n, dtype=torch.int64, device=ctx.device))

    def _valid(self, n=None):
        n = self._NLV if n is None else n
        idx = torch.arange(self._M, device=n.device)
        return idx.unsqueeze(0) < n.unsqueeze(1)

    def _calc_LAI(self):
        k = self.kiosk
        return self.states.LASUM + k.SAI + k.PAI

    @prepare_rates
    def calc_rates(self, day, drv):
        r = self.rates
        s = self.states
        p = self.params
        k = self.kiosk

        # Growth rate leaves
        r.GRLV = k.ADMI * k.FL

        # death due to water/oxygen stress
        r.DSLV1 = s.WLV * (1.-k.RFTRA) * p.PERDL

        # death due to self shading
        LAICR = 3.2/p.KDIFTB(k.DVS)
        r.DSLV2 = s.WLV * blimit(0., 0.03, 0.03*(s.LAI-LAICR)/LAICR)

        # Death of leaves due to frost damage (structural: only with a frost module)
        if "RF_FROST" in k:
            r.DSLV3 = s.WLV * k.RF_FROST
        else:
            r.DSLV3 = 0.

        # leaf death equals maximum of water stress, shading and frost
        r.DSLV = tmax(r.DSLV1, r.DSLV2, r.DSLV3)

        # Determine how much leaf biomass classes have to die in states.LV
        old = (s.LVAGE > p.SPAN.unsqueeze(1)) & self._valid()
        DALV = seq_sum(s.LV, dim=1, mask=old)
        r.DALV = tmin(DALV * k.NSLLV, k.WLV)

        # Total death rate leaves
        r.DRLV = tmax(r.DSLV, r.DALV)

        # physiologic ageing of leaves per time step
        r.FYSAGE = tmax(0., (drv.TEMP - p.TBASE)/(35. - p.TBASE))

        # specific leaf area of leaves per time step
        r.SLAT = p.SLATB(k.DVS)

        # leaf area not to exceed exponential growth curve
        lt6 = s.LAIEXP < 6.
        DTEFF = tmax(0., drv.TEMP-p.TBASE)
        GLAIEX = s.LAIEXP * p.RGRLAI * DTEFF
        GLASOL = r.GRLV * r.SLAT
        GLA = tmin(GLAIEX, GLASOL)
        r.GLAIEX = where(lt6, GLAIEX, 0.)
        r.GLASOL = where(lt6, GLASOL, 0.)
        r.SLAT = where(lt6 & (r.GRLV > 0.), GLA / where(r.GRLV > 0., r.GRLV, 1.), r.SLAT)

    @prepare_states
    def integrate(self, day, delt=1.0):
        p = self.params
        r = self.rates
        s = self.states
        k = self.kiosk

        LV, SLA, LVAGE = s.LV, s.SLA, s.LVAGE
        n = self._NLV
        active = self._get_mask()

        # Remove leaf biomass from the oldest classes (same arithmetic as the scalar loop)
        rem = r.DRLV
        while True:
            go = active & (rem > 0.) & (n > 0)
            if not bool(go.any()):
                break
            idx = (n - 1).clamp(min=0).unsqueeze(1)
            w = torch.gather(LV, 1, idx).squeeze(1)
            full = go & (rem >= w)
            part = go & ~full
            LV = torch.scatter(LV, 1, idx, torch.where(part, w - rem, w).unsqueeze(1))
            rem = torch.where(full, rem - w, torch.where(part, torch.zeros_like(rem), rem))
            n = torch.where(full, n - 1, n)

        valid = self._valid(n)
        zero = torch.zeros_like(LV)
        LV = torch.where(valid, LV, zero)
        SLA = torch.where(valid, SLA, zero)
        # Integration of physiological age
        LVAGE = torch.where(valid, LVAGE + r.FYSAGE.unsqueeze(1), zero)

        # Reallocation of leaf biomass
        sumLV = seq_sum(LV, dim=1)
        red = (k.REALLOC_LV > 0) & (k.REALLOC_LV < sumLV)
        factor = (sumLV - k.REALLOC_LV) / where(red, sumLV, 1.)
        LV = torch.where(red.unsqueeze(1), LV * factor.unsqueeze(1), LV)

        # New leaves in class 0 (youngest)
        LV = torch.cat([r.GRLV.unsqueeze(1), LV[:, :-1]], dim=1)
        SLA = torch.cat([r.SLAT.unsqueeze(1), SLA[:, :-1]], dim=1)
        LVAGE = torch.cat([torch.zeros_like(r.GRLV).unsqueeze(1), LVAGE[:, :-1]], dim=1)
        n = n + 1
        self.ctx.check(~active | (n < self._M), "Leaf class buffer overflow")

        # Calculate the new leaf area and leaf biomass
        s.LASUM = seq_sum(LV * SLA, dim=1)
        s.LAI = self._calc_LAI()
        s.LAIMAX = tmax(s.LAI, s.LAIMAX)
        s.LAIEXP = s.LAIEXP + r.GLAIEX
        s.WLV = seq_sum(LV, dim=1)
        s.DWLV = s.DWLV + r.DRLV
        s.TWLV = s.WLV + s.DWLV

        s.LV, s.SLA, s.LVAGE = LV, SLA, LVAGE
        self._NLV = n

    def trace_value(self, kind, name, i):
        """Scalar-PCSE-like value of a variable for env i (deques as lists)."""
        if kind == "S" and name in ("LV", "SLA", "LVAGE"):
            n = int(self._NLV[i])
            return getattr(self.states, name)[i, :n].detach().cpu().double().tolist()
        return None


