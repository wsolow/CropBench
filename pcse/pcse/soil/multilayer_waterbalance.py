from math import sqrt
import numpy as np

from ..traitlets import Float, Int, Instance, Bool
from ..decorators import prepare_rates, prepare_states
from ..util import limit
from ..base import ParamTemplate, StatesTemplate, RatesTemplate, \
     SimulationObject
from .. import exceptions as exc
from .. import signals

from .soil_profile import SoilProfile
# ---- batched PCSE (CropBench 2026)
import torch
from ..batch.traits import Float as BFloat, Int as BInt, Bool as BBool, Tensor as BTensor
from ..batch.ops import limit as blimit, tmin, tmax, where, safe_sqrt, seq_sum
from ..batch.afgen import BatchAfgen
from .soil_profile import BatchSoilProfile, ROOTED, PARTIALLY_ROOTED, POTENTIALLY_ROOTED, NEVER_ROOTED


def _layer_afgen(t, il):
    """The table of layer ``il`` of an (N, L, K) BatchAfgen."""
    return BatchAfgen(t.x[:, il], t.y[:, il], t.n_valid[:, il])

REFERENCE_TEST_RUN = False  # set by testing procedure

class WaterBalanceLayered_PP(SimulationObject):
    _default_RD = Float(10.)  # default rooting depth at 10 cm
    _RDold = _default_RD
    _RDM = Float(None)
    
    # Counter for Days-Dince-Last-Rain
    DSLR = Float(1)
    
    # rainfall rate of previous day
    RAINold = Float(0)

    # placeholders for soil object and parameter provider
    soil_profile = None

    # Indicates that a new crop has started
    crop_start = Bool(False)

    class Parameters(ParamTemplate):
        pass

    class StateVariables(StatesTemplate):
        SM = Instance(np.ndarray)
        WC = Instance(np.ndarray)
        WTRAT = Float(-99.)
        EVST = Float(-99.)

    class RateVariables(RatesTemplate):
        EVS = Float(-99.)
        WTRA = Float(-99.)

    def initialize(self, day, kiosk, parvalues):
        self.soil_profile = SoilProfile(parvalues)
        parvalues._soildata["soil_profile"] = self.soil_profile

        # Maximum rootable depth
        self._RDM = self.soil_profile.get_max_rootable_depth()
        self.soil_profile.validate_max_rooting_depth(self._RDM)

        SM = np.zeros(len(self.soil_profile))
        WC = np.zeros_like(SM)
        for il, layer in enumerate(self.soil_profile):
            SM[il] = layer.SMFCF
            WC[il] = SM[il] * layer.Thickness
        
        WTRAT = 0.
        EVST = 0.

        states = { "WC": WC, "SM":SM, "EVST": EVST, "WTRAT": WTRAT}
        self.rates = self.RateVariables(kiosk, publish="EVS")      
        self.states = self.StateVariables(kiosk, publish=["WC", "SM", "EVST"], **states)

    @prepare_rates
    def calc_rates(self, day, drv):
        r = self.rates
        # Transpiration and maximum soil and surface water evaporation rates
        # are calculated by the crop Evapotranspiration module.
        # However, if the crop is not yet emerged then set TRA=0 and use
        # the potential soil/water evaporation rates directly because there is
        # no shading by the canopy.
        if "TRA" not in self.kiosk:
            r.WTRA = 0.
            EVSMX = drv.ES0
        else:
            r.WTRA = self.kiosk["TRA"]
            EVSMX = self.kiosk["EVSMX"]

        # Actual evaporation rates

        if self.RAINold >= 1:
            # If rainfall amount >= 1cm on previous day assume maximum soil
            # evaporation
            r.EVS = EVSMX
            self.DSLR = 1.
        else:
            # Else soil evaporation is a function days-since-last-rain (DSLR)
            self.DSLR += 1
            EVSMXT = EVSMX * (sqrt(self.DSLR) - sqrt(self.DSLR - 1))
            r.EVS = min(EVSMX, EVSMXT + self.RAINold)

        # Hold rainfall amount to keep track of soil surface wetness and reset self.DSLR if needed
        self.RAINold = drv.RAIN
        
    @prepare_states
    def integrate(self, day, delt=1.0):
        self.states.SM = self.states.SM
        self.states.WC = self.states.WC

        # Accumulated transpiration and soil evaporation amounts
        self.states.EVST += self.rates.EVS * delt
        self.states.WTRAT += self.rates.WTRA * delt
        

class WaterBalanceLayered(SimulationObject):
    """Multi-layer water balance (batched; free drainage, no groundwater).

    Layer quantities are (N, L) tensors. The soil profile is a ``BatchSoilProfile`` shared
    through ``parvalues['soil_profile']`` (static properties); the dynamic profile state
    (rooting status, layer weights Wtop/Wpot/Wund) is hidden state of this component.
    """
    _hidden = ("_RINold", "_RIRR", "_DSLR", "_RDM", "_RAIN", "_WCI", "crop_start", "_RDold",
               "_status", "_Wtop", "_Wpot", "_Wund")
    # NB (scalar PCSE quirk, reproduced): the class body there reads ``_RDold = _default_RD``, which
    # binds both names to the same traitlets descriptor, i.e. one storage slot. Every update of
    # _RDold also changes the "default" rooting depth, so after the crop is removed the water
    # balance keeps the last crop rooting depth. Here the default rooting depth *is* ``_RDold``.

    MaxFlowIter = 50
    TinyFlow = 0.001
    UpwardFlowLimit = 0.50
    soil_profile = None

    class Parameters(ParamTemplate):
        IFUNRN = BInt(None)
        NOTINF = BFloat(None)
        SSI = BFloat(None)
        SSMAX = BFloat(None)
        SMLIM = BFloat(None)
        WAV = BFloat(None)

    class StateVariables(StatesTemplate):
        DSOS = BInt(None)
        WTRAT = BFloat(None)
        EVST = BFloat(None)
        EVWT = BFloat(None)
        TSR = BFloat(None)
        RAINT = BFloat(None)
        WDRT = BFloat(None)
        TOTINF = BFloat(None)
        TOTIRR = BFloat(None)
        CRT = BFloat(None)
        SM = BTensor()
        SM_MEAN = BFloat(None)
        WC = BTensor()
        W = BFloat(None)
        WLOW = BFloat(None)
        WWLOW = BFloat(None)
        WBOT = BFloat(None)
        WAVUPP = BFloat(None)
        WAVLOW = BFloat(None)
        WAVBOT = BFloat(None)
        SS = BFloat(None)
        BOTTOMFLOWT = BFloat(None)

    class RateVariables(RatesTemplate):
        RDSOS = BInt(None)
        Flow = BTensor()
        RIN = BFloat(None)
        WTRALY = BTensor()
        WTRA = BFloat(None)
        EVS = BFloat(None)
        EVW = BFloat(None)
        RIRR = BFloat(None)
        DWC = BTensor()
        DRAINT = BFloat(None)
        DSS = BFloat(None)
        DTSR = BFloat(None)
        BOTTOMFLOW = BFloat(None)

    def initialize(self, day, kiosk, parvalues):
        ctx = kiosk.ctx
        sp = BatchSoilProfile(parvalues, ctx)
        self.soil_profile = sp
        parvalues.set_derived("soil_profile", sp)
        self._mfp = [_layer_afgen(sp.MFPfromPF, il) for il in range(sp.L)]
        self._smpf = [_layer_afgen(sp.SMfromPF, il) for il in range(sp.L)]

        # Maximum rootable depth
        self._RDM = sp.max_rootable_depth()
        sp.validate_max_rooting_depth(self._RDM)
        self._RDold = self._as_tensor(10.)   # also the "default rooting depth" (see class note)

        self.params = self.Parameters(parvalues)
        p = self.params
        if bool((p.IFUNRN != 0).any()):
            raise exc.PCSEError("WaterBalanceLayered: IFUNRN != 0 is not supported (no NINFTB defined)")
        self._RDMCR = parvalues.tensor("RDMCR") if "RDMCR" in parvalues else None

        st, Wtop, Wpot, Wund = sp.rooting_status(self._RDold, self._RDM)
        self._status, self._Wtop, self._Wpot, self._Wund = st, Wtop, Wpot, Wund

        Th, SMW, SM0 = sp.Thickness, sp.SMW, sp.SM0
        rp = (st == ROOTED) | (st == PARTIALLY_ROOTED)
        pot = st == POTENTIALLY_ROOTED
        SML = where(rp, blimit(SMW, SM0, p.SMLIM.unsqueeze(1)), SM0)
        AVMAX = (SML - SMW) * Th
        TOPLIM = seq_sum(where(rp, AVMAX, 0.), dim=1)
        LOWLIM = seq_sum(where(pot, AVMAX, 0.), dim=1)

        WAV = p.WAV
        c0 = WAV <= 0.0
        c1 = WAV <= TOPLIM
        c2 = WAV < TOPLIM + LOWLIM
        TOPRED = where(c0, 0.0, where(c1, WAV / where(c1 & ~c0, TOPLIM, 1.), 1.0))
        LOWRED = where(c0 | c1, 0.0, where(c2, (WAV-TOPLIM) / where(c2, LOWLIM, 1.), 1.0))

        SM = where(rp, SMW + AVMAX * TOPRED.unsqueeze(1) / Th,
                   where(pot, SMW + AVMAX * LOWRED.unsqueeze(1) / Th, SMW))
        W = seq_sum(where(rp, SM * Th * Wtop, 0.), dim=1)
        WLOW = seq_sum(where(rp | pot, SM * Th * Wpot, 0.), dim=1)
        WAVUPP = seq_sum(where(rp, (SM - SMW) * Th * Wtop, 0.), dim=1)
        WAVLOW = seq_sum(where(rp | pot, (SM - SMW) * Th * Wpot, 0.), dim=1)
        WC = SM * Th

        top_half_wet = SMW[:, 0] + 0.5 * (sp.SMFCF[:, 0] - SMW[:, 0])
        self._DSLR = where(SM[:, 0] <= top_half_wet, 5., 1.)

        states = {"WTRAT": 0., "EVST": 0., "EVWT": 0., "TSR": 0., "WDRT": 0.,
                  "TOTINF": 0., "TOTIRR": 0., "BOTTOMFLOWT": 0.,
                  "CRT": 0., "RAINT": 0., "WLOW": WLOW, "W": W, "WC": WC, "SM": SM,
                  "SS": p.SSI, "WWLOW": W+WLOW, "WBOT": 0., "SM_MEAN": W/self._RDold,
                  "WAVUPP": WAVUPP, "WAVLOW": WAVLOW, "WAVBOT": 0., "DSOS": 0}
        self.states = self.StateVariables(kiosk, publish=["DSOS", "WC", "SM", "EVST"], **states)
        self._WCI = WC.sum(dim=1)

        self.rates = self.RateVariables(kiosk, publish=["RIN", "Flow", "EVS"])
        self.rates.Flow = torch.zeros((ctx.n, sp.L + 1), dtype=ctx.dtype, device=ctx.device)

        self._RINold = self._as_tensor(0.)
        self._RIRR = self._as_tensor(0.)
        self._RAIN = self._as_tensor(0.)
        self.crop_start = self._as_tensor(False)

        self._connect_signal(self._on_CROP_START, signals.crop_start)
        self._connect_signal(self._on_CROP_FINISH, signals.crop_finish)
        self._connect_signal(self._on_IRRIGATE, signals.irrigate)

    @prepare_rates
    def calc_rates(self, day, drv):
        p = self.params
        s = self.states
        k = self.kiosk
        r = self.rates
        sp = self.soil_profile
        ctx = self.ctx
        L = sp.L
        delt = 1.0

        # Update rooting setup if a new crop has started
        if bool(self.crop_start.any()):
            self._setup_new_crop(self.crop_start)
            self.crop_start = self.crop_start & False

        # Irrigation and rainfall
        r.RIRR = self._RIRR
        self._RIRR = self._as_tensor(0.)
        self._RAIN = drv.RAIN

        # Transpiration and maximum soil and surface water evaporation rates (crop growing)
        tr = ctx.masks["crop_growing"]
        TRALY = k.TRALY if isinstance(k.get("TRALY"), torch.Tensor) else torch.zeros_like(s.SM)
        WTRALY = where(tr.unsqueeze(1), torch.nan_to_num(TRALY), 0.)
        r.WTRA = where(tr, k.TRA, 0.)
        EVWMX = where(tr, k.EVWMX, drv.E0)
        EVSMX = where(tr, k.EVSMX, drv.ES0)

        # actual evaporation rates
        ss_wet = s.SS > 1.
        rin_wet = self._RINold >= 1
        EVSMXT = EVSMX * (safe_sqrt(self._DSLR + 1) - safe_sqrt(self._DSLR))
        r.EVW = where(ss_wet, EVWMX, 0.)
        r.EVS = where(ss_wet, 0., where(rin_wet, EVSMX, tmin(EVSMX, EVSMXT + self._RINold)))
        self._DSLR = where(ss_wet, self._DSLR, where(rin_wet, 1., self._DSLR + 1))

        # conductivities and Matric Flux Potentials for all layers
        pF = sp.PFfromSM(s.SM)
        conductivity = 10**sp.CONDfromPF(pF)
        matricfluxpot = sp.MFPfromPF(pF)

        # Potentially infiltrating rainfall (IFUNRN == 0)
        RINPRE = (1. - p.NOTINF) * drv.RAIN
        RINPRE = RINPRE + r.RIRR + s.SS
        AVAIL = RINPRE + r.RIRR - r.EVW
        RINPRE = where(s.SS > 0.1, tmin(sp.SurfaceConductivity, AVAIL), RINPRE)

        # maximum flow at the bottom of the profile (free drainage)
        FlowMX = [None] * (L + 1)
        FlowMX[L] = tmax(sp.CondFC[:, -1], conductivity[:, -1])

        TSL = sp.Thickness
        WC = s.WC
        EqualPotAmount = torch.zeros_like(s.SS)
        for il in reversed(range(L)):
            if il == 0:
                LIMWET = sp.SurfaceConductivity
                LIMDRY = torch.zeros_like(LIMWET)
            else:
                LIMWET = (TSL[:, il-1]+TSL[:, il]) / (TSL[:, il-1]/conductivity[:, il-1] + TSL[:, il]/conductivity[:, il])
                same = sp.same_as_prev[:, il]

                # equal soil types: flow from the MFP difference
                LIMDRY_same = 2.0 * (matricfluxpot[:, il-1]-matricfluxpot[:, il]) / (TSL[:, il-1]+TSL[:, il])
                MeanSM = (WC[:, il-1] + WC[:, il]) / (TSL[:, il-1]+TSL[:, il])
                EPA_same = WC[:, il-1] - TSL[:, il-1] * MeanSM

                if bool((~same).any()):
                    LIMDRY_diff, EPA_diff = self._flow_different_layers(il, pF, matricfluxpot, WC, TSL, ~same)
                else:
                    LIMDRY_diff, EPA_diff = LIMDRY_same, EPA_same
                LIMDRY = where(same, LIMDRY_same, LIMDRY_diff)
                EPA_new = where(same, EPA_same, EPA_diff)
                EqualPotAmount = where(LIMDRY < 0.0, EPA_new, EqualPotAmount)

            FlowDown = torch.ones_like(LIMDRY, dtype=torch.bool)
            neg = LIMDRY < 0.0
            if il > 0:
                FlowMax = tmax(LIMDRY, EqualPotAmount * self.UpwardFlowLimit)
                FCequil = sp.WCFC[:, il-1]
                TargetLimit = WTRALY[:, il-1] + FCequil - WC[:, il-1]/delt
                up = neg & (TargetLimit > 0.0)
                FlowMax = tmax(FlowMax, -1.0 * TargetLimit)
                FlowMX_up = tmax(FlowMax, FlowMX[il+1] + WTRALY[:, il] - WC[:, il]/delt)
                FlowDown = ~up
            else:
                FlowMX_up = torch.zeros_like(LIMDRY)
            FlowMax_down = tmax(LIMDRY, LIMWET)
            FlowMX_down = tmin(FlowMax_down, FlowMX[il+1] + (sp.WC0[:, il] - WC[:, il])/delt + WTRALY[:, il])
            FlowMX[il] = where(FlowDown, FlowMX_down, FlowMX_up)

        # Actual infiltration rate
        r.RIN = tmin(RINPRE, FlowMX[0])

        # Contribution of layers to soil evaporation in case of drought upward flow is allowed
        EVSL = [None] * L
        EVSL[0] = tmin(r.EVS, (WC[:, 0] - sp.WCW[:, 0]) / delt + r.RIN - WTRALY[:, 0])
        EVrest = r.EVS - EVSL[0]
        brk = torch.zeros_like(r.EVS, dtype=torch.bool)
        for il in range(1, L):
            Available = tmax(0.0, (WC[:, il] - sp.WCW[:, il])/delt - WTRALY[:, il])
            take = ~brk & (Available >= EVrest)
            EVSL[il] = where(brk, 0., where(take, EVrest, Available))
            EVrest = where(brk, EVrest, where(take, 0.0, EVrest - Available))
            brk = brk | take
        # reduce evaporation if entire profile becomes airdry
        r.EVS = r.EVS - EVrest

        # Convert contribution of soil layers to EVS as an upward flux
        EVflow = [None] * (L + 1)
        EVflow[0] = r.EVS
        for il in range(1, L):
            EVflow[il] = EVflow[il-1] - EVSL[il-1]
        EVflow[L] = torch.zeros_like(r.EVS)

        # Determine actual flow through the layers
        Flow = [None] * (L + 1)
        DWC = [None] * L
        Flow[0] = r.RIN - EVflow[0]
        for il in range(L):
            WaterLeft = sp.WCFC[:, il]
            MXLOSS = (WC[:, il] - WaterLeft)/delt
            Excess = tmax(0.0, MXLOSS + Flow[il] - WTRALY[:, il])
            Flow[il+1] = tmin(FlowMX[il+1], Excess - EVflow[il+1])
            DWC[il] = Flow[il] - Flow[il+1] - WTRALY[:, il]
        r.DWC = torch.stack(DWC, dim=1)
        r.BOTTOMFLOW = Flow[L]

        # Rate of change in surface storage and surface runoff
        SStmp = drv.RAIN + r.RIRR - r.EVW - r.RIN
        r.DSS = tmin(SStmp, (p.SSMAX - s.SS))
        r.DTSR = SStmp - r.DSS
        r.DRAINT = drv.RAIN

        self._RINold = r.RIN
        r.Flow = torch.stack(Flow, dim=1)

        # Days of oxygen stress (only with a growing crop, scalar: "TRALY" in kiosk)
        SMAIR = sp.SM0 - sp.CRAIRC
        rooted = (self._status == ROOTED) | (self._status == PARTIALLY_ROOTED)
        is_oxygen_stress = tr & ((k.SM >= SMAIR) & rooted).any(dim=1)
        RDSOS = where(is_oxygen_stress, where(s.DSOS < 4, 1., 0.), -s.DSOS)
        r.DSOS = RDSOS   # undeclared rate attribute, as in scalar PCSE

    def _flow_different_layers(self, il, pF, mfp, WC, TSL, need):
        """LIMDRY and the equal-potential amount between two layers with different soil types
        (two bisection searches, vectorized with per-element convergence)."""
        il1, il2 = il - 1, il
        PF1, PF2 = pF[:, il1], pF[:, il2]
        MFP1, MFP2 = mfp[:, il1], mfp[:, il2]
        done = ~need
        Flow1 = torch.zeros_like(PF1)
        Flow2 = torch.zeros_like(PF1)
        for z in range(self.MaxFlowIter):
            PFx = (PF1 + PF2) / 2.0
            F1 = 2.0 * (+ MFP1 - self._mfp[il1](PFx)) / TSL[:, il1]
            F2 = 2.0 * (- MFP2 + self._mfp[il2](PFx)) / TSL[:, il2]
            nd = ~done
            Flow1 = where(nd, F1, Flow1)
            Flow2 = where(nd, F2, Flow2)
            conv = abs(F1 - F2) < self.TinyFlow
            upd = nd & ~conv
            PF2 = where(upd & (abs(F1) > abs(F2)), PFx, PF2)
            PF1 = where(upd & (abs(F1) < abs(F2)), PFx, PF1)
            done = done | conv
            if bool(done.all()):
                break
        self.ctx.check(done, "WaterBalanceLayered: LIMDRY flow iteration failed")
        LIMDRY = (Flow1 + Flow2) / 2.0

        need2 = need & (LIMDRY < 0.0)
        Eq1 = -WC[:, il2]
        Eq2 = torch.zeros_like(Eq1)
        EPA = torch.zeros_like(Eq1)
        done = ~need2
        for z in range(self.MaxFlowIter):
            E = (Eq1 + Eq2) / 2.0
            SM1 = (WC[:, il1] - E) / TSL[:, il1]
            SM2 = (WC[:, il2] + E) / TSL[:, il2]
            # NB: scalar PCSE evaluates SMfromPF at soil moisture values here (kept as is)
            P1 = self._smpf[il1](SM1)
            P2 = self._smpf[il2](SM2)
            nd = ~done
            EPA = where(nd, E, EPA)
            conv = abs(Eq1 - Eq2) < self.TinyFlow
            upd = nd & ~conv
            gt = P1 > P2
            Eq2 = where(upd & gt, E, Eq2)
            Eq1 = where(upd & ~gt, E, Eq1)
            done = done | conv
            if bool(done.all()):
                break
        self.ctx.check(done, "WaterBalanceLayered: limiting amount iteration in dry flow failed")
        return LIMDRY, EPA

    @prepare_states
    def integrate(self, day, delt):
        s = self.states
        r = self.rates
        sp = self.soil_profile

        # amount of water in soil layers ; soil moisture content
        WC = s.WC + r.DWC * delt
        s.SM = WC / sp.Thickness
        s.WC = WC

        # total transpiration, evaporation, rain, infiltration, irrigation
        s.WTRAT = s.WTRAT + r.WTRA * delt
        s.EVWT = s.EVWT + r.EVW * delt
        s.EVST = s.EVST + r.EVS * delt
        s.RAINT = s.RAINT + self._RAIN
        s.TOTINF = s.TOTINF + r.RIN * delt
        s.TOTIRR = s.TOTIRR + r.RIRR * delt

        # surface storage and runoff
        s.SS = s.SS + r.DSS * delt
        s.TSR = s.TSR + r.DTSR * delt

        # loss of water by outflow through bottom of profile
        s.BOTTOMFLOWT = s.BOTTOMFLOWT + r.BOTTOMFLOW * delt

        # free drainage: no capillary rise
        s.CRT = s.CRT * 0.

        # change of rooting depth: update rooting status and layer weights
        RD = self._determine_rooting_depth()
        chg = abs(RD - self._RDold) > 0.001
        st, Wtop, Wpot, Wund = sp.rooting_status(RD, self._RDM)
        c = chg.unsqueeze(1)
        self._status = torch.where(c, st, self._status)
        self._Wtop = torch.where(c, Wtop, self._Wtop)
        self._Wpot = torch.where(c, Wpot, self._Wpot)
        self._Wund = torch.where(c, Wund, self._Wund)

        # water in the rooted, potentially rooted and unrooted zones
        W = WLOW = WBOT = WAVUPP = WAVLOW = WAVBOT = 0.0
        for il in range(sp.L):
            WCl, WCW = s.WC[:, il], sp.WCW[:, il]
            W = W + WCl * self._Wtop[:, il]
            WLOW = WLOW + WCl * self._Wpot[:, il]
            WBOT = WBOT + WCl * self._Wund[:, il]
            WAVUPP = WAVUPP + (WCl - WCW) * self._Wtop[:, il]
            WAVLOW = WAVLOW + (WCl - WCW) * self._Wpot[:, il]
            WAVBOT = WAVBOT + (WCl - WCW) * self._Wund[:, il]
        s.W = W
        s.WLOW = WLOW
        s.WWLOW = s.W + s.WLOW
        s.WBOT = WBOT
        s.WAVUPP = WAVUPP
        s.WAVLOW = WAVLOW
        s.WAVBOT = WAVBOT

        self._RDold = RD
        s.SM_MEAN = s.W/RD
        s.DSOS = s.DSOS + r.DSOS

    def finalize(self, day, mask=None):
        s = self.states
        p = self.params
        mask = self.ctx.true() if mask is None else mask
        checksum = (p.SSI - s.SS
                    + self._WCI - s.WC.sum(dim=1)
                    + s.RAINT + s.TOTIRR
                    - s.WTRAT - s.EVWT - s.EVST - s.TSR - s.BOTTOMFLOWT)
        self.ctx.check(~mask | (abs(checksum) <= 0.0001), "WaterBalanceLayered: water balance")
        SimulationObject.finalize(self, day, mask)

    def _determine_rooting_depth(self):
        """Crop rooting depth if a crop exists, else the default rooting depth."""
        return where(self.ctx.masks["crop"], self.kiosk.RD, self._RDold)

    def _on_CROP_START(self, mask=None):
        mask = self.ctx.true() if mask is None else mask
        self.crop_start = self.crop_start | mask

    def _on_CROP_FINISH(self, mask=None):
        pass

    def _on_IRRIGATE(self, amount, efficiency, mask=None):
        mask = self.ctx.true() if mask is None else mask
        self._RIRR = where(mask, amount * efficiency, self._RIRR)

    def _setup_new_crop(self, mask):
        """Maximum rootable depth of the new crop; rooting status and weights."""
        sp = self.soil_profile
        self._RDM = where(mask, self._RDMCR, self._RDM)
        sp.validate_max_rooting_depth(self._RDM, mask)
        st, Wtop, Wpot, Wund = sp.rooting_status(self._RDold, self._RDM)
        m = mask.unsqueeze(1)
        self._status = torch.where(m, st, self._status)
        self._Wtop = torch.where(m, Wtop, self._Wtop)
        self._Wpot = torch.where(m, Wpot, self._Wpot)
        self._Wund = torch.where(m, Wund, self._Wund)

    def trace_value(self, kind, name, i):
        if kind == "H" and name == "soil_profile":
            return self.soil_profile.layer_dicts(i, self._status, self._Wtop, self._Wpot, self._Wund)
        return None


