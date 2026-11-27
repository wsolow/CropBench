# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl) and Herman Berghuijs (herman.berghuijs@wur.nl), April 2014
import torch
from wofost.base import ParamTemplate, RatesTemplate, SimulationObject, StatesTemplate
from wofost.batch.ops import limit as blimit
from wofost.batch.ops import seq_sum, tmax, tmin, where
from wofost.batch.traits import Afgen as BAfgen
from wofost.batch.traits import Float as BFloat
from wofost.batch.traits import Tensor as BTensor
from wofost.decorators import prepare_rates, prepare_states


class WOFOST_Leaf_Dynamics_N(SimulationObject):
    """Leaf dynamics for the WOFOST crop model including leaf response to N stress (batched).

    The leaf classes (scalar: deques LV, SLA, LVAGE growing by one class per day) are stored
    in fixed-size buffers of shape (N, M) with M = simulation length + 2; index 0 is the youngest
    class. ``_NLV`` holds the number of valid classes per environment.
    """

    _hidden = ("_NLV",)

    class Parameters(ParamTemplate):
        RGRLAI = BFloat(-99.0)
        SPAN = BFloat(-99.0)
        TBASE = BFloat(-99.0)
        PERDL = BFloat(-99.0)
        TDWI = BFloat(-99.0)
        SLATB = BAfgen()
        KDIFTB = BAfgen()

    class StateVariables(StatesTemplate):
        LV = BTensor()
        SLA = BTensor()
        LVAGE = BTensor()
        LAIEM = BFloat(-99.0)
        LASUM = BFloat(-99.0)
        LAIEXP = BFloat(-99.0)
        LAIMAX = BFloat(-99.0)
        LAI = BFloat(-99.0)
        WLV = BFloat(-99.0)
        DWLV = BFloat(-99.0)
        TWLV = BFloat(-99.0)

    class RateVariables(RatesTemplate):
        GRLV = BFloat(-99.0)
        DSLV1 = BFloat(-99.0)
        DSLV2 = BFloat(-99.0)
        DSLV3 = BFloat(-99.0)
        DSLV4 = BFloat(-99.0)
        DSLV = BFloat(-99.0)
        DALV = BFloat(-99.0)
        DRLV = BFloat(-99.0)
        SLAT = BFloat(-99.0)
        FYSAGE = BFloat(-99.0)
        GLAIEX = BFloat(-99.0)
        GLASOL = BFloat(-99.0)

    def initialize(self, day, kiosk, cropdata):
        self.kiosk = kiosk
        self.params = self.Parameters(cropdata)
        self.rates = self.RateVariables(kiosk, publish=["DRLV", "GRLV"])
        # at most one leaf class per day of the crop cycle (max_duration) plus the initial class
        self._M = int(getattr(kiosk.ctx, "max_crop_days", 400)) + 3
        vals = self._init_states(day)
        self._NLV = vals.pop("_NLV")
        self.states = self.StateVariables(kiosk, publish=["LAI", "TWLV", "WLV"], **vals)

    def _init_states(self, day):
        p = self.params
        k = self.kiosk
        ctx = self.ctx
        WLV = (p.TDWI * (1 - k.FR)) * k.FL
        DWLV = 0.0
        TWLV = WLV + DWLV
        SLA0 = p.SLATB(k.DVS)
        pad = torch.zeros((ctx.n, self._M - 1), dtype=ctx.dtype, device=ctx.device)
        LV = torch.cat([WLV.unsqueeze(1), pad], dim=1)
        SLA = torch.cat([SLA0.unsqueeze(1), pad], dim=1)
        LVAGE = torch.zeros((ctx.n, self._M), dtype=ctx.dtype, device=ctx.device)
        LAIEM = WLV * SLA0
        LASUM = LAIEM
        LAI = LASUM + k.SAI + k.PAI
        return {
            "LV": LV,
            "SLA": SLA,
            "LVAGE": LVAGE,
            "LAIEM": LAIEM,
            "LASUM": LASUM,
            "LAIEXP": LAIEM,
            "LAIMAX": LAIEM,
            "LAI": LAI,
            "WLV": WLV,
            "DWLV": DWLV,
            "TWLV": TWLV,
            "_NLV": torch.ones(ctx.n, dtype=torch.int64, device=ctx.device),
        }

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
        r.DSLV1 = s.WLV * (1.0 - k.RFTRA) * p.PERDL

        # death due to self shading
        LAICR = 3.2 / p.KDIFTB(k.DVS)
        r.DSLV2 = s.WLV * blimit(0.0, 0.03, 0.03 * (s.LAI - LAICR) / LAICR)

        # Death of leaves due to frost damage (structural: only with a frost module)
        if "RF_FROST" in k:
            r.DSLV3 = s.WLV * k.RF_FROST
        else:
            r.DSLV3 = 0.0

        # leaf death equals maximum of water stress, shading and frost
        r.DSLV = tmax(r.DSLV1, r.DSLV2, r.DSLV3)

        # Determine how much leaf biomass classes have to die in states.LV
        old = (s.LVAGE > p.SPAN.unsqueeze(1)) & self._valid()
        DALV = seq_sum(s.LV, dim=1, mask=old)
        r.DALV = tmin(DALV * k.NSLLV, k.WLV)

        # Total death rate leaves
        r.DRLV = tmax(r.DSLV, r.DALV)

        # physiologic ageing of leaves per time step
        r.FYSAGE = tmax(0.0, (drv.TEMP - p.TBASE) / (35.0 - p.TBASE))

        # specific leaf area of leaves per time step
        r.SLAT = p.SLATB(k.DVS)

        # leaf area not to exceed exponential growth curve
        lt6 = s.LAIEXP < 6.0
        DTEFF = tmax(0.0, drv.TEMP - p.TBASE)
        GLAIEX = s.LAIEXP * p.RGRLAI * DTEFF
        GLASOL = r.GRLV * r.SLAT
        GLA = tmin(GLAIEX, GLASOL)
        r.GLAIEX = where(lt6, GLAIEX, 0.0)
        r.GLASOL = where(lt6, GLASOL, 0.0)
        r.SLAT = where(lt6 & (r.GRLV > 0.0), GLA / where(r.GRLV > 0.0, r.GRLV, 1.0), r.SLAT)

    @prepare_states
    def integrate(self, day, delt=1.0):
        r = self.rates
        s = self.states
        k = self.kiosk

        LV, SLA, LVAGE = s.LV, s.SLA, s.LVAGE
        n = self._NLV
        active = self._get_mask()

        # Remove leaf biomass from the oldest classes (vectorised, no device sync).
        # C[:, j] = weight of class j plus all older classes. A class is removed completely when
        # C[j] <= DRLV; the youngest affected class keeps C[j] - DRLV (scalar loop:
        # w - remaining death). Equal to the scalar subtraction loop up to rounding.
        valid0 = self._valid(n)
        LV = torch.where(valid0, LV, torch.zeros_like(LV))
        C = torch.flip(torch.cumsum(torch.flip(LV, dims=[1]), dim=1), dims=[1])
        C_older = torch.cat([C[:, 1:], torch.zeros_like(C[:, :1])], dim=1)
        DR = r.DRLV.unsqueeze(1)
        go = (active & (r.DRLV > 0.0)).unsqueeze(1)
        removed = go & valid0 & (C <= DR)
        partial = go & valid0 & ~removed & (C_older <= DR) & (C_older < DR)
        LV = torch.where(partial, C - DR, LV)
        n = n - removed.sum(dim=1)

        valid = self._valid(n)
        zero = torch.zeros_like(LV)
        LV = torch.where(valid, LV, zero)
        SLA = torch.where(valid, SLA, zero)
        # Integration of physiological age
        LVAGE = torch.where(valid, LVAGE + r.FYSAGE.unsqueeze(1), zero)

        # Reallocation of leaf biomass
        sumLV = seq_sum(LV, dim=1)
        red = (k.REALLOC_LV > 0) & (k.REALLOC_LV < sumLV)
        factor = (sumLV - k.REALLOC_LV) / where(red, sumLV, 1.0)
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
        """Scalar-WOFOST-like value of a variable for env i (deques as lists)."""
        if kind == "S" and name in ("LV", "SLA", "LVAGE"):
            n = int(self._NLV[i])
            return getattr(self.states, name)[i, :n].detach().cpu().double().tolist()
        return None
