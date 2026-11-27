# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl) and Herman Berghuijs (herman.berghuijs@wur.nl), January 2024
import math

import torch
from wofost.base import ParamTemplate, SimulationObject
from wofost.batch.ops import seq_sum, tmax, tmin, where
from wofost.batch.traits import Afgen as BAfgen
from wofost.batch.traits import Float as BFloat
from wofost.decorators import prepare_rates

"""SimulationObjects implementing |CO2| Assimilation for use with WOFOST.
"""


_XGAUSS = [0.1127017, 0.5000000, 0.8872983]


_WGAUSS = [0.2777778, 0.4444444, 0.2777778]


def _gauss(like):
    """Gaussian points and weights as cached constants of the batch dtype/device."""
    key = (like.dtype, like.device)
    g = _GAUSS_T.get(key)
    if g is None:
        g = _GAUSS_T[key] = (
            torch.tensor(_XGAUSS, dtype=like.dtype, device=like.device),
            torch.tensor(_WGAUSS, dtype=like.dtype, device=like.device),
        )
    return g


_GAUSS_T = {}


def _wsum3(F, W):
    """Left-fold weighted sum over the last axis of length 3 (same rounding as the scalar loop)."""
    return F[..., 0] * W[0] + F[..., 1] * W[1] + F[..., 2] * W[2]


def assim8_batch(AMAX_LNB, AMAX_REF, AMAX_SLP, CO2AMAX, TMPF, EFF, KN, LAI, NLV, KDIF, SINB, PARDIR, PARDIF):
    """Batched ``assim8`` over all canopy depths at once (same arithmetic as the scalar loop;
    divisions are guarded for gated-off envs).

    Per-env inputs have shape (N, 1, 1); SINB, PARDIR, PARDIF (N, H, 1) for H Gaussian hours; the
    canopy depth is the last axis (3). Returns FGROS of shape (N, H)."""
    XG, WG = _gauss(LAI)
    SCV = 0.2
    REFH = (1.0 - math.sqrt(1.0 - SCV)) / (1.0 + math.sqrt(1.0 - SCV))
    SINBs = where(SINB > 0.0, SINB, 1.0)
    REFS = REFH * 2.0 / (1.0 + 1.6 * SINB)
    KDIRBL = (0.5 / SINBs) * KDIF / (0.8 * math.sqrt(1.0 - SCV))
    KDIRT = KDIRBL * math.sqrt(1.0 - SCV)

    big = LAI >= 0.01
    LAIb = where(big, LAI, 1.0)
    LAIs = where(LAI > 0.0, LAI, 1.0)
    LAIC = LAI * XG  # (N, 1, 3)
    SLN = where(big, NLV * KN * torch.exp(-KN * LAIb * XG) / (1 - torch.exp(-KN * LAIb)), NLV / LAIs)
    AMAX = CO2AMAX * TMPF * tmin(AMAX_REF, tmax(0, AMAX_SLP * (SLN - AMAX_LNB)))
    VISDF = (1.0 - REFS) * PARDIF * KDIF * torch.exp(-KDIF * LAIC)  # (N, H, 3)
    VIST = (1.0 - REFS) * PARDIR * KDIRT * torch.exp(-KDIRT * LAIC)
    VISD = (1.0 - SCV) * PARDIR * KDIRBL * torch.exp(-KDIRBL * LAIC)
    VISSHD = VISDF + VIST - VISD
    AMAX2 = tmax(2.0, AMAX)
    FGRSH = AMAX * (1.0 - torch.exp(-VISSHD * EFF / AMAX2))
    VISPP = (1.0 - SCV) * PARDIR / SINBs
    pos = VISPP > 0.0
    VISPPs = where(pos, VISPP, 1.0)
    FGRSUN = where(
        pos, AMAX * (1.0 - (AMAX - FGRSH) * (1.0 - torch.exp(-VISPPs * EFF / AMAX2)) / (EFF * VISPPs)), FGRSH
    )
    FSLLA = torch.exp(-KDIRBL * LAIC)
    FGL = FSLLA * FGRSUN + (1.0 - FSLLA) * FGRSH
    FGROS = _wsum3(FGL, WG)
    return FGROS * LAI[..., 0]


def totass8_batch(
    AMAX_LNB, AMAX_REF, AMAX_SLP, DAYL, CO2AMAX, TMPF, EFF, KN, LAI, NLV, KDIF, AVRAD, DIFPP, DSINBE, SINLD, COSLD
):
    """Batched ``totass8``: Gaussian integration over the day, all three hours at once (gated
    where LAI or DAYL is 0). Inputs (N,), returns DTGA (N,)."""
    XG, WG = _gauss(LAI)
    c = lambda t: t.unsqueeze(-1) if isinstance(t, torch.Tensor) else t  # (N,) -> (N, 1)
    gate = (LAI > 0.0) & (DAYL > 0.0)
    DSINBEs = where(DSINBE != 0.0, DSINBE, 1.0)
    HOUR = 12.0 + 0.5 * c(DAYL) * XG  # (N, 3)
    SINB = tmax(0.0, c(SINLD) + c(COSLD) * torch.cos(2.0 * math.pi * (HOUR + 12.0) / 24.0))
    PAR = 0.5 * c(AVRAD) * SINB * (1.0 + 0.4 * SINB) / c(DSINBEs)
    PARDIF = tmin(PAR, SINB * c(DIFPP))
    PARDIR = PAR - PARDIF
    cc = lambda t: c(c(t))  # (N,) -> (N, 1, 1)
    FGROS = assim8_batch(
        cc(AMAX_LNB),
        cc(AMAX_REF),
        cc(AMAX_SLP),
        cc(CO2AMAX),
        cc(TMPF),
        cc(EFF),
        cc(KN),
        cc(LAI),
        cc(NLV),
        cc(KDIF),
        c(SINB),
        c(PARDIR),
        c(PARDIF),
    )
    DTGA = _wsum3(FGROS, WG)
    DTGA = where(gate, DTGA, 0.0)
    DTGA = DTGA * DAYL
    return DTGA


class WOFOST81_Assimilation(SimulationObject):
    """Canopy gross CO2 assimilation with AMAX from specific leaf N (WOFOST 8.1), batched.

    The 7-day running mean of TMIN (scalar: deque of max length 7, emptied at crop start) is a
    (N, 7) buffer (index 0 newest) with a per-env count.
    """

    _hidden = ("_TMNSAV", "_TMNSAV_N")

    class Parameters(ParamTemplate):
        AMAX_LNB = BFloat(-99.0)
        AMAX_REF = BFloat(-99.0)
        AMAX_SLP = BFloat(-99.0)
        EFFTB = BAfgen()
        KDIFTB = BAfgen()
        TMPFTB = BAfgen()
        TMNFTB = BAfgen()
        CO2AMAXTB = BAfgen()
        CO2EFFTB = BAfgen()
        CO2 = BFloat(-99.0)
        KN = BFloat()

    def initialize(self, day, kiosk, cropdata):
        self.params = self.Parameters(cropdata)
        self.kiosk = kiosk
        vals = self._init_states(day)
        self._TMNSAV = vals["_TMNSAV"]
        self._TMNSAV_N = vals["_TMNSAV_N"]

    def _init_states(self, day):
        ctx = self.ctx
        return {
            "_TMNSAV": torch.zeros((ctx.n, 7), dtype=ctx.dtype, device=ctx.device),
            "_TMNSAV_N": torch.zeros(ctx.n, dtype=torch.int64, device=ctx.device),
        }

    @prepare_rates
    def __call__(self, day, drv):
        p = self.params
        k = self.kiosk

        DVS = k.DVS
        LAI = k.LAI
        NLV = k.NamountLV

        # 7-day running average of TMIN
        buf = torch.cat([drv.TMIN.unsqueeze(1), self._TMNSAV[:, :6]], dim=1)
        n = torch.clamp(self._TMNSAV_N + 1, max=7)
        valid = torch.arange(7, device=buf.device).unsqueeze(0) < n.unsqueeze(1)
        TMINRA = seq_sum(buf, dim=1, mask=valid) / n.to(buf.dtype)
        self._TMNSAV = buf
        self._TMNSAV_N = n

        # Astronomical parameters: precomputed with the weather (drv.DAYL, drv.DIFPP, ...)
        a = drv

        # gross assimilation and correction for sub-optimum average day temperature
        CO2AMAX = p.CO2AMAXTB(p.CO2)
        TMPF = p.TMPFTB(drv.DTEMP)
        KDIF = p.KDIFTB(DVS)
        CO2EFFTB = p.CO2EFFTB(p.CO2)
        EFF = p.EFFTB(drv.DTEMP) * CO2EFFTB
        DTGA = totass8_batch(
            p.AMAX_LNB,
            p.AMAX_REF,
            p.AMAX_SLP,
            a.DAYL,
            CO2AMAX,
            TMPF,
            EFF,
            p.KN,
            LAI,
            NLV,
            KDIF,
            drv.IRRAD,
            a.DIFPP,
            a.DSINBE,
            a.SINLD,
            a.COSLD,
        )

        # correction for low minimum temperature potential
        DTGA = DTGA * p.TMNFTB(TMINRA)

        # assimilation in kg CH2O per ha
        PGASS = DTGA * 30.0 / 44.0
        return PGASS

    def trace_value(self, kind, name, i):
        if kind == "H" and name == "_TMNSAV":
            n = int(self._TMNSAV_N[i])
            return self._TMNSAV[i, :n].detach().cpu().double().tolist()
        return None
