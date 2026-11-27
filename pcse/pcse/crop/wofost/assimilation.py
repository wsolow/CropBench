# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl) and Herman Berghuijs (herman.berghuijs@wur.nl), January 2024
from math import sqrt, exp, cos, pi
from collections import deque
from pcse.base import ParamTemplate, SimulationObject
import math
import torch
from pcse.batch.traits import Float as BFloat, Afgen as BAfgen
from pcse.batch.ops import tmin, tmax, where, seq_sum
from pcse.batch.astro import astro as astro_batch
from pcse.decorators import prepare_rates


"""SimulationObjects implementing |CO2| Assimilation for use with PCSE.
"""


_XGAUSS = [0.1127017, 0.5000000, 0.8872983]


_WGAUSS = [0.2777778, 0.4444444, 0.2777778]


def assim8_batch(AMAX_LNB, AMAX_REF, AMAX_SLP, CO2AMAX, TMPF, EFF, KN, LAI, NLV, KDIF, SINB, PARDIR, PARDIF):
    """Batched ``assim8`` (same arithmetic; divisions are guarded for gated-off envs)."""
    SCV = 0.2
    REFH = (1.-math.sqrt(1.-SCV))/(1.+math.sqrt(1.-SCV))
    SINBs = where(SINB > 0., SINB, 1.)
    REFS = REFH*2./(1.+1.6*SINB)
    KDIRBL = (0.5/SINBs)*KDIF/(0.8*math.sqrt(1.-SCV))
    KDIRT = KDIRBL*math.sqrt(1.-SCV)

    big = LAI >= 0.01
    LAIb = where(big, LAI, 1.)
    LAIs = where(LAI > 0., LAI, 1.)
    FGROS = 0.
    for i in range(3):
        LAIC = LAI*_XGAUSS[i]
        SLN = where(big, NLV * KN * torch.exp(-KN * LAIb*_XGAUSS[i]) / (1 - torch.exp(-KN * LAIb)),
                    NLV/LAIs)
        AMAX = CO2AMAX * TMPF * tmin(AMAX_REF, tmax(0, AMAX_SLP * (SLN - AMAX_LNB)))
        VISDF  = (1.-REFS)*PARDIF*KDIF  *torch.exp(-KDIF  *LAIC)
        VIST   = (1.-REFS)*PARDIR*KDIRT *torch.exp(-KDIRT *LAIC)
        VISD   = (1.-SCV) *PARDIR*KDIRBL*torch.exp(-KDIRBL*LAIC)
        VISSHD = VISDF+VIST-VISD
        FGRSH  = AMAX*(1.-torch.exp(-VISSHD*EFF/tmax(2.0, AMAX)))
        VISPP  = (1.-SCV)*PARDIR/SINBs
        pos = VISPP > 0.
        VISPPs = where(pos, VISPP, 1.)
        FGRSUN = where(pos, AMAX*(1.-(AMAX-FGRSH)*(1.-torch.exp(-VISPPs*EFF/tmax(2.0, AMAX))) / (EFF*VISPPs)),
                       FGRSH)
        FSLLA  = torch.exp(-KDIRBL*LAIC)
        FGL    = FSLLA*FGRSUN+(1.-FSLLA)*FGRSH
        FGROS = FGROS + FGL*_WGAUSS[i]
    FGROS = FGROS*LAI
    return FGROS


def totass8_batch(AMAX_LNB, AMAX_REF, AMAX_SLP, DAYL, CO2AMAX, TMPF, EFF, KN, LAI, NLV, KDIF, AVRAD,
                  DIFPP, DSINBE, SINLD, COSLD):
    """Batched ``totass8``: Gaussian integration over the day (gated where LAI or DAYL is 0)."""
    gate = (LAI > 0.) & (DAYL > 0.)
    DSINBEs = where(DSINBE != 0., DSINBE, 1.)
    DTGA = 0.
    for i in range(3):
        HOUR   = 12.0+0.5*DAYL*_XGAUSS[i]
        SINB   = tmax(0., SINLD+COSLD*torch.cos(2.*math.pi*(HOUR+12.)/24.))
        PAR    = 0.5*AVRAD*SINB*(1.+0.4*SINB)/DSINBEs
        PARDIF = tmin(PAR, SINB*DIFPP)
        PARDIR = PAR-PARDIF
        FGROS = assim8_batch(AMAX_LNB, AMAX_REF, AMAX_SLP, CO2AMAX, TMPF, EFF, KN, LAI, NLV, KDIF,
                             SINB, PARDIR, PARDIF)
        DTGA = DTGA + FGROS*_WGAUSS[i]
    DTGA = where(gate, DTGA, 0.)
    DTGA = DTGA * DAYL
    return DTGA


class WOFOST81_Assimilation(SimulationObject):
    """Canopy gross CO2 assimilation with AMAX from specific leaf N (WOFOST 8.1), batched.

    The 7-day running mean of TMIN (scalar: deque of max length 7, emptied at crop start) is a
    (N, 7) buffer (index 0 newest) with a per-env count.
    """
    _hidden = ("_TMNSAV", "_TMNSAV_N")

    class Parameters(ParamTemplate):
        AMAX_LNB = BFloat(-99.)
        AMAX_REF = BFloat(-99.)
        AMAX_SLP = BFloat(-99.)
        EFFTB = BAfgen()
        KDIFTB = BAfgen()
        TMPFTB = BAfgen()
        TMNFTB = BAfgen()
        CO2AMAXTB = BAfgen()
        CO2EFFTB = BAfgen()
        CO2 = BFloat(-99.)
        KN = BFloat()

    def initialize(self, day, kiosk, cropdata):
        self.params = self.Parameters(cropdata)
        self.kiosk = kiosk
        vals = self._init_states(day)
        self._TMNSAV = vals["_TMNSAV"]
        self._TMNSAV_N = vals["_TMNSAV_N"]

    def _init_states(self, day):
        ctx = self.ctx
        return dict(_TMNSAV=torch.zeros((ctx.n, 7), dtype=ctx.dtype, device=ctx.device),
                    _TMNSAV_N=torch.zeros(ctx.n, dtype=torch.int64, device=ctx.device))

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

        # Astronomical parameters
        a = astro_batch(day, drv.LAT, drv.IRRAD)

        # gross assimilation and correction for sub-optimum average day temperature
        CO2AMAX = p.CO2AMAXTB(p.CO2)
        TMPF = p.TMPFTB(drv.DTEMP)
        KDIF = p.KDIFTB(DVS)
        CO2EFFTB = p.CO2EFFTB(p.CO2)
        EFF  = p.EFFTB(drv.DTEMP) * CO2EFFTB
        DTGA = totass8_batch(p.AMAX_LNB, p.AMAX_REF, p.AMAX_SLP, a.DAYL, CO2AMAX, TMPF, EFF, p.KN, LAI, NLV,
                             KDIF, drv.IRRAD, a.DIFPP, a.DSINBE, a.SINLD, a.COSLD)

        # correction for low minimum temperature potential
        DTGA = DTGA * p.TMNFTB(TMINRA)

        # assimilation in kg CH2O per ha
        PGASS = DTGA * 30./44.
        return PGASS

    def trace_value(self, kind, name, i):
        if kind == "H" and name == "_TMNSAV":
            n = int(self._TMNSAV_N[i])
            return self._TMNSAV[i, :n].detach().cpu().double().tolist()
        return None
