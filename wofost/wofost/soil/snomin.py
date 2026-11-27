# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Herman Berghuijs (herman.berghuijs@wur.nl) and Allard de Wit (allard.dewit@wur.nl), January 2024
import torch
from wofost import exceptions as exc
from wofost import signals
from wofost.base import ParamTemplate, RatesTemplate, SimulationObject, StatesTemplate
from wofost.batch.ops import tmax, tmin, where
from wofost.batch.traits import Float as BFloat
from wofost.batch.traits import Tensor as BTensor
from wofost.decorators import prepare_rates, prepare_states


def _w(c, a, b):
    return where(c, a, b)


# --- Janssen model (SoilOrganicNModel.Janssen), batched
_J_M, _J_B, _J_Y = 1.6, 2.82, 365.25


def _f_SM(pF):
    return _w(pF < 2.7, 1.0, _w(pF < 4.2, 1.0 * (4.2 - pF) / (4.2 - 2.7), 0.0))


def _f_pH(pH):
    return 1 / (1 + torch.exp(-1.5 * (pH - 4)))


def _f_T_yang(T):
    return _w(T < -1, 0.0, _w(T < 9.0, 0.09 * (T + 1), _w(T < 27.0, 0.88 * torch.pow(2, (T - 9) / 9), 3.5)))


def _nitr_fW(SM, SM0):
    WFPS = SM / SM0
    return 0.9 / (1.0 + torch.exp(-15 * (WFPS - 0.45))) + 0.1 - 1 / (1 + torch.exp(-50.0 * (WFPS - 0.95)))


def _nitr_fT(T):
    return 1 / (1 + torch.exp(-0.26 * (T - 17.0))) - 1 / (1 + torch.exp(-0.77 * (T - 41.9)))


def _denitr_fT(T):
    return 1 / (1 + torch.exp(-0.26 * (T - 17))) - 1 / (1 + torch.exp(-0.77 * (T - 41.9)))


def _app_amount(amount, depth, frac, thickness, zmax, zmin):
    """calculate_*_application_amount: (N,) inputs per layer."""
    return _w(
        depth > zmax,
        (thickness / depth) * frac * amount,
        _w((zmin <= depth) & (depth <= zmax), ((depth - zmin) / depth) * frac * amount, 0.0),
    )


class SNOMIN(SimulationObject):
    """SNOMIN (Soil Nitrogen module for Mineral and Inorganic Nitrogen), batched.

    Organic matter pools have shape (N, A, L): one row for the initial soil organic matter and
    one per amendment (scalar WOFOST stacks rows; here a fixed capacity ``A = ctx.max_amendments``
    with a per-env row count ``_NAM``). Inorganic N pools are (N, L).
    """

    _hidden = (
        "_NAM",
        "_RAGEAM",
        "_RORGMATAM",
        "_RCORGAM",
        "_RNORGAM",
        "_RNH4AM",
        "_RNO3AM",
        "_ORGMATI",
        "_CORGI",
        "_NORGI",
        "_NH4I",
        "_NO3I",
        "_flag_include_crop_residues",
        "_frac_LV_harvested",
        "_frac_ST_harvested",
        "_frac_SO_harvested",
        "_ploughing_depth",
    )

    g_to_kg = 1e-3
    cm_to_m = 1e-2
    cm2_to_ha = 1e-8
    cm3_to_m3 = 1e-6
    ha_to_m2 = 1e-4
    m2_to_ha = 1e-4
    y_to_d = 365.25
    OM_to_C = 0.58
    soiln_profile = None

    class StateVariables(StatesTemplate):
        AGE0 = BTensor()  # Initial age of material (d)
        AGE = BTensor()  # Appearant age of material (d)
        ORGMAT = BTensor()  # Amount of organic matter (kg ORG ha-1)
        CORG = BTensor()  # Amount of C in organic matter (kg C ha-1)
        NORG = BTensor()
        NH4 = BTensor()  # Amount of NH4-N (kg N ha-1)
        NO3 = BTensor()  # Amount of NO3-N (kg N ha-1)
        NAVAIL = BFloat()  # total mineral N from soil and fertiliser  kg N ha-1
        NDENITCUM = BFloat()
        NO3LEACHCUM = BFloat()
        NH4LEACHCUM = BFloat()
        NLOSSCUM = BFloat()
        RORGMATDISTT = BFloat()
        RORGMATAMTT = BFloat()
        RCORGDISTT = BFloat()
        RCORGAMTT = BFloat()
        RNORGDISTT = BFloat()
        RNORGAMTT = BFloat()
        RNO3NITRTT = BFloat()
        RNO3DENITRTT = BFloat()
        RNO3UPTT = BFloat()
        RNO3INTT = BFloat()
        RNO3OUTTT = BFloat()
        RNO3AMTT = BFloat()
        RNO3DEPOSTT = BFloat()
        RNH4MINTT = BFloat()
        RNH4NITRTT = BFloat()
        RNH4UPTT = BFloat()
        RNH4INTT = BFloat()
        RNH4OUTTT = BFloat()
        RNH4AMTT = BFloat()
        RNH4DEPOSTT = BFloat()
        ORGMATT = BFloat()
        CORGT = BFloat()
        NORGT = BFloat()
        RMINT = BFloat()
        NH4T = BFloat()
        NO3T = BFloat()

    class RateVariables(RatesTemplate):
        RAGE = BTensor()
        RORGMAT = BTensor()
        RCORG = BTensor()
        RNORG = BTensor()
        RAGEAG = BTensor()
        RORGMATDIS = BTensor()
        RCORGDIS = BTensor()
        RNORGDIS = BTensor()
        RAGEAM = BTensor()
        RORGMATAM = BTensor()
        RCORGAM = BTensor()
        RNORGAM = BTensor()
        RNH4 = BTensor()
        RNH4MIN = BTensor()
        RNH4NITR = BTensor()
        RNH4UP = BTensor()
        RNH4IN = BTensor()
        RNH4OUT = BTensor()
        RNH4AM = BTensor()
        RNH4DEPOS = BTensor()
        RNO3 = BTensor()
        RNO3NITR = BTensor()
        RNO3DENITR = BTensor()
        RNO3UP = BTensor()
        RNO3IN = BTensor()
        RNO3OUT = BTensor()
        RNO3AM = BTensor()
        RNO3DEPOS = BTensor()
        RNH4LEACHCUM = BFloat()
        RNO3LEACHCUM = BFloat()
        RNDENITCUM = BFloat()
        RNLOSS = BFloat()

    class Parameters(ParamTemplate):
        A0SOM = BFloat()  # Initial age of humus (y)
        CNRatioBio = BFloat()  # C:N ratio of microbial biomass (kg C kg-1 N)
        FASDIS = BFloat()  # Fraction of assimilation to dissimilation (kg ORG kg-1 ORG)
        KDENIT_REF = BFloat()  # Reference first order denitrification rate constant (d-1)
        KNIT_REF = BFloat()  # Reference first order nitrification rate constant (d-1)
        KSORP = BFloat()  # Sorption coefficient ammonium (m3 water kg-1 soil)
        MRCDIS = BFloat()  # Michaelis Menten constant for response factor denitrification to soil respiration
        NO3ConcR = BFloat()  # NO3-N concentration in rain water (mg N L-1)
        NH4ConcR = BFloat()  # NH4-N concentration in rain water (mg N L-1)
        NO3I = BTensor()  # Initial amount of NO3-N (kg N ha-1)
        NH4I = BTensor()  # Initial amount of NH4-N (kg N ha-1)
        WFPS_CRIT = BFloat()  # Critical water filled pore space fraction (m3 water m-3 pore) for denitrification

    def initialize(self, day, kiosk, parvalues):
        self.kiosk = kiosk
        self.params = self.Parameters(parvalues)
        if "soil_profile" not in parvalues:
            msg = (
                "Cannot find 'soil_profile' object in `parvalues`. The 'soil_profile' object should be "
                "instantiated by the multi-layer waterbalance before SNOMIN can run. It looks like SNOMIN "
                "was started before the waterbalance."
            )
            raise exc.WOFOSTError(msg)
        sp = parvalues["soil_profile"]
        self.soiln_profile = sp
        ctx = kiosk.ctx
        L = sp.L
        A = int(getattr(ctx, "max_amendments", 8))
        self._A = A
        dt_, dev = ctx.dtype, ctx.device

        # layer depths in m (sequential accumulation as in scalar WOFOST)
        zmin, z = [], torch.zeros(ctx.n, dtype=dt_, device=dev)
        for il in range(L):
            zmin.append(z)
            z = z + sp.Thickness_m[:, il]
        self._zmin_m = zmin
        self._zmax_m = zmin[1:] + [z]
        zmin, z = [], torch.zeros(ctx.n, dtype=dt_, device=dev)
        for il in range(L):
            zmin.append(z)
            z = z + sp.Thickness[:, il]
        self._zmin_cm = zmin
        self._zmax_cm = zmin[1:] + [z]

        p = self.params
        NH4 = p.NH4I * self.m2_to_ha
        NO3 = p.NO3I * self.m2_to_ha
        zrow = torch.zeros((ctx.n, A, L), dtype=dt_, device=dev)
        row0 = torch.zeros((ctx.n, A, 1), dtype=dt_, device=dev)
        row0[:, 0, 0] = 1.0
        first = row0.expand(-1, -1, L) > 0
        AGE0 = torch.where(first, (p.A0SOM * self.y_to_d).reshape(-1, 1, 1).expand(-1, A, L), zrow)
        AGE = AGE0
        ORGMAT0 = sp.RHOD_kg_per_m3 * sp.FSOMI * sp.Thickness_m
        ORGMAT = torch.where(first, ORGMAT0.unsqueeze(1).expand(-1, A, -1), zrow)
        CORG = ORGMAT * self.OM_to_C
        NORG = torch.where(first, (ORGMAT0 * self.OM_to_C / sp.CNRatioSOMI).unsqueeze(1).expand(-1, A, -1), zrow)

        states = {
            "NH4": NH4,
            "NO3": NO3,
            "AGE": AGE,
            "AGE0": AGE0,
            "ORGMAT": ORGMAT,
            "CORG": CORG,
            "NORG": NORG,
            "RORGMATDISTT": 0.0,
            "RORGMATAMTT": 0.0,
            "RCORGDISTT": 0.0,
            "RCORGAMTT": 0.0,
            "RNORGDISTT": 0.0,
            "RNORGAMTT": 0.0,
            "RNH4MINTT": 0.0,
            "RNH4NITRTT": 0.0,
            "RNH4UPTT": 0.0,
            "RNH4INTT": 0.0,
            "RNH4OUTTT": 0.0,
            "RNH4AMTT": 0.0,
            "RNH4DEPOSTT": 0.0,
            "RNO3NITRTT": 0.0,
            "RNO3DENITRTT": 0.0,
            "RNO3UPTT": 0.0,
            "RNO3INTT": 0.0,
            "RNO3OUTTT": 0.0,
            "RNO3AMTT": 0.0,
            "RNO3DEPOSTT": 0.0,
            "CORGT": CORG.sum(dim=(1, 2)) / self.m2_to_ha,
            "NORGT": NORG.sum(dim=(1, 2)) / self.m2_to_ha,
            "ORGMATT": ORGMAT.sum(dim=(1, 2)) / self.m2_to_ha,
            "RMINT": 0.0,
            "NH4T": NH4.sum(dim=1) / self.m2_to_ha,
            "NO3T": NO3.sum(dim=1) / self.m2_to_ha,
            "NAVAIL": 0.0,
            "NH4LEACHCUM": 0.0,
            "NO3LEACHCUM": 0.0,
            "NDENITCUM": 0.0,
            "NLOSSCUM": 0.0,
        }
        self.states = self.StateVariables(kiosk, publish=["NAVAIL", "ORGMATT", "CORGT", "NORGT"], **states)
        self.rates = self.RateVariables(kiosk)

        self._NAM = torch.ones(ctx.n, dtype=torch.int64, device=dev)
        self._RAGEAM = zrow
        self._RORGMATAM = zrow
        self._RCORGAM = zrow
        self._RNORGAM = zrow
        self._RNH4AM = torch.zeros_like(NH4)
        self._RNO3AM = torch.zeros_like(NO3)
        self._ORGMATI = ORGMAT0
        self._CORGI = ORGMAT0 * self.OM_to_C
        self._NORGI = ORGMAT0 * self.OM_to_C / sp.CNRatioSOMI
        self._NH4I = NH4
        self._NO3I = NO3
        self._flag_include_crop_residues = self._as_tensor(False)
        self._frac_LV_harvested = self._as_tensor(0.0)
        self._frac_ST_harvested = self._as_tensor(0.0)
        self._frac_SO_harvested = self._as_tensor(0.0)
        self._ploughing_depth = self._as_tensor(0.0)

        self._residues_possible = bool(getattr(ctx, "residues_possible", True))
        self._connect_signal(self._on_APPLY_N_SNOMIN, signals.apply_n_snomin)
        self._connect_signal(self._APPLY_CROP_RESIDUES, signals.apply_crop_residues_snomin)

    def _rows(self, n=None):
        n = self._NAM if n is None else n
        return (torch.arange(self._A, device=n.device).unsqueeze(0) < n.unsqueeze(1)).unsqueeze(2)

    @prepare_rates
    def calc_rates(self, day, drv):
        k = self.kiosk
        r = self.rates
        s = self.states
        p = self.params
        sp = self.soiln_profile
        ctx = self.ctx
        L = sp.L
        delt = 1.0

        # Crop residues (CropCalendarWithCropResidues): added as amendments
        if self._residues_possible:  # static: some env has a crop calendar with residues
            m = self._flag_include_crop_residues
            self._flag_include_crop_residues = self._flag_include_crop_residues & False
            self._include_crop_residues(m)

        infiltration_rate_m_per_d = k.RIN * self.cm_to_m
        flow_m_per_d = k.Flow * self.cm_to_m
        N_demand_soil = where(ctx.masks["crop_growing"], k.RNuptake * self.m2_to_ha, 0.0)
        RD_m = where(ctx.masks["crop"], k.RD * self.cm_to_m, 0.0)
        SM = k.SM
        pF = sp.PFfromSM(SM)
        T = drv.TEMP.unsqueeze(1)
        pH = sp.Soil_pH

        # amendment pulses
        r.RAGEAM = self._RAGEAM
        r.RORGMATAM = self._RORGMATAM
        r.RCORGAM = self._RCORGAM
        r.RNORGAM = self._RNORGAM
        r.RNH4AM = self._RNH4AM
        r.RNO3AM = self._RNO3AM
        z3 = torch.zeros_like(s.AGE)
        self._RAGEAM = z3
        self._RORGMATAM = z3
        self._RCORGAM = z3
        self._RNORGAM = z3
        self._RNH4AM = torch.zeros_like(s.NH4)
        self._RNO3AM = torch.zeros_like(s.NH4)

        rows = self._rows()

        # Apparent age increase and dissimilation (Janssen / MINIP)
        fpH, fT, fSM = _f_pH(pH), _f_T_yang(T), _f_SM(pF)
        dA = fpH * fT * fSM * delt  # (N, L)
        r.RAGEAG = torch.where(rows, dA.unsqueeze(1).expand_as(s.AGE), z3)
        pos = s.ORGMAT > 0
        AGEs = torch.where(pos, s.AGE, torch.ones_like(s.AGE))
        kdis = (fpH * fT * fSM).unsqueeze(1) * _J_B * torch.pow(AGEs / _J_Y, -_J_M) / _J_Y
        RORGMATDIS = kdis * s.ORGMAT
        Corg = s.ORGMAT * self.OM_to_C
        r_dis_C = kdis * Corg
        r_ass_C = r_dis_C * p.FASDIS.reshape(-1, 1, 1)
        r_ass_N = r_ass_C / p.CNRatioBio.reshape(-1, 1, 1)
        r_conv_C = r_dis_C + r_ass_C
        C = s.ORGMAT * self.OM_to_C
        r_conv_N = r_conv_C * (s.NORG / torch.where(pos, C, torch.ones_like(C)))
        RNORGDIS = r_conv_N - r_ass_N
        r.RORGMATDIS = torch.where(pos, RORGMATDIS, z3)
        r.RCORGDIS = torch.where(pos, r_dis_C, z3)
        RNORGDIS = torch.where(pos, RNORGDIS, z3)

        r.RAGE = r.RAGEAG + r.RAGEAM
        r.RORGMAT = r.RORGMATAM - r.RORGMATDIS
        r.RCORG = r.RCORGAM - r.RCORGDIS

        # Plant uptake of NH4 and NO3 (layer by layer, demand decreases)
        KS = p.KSORP
        RNH4UP, RNO3UP = [], []
        dem = N_demand_soil
        for il in range(L):
            zmin, zmax = self._zmin_m[il], self._zmax_m[il]
            nh4_av = self._available_NH4(KS, s.NH4[:, il], RD_m, sp.RHOD_kg_per_m3[:, il], SM[:, il], zmax, zmin)
            up4 = tmin(dem, nh4_av)
            dem = dem - up4 * delt
            no3_av = self._available_NO3(s.NO3[:, il], RD_m, SM[:, il], zmax, zmin)
            up3 = tmin(dem, no3_av)
            dem = dem - up3 * delt
            RNH4UP.append(up4)
            RNO3UP.append(up3)
        r.RNH4UP = torch.stack(RNH4UP, dim=1)
        r.RNO3UP = torch.stack(RNO3UP, dim=1)

        # Reaction rates
        NH4PRE = s.NH4 - r.RNH4UP * delt
        NO3PRE = s.NO3 - r.RNO3UP * delt
        Th_m = sp.Thickness_m
        RNH4MIN = RNORGDIS.sum(dim=1)
        cNH4 = (1 / (KS.unsqueeze(1) * sp.RHOD_kg_per_m3 + SM)) * NH4PRE / Th_m
        RNH4NITR = _nitr_fW(SM, sp.SM0) * _nitr_fT(T) * p.KNIT_REF.unsqueeze(1) * SM * cNH4 * Th_m
        RNO3NITR = RNH4NITR
        cNO3 = NO3PRE / (Th_m * SM)
        RCORGT = r.RCORGDIS.sum(dim=1)
        MR = p.MRCDIS.unsqueeze(1)
        fR = RCORGT / (MR + RCORGT)
        WFPS = SM / sp.SM0
        crit = p.WFPS_CRIT.unsqueeze(1)
        fW = where(WFPS < crit, 0.0, torch.pow((WFPS - crit) / (1 - crit), 2))
        RNO3DENITR = fW * _denitr_fT(T) * fR * p.KDENIT_REF.unsqueeze(1) * SM * cNO3 * Th_m

        # Avoid negative NH4: scale back mineralization
        neg = NH4PRE + (RNH4MIN - RNH4NITR) * delt < 0
        RNH4MIN = where(neg, NH4PRE - RNH4NITR, RNH4MIN)
        RNORDIST = RNORGDIS.sum(dim=1)
        scale = RNH4MIN / where(neg, RNORDIST, torch.ones_like(RNORDIST))
        RNORGDIS = torch.where(neg.unsqueeze(1), scale.unsqueeze(1) * RNORGDIS, RNORGDIS)
        r.RNH4MIN = RNH4MIN
        r.RNH4NITR = RNH4NITR
        r.RNO3NITR = RNO3NITR
        r.RNO3DENITR = RNO3DENITR
        r.RNORGDIS = RNORGDIS
        r.RNORG = r.RNORGAM - r.RNORGDIS

        # Deposition with rain (top layer only)
        mg_to_kg, L_to_m3 = 1e-6, 1e-3
        top = (torch.arange(L, device=SM.device) == 0).unsqueeze(0).expand_as(SM)
        r.RNH4DEPOS = where(top, ((mg_to_kg / L_to_m3) * p.NH4ConcR * infiltration_rate_m_per_d).unsqueeze(1), 0.0)
        r.RNO3DEPOS = where(top, ((mg_to_kg / L_to_m3) * p.NO3ConcR * infiltration_rate_m_per_d).unsqueeze(1), 0.0)

        # Flow of NH4 and NO3 with water between layers
        NH4PRE2 = NH4PRE + (r.RNH4AM + r.RNH4MIN + r.RNH4DEPOS - r.RNH4NITR) * delt
        NO3PRE2 = NO3PRE + (r.RNO3AM + r.RNO3NITR + r.RNO3DEPOS - r.RNO3DENITR) * delt
        c4 = (1 / (KS.unsqueeze(1) * sp.RHOD_kg_per_m3 + SM)) * NH4PRE2 / Th_m
        c3 = NO3PRE2 / (Th_m * SM)
        r.RNH4IN, r.RNH4OUT = self._flow_rates(flow_m_per_d, c4, nitrate=False)
        r.RNO3IN, r.RNO3OUT = self._flow_rates(flow_m_per_d, c3, nitrate=True)

        r.RNH4 = r.RNH4AM + r.RNH4MIN + r.RNH4DEPOS - r.RNH4NITR - r.RNH4UP + r.RNH4IN - r.RNH4OUT
        r.RNO3 = r.RNO3AM + r.RNO3NITR + r.RNO3DEPOS - r.RNO3DENITR - r.RNO3UP + r.RNO3IN - r.RNO3OUT

        r.RNH4LEACHCUM = (1 / self.m2_to_ha) * r.RNH4OUT[:, -1]
        r.RNO3LEACHCUM = (1 / self.m2_to_ha) * r.RNO3OUT[:, -1]
        r.RNDENITCUM = (1 / self.m2_to_ha) * r.RNO3DENITR.sum(dim=1)

    def _flow_rates(self, flow, c, nitrate):
        """calculate_NH4/NO3_flow_rates with the same sequence of additions."""
        L = c.shape[1]
        zero = torch.zeros_like(c[:, 0])
        IN = [zero] * L
        OUT = [zero] * L
        for il in range(L):
            down = flow[:, il] >= 0.0
            if il > 0:
                v = flow[:, il] * c[:, il - 1]
                IN[il] = IN[il] + where(down, v, 0.0)
                OUT[il - 1] = OUT[il - 1] + where(down, v, 0.0)
        down_last = flow[:, L - 1] >= 0.0
        OUT[L - 1] = OUT[L - 1] + where(down_last, flow[:, L] * c[:, L - 1], 0.0)
        for il in reversed(range(L)):
            up = flow[:, il + 1] < 0.0
            if il == L - 1:
                IN[il] = IN[il] + where(up, -flow[:, il + 1] * 0.0, 0.0)
            else:
                v = -flow[:, il + 1] * c[:, il + 1]
                IN[il] = IN[il] + where(up, v, 0.0)
                OUT[il + 1] = OUT[il + 1] + where(up, v, 0.0)
        up0 = flow[:, 0] < 0.0
        OUT[0] = OUT[0] + where(up0, -flow[:, 0] * c[:, 0], 0.0)
        return torch.stack(IN, dim=1), torch.stack(OUT, dim=1)

    @staticmethod
    def _available_NH4(KSORP, NH4, RD, RHOD, SM, zmax, zmin):
        layer_thickness = zmax - zmin
        f = (SM / (KSORP * RHOD + SM)) * NH4
        return where(
            RD <= zmin, 0.0, where(RD > zmax, f, ((RD - zmin) / layer_thickness) * (SM / (KSORP * RHOD + SM)) * NH4)
        )

    @staticmethod
    def _available_NO3(NO3, RD, SM, zmax, zmin):
        layer_thickness = zmax - zmin
        return where(RD <= zmin, 0.0, where(RD > zmax, NO3, ((RD - zmin) / layer_thickness) * NO3))

    def _calculate_NAVAIL(self, KSORP, NH4, NO3, RD_m, SM):
        sp = self.soiln_profile
        NAVAIL = 0.0
        for il in range(sp.L):
            zmin, zmax = self._zmin_m[il], self._zmax_m[il]
            a4 = self._available_NH4(KSORP, NH4[:, il], RD_m, sp.RHOD_kg_per_m3[:, il], SM[:, il], zmax, zmin)
            a3 = self._available_NO3(NO3[:, il], RD_m, SM[:, il], zmax, zmin)
            NAVAIL = NAVAIL + (a4 + a3)
        return NAVAIL

    @prepare_states
    def integrate(self, day, delt=1.0):
        k = self.kiosk
        p = self.params
        r = self.rates
        s = self.states
        ctx = self.ctx

        # Organic matter
        AGE = s.AGE + r.RAGE * delt
        ORGMAT = s.ORGMAT + r.RORGMAT * delt
        CORG = s.CORG + r.RCORG * delt
        NORG = s.NORG + r.RNORG * delt

        # Inorganic N
        NH4 = s.NH4 + r.RNH4 * delt
        NO3 = s.NO3 + r.RNO3 * delt

        s.AGE = AGE
        s.ORGMAT = ORGMAT
        s.CORG = CORG
        s.NORG = NORG
        s.NH4 = NH4
        s.NO3 = NO3

        RD_m = where(ctx.masks["crop"], k.RD * self.cm_to_m, 0.0)
        SM = k.SM

        s.NAVAIL = self._calculate_NAVAIL(p.KSORP, s.NH4, s.NO3, RD_m, SM) / self.m2_to_ha
        self._check_mass_balances(day, delt)

        s.ORGMATT = s.ORGMAT.sum(dim=(1, 2)) * (1 / self.m2_to_ha)
        s.CORGT = s.CORG.sum(dim=(1, 2)) * (1 / self.m2_to_ha)
        s.NORGT = s.NORG.sum(dim=(1, 2)) * (1 / self.m2_to_ha)
        s.RMINT = s.RMINT + r.RNORGDIS.sum(dim=(1, 2)) * (1 / self.m2_to_ha)
        s.NH4T = s.NH4.sum(dim=1) * (1 / self.m2_to_ha)
        s.NO3T = s.NO3.sum(dim=1) * (1 / self.m2_to_ha)
        NH4LEACHCUM = s.NH4LEACHCUM + r.RNH4LEACHCUM * delt
        NO3LEACHCUM = s.NO3LEACHCUM + r.RNO3LEACHCUM * delt
        NDENITCUM = s.NDENITCUM + r.RNDENITCUM * delt
        NLOSSCUM = NH4LEACHCUM + NO3LEACHCUM + NDENITCUM
        s.NH4LEACHCUM = NH4LEACHCUM
        s.NO3LEACHCUM = NO3LEACHCUM
        s.NDENITCUM = NDENITCUM
        s.NLOSSCUM = NLOSSCUM

    def _check_mass_balances(self, day, delt):
        s = self.states
        r = self.rates
        S3 = lambda t: t.sum(dim=(1, 2))
        S2 = lambda t: t.sum(dim=1)
        s.RORGMATAMTT = s.RORGMATAMTT + delt * S3(r.RORGMATAM)
        s.RORGMATDISTT = s.RORGMATDISTT + delt * S3(r.RORGMATDIS)
        s.RCORGAMTT = s.RCORGAMTT + delt * S3(r.RCORGAM)
        s.RCORGDISTT = s.RCORGDISTT + delt * S3(r.RCORGDIS)
        s.RNORGAMTT = s.RNORGAMTT + delt * S3(r.RNORGAM)
        s.RNORGDISTT = s.RNORGDISTT + delt * S3(r.RNORGDIS)

        s.RNH4MINTT = s.RNH4MINTT + delt * S2(r.RNH4MIN)
        s.RNH4NITRTT = s.RNH4NITRTT + delt * S2(r.RNH4NITR)
        s.RNH4UPTT = s.RNH4UPTT + delt * S2(r.RNH4UP)
        s.RNH4INTT = s.RNH4INTT + delt * S2(r.RNH4IN)
        s.RNH4OUTTT = s.RNH4OUTTT + delt * S2(r.RNH4OUT)
        s.RNH4AMTT = s.RNH4AMTT + delt * S2(r.RNH4AM)
        s.RNH4DEPOSTT = s.RNH4DEPOSTT + delt * S2(r.RNH4DEPOS)

        s.RNO3NITRTT = s.RNO3NITRTT + delt * S2(r.RNO3NITR)
        s.RNO3DENITRTT = s.RNO3DENITRTT + delt * S2(r.RNO3DENITR)
        s.RNO3UPTT = s.RNO3UPTT + delt * S2(r.RNO3UP)
        s.RNO3INTT = s.RNO3INTT + delt * S2(r.RNO3IN)
        s.RNO3OUTTT = s.RNO3OUTTT + delt * S2(r.RNO3OUT)
        s.RNO3AMTT = s.RNO3AMTT + delt * S2(r.RNO3AM)
        s.RNO3DEPOSTT = s.RNO3DEPOSTT + delt * S2(r.RNO3DEPOS)

        m = self._get_mask()
        chk = self.ctx.check
        chk(
            ~m | (abs(S2(self._ORGMATI) - S3(s.ORGMAT) + s.RORGMATAMTT - s.RORGMATDISTT) <= 0.0001),
            "SNOMIN: organic matter balance",
        )
        chk(
            ~m | (abs(S2(self._CORGI) - S3(s.CORG) + s.RCORGAMTT - s.RCORGDISTT) <= 0.0001),
            "SNOMIN: organic carbon balance",
        )
        chk(
            ~m | (abs(S2(self._NORGI) - S3(s.NORG) + s.RNORGAMTT - s.RNORGDISTT) <= 0.0001),
            "SNOMIN: organic nitrogen balance",
        )
        chk(
            ~m
            | (
                abs(
                    S2(self._NH4I)
                    - S2(s.NH4)
                    + s.RNH4AMTT
                    + s.RNH4INTT
                    + s.RNH4MINTT
                    + s.RNH4DEPOSTT
                    - s.RNH4NITRTT
                    - s.RNH4OUTTT
                    - s.RNH4UPTT
                )
                <= 0.0001
            ),
            "SNOMIN: NH4 balance",
        )
        chk(
            ~m
            | (
                abs(
                    S2(self._NO3I)
                    - S2(s.NO3)
                    + s.RNO3AMTT
                    + s.RNO3NITRTT
                    + s.RNO3INTT
                    + s.RNO3DEPOSTT
                    - s.RNO3DENITRTT
                    - s.RNO3OUTTT
                    - s.RNO3UPTT
                )
                <= 0.0001
            ),
            "SNOMIN: NO3 balance",
        )

    def _on_APPLY_N_SNOMIN(
        self,
        amount=None,
        application_depth=None,
        cnratio=None,
        f_orgmat=None,
        f_NH4N=None,
        f_NO3N=None,
        initial_age=None,
        mask=None,
    ):
        """Organic/inorganic amendment for the envs in ``mask`` (amounts may be tensors)."""
        ctx = self.ctx
        mask = ctx.true() if mask is None else mask
        sp = self.soiln_profile
        s = self.states
        L = sp.L
        T = lambda v: (
            v if isinstance(v, torch.Tensor) else torch.full((ctx.n,), float(v), dtype=ctx.dtype, device=ctx.device)
        )
        amount, application_depth, cnratio = T(amount), T(application_depth), T(cnratio)
        f_orgmat, f_NH4N, f_NO3N, initial_age = T(f_orgmat), T(f_NH4N), T(f_NO3N), T(initial_age)

        application_depth = where(application_depth < sp.Thickness[:, 0], sp.Thickness[:, 0], application_depth)
        RAGE_am = initial_age * self.y_to_d
        NH4_am, NO3_am, OM_am, C_am, N_am = [], [], [], [], []
        for il in range(L):
            zmin, zmax, th = self._zmin_cm[il], self._zmax_cm[il], sp.Thickness[:, il]
            NH4_am.append(_app_amount(amount, application_depth, f_NH4N, th, zmax, zmin))
            NO3_am.append(_app_amount(amount, application_depth, f_NO3N, th, zmax, zmin))
            om = _app_amount(amount, application_depth, f_orgmat, th, zmax, zmin)
            c = om * self.OM_to_C
            OM_am.append(om)
            C_am.append(c)
            N_am.append(where(cnratio == 0, 0.0, c / where(cnratio == 0, 1.0, cnratio)))
        RNH4_am = torch.stack(NH4_am, dim=1) * self.m2_to_ha
        RNO3_am = torch.stack(NO3_am, dim=1) * self.m2_to_ha
        RORGMAT_am = torch.stack(OM_am, dim=1) * self.m2_to_ha
        RCORG_am = torch.stack(C_am, dim=1) * self.m2_to_ha
        RNORG_am = torch.stack(N_am, dim=1) * self.m2_to_ha

        # new organic matter row at slot _NAM (zeroed states, pulses for this row)
        ctx.check(~mask | (self._NAM < self._A), "SNOMIN: amendment buffer overflow (increase max_amendments)")
        slot = (torch.arange(self._A, device=ctx.device).unsqueeze(0) == self._NAM.unsqueeze(1)) & mask.unsqueeze(1)
        slot3 = slot.unsqueeze(2)
        bc = lambda v: v.unsqueeze(1).expand(-1, self._A, -1)
        zero = torch.zeros_like(s.AGE)
        s.AGE0 = torch.where(slot3, bc(RAGE_am.unsqueeze(1).expand(-1, L)), s.AGE0)
        s.ORGMAT = torch.where(slot3, zero, s.ORGMAT)
        s.CORG = torch.where(slot3, zero, s.CORG)
        s.NORG = torch.where(slot3, zero, s.NORG)
        s.AGE = torch.where(slot3, zero, s.AGE)
        self._RAGEAM = torch.where(slot3, bc(RAGE_am.unsqueeze(1).expand(-1, L)), self._RAGEAM)
        self._RORGMATAM = torch.where(slot3, bc(RORGMAT_am), self._RORGMATAM)
        self._RCORGAM = torch.where(slot3, bc(RCORG_am), self._RCORGAM)
        self._RNORGAM = torch.where(slot3, bc(RNORG_am), self._RNORGAM)
        self._RNH4AM = torch.where(mask.unsqueeze(1), RNH4_am, self._RNH4AM)
        self._RNO3AM = torch.where(mask.unsqueeze(1), RNO3_am, self._RNO3AM)
        self._NAM = torch.where(mask, self._NAM + 1, self._NAM)

    def _APPLY_CROP_RESIDUES(self, frac_LV_harvested, frac_ST_harvested, frac_SO_harvested, ploughing_depth, mask=None):
        mask = self.ctx.true() if mask is None else mask
        self._flag_include_crop_residues = self._flag_include_crop_residues | mask
        self._frac_LV_harvested = where(mask, frac_LV_harvested, self._frac_LV_harvested)
        self._frac_ST_harvested = where(mask, frac_ST_harvested, self._frac_ST_harvested)
        self._frac_SO_harvested = where(mask, frac_SO_harvested, self._frac_SO_harvested)
        self._ploughing_depth = where(mask, ploughing_depth, self._ploughing_depth)

    def _include_crop_residues(self, mask):
        k = self.kiosk
        WLV_residue = (1 - self._frac_LV_harvested) * k.WLV
        WSO_residue = (1 - self._frac_SO_harvested) * k.WSO
        WST_residue = (1 - self._frac_ST_harvested) * k.WST
        NamountLV_residue = WLV_residue * k.NamountLV
        NamountST_residue = WST_residue * k.NamountST
        NamountSO_residue = WSO_residue * k.NamountSO
        W_residue_shoot = WLV_residue + WSO_residue + WST_residue
        frac_C = self.OM_to_C
        C_residue_shoot = W_residue_shoot * frac_C
        Namount_residue_shoot = tmax(0.001, NamountLV_residue + NamountST_residue + NamountSO_residue)
        CN_ratio_shoot = C_residue_shoot / Namount_residue_shoot
        self._on_APPLY_N_SNOMIN(
            amount=W_residue_shoot,
            application_depth=self._ploughing_depth,
            cnratio=CN_ratio_shoot,
            f_orgmat=1.0,
            f_NH4N=0.0,
            f_NO3N=0.0,
            initial_age=0.99,
            mask=mask,
        )
        W_residue_root = k.WRT
        C_residue_root = W_residue_root * frac_C
        Namount_residue_root = tmax(0.001, k.NamountRT)
        CN_ratio_root = C_residue_root / Namount_residue_root
        self._on_APPLY_N_SNOMIN(
            amount=W_residue_root,
            application_depth=k.RD,
            cnratio=CN_ratio_root,
            f_orgmat=1.0,
            f_NH4N=0.0,
            f_NO3N=0.0,
            initial_age=1.57,
            mask=mask,
        )

    def trace_value(self, kind, name, i):
        """Scalar-WOFOST-like values for env i: organic matter rows up to the row count."""
        n = int(self._NAM[i])
        three = {
            "AGE0",
            "AGE",
            "ORGMAT",
            "CORG",
            "NORG",
            "RAGE",
            "RORGMAT",
            "RCORG",
            "RNORG",
            "RAGEAG",
            "RORGMATDIS",
            "RCORGDIS",
            "RNORGDIS",
            "RAGEAM",
            "RORGMATAM",
            "RCORGAM",
            "RNORGAM",
            "_RAGEAM",
            "_RORGMATAM",
            "_RCORGAM",
            "_RNORGAM",
        }
        if name in three:
            t = getattr(self.states if kind == "S" else self.rates if kind == "R" else self, name, None)
            if t is None:
                return None
            if t.ndim == 3:
                return t[i, :n].detach().cpu().double().tolist()
        if kind == "H" and name in ("_ORGMATI", "_CORGI", "_NORGI"):
            return [getattr(self, name)[i].detach().cpu().double().tolist()]
        if kind == "H" and name == "soiln_profile":
            wb = self.kiosk._engine.soil.waterbalance
            return wb.trace_value("H", "soil_profile", i)
        return None
