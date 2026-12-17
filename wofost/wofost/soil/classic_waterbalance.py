# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
from wofost import signals
from wofost.base import ParamTemplate, RatesTemplate, SimulationObject, StatesTemplate
from wofost.batch.afgen import BatchAfgen
from wofost.batch.ops import limit, safe_sqrt, tmax, tmin, where
from wofost.batch.traits import Float, Int
from wofost.decorators import prepare_rates, prepare_states

"""Python implementations of the WOFOST waterbalance modules for simulation
of potential production (`WaterbalancePP`) and water-limited production
(`WaterbalanceFD`) under freely draining conditions.
"""


class WaterbalancePP(SimulationObject):
    """Dummy waterbalance for production conditions (batched).

    Keeps soil moisture at field capacity and tracks crop transpiration and soil evaporation.
    "TRA in kiosk" (scalar) == crop growing this step (``ctx.masks['crop_growing']``).
    """

    _hidden = ("DSLR", "RAINold")

    class Parameters(ParamTemplate):
        SMFCF = Float(-99.0)

    class StateVariables(StatesTemplate):
        DSOS = Int(-99.0)
        SM = Float(-99.0)
        WTRAT = Float(-99.0)
        EVST = Float(-99.0)

    class RateVariables(RatesTemplate):
        EVS = Float(-99.0)
        WTRA = Float(-99.0)

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk, publish="EVS")
        vals = self._init_states(day)
        self.DSLR = self._as_tensor(vals.pop("DSLR"))
        self.RAINold = self._as_tensor(vals.pop("RAINold"))
        self.states = self.StateVariables(kiosk, publish=["SM", "DSOS"], **vals)

    def _init_states(self, day):
        return dict(SM=self.params.SMFCF, DSOS=0, EVST=0, WTRAT=0, DSLR=1.0, RAINold=0.0)

    @prepare_rates
    def calc_rates(self, day, drv):
        r = self.rates
        k = self.kiosk
        tra = self.ctx.masks["crop_growing"]
        r.WTRA = where(tra, k.TRA, 0.0)
        EVSMX = where(tra, k.EVSMX, drv.ES0)

        wet = self.RAINold >= 1
        DSLR = where(wet, 1.0, self.DSLR + 1)
        EVSMXT = EVSMX * (safe_sqrt(DSLR) - safe_sqrt(DSLR - 1))
        r.EVS = where(wet, EVSMX, tmin(EVSMX, EVSMXT + self.RAINold))
        self.DSLR = DSLR
        self.RAINold = drv.RAIN

    @prepare_states
    def integrate(self, day, delt=1.0):
        self.states.SM = self.params.SMFCF
        self.states.DSOS = 0
        self.states.EVST = self.states.EVST + self.rates.EVS * delt
        self.states.WTRAT = self.states.WTRAT + self.rates.WTRA * delt


class WaterbalanceFD(SimulationObject):
    """Waterbalance for freely draining soils under water-limited production (batched).

    Same equations as scalar WOFOST (WATFD). Presence of the crop is explicit:

    * crop rooting depth is used when a crop exists (``ctx.masks['crop']``), else DEFAULT_RD;
    * crop transpiration / EVWMX / EVSMX are used when the crop is growing
      (``ctx.masks['crop_growing']``), else E0/ES0.

    Hidden state (scalar instance attributes) are registered tensors (``_hidden``).
    """

    _hidden = (
        "RDold",
        "RDM",
        "DSLR",
        "RINold",
        "in_crop_cycle",
        "rooted_layer_needs_reset",
        "_RIRR",
        "_RIRR_APPLIED",
        "DEFAULT_RD",
    )

    class Parameters(ParamTemplate):
        SMFCF = Float(-99.0)
        SM0 = Float(-99.0)
        SMW = Float(-99.0)
        CRAIRC = Float(-99.0)
        SOPE = Float(-99.0)
        KSUB = Float(-99.0)
        RDMSOL = Float(-99.0)
        IFUNRN = Float(-99.0)
        SSMAX = Float(-99.0)
        SSI = Float(-99.0)
        WAV = Float(-99.0)
        NOTINF = Float(-99.0)

    class StateVariables(StatesTemplate):
        SM = Float(-99.0)
        SS = Float(-99.0)
        SSI = Float(-99.0)
        W = Float(-99.0)
        WI = Float(-99.0)
        WLOW = Float(-99.0)
        WLOWI = Float(-99.0)
        WWLOW = Float(-99.0)
        WTRAT = Float(-99.0)
        EVST = Float(-99.0)
        EVWT = Float(-99.0)
        TSR = Float(-99.0)
        RAINT = Float(-99.0)
        WDRT = Float(-99.0)
        TOTINF = Float(-99.0)
        TOTIRR = Float(-99.0)
        CTOTIRR = Float(-99.0)
        CTOTIRR_APPLIED = Float(-99.0)
        CTOTIRR_EVENTS = Int()
        PERCT = Float(-99.0)
        LOSST = Float(-99.0)
        WBALRT = Float(-99.0)
        WBALTT = Float(-99.0)
        DSOS = Int(-99)

    class RateVariables(RatesTemplate):
        EVS = Float(-99.0)
        EVW = Float(-99.0)
        WTRA = Float(-99.0)
        RIN = Float(-99.0)
        RIRR = Float(-99.0)
        RIRR_APPLIED = Float(-99.0)
        PERC = Float(-99.0)
        LOSS = Float(-99.0)
        DW = Float(-99.0)
        DWLOW = Float(-99.0)
        DTSR = Float(-99.0)
        DSS = Float(-99.0)
        DRAINT = Float(-99.0)

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self._SMLIM_par = parvalues.tensor("SMLIM")
        ctx = kiosk.ctx
        self._NINFTB = BatchAfgen.from_tables(
            [[0.0, 0.0, 0.5, 0.0, 1.5, 1.0]] * ctx.n, dtype=ctx.dtype, device=ctx.device
        )
        vals = self._init_states(day)
        for k in self._hidden:
            setattr(self, k, self._as_tensor(vals.pop(k)))
        self.states = self.StateVariables(kiosk, publish=["SM", "DSOS"], **vals)
        self.rates = self.RateVariables(kiosk, publish=["EVS", "DTSR"])
        self._connect_signal(self._on_CROP_START, signals.crop_start)
        self._connect_signal(self._on_CROP_FINISH, signals.crop_finish)
        self._connect_signal(self._on_IRRIGATE, signals.irrigate)

    def _init_states(self, day):
        """Initial states and hidden state (also used for per-environment resets)."""
        p = self.params
        SMLIM = limit(p.SMW, p.SM0, self._SMLIM_par)

        RD = self._as_tensor(10.0)
        RDM = tmax(RD, p.RDMSOL)

        SS = p.SSI
        SM = limit(p.SMW, SMLIM, (p.SMW + p.WAV / RD))
        W = SM * RD
        WI = W
        WLOW = limit(0.0, p.SM0 * (RDM - RD), (p.WAV + RDM * p.SMW - W))
        WLOWI = WLOW
        WWLOW = W + WLOW
        return {
            "SM": SM,
            "SS": SS,
            "SSI": p.SSI,
            "W": W,
            "WI": WI,
            "WLOW": WLOW,
            "WLOWI": WLOWI,
            "WWLOW": WWLOW,
            "WTRAT": 0.0,
            "EVST": 0.0,
            "EVWT": 0.0,
            "TSR": 0.0,
            "RAINT": 0.0,
            "WDRT": 0.0,
            "TOTINF": 0.0,
            "TOTIRR": 0.0,
            "CTOTIRR": 0.0,
            "CTOTIRR_APPLIED": 0.0,
            "CTOTIRR_EVENTS": 0,
            "DSOS": 0,
            "PERCT": 0.0,
            "LOSST": 0.0,
            "WBALRT": -999.0,
            "WBALTT": -999.0,
            "DEFAULT_RD": RD,
            "RDold": RD,
            "RDM": RDM,
            "DSLR": where(SM >= (p.SMW + 0.5 * (p.SMFCF - p.SMW)), 1.0, 5.0),
            "RINold": 0.0,
            "in_crop_cycle": False,
            "rooted_layer_needs_reset": False,
            "_RIRR": 0.0,
            "_RIRR_APPLIED": 0.0,
        }

    @prepare_rates
    def calc_rates(self, day, drv):
        s = self.states
        p = self.params
        r = self.rates
        k = self.kiosk
        ctx = self.ctx

        # Apply irrigation
        r.RIRR = self._RIRR
        r.RIRR_APPLIED = self._RIRR_APPLIED
        self._RIRR = self._as_tensor(0.0)
        self._RIRR_APPLIED = self._as_tensor(0.0)

        # Transpiration and maximum soil and surfacewater evaporation rates
        tra = ctx.masks["crop_growing"]
        r.WTRA = where(tra, k.TRA, 0.0)
        EVWMX = where(tra, k.EVWMX, drv.E0)
        EVSMX = where(tra, k.EVSMX, drv.ES0)

        # actual evaporation rates
        ss_wet = s.SS > 1.0
        rin_wet = self.RINold >= 1
        EVSMXT = EVSMX * (safe_sqrt(self.DSLR + 1) - safe_sqrt(self.DSLR))
        r.EVW = where(ss_wet, EVWMX, 0.0)
        r.EVS = where(ss_wet, 0.0, where(rin_wet, EVSMX, tmin(EVSMX, EVSMXT + self.RINold)))
        self.DSLR = where(ss_wet, self.DSLR, where(rin_wet, 1.0, self.DSLR + 1))

        # Preliminary infiltration rate
        RINPRE = where(p.IFUNRN == 0, (1.0 - p.NOTINF) * drv.RAIN, (1.0 - p.NOTINF * self._NINFTB(drv.RAIN)) * drv.RAIN)

        # Second stage preliminary infiltration rate
        RINPRE = RINPRE + r.RIRR + s.SS
        AVAIL = RINPRE - r.EVW
        RINPRE = where(s.SS > 0.1, tmin(p.SOPE, AVAIL), RINPRE)

        # maximum percolation and loss rates
        RD = self._determine_rooting_depth()
        WE = p.SMFCF * RD
        PERC1 = limit(0.0, p.SOPE, (s.W - WE) - r.WTRA - r.EVS)

        WELOW = p.SMFCF * (self.RDM - RD)
        r.LOSS = limit(0.0, p.KSUB, (s.WLOW - WELOW + PERC1))

        PERC2 = ((self.RDM - RD) * p.SM0 - s.WLOW) + r.LOSS
        r.PERC = tmin(PERC1, PERC2)

        # adjustment of infiltration rate
        r.RIN = tmin(RINPRE, (p.SM0 - s.SM) * RD + r.WTRA + r.EVS + r.PERC)
        self.RINold = r.RIN

        # rates of change in amounts of moisture W and WLOW
        r.DW = r.RIN - r.WTRA - r.EVS - r.PERC
        r.DWLOW = r.PERC - r.LOSS

        # Check that the change in soil moisture does not lead to negative W
        Wtmp = s.W + r.DW
        neg = Wtmp < 0.0
        r.EVS = where(neg, r.EVS + Wtmp, r.EVS)
        ctx.check(r.EVS >= 0.0, "WaterbalanceFD: negative soil evaporation")
        r.DW = where(neg, -s.W, r.DW)

        # Computation of rate of change in surface storage and surface runoff
        SStmp = drv.RAIN + r.RIRR - r.EVW - r.RIN
        r.DSS = tmin(SStmp, (p.SSMAX - s.SS))
        r.DTSR = SStmp - r.DSS
        r.DRAINT = drv.RAIN

    @prepare_states
    def integrate(self, day, delt=1.0):
        s = self.states
        p = self.params
        r = self.rates

        s.WTRAT = s.WTRAT + r.WTRA * delt
        s.EVWT = s.EVWT + r.EVW * delt
        s.EVST = s.EVST + r.EVS * delt
        s.RAINT = s.RAINT + r.DRAINT * delt
        s.TOTINF = s.TOTINF + r.RIN * delt
        s.TOTIRR = s.TOTIRR + r.RIRR * delt
        s.CTOTIRR = s.CTOTIRR + r.RIRR * delt
        s.CTOTIRR_APPLIED = s.CTOTIRR_APPLIED + r.RIRR_APPLIED * delt
        s.CTOTIRR_EVENTS = where(r.RIRR > 0.0, s.CTOTIRR_EVENTS + 1, s.CTOTIRR_EVENTS)

        s.SS = s.SS + r.DSS * delt
        s.TSR = s.TSR + r.DTSR * delt

        s.W = s.W + r.DW * delt
        self.ctx.check(s.W >= 0.0, "WaterbalanceFD: negative water in root zone")

        s.PERCT = s.PERCT + r.PERC * delt
        s.LOSST = s.LOSST + r.LOSS * delt

        s.WLOW = s.WLOW + r.DWLOW * delt
        s.WWLOW = s.W + s.WLOW * delt

        RD = self._determine_rooting_depth()
        RDchange = RD - self.RDold
        self._redistribute_water(RDchange)

        s.SM = s.W / RD
        s.DSOS = where(s.SM >= (p.SM0 - p.CRAIRC), s.DSOS + 1, 0.0)
        self.RDold = RD

    def finalize(self, day, mask=None):
        s = self.states
        mask = self.ctx.true() if mask is None else mask
        WBALRT = s.TOTINF + s.WI + s.WDRT - s.EVST - s.WTRAT - s.PERCT - s.W
        WBALTT = (
            s.SSI
            + s.RAINT
            + s.TOTIRR
            + s.WI
            - s.W
            + s.WLOWI
            - s.WLOW
            - s.WTRAT
            - s.EVWT
            - s.EVST
            - s.TSR
            - s.LOSST
            - s.SS
        )
        s.WBALRT = where(mask, WBALRT, s.WBALRT)
        s.WBALTT = where(mask, WBALTT, s.WBALTT)
        self.ctx.check(~mask | (abs(s.WBALRT) <= 0.0001), "WaterbalanceFD: root zone balance")
        self.ctx.check(~mask | (abs(s.WBALTT) <= 0.0001), "WaterbalanceFD: profile balance")
        SimulationObject.finalize(self, day, mask)

    def _determine_rooting_depth(self):
        """Crop rooting depth if a crop exists, else the default depth of the upper layer."""
        return where(self.ctx.masks["crop"], self.kiosk.RD, self.DEFAULT_RD)

    def _redistribute_water(self, RDchange):
        s = self.states
        p = self.params
        grow = RDchange > 0.001
        WDR_grow = tmin(s.WLOW, s.WLOW * RDchange / where(grow, p.RDMSOL - self.RDold, 1.0))
        WDR_shrink = s.W * RDchange / self.RDold
        WDR = where(grow, WDR_grow, WDR_shrink)
        nz = abs(WDR) > 0.0
        s.WLOW = where(nz, s.WLOW - WDR, s.WLOW)
        s.W = where(nz, s.W + WDR, s.W)
        s.WDRT = where(nz, s.WDRT + WDR, s.WDRT)

    def _on_CROP_START(self, mask=None):
        mask = self.ctx.true() if mask is None else mask
        self.in_crop_cycle = self.in_crop_cycle | mask
        self.rooted_layer_needs_reset = self.rooted_layer_needs_reset | mask
        s = self.states
        s.CTOTIRR = where(mask, 0.0, s.CTOTIRR)
        s.CTOTIRR_APPLIED = where(mask, 0.0, s.CTOTIRR_APPLIED)
        s.CTOTIRR_EVENTS = where(mask, 0.0, s.CTOTIRR_EVENTS)

    def _on_CROP_FINISH(self, mask=None):
        mask = self.ctx.true() if mask is None else mask
        self.in_crop_cycle = self.in_crop_cycle & ~mask
        self.rooted_layer_needs_reset = self.rooted_layer_needs_reset | mask

    def _on_IRRIGATE(self, amount, efficiency, mask=None, total_irrigation_max=1e6):
        """Irrigation (amount [cm], efficiency [-]) for the envs in ``mask``. The amount may be a
        tensor requiring gradients (action)."""
        mask = self.ctx.true() if mask is None else mask
        remaining_irrigation_amount = tmax(0.0, total_irrigation_max - self.states.CTOTIRR_APPLIED)
        actual_amount = tmin(amount, remaining_irrigation_amount)
        self._RIRR_APPLIED = where(mask, actual_amount, self._RIRR_APPLIED)
        self._RIRR = where(mask, actual_amount * efficiency, self._RIRR)
