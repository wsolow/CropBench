# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
# Batched/tensor version for CropBench (2026).
import torch
from wofost import signals
from wofost.base import ParamTemplate, RatesTemplate, SimulationObject, StatesTemplate
from wofost.batch.ops import limit, safe_div, where
from wofost.batch.traits import Afgen as AfgenTrait
from wofost.batch.traits import Bool, Date, Enum, Float
from wofost.decorators import prepare_rates, prepare_states
from wofost.traitlets import Instance

"""Phenological development (DVS) including vernalisation, batched.

Stages are integer codes: 0 emerging, 1 vegetative, 2 reproductive, 3 mature.
"""


STAGES = ["emerging", "vegetative", "reproductive", "mature"]


EMERGING, VEGETATIVE, REPRODUCTIVE, MATURE = range(4)


def _day_ord(ctx, day):
    """Per-environment date ordinals of ``day`` (a BatchDate; a datetime.date is broadcast)."""
    if hasattr(day, "ord"):
        return day.ord
    return torch.full((ctx.n,), day.toordinal(), dtype=torch.int64, device=ctx.device)


class Vernalisation(SimulationObject):
    """Vernalisation (batched). Only active in the vegetative stage of crops with IDSL >= 2
    (mask key 'vernalisation', set by DVS_Phenology)."""

    _hidden = ("_force_vernalisation",)

    class Parameters(ParamTemplate):
        VERNSAT = Float(-99.0)  # Saturated vernalisation requirements
        VERNBASE = Float(-99.0)  # Base vernalisation requirements
        VERNRTB = AfgenTrait()  # Vernalisation temperature response
        VERNDVS = Float(-99.0)  # Critical DVS for vernalisation fulfillment

    class RateVariables(RatesTemplate):
        VERNR = Float(-99.0)  # Rate of vernalisation
        VERNFAC = Float(-99.0)  # Red. factor for phenol. devel.

    class StateVariables(StatesTemplate):
        VERN = Float(-99.0)  # Vernalisation state
        DOV = Date()  # Day when vernalisation requirements are fulfilled
        ISVERNALISED = Bool()  # True when VERNSAT is reached and

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk, publish=["VERNFAC"])
        self.kiosk = kiosk
        vals = self._init_states(day)
        self._force_vernalisation = self._as_tensor(vals.pop("_force_vernalisation"))
        self.states = self.StateVariables(kiosk, publish=["ISVERNALISED"], **vals)

    def _init_states(self, day):
        return {"VERN": 0.0, "DOV": None, "ISVERNALISED": False, "_force_vernalisation": False}

    @prepare_rates
    def calc_rates(self, day, drv):
        rates = self.rates
        states = self.states
        params = self.params

        DVS = self.kiosk["DVS"]
        notv = ~states.ISVERNALISED
        below = DVS < params.VERNDVS
        act = notv & below
        rates.VERNR = where(act, params.VERNRTB(drv.TEMP), 0.0)
        r = (states.VERN - params.VERNBASE) / (params.VERNSAT - params.VERNBASE)
        rates.VERNFAC = where(act, limit(0.0, 1.0, r), 1.0)
        self._force_vernalisation = self._force_vernalisation | (notv & ~below)

    @prepare_states
    def integrate(self, day, delt=1.0):
        states = self.states
        rates = self.rates
        params = self.params

        states.VERN = states.VERN + rates.VERNR
        reached = states.VERN >= params.VERNSAT
        states.DOV = torch.where(reached & (states.DOV < 0), _day_ord(self.ctx, day), states.DOV)
        states.ISVERNALISED = reached | self._force_vernalisation


class DVS_Phenology(SimulationObject):
    """Implements the algorithms for phenologic development in WOFOST (batched)."""

    vernalisation = Instance(Vernalisation)

    class Parameters(ParamTemplate):
        TSUMEM = Float(-99.0)  # Temp. sum for emergence
        TBASEM = Float(-99.0)  # Base temp. for emergence
        TEFFMX = Float(-99.0)  # Max eff temperature for emergence
        TSUM1 = Float(-99.0)  # Temperature sum emergence to anthesis
        TSUM2 = Float(-99.0)  # Temperature sum anthesis to maturity
        IDSL = Float(-99.0)  # Switch for photoperiod (1) and vernalisation (2)
        DLO = Float(-99.0)  # Optimal day length for phenol. development
        DLC = Float(-99.0)  # Critical day length for phenol. development
        DVSI = Float(-99.0)  # Initial development stage
        DVSEND = Float(-99.0)  # Final development stage
        DTSMTB = AfgenTrait()  # Temperature response function for phenol. development
        CROP_START_TYPE = Enum(signals.CROP_START_TYPES)
        CROP_END_TYPE = Enum(signals.CROP_END_TYPES)

    class RateVariables(RatesTemplate):
        DTSUME = Float(-99.0)  # increase in temperature sum for emergence
        DTSUM = Float(-99.0)  # increase in temperature sum
        DVR = Float(-99.0)  # development rate

    class StateVariables(StatesTemplate):
        DVS = Float(-99.0)  # Development stage
        TSUM = Float(-99.0)  # Temperature sum state
        TSUME = Float(-99.0)  # Temperature sum for emergence state
        DOS = Date()  # Day of sowing
        DOE = Date()  # Day of emergence
        DOA = Date()  # Day of anthesis
        DOM = Date()  # Day of maturity
        DOH = Date()  # Day of harvest
        STAGE = Enum(STAGES)

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk)
        self.kiosk = kiosk

        self._connect_signal(self._on_CROP_FINISH, signal=signals.crop_finish)

        self.states = self.StateVariables(kiosk, publish="DVS", **self._init_states(day))

        # initialize vernalisation for crops that need it (IDSL >= 2 in any environment)
        if bool((self.params.IDSL >= 2).any()):
            self.vernalisation = Vernalisation(day, kiosk, parvalues)
            self.vernalisation._mask_key = "vernalisation"
        self._vern_mask()

    def _init_states(self, day):
        p = self.params
        ctx = self.ctx
        emerg = p.CROP_START_TYPE == signals.CROP_START_TYPES.index("emergence")
        dord = _day_ord(ctx, day)
        none = torch.full_like(dord, -1)
        STAGE = torch.where(emerg, torch.full_like(dord, VEGETATIVE), torch.full_like(dord, EMERGING))
        DOE = torch.where(emerg, dord, none)
        DOS = torch.where(emerg, none, dord)
        DVS = where(emerg, p.DVSI, -0.1)
        return {
            "TSUM": 0.0,
            "TSUME": 0.0,
            "DVS": DVS,
            "DOS": DOS,
            "DOE": DOE,
            "DOA": None,
            "DOM": None,
            "DOH": None,
            "STAGE": STAGE,
        }

    def _vern_mask(self):
        """Envs in which the vernalisation sub-model runs this phase."""
        m = self.ctx.masks["crop"] & (self.params.IDSL >= 2) & (self.states.STAGE == VEGETATIVE)
        self.ctx.masks["vernalisation"] = m
        return m

    @prepare_rates
    def calc_rates(self, day, drv):
        p = self.params
        r = self.rates
        s = self.states

        # Day length sensitivity
        DAYLP = drv.DAYLP  # photoperiodic daylength, precomputed with the weather
        DVRED = where(p.IDSL >= 1, limit(0.0, 1.0, safe_div(DAYLP - p.DLC, p.DLO - p.DLC)), 1.0)

        # Vernalisation
        VERNFAC = 1.0
        if self.vernalisation is not None:
            vmask = self._vern_mask()
            self.vernalisation.calc_rates(day, drv)
            VERNFAC = where(vmask, self.kiosk["VERNFAC"], 1.0)

        em = s.STAGE == EMERGING
        veg = s.STAGE == VEGETATIVE
        rep = s.STAGE == REPRODUCTIVE
        DTSUME_em = limit(0.0, (p.TEFFMX - p.TBASEM), (drv.TEMP - p.TBASEM))
        DTSMT = p.DTSMTB(drv.TEMP)
        r.DTSUME = where(em, DTSUME_em, 0.0)
        r.DTSUM = where(veg, DTSMT * VERNFAC * DVRED, where(rep, DTSMT, 0.0))
        r.DVR = where(em, 0.1 * DTSUME_em / p.TSUMEM, where(veg, r.DTSUM / p.TSUM1, where(rep, r.DTSUM / p.TSUM2, 0.0)))

    @prepare_states
    def integrate(self, day, delt=1.0):
        p = self.params
        r = self.rates
        s = self.states
        ctx = self.ctx

        stage = s.STAGE
        if self.vernalisation is not None:
            self._vern_mask()
            self.vernalisation.integrate(day, delt)

        s.TSUME = s.TSUME + r.DTSUME
        s.DVS = s.DVS + r.DVR
        s.TSUM = s.TSUM + r.DTSUM

        active = self._get_mask()
        em = (stage == EMERGING) & (s.DVS >= 0.0)
        veg = (stage == VEGETATIVE) & (s.DVS >= 1.0)
        rep = (stage == REPRODUCTIVE) & (s.DVS >= p.DVSEND)

        dord = _day_ord(ctx, day)
        s.DOE = torch.where(em, dord, s.DOE)
        s.DOA = torch.where(veg, dord, s.DOA)
        s.DOM = torch.where(rep, dord, s.DOM)
        s.DVS = where(em, 0.0, where(veg, 1.0, where(rep, p.DVSEND, s.DVS)))
        s.STAGE = torch.where(
            em,
            torch.full_like(stage, VEGETATIVE),
            torch.where(
                veg, torch.full_like(stage, REPRODUCTIVE), torch.where(rep, torch.full_like(stage, MATURE), stage)
            ),
        )

        endtype_ok = (p.CROP_END_TYPE == signals.CROP_END_TYPES.index("maturity")) | (
            p.CROP_END_TYPE == signals.CROP_END_TYPES.index("earliest")
        )
        fin = rep & endtype_ok & active
        # always sent (masked): no device sync
        ftype = torch.full((ctx.n,), signals.FINISH_TYPES.index("maturity"), dtype=torch.int64, device=ctx.device)
        self._send_signal(signal=signals.crop_finish, day=day, mask=fin, finish_type=ftype, crop_delete=True)

    def _on_CROP_FINISH(self, day, mask=None, finish_type=None):
        """Day of harvest (DOH) for envs finished by harvest/earliest."""
        if mask is None or finish_type is None:
            return
        harvest = (finish_type == signals.FINISH_TYPES.index("harvest")) | (
            finish_type == signals.FINISH_TYPES.index("earliest")
        )
        m = mask & harvest
        self.states.DOH = torch.where(m, _day_ord(self.ctx, day), self.states.DOH)

    def reset(self, day, mask):
        self._reset_self(day, mask)
        if self.vernalisation is not None:
            self.vernalisation.reset(day, mask)
