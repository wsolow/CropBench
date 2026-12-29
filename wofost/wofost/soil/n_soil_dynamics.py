# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
# Batched/tensor version for CropBench (2026).
from wofost import signals
from wofost.base import ParamTemplate, RatesTemplate, SimulationObject, StatesTemplate
from wofost.batch.ops import tmax, tmin, where
from wofost.batch.traits import Afgen, Float
from wofost.decorators import prepare_rates, prepare_states


class N_PotentialProduction(SimulationObject):
    """Provides unlimited soil N for potential production simulations.

    NAVAIL just remains 100 kg/ha whatever the crop takes.
    """

    class StateVariables(StatesTemplate):
        NAVAIL = Float(-99.0)  # total mineral N from soil and fertiliser  kg N ha-1

    def initialize(self, day, kiosk, parvalues):
        self.states = self.StateVariables(kiosk, publish=["NAVAIL"], NAVAIL=100.0)

    def calc_rates(self, day, drv):
        pass

    @prepare_states
    def integrate(self, day, delt=1.0):
        self.touch()


class N_Soil_Dynamics(SimulationObject):
    """Simple soil N balance (classic N balance of WOFOST 8.1), batched.

    "RNuptake in kiosk" (scalar) == crop growing this step (``ctx.masks['crop_growing']``).
    ``_on_APPLY_N`` accepts tensor amounts (actions) and a mask.

    Optional surface N pool and runoff, ported from WOFOSTGym's NPK_Soil_Dynamics
    (pcse/pcse/soil/npk_soil_dynamics.py in Intelligent-Reliable-Autonomous-Systems/WOFOSTGym),
    on when the site parameter N_SURFACE is 1. Fertilizer then lands on the surface
    (SURFACE_N) instead of going straight into NAVAIL. Each day a fraction RNABSORPTION of it,
    at most RNSOILMAX kg/ha, moves into the soil, and a fraction RNPKRUNOFF(DTSR) washes off
    with the day's surface water runoff DTSR (cm, from the water balance); TOTN_RUNOFF counts
    it. NAVAIL is capped at NMAX; N above it is lost. With N_SURFACE 0 (default) none of this
    runs and the balance is the classic one. One change from WOFOSTGym: runoff is limited to
    the N left on the surface after absorption, so SURFACE_N cannot go negative.
    """

    _hidden = ("NSOILI",)

    class Parameters(ParamTemplate):
        NSOILBASE = Float(-99.0)  # total mineral soil N available at start of growth period [kg N/ha]
        NSOILBASE_FR = Float(-99.0)  # fraction of soil mineral N coming available per day [day-1]
        NAVAILI = Float()
        BG_N_SUPPLY = Float()

    class SurfaceParameters(ParamTemplate):  # only with N_SURFACE = 1 (WOFOSTGym)
        RNABSORPTION = Float()  # fraction of surface N moving into the soil per day [-]
        RNSOILMAX = Float()  # maximum rate of surface N into the soil [kg N/ha/day]
        NMAX = Float()  # maximum of NAVAIL [kg N/ha]
        RNPKRUNOFF = Afgen()  # fraction of surface N lost per day as a function of surface runoff [cm/day]

    class StateVariables(StatesTemplate):
        NSOIL = Float(-99.0)  # mineral N available from soil for crop    kg N ha-1
        NAVAIL = Float(-99.0)  # total mineral N from soil and fertiliser  kg N ha-1
        SURFACE_N = Float(0.0)  # fertilizer N on the surface, not yet in the soil  kg N ha-1
        TOTN_RUNOFF = Float(0.0)  # total N washed off the surface  kg N ha-1

    class RateVariables(RatesTemplate):
        RNSOIL = Float(-99.0)
        RNAVAIL = Float(-99.0)
        # Rate of fertilizer supply for N [kg/ha/day]
        FERT_N_SUPPLY = Float()
        RNSUBSOIL = Float()  # surface N moving into the soil [kg/ha/day]
        RRUNOFF_N = Float()  # surface N washed off [kg/ha/day]

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk)
        self.kiosk = kiosk

        # INITIAL STATES
        p = self.params
        self.NSOILI = p.NSOILBASE
        self.states = self.StateVariables(kiosk, publish=["NAVAIL", "SURFACE_N", "TOTN_RUNOFF"],
                                          NSOIL=p.NSOILBASE, NAVAIL=p.NAVAILI, SURFACE_N=0.0, TOTN_RUNOFF=0.0)
        self._connect_signal(self._on_APPLY_N, signals.apply_n)
        flags = set(int(v) for v in parvalues.per_env("N_SURFACE")) if "N_SURFACE" in parvalues else {0}
        if len(flags) > 1:
            raise ValueError("N_SURFACE must be the same for all environments")
        self._surface = flags == {1}
        self._sp = self.SurfaceParameters(parvalues) if self._surface else None

    @prepare_rates
    def calc_rates(self, day, drv):
        r = self.rates
        s = self.states
        p = self.params
        k = self.kiosk

        r.RNSOIL = -tmax(0.0, tmin(p.NSOILBASE_FR * self.NSOILI, s.NSOIL))

        # Check uptake rates from crop, if a crop is actually growing
        RNuptake = where(self.ctx.masks["crop_growing"], k.RNuptake, 0.0)
        if not self._surface:
            r.RNAVAIL = r.FERT_N_SUPPLY + p.BG_N_SUPPLY - RNuptake - r.RNSOIL
            return
        sp = self._sp
        DTSR = k.DTSR if "DTSR" in k else 0.0 * s.SURFACE_N
        r.RNSUBSOIL = tmin(sp.RNSOILMAX, s.SURFACE_N * sp.RNABSORPTION)
        r.RRUNOFF_N = tmin(s.SURFACE_N * sp.RNPKRUNOFF(DTSR), s.SURFACE_N - r.RNSUBSOIL)
        r.RNAVAIL = r.RNSUBSOIL + p.BG_N_SUPPLY - RNuptake - r.RNSOIL

    @prepare_states
    def integrate(self, day, delt=1.0):
        rates = self.rates
        states = self.states

        # mineral N amount in the soil
        states.NSOIL = states.NSOIL + rates.RNSOIL * delt

        # total (soil + fertilizer) N amount in soil
        states.NAVAIL = states.NAVAIL + rates.RNAVAIL * delt
        if self._surface:
            states.SURFACE_N = states.SURFACE_N + (rates.FERT_N_SUPPLY - rates.RNSUBSOIL - rates.RRUNOFF_N) * delt
            states.TOTN_RUNOFF = states.TOTN_RUNOFF + rates.RRUNOFF_N * delt
            states.NAVAIL = tmin(states.NAVAIL, self._sp.NMAX)

    def _on_APPLY_N(self, N_amount=None, N_recovery=None, mask=None):
        mask = self.ctx.true() if mask is None else mask
        r = self.rates
        r.FERT_N_SUPPLY = where(mask, N_amount * N_recovery, r.FERT_N_SUPPLY)
