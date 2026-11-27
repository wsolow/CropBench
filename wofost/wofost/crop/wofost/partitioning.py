# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
from collections import namedtuple

from wofost.base import ParamTemplate, SimulationObject, StatesTemplate
from wofost.batch.ops import tmax, tmin
from wofost.batch.traits import Afgen as BAfgen
from wofost.batch.traits import Float as BFloat
from wofost.batch.traits import Object as BObject
from wofost.decorators import prepare_states


# Template for namedtuple containing partitioning factors
class PartioningFactors(namedtuple("partitioning_factors", "FR FL FS FO")):
    pass


class DVS_Partitioning_N(SimulationObject):
    """Partitioning of assimilates to roots, stems, leaves and storage organs as a function of
    development stage, with a modifier for water stress on root partitioning (batched)."""

    class Parameters(ParamTemplate):
        FRTB = BAfgen()
        FLTB = BAfgen()
        FSTB = BAfgen()
        FOTB = BAfgen()

    class StateVariables(StatesTemplate):
        FR = BFloat(-99.0)
        FL = BFloat(-99.0)
        FS = BFloat(-99.0)
        FO = BFloat(-99.0)
        PF = BObject()

    def initialize(self, day, kiosk, parameters):
        self.params = self.Parameters(parameters)
        self.states = self.StateVariables(kiosk, publish=["FR", "FL", "FS", "FO"], **self._init_states(day))
        self._check_partitioning()

    def _init_states(self, day):
        k = self.kiosk
        FR = self.params.FRTB(k.DVS)
        FL = self.params.FLTB(k.DVS)
        FS = self.params.FSTB(k.DVS)
        FO = self.params.FOTB(k.DVS)
        return {"FR": FR, "FL": FL, "FS": FS, "FO": FO, "PF": PartioningFactors(FR, FL, FS, FO)}

    def _check_partitioning(self):
        s = self.states
        checksum = s.FR + (s.FL + s.FS + s.FO) * (1.0 - s.FR) - 1.0
        self.ctx.check(~self._get_mask() | (abs(checksum) < 0.0001), "Partitioning checksum")

    @prepare_states
    def integrate(self, day, delt=1.0):
        p = self.params
        s = self.states
        k = self.kiosk

        # Partitioning factors with water stress modifier on root partitioning
        FRTMOD = tmax(1.0, 1.0 / (k.RFTRA + 0.5))
        s.FR = tmin(0.6, p.FRTB(k.DVS) * FRTMOD)
        s.FL = p.FLTB(k.DVS)
        s.FS = p.FSTB(k.DVS)
        s.FO = p.FOTB(k.DVS)
        self._check_partitioning()

    def calc_rates(self, day, drv):
        """Return the partitioning factors (from the current, masked states)."""
        s = self.states
        s.PF = PartioningFactors(s.FR, s.FL, s.FS, s.FO)
        return s.PF

    def reset(self, day, mask):
        self._reset_self(day, mask)
        s = self.states
        s.PF = PartioningFactors(s.FR, s.FL, s.FS, s.FO)
