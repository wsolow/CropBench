#!/usr/bin/env python
# Herman Berghuijs (herman.berghuijs@wur.nl) and Allard de Wit (allard.dewit@wur.nl), April 2024

from pcse import exceptions as exc
from pcse.traitlets import Float, Int, Instance
from pcse.decorators import prepare_rates, prepare_states
from pcse.base import ParamTemplate, StatesTemplate, RatesTemplate, \
    SimulationObject
from pcse.util import AfgenTrait
from pcse.crop.wofost.n_demand_uptake import N_Demand_Uptake
# ---- batched PCSE (CropBench 2026)
from pcse.batch.traits import Float as BFloat, Int as BInt, Bool as BBool, Date as BDate, \
    Enum as BEnum, Tensor as BTensor, Object as BObject, Afgen as BAfgen
from pcse.batch.ops import limit as blimit, tmin, tmax, where, safe_div, safe_sqrt
from pcse.batch import ops as bops
import torch

class N_Crop_Dynamics(SimulationObject):
    """Implementation of overall N crop dynamics (batched)."""

    demand_uptake = Instance(SimulationObject)
    _hidden = ("NamountLVI", "NamountSTI", "NamountRTI", "NamountSOI")
    _reset_order = ["demand_uptake", "self"]

    class Parameters(ParamTemplate):
        NMAXLV_TB = BAfgen()
        NMAXST_FR = BFloat(-99.)
        NMAXRT_FR = BFloat(-99.)
        NRESIDLV = BFloat(-99.)  # residual N fraction in leaves [kg N kg-1 dry biomass]
        NRESIDST = BFloat(-99.)  # residual N fraction in stems [kg N kg-1 dry biomass]
        NRESIDRT = BFloat(-99.)  # residual N fraction in roots [kg N kg-1 dry biomass]

    class StateVariables(StatesTemplate):
        NamountLV = BFloat(-99.) # N amount in leaves [kg N ha-1]
        NamountST = BFloat(-99.) # N amount in stems [kg N ]
        NamountSO = BFloat(-99.) # N amount in storage organs [kg N ]
        NamountRT = BFloat(-99.) # N amount in roots [kg N ]
        NuptakeTotal = BFloat(-99.) # total absorbed N amount [kg N ]
        NfixTotal = BFloat(-99.) # total biological fixated N amount [kg N ]
        NlossesTotal = BFloat(-99.)

    class RateVariables(RatesTemplate):
        RNamountLV = BFloat(-99.)  # Net rates of N in different plant organs
        RNamountST = BFloat(-99.)
        RNamountRT = BFloat(-99.)
        RNdeathLV = BFloat(-99.)  # N loss rate leaves [kg ha-1 d-1]
        RNdeathST = BFloat(-99.)  # N loss rate stems  [kg ha-1 d-1]
        RNdeathRT = BFloat(-99.)  # N loss rate roots  [kg ha-1 d-1]
        RNloss = BFloat(-99.)

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self.rates = self.RateVariables(kiosk)
        self.kiosk = kiosk

        # Initialize components of the npk_crop_dynamics
        self.demand_uptake = N_Demand_Uptake(day, kiosk, parvalues)

        vals = self._init_states(day)
        for k in self._hidden:
            setattr(self, k, self._as_tensor(vals.pop(k)))
        self.states = self.StateVariables(kiosk,
                        publish=["NamountLV", "NamountST", "NamountRT", "NamountSO"], **vals)

    def _init_states(self, day):
        params = self.params
        k = self.kiosk
        NamountLV = k.WLV * params.NMAXLV_TB(k.DVS)
        NamountST = k.WST * params.NMAXLV_TB(k.DVS) * params.NMAXST_FR
        NamountRT = k.WRT * params.NMAXLV_TB(k.DVS) * params.NMAXRT_FR
        NamountSO = 0.
        return dict(NamountLV=NamountLV, NamountST=NamountST, NamountRT=NamountRT, NamountSO=NamountSO,
                    NuptakeTotal=0, NfixTotal=0., NlossesTotal=0,
                    NamountLVI=NamountLV, NamountSTI=NamountST, NamountRTI=NamountRT, NamountSOI=NamountSO)

    @prepare_rates
    def calc_rates(self, day, drv):
        rates = self.rates
        states = self.states
        k = self.kiosk

        self.demand_uptake.calc_rates(day, drv)

        # Compute loss of NPK due to death of plant material
        rates.RNdeathLV = where(k.WLV > 0., safe_div(states.NamountLV, k.WLV) * k.DRLV, 0.)
        rates.RNdeathST = where(k.WST > 0., safe_div(states.NamountST, k.WST) * k.DRST, 0.)
        rates.RNdeathRT = where(k.WRT > 0., safe_div(states.NamountRT, k.WRT) * k.DRRT, 0.)

        # N rates in leaves, stems, root and storage organs computed as
        # uptake - translocation - death.
        rates.RNamountLV = k.RNuptakeLV - k.RNtranslocationLV - rates.RNdeathLV
        rates.RNamountST = k.RNuptakeST - k.RNtranslocationST - rates.RNdeathST
        rates.RNamountRT = k.RNuptakeRT - k.RNtranslocationRT - rates.RNdeathRT
        rates.RNamountSO = k.RNuptakeSO + k.RNtranslocation   # (undeclared rate, as in scalar PCSE)
        rates.RNloss = rates.RNdeathLV + rates.RNdeathST + rates.RNdeathRT

        self._check_N_balance(day)

    @prepare_states
    def integrate(self, day, delt=1.0):
        rates = self.rates
        states = self.states
        k = self.kiosk

        # N amount in leaves, stems, root and storage organs
        states.NamountLV = states.NamountLV + rates.RNamountLV
        states.NamountST = states.NamountST + rates.RNamountST
        states.NamountRT = states.NamountRT + rates.RNamountRT
        states.NamountSO = states.NamountSO + rates.RNamountSO

        self.demand_uptake.integrate(day, delt)

        # total NPK uptake from soil
        states.NuptakeTotal = states.NuptakeTotal + k.RNuptake
        states.NfixTotal = states.NfixTotal + k.RNfixation
        states.NlossesTotal = states.NlossesTotal + rates.RNloss

    def _check_N_balance(self, day):
        s = self.states
        checksum = abs(s.NuptakeTotal + s.NfixTotal +
                       (self.NamountLVI + self.NamountSTI + self.NamountRTI + self.NamountSOI) -
                       (s.NamountLV + s.NamountST + s.NamountRT + s.NamountSO + s.NlossesTotal))
        self.ctx.check(~self._get_mask() | (abs(checksum) < 1.0), "N_Crop_Dynamics: N balance")


