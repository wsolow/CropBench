# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
from collections import namedtuple

from wofost.base import ParamTemplate, RatesTemplate, SimulationObject, StatesTemplate
from wofost.batch.ops import safe_div, tmax, tmin, where
from wofost.batch.traits import Afgen as BAfgen
from wofost.batch.traits import Float as BFloat
from wofost.decorators import prepare_rates, prepare_states

MaxNutrientConcentrations = namedtuple("MaxNutrientConcentrations", ["NMAXLV", "NMAXST", "NMAXRT", "NMAXSO"])


class N_Demand_Uptake(SimulationObject):
    """Calculates the crop N demand and its uptake from the soil (batched).

    Note: as in scalar WOFOST the translocatable amounts are computed into attributes named
    ``NTranslocatable*`` (capital T) while the declared states ``Ntranslocatable*`` stay 0.
    """

    class Parameters(ParamTemplate):
        NMAXLV_TB = BAfgen()  # maximum N concentration in leaves as function of dvs
        DVS_N_TRANSL = BFloat(-99.0)
        NMAXRT_FR = BFloat(-99.0)  # maximum N concentration in roots as fraction of maximum N concentration in leaves
        NMAXST_FR = BFloat(-99.0)  # maximum N concentration in stems as fraction of maximum N concentration in leaves
        NMAXSO = BFloat(-99.0)  # maximum P concentration in storage organs [kg N kg-1 dry biomass]
        TCNT = BFloat(-99.0)  # time coefficient for N translocation to storage organs [days]
        NFIX_FR = BFloat(-99.0)  # fraction of crop nitrogen uptake by biological fixation
        RNUPTAKEMAX = BFloat()  # Maximum N uptake rate
        NRESIDLV = BFloat(-99.0)  # residual N fraction in leaves [kg N kg-1 dry biomass]
        NRESIDST = BFloat(-99.0)  # residual N fraction in stems [kg N kg-1 dry biomass]
        NRESIDRT = BFloat(-99.0)  # residual N fraction in roots [kg N kg-1 dry biomass]

    class RateVariables(RatesTemplate):
        RNtranslocationLV = BFloat(-99.0)  # N translocation rate from leaves [kg ha-1 d-1]
        RNtranslocationST = BFloat(-99.0)  # N translocation rate from stems [kg ha-1 d-1]
        RNtranslocationRT = BFloat(-99.0)  # N translocation rate from roots [kg ha-1 d-1]
        RNtranslocation = BFloat(-99.0)  # N translocation rate to storage organs [kg ha-1 d-1]
        RNuptakeLV = BFloat(-99.0)  # N uptake rates in organs [kg ha-1 d -1]
        RNuptakeST = BFloat(-99.0)
        RNuptakeRT = BFloat(-99.0)
        RNuptakeSO = BFloat(-99.0)
        RNuptake = BFloat(-99.0)  # Total N uptake rates [kg ha-1 d -1]
        RNfixation = BFloat(-99.0)  # Total N fixated
        NdemandLV = BFloat(-99.0)  # N demand in organs [kg ha-1]
        NdemandST = BFloat(-99.0)
        NdemandRT = BFloat(-99.0)
        NdemandSO = BFloat(-99.0)
        Ndemand = BFloat()  # Total N/P/K demand of the crop

    class StateVariables(StatesTemplate):
        NtranslocatableLV = BFloat(-99.0)  # translocatable N amount in leaves [kg N ha-1]
        NtranslocatableST = BFloat(-99.0)  # translocatable N amount in stems [kg N ha-1]
        NtranslocatableRT = BFloat(-99.0)  # translocatable N amount in roots [kg N ha-1]
        Ntranslocatable = BFloat(-99.0)

    def initialize(self, day, kiosk, parvalues):
        self.params = self.Parameters(parvalues)
        self.kiosk = kiosk
        self.rates = self.RateVariables(
            kiosk,
            publish=[
                "RNtranslocationLV",
                "RNtranslocationST",
                "RNtranslocationRT",
                "RNtranslocation",
                "RNuptakeLV",
                "RNuptakeST",
                "RNuptakeRT",
                "RNuptakeSO",
                "RNuptake",
                "RNfixation",
            ],
        )
        self.states = self.StateVariables(kiosk, publish=["Ntranslocatable"], **self._init_states(day))

    def _init_states(self, day):
        return {"NtranslocatableLV": 0.0, "NtranslocatableST": 0.0, "NtranslocatableRT": 0.0, "Ntranslocatable": 0.0}

    @prepare_rates
    def calc_rates(self, day, drv):
        r = self.rates
        p = self.params
        k = self.kiosk
        s = self.states

        delt = 1.0
        mc = self._compute_N_max_concentrations()

        # No nutrients are absorbed when severe water shortage occurs i.e. RFTRA <= 0.01
        NutrientLIMIT = where(k.RFTRA > 0.01, 1.0, 0.0)

        # N demand [kg ha-1]
        r.NdemandLV = tmax(mc.NMAXLV * k.WLV - k.NamountLV, 0.0) + tmax(k.GRLV * mc.NMAXLV, 0) * delt
        r.NdemandST = tmax(mc.NMAXST * k.WST - k.NamountST, 0.0) + tmax(k.GRST * mc.NMAXST, 0) * delt
        r.NdemandRT = tmax(mc.NMAXRT * k.WRT - k.NamountRT, 0.0) + tmax(k.GRRT * mc.NMAXRT, 0) * delt
        r.NdemandSO = tmax(mc.NMAXSO * k.WSO - k.NamountSO, 0.0) + tmax(k.GRSO * mc.NMAXSO, 0) * delt

        r.Ndemand = r.NdemandLV + r.NdemandST + r.NdemandRT + r.NdemandSO

        # biological nitrogen fixation
        r.RNfixation = tmax(0.0, p.NFIX_FR * r.Ndemand) * NutrientLIMIT

        # Calculate translocatable N
        trans = k.DVS >= p.DVS_N_TRANSL
        NTrLV = where(trans, tmax(0.0, k.NamountLV - k.WLV * p.NRESIDLV), 0.0)
        NTrRT = where(trans, tmax(0.0, k.NamountRT - k.WRT * p.NRESIDRT), 0.0)
        NTrST = where(trans, tmax(0.0, k.NamountST - k.WST * p.NRESIDST), 0.0)
        NTr = where(trans, NTrLV + NTrRT + NTrST, 0.0)
        s.NTranslocatableLV, s.NTranslocatableRT, s.NTranslocatableST, s.NTranslocatable = (
            NTrLV,
            NTrRT,
            NTrST,
            NTr,
        )  # undeclared attributes, as in scalar WOFOST

        # total N translocation rate to storage organs
        r.RNtranslocation = tmin(r.NdemandSO / delt, NTr / p.TCNT)

        zero = NTr == 0
        r.RNtranslocationLV = where(zero, 0.0, r.RNtranslocation * safe_div(NTrLV, NTr))
        r.RNtranslocationRT = where(zero, 0.0, r.RNtranslocation * safe_div(NTrRT, NTr))
        r.RNtranslocationST = where(zero, 0.0, r.RNtranslocation * safe_div(NTrST, NTr))

        # NPK uptake rate from soil
        r.RNuptake = tmax(0.0, tmin(r.Ndemand - r.RNfixation, k.NAVAIL, p.RNUPTAKEMAX)) * NutrientLIMIT

        nd0 = r.Ndemand == 0
        Nd = where(nd0, 1.0, r.Ndemand)
        upfix = r.RNuptake + r.RNfixation
        r.RNuptakeLV = where(
            nd0,
            0.0,
            tmax(
                0.0,
                tmin(r.NdemandLV / delt + r.RNtranslocationLV, upfix * (r.NdemandLV / delt + r.RNtranslocationLV) / Nd),
            ),
        )
        r.RNuptakeRT = where(
            nd0,
            0.0,
            tmax(
                0.0,
                tmin(r.NdemandRT / delt + r.RNtranslocationRT, upfix * (r.NdemandRT / delt + r.RNtranslocationRT) / Nd),
            ),
        )
        r.RNuptakeST = where(
            nd0,
            0.0,
            tmax(
                0.0,
                tmin(r.NdemandST / delt + r.RNtranslocationST, upfix * (r.NdemandST / delt + r.RNtranslocationST) / Nd),
            ),
        )
        r.RNuptakeSO = where(
            nd0,
            0.0,
            tmax(
                0.0, tmin(r.NdemandSO / delt - r.RNtranslocation, upfix * (r.NdemandSO / delt - r.RNtranslocation) / Nd)
            ),
        )

    @prepare_states
    def integrate(self, day, delt=1.0):
        pass

    def _compute_N_max_concentrations(self):
        p = self.params
        k = self.kiosk
        NMAXLV = p.NMAXLV_TB(k.DVS)
        return MaxNutrientConcentrations(
            NMAXLV=NMAXLV, NMAXST=(p.NMAXST_FR * NMAXLV), NMAXRT=p.NMAXRT_FR * NMAXLV, NMAXSO=p.NMAXSO
        )
