# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Herman Berghuijs (herman.berghuijs@wur.nl) and Allard de Wit (allard.dewit@wur.nl), January 2024

import datetime

from ..traitlets import Float, Instance, Unicode
import torch
from ..batch.traits import Float as BFloat, Date as BDate, Enum as BEnum
from ..batch.ops import tmin, tmax, where
from pcse.crop.wofost.phenology import EMERGING
from ..decorators import prepare_rates, prepare_states
from ..base import ParamTemplate, StatesTemplate, RatesTemplate, \
     SimulationObject
from .. import signals
from .. import exceptions as exc
from pcse.crop.wofost.phenology import DVS_Phenology as Phenology
from pcse.crop.wofost.respiration import WOFOST_Maintenance_Respiration as MaintenanceRespiration
from pcse.crop.wofost.stem_dynamics import WOFOST_Stem_Dynamics as Stem_Dynamics
from pcse.crop.wofost.root_dynamics import WOFOST_Root_Dynamics as Root_Dynamics
from pcse.crop.wofost.leaf_dynamics import WOFOST_Leaf_Dynamics_N as Leaf_Dynamics
from pcse.crop.wofost.storage_organ_dynamics import WOFOST_Storage_Organ_Dynamics as \
    Storage_Organ_Dynamics
from pcse.crop.wofost.assimilation import WOFOST81_Assimilation as Assimilation
from pcse.crop.wofost.partitioning import DVS_Partitioning_N as Partitioning
from pcse.crop.wofost.evapotranspiration import EvapotranspirationWrapper as Evapotranspiration
from pcse.crop.wofost.n_dynamics import N_Crop_Dynamics as N_crop
from pcse.crop.wofost.n_stress import N_Stress as N_Stress

class Wofost81(SimulationObject):
    """Top level object organizing the different components of the WOFOST crop
    simulation. EvapotranspirationCO2Layered is used as the Evapotranspiration
    to allow simulations with the layered soil water balance watfgdw.    
            
    The CropSimulation object organizes the different processes of the crop
    simulation. Moreover, it contains the parameters, rate and state variables
    which are relevant at the level of the entire crop. The processes that are
    implemented as embedded simulation objects consist of:
    
        1. Phenology (self.pheno)
        2. Partitioning (self.part)
        3. Assimilation (self.assim)
        4. Maintenance respiration (self.mres)
        5. Evapotranspiration (self.evtra)
        6. Leaf dynamics (self.lv_dynamics)
        7. Stem dynamics (self.st_dynamics)
        8. Root dynamics (self.ro_dynamics)
        9. Storage organ dynamics (self.so_dynamics)
        10. N crop dynamics (self.n_crop_dynamics)
        11. N stress (self.n_stress)

    **Simulation parameters:**
    
    ======== =============================================== =======  ==========
     Name     Description                                     Type     Unit
    ======== =============================================== =======  ==========
    CVL      Conversion factor for assimilates to leaves       SCr     -
    CVO      Conversion factor for assimilates to storage      SCr     -
             organs.
    CVR      Conversion factor for assimilates to roots        SCr     -
    CVS      Conversion factor for assimilates to stems        SCr     -
    ======== =============================================== =======  ==========
    
    
    **State variables:**

    ============  ================================================= ==== ===============
     Name          Description                                      Pbl      Unit
    ============  ================================================= ==== ===============
    TAGP          Total above-ground Production                      N    |kg ha-1|
    GASST         Total gross assimilation                           N    |kg CH2O ha-1|
    MREST         Total gross maintenance respiration                N    |kg CH2O ha-1|
    CTRAT         Total crop transpiration accumulated over the
                  crop cycle                                         N    cm
    CEVST         Total soil evaporation accumulated over the
                  crop cycle                                         N    cm
    HI            Harvest Index (only calculated during              N    -
                  `finalize()`)
    DOF           Date representing the day of finish of the crop    N    -
                  simulation.
    FINISH_TYPE   String representing the reason for finishing the   N    -
                  simulation: maturity, harvest, leave death, etc.
    REALLOC_<o>   Reallocation rate of organ o                      
    ============  ================================================= ==== ===============

 
     **Rate variables:**

    ======================= ================================================= ==== =============
     Name                    Description                                      Pbl      Unit
    =======================  ================================================ ==== =============
    GASS                    Assimilation rate corrected for water stress       N  |kg CH2O ha-1 d-1|
    PGASS                   Potential assimilation rate                        N  |kg CH2O ha-1 d-1|
    MRES                    Actual maintenance respiration rate, taking into
                            account that MRES <= GASS.                         N  |kg CH2O ha-1 d-1|
    PMRES                   Potential maintenance respiration rate             N  |kg CH2O ha-1 d-1|
    REALLOC_DVS             Development stage at which reallocation starts     N  -
    REALLOC_<o>_FRACTION    Fraction of dry matter of organ o that becomes
                            available at development stage REALLOC_DVS         Y  |kg DM kg-1 DM|
    REALLOC_<o>_RATE:       Relative rate of reallocation from organ o.        N  |d-1|
    REALLOC_EFFICIENCY:     Efficiency of reallocation                         N  |kg DM kg-1 DM|
    ASRC                    Net available assimilates (GASS - MRES)            N  |kg CH2O ha-1 d-1|
    DMI                     Total dry matter increase, calculated as ASRC
                            times a weighted conversion efficieny.             Y  |kg ha-1 d-1|
    ADMI                    Aboveground dry matter increase                    Y  |kg ha-1 d-1|
    =======================  ================================================ ==== =============

    """
   
    _hidden = ("_WLV_REALLOC", "_WST_REALLOC", "_REALLOC_SET")
    _reset_order = ["pheno", "part", "assim", "mres", "evtra", "ro_dynamics", "st_dynamics",
                    "so_dynamics", "lv_dynamics", "n_crop_dynamics", "n_stress", "self"]

    # sub-model components for crop simulation
    pheno = Instance(SimulationObject)
    part  = Instance(SimulationObject)
    assim = Instance(SimulationObject)
    mres  = Instance(SimulationObject)
    evtra = Instance(SimulationObject)
    lv_dynamics = Instance(SimulationObject)
    st_dynamics = Instance(SimulationObject)
    ro_dynamics = Instance(SimulationObject)
    so_dynamics = Instance(SimulationObject)
    n_crop_dynamics = Instance(SimulationObject)
    n_stress = Instance(SimulationObject)

    # Parameters, rates and states which are relevant at the main crop
    # simulation level
    class Parameters(ParamTemplate):
        CVL = BFloat(-99.)
        CVO = BFloat(-99.)
        CVR = BFloat(-99.)
        CVS = BFloat(-99.)
        REALLOC_DVS = BFloat(2.0)
        REALLOC_STEM_FRACTION = BFloat(0.)
        REALLOC_LEAF_FRACTION = BFloat(0.)
        REALLOC_STEM_RATE = BFloat(0.)
        REALLOC_LEAF_RATE = BFloat(0.)
        REALLOC_EFFICIENCY = BFloat(0.)

    class StateVariables(StatesTemplate):
        TAGP  = BFloat(-99.)
        GASST = BFloat(-99.)
        MREST = BFloat(-99.)
        CEVST = BFloat(-99.)
        CTRAT = BFloat(-99.) # Crop total transpiration
        HI    = BFloat(-99.)
        DOF = BDate()
        FINISH_TYPE = BEnum(signals.FINISH_TYPES)
        LV_REALLOCATED = BFloat(0.)
        ST_REALLOCATED = BFloat(0.)

    class RateVariables(RatesTemplate):
        GASS  = BFloat(-99.)
        MRES  = BFloat(-99.)
        ASRC  = BFloat(-99.)
        DMI   = BFloat(-99.)
        ADMI  = BFloat(-99.)
        REALLOC_LV = BFloat(0.)
        REALLOC_ST = BFloat(0.)
        REALLOC_SO = BFloat(0.)
        RLV_REALLOCATED = BFloat(0.)
        RST_REALLOCATED = BFloat(0.)

    def initialize(self, day, kiosk, parvalues):
        """
        :param day: start date of the simulation
        :param kiosk: variable kiosk of this PCSE  instance
        :param parvalues: `BatchParameterProvider` object providing parameters as tensors
        """
        self.params = self.Parameters(parvalues)
        self.rates  = self.RateVariables(kiosk, publish=["DMI","ADMI", "REALLOC_LV", "REALLOC_ST", "REALLOC_SO"])
        self.kiosk = kiosk
        self._TDWI = parvalues.tensor("TDWI")

        # Initialize components of the crop
        self.pheno = Phenology(day, kiosk, parvalues)
        self.part  = Partitioning(day, kiosk, parvalues)
        self.assim = Assimilation(day, kiosk, parvalues)
        self.mres  = MaintenanceRespiration(day, kiosk, parvalues)
        self.evtra = Evapotranspiration(day, kiosk, parvalues)
        self.ro_dynamics = Root_Dynamics(day, kiosk, parvalues)
        self.st_dynamics = Stem_Dynamics(day, kiosk, parvalues)
        self.so_dynamics = Storage_Organ_Dynamics(day, kiosk, parvalues)
        self.lv_dynamics = Leaf_Dynamics(day, kiosk, parvalues)

        # Added for book keeping of N/P/K in crop and soil
        self.n_crop_dynamics = N_crop(day, kiosk, parvalues)
        self.n_stress = N_Stress(day, kiosk, parvalues)

        # activity masks: phenology runs while the crop exists, the other components only
        # once the crop has emerged (scalar: early return while STAGE == "emerging")
        self._mask_key = "crop"
        self.pheno._mask_key = "crop"
        for name, child in self._children():
            if name != "pheno":
                _set_mask_key_tree(child, "crop_growing")

        vals = self._init_states(day)
        for k in self._hidden:
            setattr(self, k, self._as_tensor(vals.pop(k)))
        self.states = self.StateVariables(kiosk, publish=["TAGP", "GASST", "MREST", "HI"], **vals)
        self._check_TDWI(self.ctx.true())

        # assign handler for CROP_FINISH signal
        self._connect_signal(self._on_CROP_FINISH, signal=signals.crop_finish)

    def _init_states(self, day):
        # Initial total (living+dead) above-ground biomass of the crop
        TAGP = self.kiosk.TWLV + self.kiosk.TWST + self.kiosk.TWSO
        return dict(TAGP=TAGP, GASST=0.0, MREST=0.0, CEVST=0.0, CTRAT=0.0, HI=0.0,
                    LV_REALLOCATED=0., ST_REALLOCATED=0., DOF=None, FINISH_TYPE=None,
                    _WLV_REALLOC=0., _WST_REALLOC=0., _REALLOC_SET=False)

    def _check_TDWI(self, mask):
        checksum = self._TDWI - self.states.TAGP - self.kiosk["TWRT"]
        self.ctx.check(~mask | (abs(checksum) <= 0.0001), "Wofost81: partitioning of initial biomass (TDWI)")

    def reset(self, day, mask):
        SimulationObject.reset(self, day, mask)
        self._check_TDWI(mask)

    #---------------------------------------------------------------------------
    def _check_carbon_balance(self, day, DMI, GASS, MRES, CVF, pf, mask):
        (FR, FL, FS, FO) = pf
        checksum = (GASS - MRES - (FR+(FL+FS+FO)*(1.-FR)) * DMI/CVF) * \
                    1./(tmax(0.0001, GASS))
        self.ctx.check(~mask | (abs(checksum) < 0.0001), "Wofost81: carbon balance")

    #---------------------------------------------------------------------------
    @prepare_rates
    def calc_rates(self, day, drv):
        p = self.params
        r = self.rates
        k = self.kiosk
        ctx = self.ctx

        # Phenology
        self.pheno.calc_rates(day, drv)

        # Envs where the crop has emerged: all sub-models run (scalar: return if "emerging")
        growing = ctx.masks["crop"] & (self.pheno.states.STAGE != EMERGING)
        ctx.masks["crop_growing"] = growing

        # Potential assimilation
        PGASS = self.assim(day, drv)

        # (evapo)transpiration rates
        self.evtra(day, drv)

        # water stress reduction
        r.GASS = PGASS * k.RFTRA

        # Respiration
        PMRES = self.mres(day, drv)
        r.MRES  = tmin(r.GASS, PMRES)

        # Net available assimilates
        r.ASRC  = r.GASS - r.MRES

        # DM partitioning factors (pf), conversion factor (CVF),
        # dry matter increase (DMI) and check on carbon balance
        pf = self.part.calc_rates(day, drv)
        CVF = 1./((pf.FL/p.CVL + pf.FS/p.CVS + pf.FO/p.CVO) *
                  (1.-pf.FR) + pf.FR/p.CVR)
        r.DMI = CVF * r.ASRC
        self._check_carbon_balance(day, r.DMI, r.GASS, r.MRES, CVF, pf, growing & ctx.masks["env"])

        # Reallocation from stems/leaves
        before = k.DVS < p.REALLOC_DVS
        start = growing & ~before & ~self._REALLOC_SET   # start of reallocation (one-shot latch)
        self._WST_REALLOC = where(start, k.WST * p.REALLOC_STEM_FRACTION, self._WST_REALLOC)
        self._WLV_REALLOC = where(start, k.WLV * p.REALLOC_LEAF_FRACTION, self._WLV_REALLOC)
        self._REALLOC_SET = self._REALLOC_SET | start
        s = self.states
        lv_ok = s.LV_REALLOCATED < self._WLV_REALLOC
        st_ok = s.ST_REALLOCATED < self._WST_REALLOC
        REALLOC_LV = where(lv_ok, tmin(self._WLV_REALLOC * p.REALLOC_LEAF_RATE, self._WLV_REALLOC - s.LV_REALLOCATED), 0.)
        REALLOC_ST = where(st_ok, tmin(self._WST_REALLOC * p.REALLOC_STEM_RATE, self._WST_REALLOC - s.ST_REALLOCATED), 0.)
        r.REALLOC_LV = where(before, 0.0, REALLOC_LV)
        r.REALLOC_ST = where(before, 0.0, REALLOC_ST)
        r.REALLOC_SO = where(before, 0.0, (r.REALLOC_LV + r.REALLOC_ST) * p.REALLOC_EFFICIENCY)

        # Calculate N stress indices
        self.n_stress(day, drv)

        # Below-ground dry matter increase and root dynamics
        self.ro_dynamics.calc_rates(day, drv)
        # Aboveground dry matter increase and distribution over stems,
        # leaves, organs
        r.ADMI = (1. - pf.FR) * r.DMI
        self.st_dynamics.calc_rates(day, drv)
        self.so_dynamics.calc_rates(day, drv)
        self.lv_dynamics.calc_rates(day, drv)

        self.n_crop_dynamics.calc_rates(day, drv)

        # own rates are zero for envs that have not emerged yet
        for name in ("GASS", "MRES", "ASRC", "DMI", "ADMI", "REALLOC_LV", "REALLOC_ST", "REALLOC_SO"):
            setattr(r, name, where(growing, getattr(r, name), 0.))

    #---------------------------------------------------------------------------
    @prepare_states
    def integrate(self, day, delt=1.0):
        rates = self.rates
        states = self.states
        ctx = self.ctx

        # crop stage before integration
        growing = ctx.masks["crop"] & (self.pheno.states.STAGE != EMERGING)
        ctx.masks["crop_growing"] = growing

        # Phenology
        self.pheno.integrate(day, delt)

        # Partitioning
        self.part.integrate(day, delt)

        # Integrate states on leaves, storage organs, stems and roots
        self.ro_dynamics.integrate(day, delt)
        self.so_dynamics.integrate(day, delt)
        self.st_dynamics.integrate(day, delt)
        self.lv_dynamics.integrate(day, delt)

        self.n_crop_dynamics.integrate(day, delt)

        k = self.kiosk
        g = growing
        # Integrate total (living+dead) above-ground biomass of the crop
        states.TAGP = where(g, k.TWLV + k.TWST + k.TWSO, states.TAGP)

        # Keep track of amount of reallocated biomass
        states.LV_REALLOCATED = where(g, states.LV_REALLOCATED + rates.REALLOC_LV * delt, states.LV_REALLOCATED)
        states.ST_REALLOCATED = where(g, states.ST_REALLOCATED + rates.REALLOC_ST * delt, states.ST_REALLOCATED)

        # total gross assimilation and maintenance respiration
        states.GASST = where(g, states.GASST + rates.GASS * delt, states.GASST)
        states.MREST = where(g, states.MREST + rates.MRES * delt, states.MREST)
        states.CEVST = where(g, states.CEVST + k.EVS * delt, states.CEVST)
        states.CTRAT = where(g, states.CTRAT + k.TRA * delt, states.CTRAT)

    #---------------------------------------------------------------------------
    def finalize(self, day, mask=None):
        mask = self.ctx.true() if mask is None else mask
        s = self.states
        HI = where(s.TAGP > 0, self.kiosk.TWSO / where(s.TAGP > 0, s.TAGP, 1.), -1.)
        s.HI = where(mask, HI, s.HI)
        SimulationObject.finalize(self, day, mask)

    #---------------------------------------------------------------------------
    def _on_CROP_FINISH(self, day, mask=None, finish_type=None):
        """Day of finish (DOF) and reason for finishing (FINISH_TYPE) per environment."""
        if mask is None:
            return
        s = self.states
        dord = torch.full((self.ctx.n,), day.toordinal(), dtype=torch.int64, device=self.ctx.device)
        s.DOF = torch.where(mask, dord, s.DOF)
        if finish_type is not None:
            s.FINISH_TYPE = torch.where(mask, finish_type, s.FINISH_TYPE)


def _set_mask_key_tree(obj, key):
    """Set the activity mask key of a component tree (vernalisation keeps its own key)."""
    if obj._mask_key != "vernalisation":
        obj._mask_key = key
    for _, child in obj._children():
        _set_mask_key_tree(child, key)
