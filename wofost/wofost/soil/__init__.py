# Batched WOFOST (CropBench): soil water and nitrogen balances used by WOFOST 8.1.
from wofost.soil.classic_waterbalance import WaterbalanceFD as WaterbalanceFD
from wofost.soil.classic_waterbalance import WaterbalancePP as WaterbalancePP
from wofost.soil.multilayer_waterbalance import WaterBalanceLayered as WaterBalanceLayered
from wofost.soil.n_soil_dynamics import N_PotentialProduction as N_PotentialProduction
from wofost.soil.n_soil_dynamics import N_Soil_Dynamics as N_Soil_Dynamics
from wofost.soil.snomin import SNOMIN as SNOMIN
