# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl) and Herman Berghuijs (herman.berghuijs@wur.nl), May 2024

from pcse.engine import Engine


class Wofost81_PP(Engine):
    """Convenience class for running WOFOST8.1 potential production

    see `pcse.engine.Engine` for description of arguments and keywords
    """
    config = "Wofost81_PP.conf"
    __productionlevel__ = "PP"
    __cropmodel__ = "WOFOST"
    __cropmodelversion__ = "8.1"
    __waterbalance__ = None
    __nitrogenbalance__ = None


class Wofost81_WLP_CWB(Engine):
    """Convenience class for running WOFOST8.1  water-limited production using the classic
    waterbalance.

    see `pcse.engine.Engine` for description of arguments and keywords
    """
    config = "Wofost81_WLP_CWB.conf"
    __productionlevel__ = "WLP"
    __cropmodel__ = "WOFOST"
    __cropmodelversion__ = "8.1"
    __waterbalance__ = "CWB"
    __nitrogenbalance__ = None


class Wofost81_WLP_MLWB(Engine):
    """Convenience class for running WOFOST8.1  water-limited production using the multi-layer
    waterbalance.

    see `pcse.engine.Engine` for description of arguments and keywords
    """
    config = "Wofost81_WLP_MLWB.conf"
    __productionlevel__ = "WLP"
    __cropmodel__ = "WOFOST"
    __cropmodelversion__ = "8.1"
    __waterbalance__ = "MLWB"
    __nitrogenbalance__ = None


class Wofost81_NWLP_CWB_CNB(Engine):
    """Convenience class for running WOFOST8.1 nutrient and water-limited production
    using the classic waterbalance and classic nitrogen balance.

    see `pcse.engine.Engine` for description of arguments and keywords
    """
    config = "Wofost81_NWLP_CWB_CNB.conf"
    __productionlevel__ = "NWLP"
    __cropmodel__ = "WOFOST"
    __cropmodelversion__ = "8.1"
    __waterbalance__ = "CWB"
    __nitrogenbalance__ = "CNB"


class Wofost81_NWLP_MLWB_CNB(Engine):
    """Convenience class for running WOFOST8.1 nutrient and water-limited production
    using the multi-layer waterbalance and classic nitrogen balance.

    see `pcse.engine.Engine` for description of arguments and keywords
    """
    config = "Wofost81_NWLP_MLWB_CNB.conf"
    __productionlevel__ = "NWLP"
    __cropmodel__ = "WOFOST"
    __cropmodelversion__ = "8.1"
    __waterbalance__ = "MLWB"
    __nitrogenbalance__ = "CNB"


class Wofost81_NWLP_MLWB_SNOMIN(Engine):
    """Convenience class for running WOFOST8.1 nutrient and water-limited production
    using the multi-layer waterbalance and the SNOMIN carbon/nitrogen balance.

    see `pcse.engine.Engine` for description of arguments and keywords
    """
    config = "Wofost81_NWLP_MLWB_SNOMIN.conf"
    __productionlevel__ = "NWLP"
    __cropmodel__ = "WOFOST"
    __cropmodelversion__ = "8.1"
    __waterbalance__ = "MLWB"
    __nitrogenbalance__ = "SNOMIN"

