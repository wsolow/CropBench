# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl) and Herman Berghuijs (herman.berghuijs@wur.nl), April 2024
"""Exception hierarchy for WOFOST"""


class WOFOSTError(Exception):
    """Top WOFOST Exception"""


class CarbonBalanceError(WOFOSTError):
    "Raised when carbon flows are not balanced."


class NutrientBalanceError(WOFOSTError):
    "Raised when nitrogen flows are not balanced."


class WaterBalanceError(WOFOSTError):
    "Raised when water balance does not close"


class PartitioningError(WOFOSTError):
    "Raised when problems with partitioning are found."


class ParameterError(WOFOSTError):
    "Raised when problems with parameters are found."


class VariableKioskError(WOFOSTError):
    "Raised when problems with kiosk registrations are found."


class WeatherDataProviderError(WOFOSTError):
    "Raised when problems occur with the WeatherDataProviders"


class SoilOrganicMatterBalanceError(WOFOSTError):
    "Raised when soil organic matter balance does not close"


class SoilOrganicCarbonBalanceError(WOFOSTError):
    "Raised when soil organic carbon balance does not close"


class SoilOrganicNitrogenBalanceError(WOFOSTError):
    "Raised when soil organic nitrogen balance does not close"


class SoilAmmoniumBalanceError(WOFOSTError):
    "Raised when soil ammonium balance does not close"


class SoilNitrateBalanceError(WOFOSTError):
    "Raised when soil nitrate balance does not close"
