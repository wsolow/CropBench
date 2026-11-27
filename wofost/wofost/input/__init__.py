# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
"""Tools for reading  weather and parameter files.

Contains the following data providers:
- CABOWeatherDataProvider reads CABOWE weather files for use in WOFOST
- CABOFileReader reads CABO parameter files.
- WOFOSTFileReader reads parameters files in the WOFOST format
- ExcelWeatherDataProvider reads weather data in xlsx format
- CSVWeatherDataProvider reads weather data in CSV format
- YAMLAgroManagementReader reads agromanagement data in YAML format
- YAMLCropDataProvider reads crop parameters in YAML format

Site data providers for several WOFOST versions:
- WOFOST72SiteDataProvider
- WOFOST73SiteDataProvider
- WOFOST81SiteDataProvider_Classic
- WOFOST81SiteDataProvider_SNOMIN


"""

from wofost.input.agera5_weatherdataprovider import AgERA5CHIRPSWeatherDataProvider as AgERA5CHIRPSWeatherDataProvider
from wofost.input.agera5_weatherdataprovider import AgERA5WeatherDataProvider as AgERA5WeatherDataProvider
from wofost.input.cabo_reader import CABOFileReader as CABOFileReader
from wofost.input.cabo_weather import CABOWeatherDataProvider as CABOWeatherDataProvider
from wofost.input.csvweatherdataprovider import CSVWeatherDataProvider as CSVWeatherDataProvider
from wofost.input.excelweatherdataprovider import ExcelWeatherDataProvider as ExcelWeatherDataProvider
from wofost.input.nasapower import NASAPowerWeatherDataProvider as NASAPowerWeatherDataProvider
from wofost.input.openmeteo import OpenMeteoWeatherDataProvider as OpenMeteoWeatherDataProvider
from wofost.input.sitedataproviders import (
    WOFOST72SiteDataProvider as WOFOST72SiteDataProvider,
)
from wofost.input.sitedataproviders import (
    WOFOST73SiteDataProvider as WOFOST73SiteDataProvider,
)
from wofost.input.sitedataproviders import (
    WOFOST81SiteDataProvider_Classic as WOFOST81SiteDataProvider_Classic,
)
from wofost.input.sitedataproviders import (
    WOFOST81SiteDataProvider_SNOMIN as WOFOST81SiteDataProvider_SNOMIN,
)
from wofost.input.soildataproviders import CWBSimpleSoilDataProvider as CWBSimpleSoilDataProvider
from wofost.input.soildataproviders import DummySoilDataProvider as DummySoilDataProvider
from wofost.input.wofostfilereader import WOFOSTFileReader as WOFOSTFileReader
from wofost.input.yaml_agro_loader import YAMLAgroManagementReader as YAMLAgroManagementReader
from wofost.input.yaml_cropdataprovider import YAMLCropDataProvider as YAMLCropDataProvider
