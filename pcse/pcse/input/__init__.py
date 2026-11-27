# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
"""Tools for reading  weather and parameter files.

Contains the following data providers:
- CABOWeatherDataProvider reads CABOWE weather files for use in PCSE
- CABOFileReader reads CABO parameter files.
- PCSEFileReader reads parameters files in the PCSE format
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

from pcse.input.agera5_weatherdataprovider import AgERA5CHIRPSWeatherDataProvider as AgERA5CHIRPSWeatherDataProvider
from pcse.input.agera5_weatherdataprovider import AgERA5WeatherDataProvider as AgERA5WeatherDataProvider
from pcse.input.cabo_reader import CABOFileReader as CABOFileReader
from pcse.input.cabo_weather import CABOWeatherDataProvider as CABOWeatherDataProvider
from pcse.input.csvweatherdataprovider import CSVWeatherDataProvider as CSVWeatherDataProvider
from pcse.input.excelweatherdataprovider import ExcelWeatherDataProvider as ExcelWeatherDataProvider
from pcse.input.nasapower import NASAPowerWeatherDataProvider as NASAPowerWeatherDataProvider
from pcse.input.openmeteo import OpenMeteoWeatherDataProvider as OpenMeteoWeatherDataProvider
from pcse.input.pcsefilereader import PCSEFileReader as PCSEFileReader
from pcse.input.sitedataproviders import (
    WOFOST72SiteDataProvider as WOFOST72SiteDataProvider,
)
from pcse.input.sitedataproviders import (
    WOFOST73SiteDataProvider as WOFOST73SiteDataProvider,
)
from pcse.input.sitedataproviders import (
    WOFOST81SiteDataProvider_Classic as WOFOST81SiteDataProvider_Classic,
)
from pcse.input.sitedataproviders import (
    WOFOST81SiteDataProvider_SNOMIN as WOFOST81SiteDataProvider_SNOMIN,
)
from pcse.input.soildataproviders import CWBSimpleSoilDataProvider as CWBSimpleSoilDataProvider
from pcse.input.soildataproviders import DummySoilDataProvider as DummySoilDataProvider
from pcse.input.yaml_agro_loader import YAMLAgroManagementReader as YAMLAgroManagementReader
from pcse.input.yaml_cropdataprovider import YAMLCropDataProvider as YAMLCropDataProvider
