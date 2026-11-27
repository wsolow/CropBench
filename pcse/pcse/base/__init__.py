# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
"""Base classes for creating PCSE simulation units.

In general these classes are not to be used directly, but are to be subclassed
when creating PCSE simulation units.
"""
from pcse.base.variablekiosk import VariableKiosk
from pcse.base.engine import BaseEngine
from pcse.base.parameter_providers import ParameterProvider, MultiCropDataProvider, BatchParameterProvider
from pcse.base.simulationobject import SimulationObject, AncillaryObject
from pcse.base.states_rates import StatesTemplate, RatesTemplate, ParamTemplate
from pcse.base.weather import WeatherDataContainer, WeatherDataProvider, BatchWeatherDataProvider, BatchDrivingVariables
from pcse.base.dispatcher import DispatcherObject
from pcse.base.config_loader import ConfigurationLoader