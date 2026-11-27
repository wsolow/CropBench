# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl) and Herman Berghuijs, June 2024
"""
The Python Crop Simulation Environment (WOFOST) has been developed
to facilitate implementing crop simulation models that were
developed in Wageningen. WOFOST provides a set of building blocks
that on the one hand facilitates implementing the crop simulation
models themselves and other hand allows to interface these models with
external inputs and outputs (files, databases, webservers)

WOFOST builds on existing ideas implemented in the FORTRAN
Translator (FST) and its user interface FSE. It inherits ideas
regarding the rigid distinction between rate calculation
and state integration and the initialization of parameters
in a WOFOST model. Moreover WOFOST provides support for reusing
input files and weather files that are used by FST models.

WOFOST currently provides an implementation of the WOFOST and LINTUL crop
simulation models and the LINGRA grassland simulation model.

See Also
--------
* http://www.wageningenur.nl/wofost
* http://github.com/ajwdewit/wofost
* http://wofost.readthedocs.org
"""

__author__ = "Allard de Wit <allard.dewit@wur.nl>"
__license__ = "European Union Public License"
__stable__ = True
__version__ = "6.1.0"


import os
import sys

from wofost import util


# First define and run setup before importing the rest of the stuff
def setup():
    """
    Set up the .wofost folder and user settings file, add ~/.wofost to the
    sys.path.
    """

    user_home = util.get_user_home()
    wofost_user_home = os.path.join(user_home, ".wofost")
    if not os.path.exists(wofost_user_home):
        os.mkdir(wofost_user_home)

    # Add WOFOST home to python PATH
    sys.path.append(wofost_user_home)

    # Check existence of user settings file. If not exists, create it.
    user_settings_file = os.path.join(wofost_user_home, "user_settings.py")
    if not os.path.exists(user_settings_file):
        wofost_dir = os.path.dirname(__file__)
        default_settings_file = os.path.join(wofost_dir, "settings", "default_settings.py")
        lines = open(default_settings_file).readlines()
        with open(user_settings_file, "w") as fp:
            for line in lines:
                if line.startswith(("#", '"', "'", "import")) or len(line.strip()) == 0:
                    cline = line
                else:
                    cline = "# " + line
                fp.write(cline)


setup()

import logging.config

from wofost.settings import settings

logging.config.dictConfig(settings.LOG_CONFIG)

from wofost import agromanager as agromanager
from wofost import batch as batch
from wofost import crop as crop
from wofost import input as input
from wofost import soil as soil

if not __stable__:
    print(f"Warning: You are running a WOFOST development version:  {__version__}")
