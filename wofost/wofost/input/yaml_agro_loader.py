__author__ = "wit015"
import os

import yaml
from wofost import exceptions as exc


class YAMLAgroManagementReader(list):
    """Reads WOFOST agromanagement files in the YAML format.

    :param fname: filename of the agromanagement file. If fname is not provided as a absolute or
        relative path the file is assumed to be in the current working directory.
    """

    def __init__(self, fname):
        fname_fp = os.path.normpath(os.path.abspath(fname))
        if not os.path.exists(fname_fp):
            msg = f"Cannot find agromanagement file: {fname_fp}"
            raise exc.WOFOSTError(msg)

        with open(fname) as fp:
            try:
                r = yaml.safe_load(fp)
            except yaml.YAMLError as e:
                msg = f"Failed parsing agromanagement file {fname_fp}: {e}"
                raise exc.WOFOSTError(msg)

        list.__init__(self, r["AgroManagement"])

    def __str__(self):
        return yaml.dump(self, default_flow_style=False)
