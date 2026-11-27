# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
"""Base classes for creating PCSE simulation units.

In general these classes are not to be used directly, but are to be subclassed
when creating PCSE simulation units.
"""
import sys
import logging
from collections import Counter
from abc import ABC, abstractmethod
if sys.version_info > (3, 8):
    from collections.abc import MutableMapping
else:
    from collections import MutableMapping

from pcse import exceptions as exc


class ParameterProvider(MutableMapping):
    """Class providing a dictionary-like interface over all parameter sets (crop, soil, site).
    It acts very much like a ChainMap with some additional features.

    The idea behind this class is threefold. First of all by encapsulating the
    different parameter sets (sitedata, cropdata, soildata) into a single object,
    the signature of the `initialize()` method of each `SimulationObject` can be
    harmonized across all SimulationObjects. Second, the ParameterProvider itself
    can be easily adapted when different sets of parameter values are needed. For
    example when running PCSE with crop rotations, different sets of cropdata
    are needed, this can now be handled easily by enhancing
    ParameterProvider to rotate a new set of cropdata when the engine receives a
    CROP_START signal. Finally, specific parameter values can be easily changed
    by setting an `override` on that parameter.

    See also the `MultiCropDataProvider`
    """
    _maps = []
    _sitedata = {}
    _soildata = {}
    _cropdata = {}
    _timerdata = {}
    _override = {}
    _iter = 0  # Counter for iterator
    _ncrops_activated = 0  # Counts the number of times `set_crop_type()` has been called.

    def __init__(self, sitedata=None, timerdata=None, soildata=None, cropdata=None):
        if sitedata is not None:
            self._sitedata = sitedata
        else:
            self._sitedata = {}
        if cropdata is not None:
            self._cropdata = cropdata
        else:
            self._cropdata = {}
        if soildata is not None:
            self._soildata = soildata
        else:
            self._soildata = {}
        if timerdata is not None:
            self._timerdata = timerdata
        else:
            self._timerdata = {}
        self._override = {}
        self._derived = {}
        self._maps = [self._override, self._sitedata, self._timerdata, self._soildata,
                      self._cropdata, self._derived]
        self._test_uniqueness()

    def set_active_crop(self, crop_name=None, variety_name=None, crop_start_type=None, crop_end_type=None):
        """Activate the crop parameters for the given crop_name and variety_name.

        :param crop_name: string identifying the crop name, is ignored as only
               one crop is assumed to be here.
        :param variety_name: string identifying the variety name, is ignored as only
               one crop is assumed to be here.
        :param crop_start_type: start type for the given crop: 'sowing'|'emergence'
        :param crop_end_type: end type for the given crop: 'maturity'|'harvest'|'earliest'

        In case of crop rotations, there is a new set of crop parameters needed when a new
        crop is started. This routine activates the crop parameters for the given crop_name and
        variety_name. The `crop_name`, `variety_name` `crop_start_type` and `crop_end_type`
        are defined in the agromanagement and supported by the AgroManager.

        Note that many CropDataProviders are not designed for crop rotations and only support a single
        crop whose parameters are active by default. In this case a call to `set_active_crop()` has no
        effect and the `crop_name` and `variety_name` parameters are ignored.
        CropDataProviders that support crop rotations explicitly have to subclass from
        `pcse.base.MultiCropDataProvider` in order to be recognized.

        Besides the crop parameters, this method also sets the `crop_start_type` and `crop_end_type` of the
        crop which is required for all crops by the phenology module.

        """

        self._timerdata["CROP_START_TYPE"] = crop_start_type
        self._timerdata["CROP_END_TYPE"] = crop_end_type
        if isinstance(self._cropdata, MultiCropDataProvider):
            # we have a MultiCropDataProvider, so set the active crop and variety
            self._cropdata.set_active_crop(crop_name, variety_name)
        else:
            # we do not have a MultiCropDataProvider, this means that crop rotations are not supported
            # At the first call this is OK. However issue a warning when subsequent calls
            # to set_crop_type() are done because we cannot change the set of crop parameters
            if self._ncrops_activated > 0:
                # has been called multiple times
                msg = "A second crop was scheduled: however, the CropDataProvider does not " \
                      "support multiple crop parameter sets. This will only work for crop" \
                      "rotations with the same crop."
                self.logger.warning(msg)

        self._ncrops_activated += 1
        self._test_uniqueness()

    @property
    def logger(self):
        loggername = "%s.%s" % (self.__class__.__module__,
                                self.__class__.__name__)
        return logging.getLogger(loggername)

    def set_override(self, varname, value, check=True):
        """"Override the value of parameter varname in the parameterprovider.

        Overriding the value of particular parameter is often useful for example
        when running for different sets of parameters or for calibration
        purposes.

        Note that if check=True (default) varname should already exist in one of site, timer,
        soil or cropdata.
        """

        if check:
            if varname in self:
                self._override[varname] = value
            else:
                msg = "Cannot override '%s', parameter does not already exist." % varname
                raise exc.PCSEError(msg)
        else:
            self._override[varname] = value

    def clear_override(self, varname=None):
        """Removes parameter varname from the set of overridden parameters.

        Without arguments all overridden parameters are removed.
        """

        if varname is None:
            self._override.clear()
        else:
            if varname in self._override:
                self._override.pop(varname)
            else:
                msg = "Cannot clear varname '%s' from override" % varname
                raise exc.PCSEError(msg)

    def set_derived(self, varname, value):
        """Allows to set an additional `derived` parameter to the ParameterProvider

        Sometimes it is required to compute new parameters from given parameters. An
        example is the soil moisture and conductivity values at specific pF values.

        :param varname: The name of the parameter
        :param value: the value of the parameters
        """

        self._derived[varname] = value

    def _test_uniqueness(self):
        """Check if parameter names are unique and raise an error if duplicates occur.

        Note that the uniqueness is not tested for parameters in self._override as this
        is specifically meant for overriding parameters.
        """
        parnames = []
        for mapping in [self._sitedata, self._timerdata, self._soildata, self._cropdata]:
            parnames.extend(mapping.keys())
        unique = Counter(parnames)
        for parname, count in unique.items():
            if count > 1:
                msg = "Duplicate parameter found: %s" % parname
                raise exc.PCSEError(msg)

    @property
    def _unique_parameters(self):
        """Returns a list of unique parameter names across all sets of parameters.

        This includes the parameters in self._override in order to be able to
        iterate over all parameters in the ParameterProvider.
        """
        s = []
        for mapping in self._maps:
            s.extend(mapping.keys())
        return sorted(set(s))

    def __getitem__(self, key):
        """Returns the value of the given parameter (key).

        Note that the search order in self._map is such that self._override is tested first for the
        existence of the key. Thus ensuring that overridden parameters will be found first.

        :param key: parameter name to return
        """
        for mapping in self._maps:
            if key in mapping:
                return mapping[key]
        raise KeyError(key)

    def __contains__(self, key):
        for mapping in self._maps:
            if key in mapping:
                return True
        return False

    def __str__(self):
        msg = "ParameterProvider providing %i parameters, %i parameters overridden: %s."
        return msg % (len(self), len(self._override), self._override.keys())

    def __setitem__(self, key, value):
        """Override an existing parameter (key) by value.

         The parameter that is overridden is added to self._override, note that only *existing*
         parameters may be overridden this way. If it is needed to really add a *new* parameter
         than use: ParameterProvider.set_override(key, value, check=False)

        :param key: The name of the parameter to override
        :param value: the value of the parameter
        """
        if key in self:
            self._override[key] = value
        else:
            msg = "Cannot override parameter '%s', parameter does not exist. " \
                  "to bypass this check use: set_override(parameter, value, check=False)" % key
            raise exc.PCSEError(msg)

    def __delitem__(self, key):
        """Deletes a parameter from self._override.

        Note that only parameters that exist in self._override can be deleted. This also means that
        if an parameter is overridden its original value will return after a parameter is deleted.

        :param key: The name of the parameter to delete
        """
        if key in self._override:
            self._override.pop(key)
        elif key in self:
            msg = "Cannot delete default parameter: %s" % key
            raise exc.PCSEError(msg)
        else:
            msg = "Parameter not found!"
            raise KeyError(msg)

    def __len__(self):
        return len(self._unique_parameters)

    def __iter__(self):
        return iter(self._unique_parameters)

    def next(self):
        i = self._iter
        if i < len(self):
            self._iter += 1
            return self._unique_parameters[self._iter - 1]
        else:
            self._iter = 0
            raise StopIteration


class MultiCropDataProvider(ABC, dict):

    def __init__(self):
        dict.__init__(self)
        self._store = {}

    @abstractmethod
    def set_active_crop(self, crop_name, variety_name):
        """Sets the crop parameters for the crop identified by crop_name and variety_name.

        Needs to be implemented by each subclass of MultiCropDataProvider
        """
        msg = "'set_crop_type()' method should be implemented specifically for each" \
              "subclass of MultiCropDataProvider."
        raise NotImplementedError(msg)



class BatchParameterProvider(object):
    """Per-environment parameters for a batched Engine.

    :param providers: list of N scalar ``ParameterProvider`` objects (one per env), with the
        active crop already set (``set_active_crop``).
    :param ctx: the ``BatchContext``

    ``batch_value(name, decl)`` returns the parameter as a tensor of shape (N,) (or (N, K) for
    list parameters, a ``BatchAfgen`` for tables). The same tensor object is returned to every
    component that asks for it, so a user override with ``requires_grad=True`` collects the
    gradients of all uses.

    Overrides (``set_override``) accept a scalar (broadcast), a sequence of N values, a tensor
    (N,) (may require grad), or for AFGEN tables a ``BatchAfgen``, a flat (N, 2K) tensor in PCSE
    layout or an (x, y) pair of (N, K) tensors.
    """

    def __init__(self, providers, ctx):
        self.providers = list(providers)
        self.ctx = ctx
        if len(self.providers) != ctx.n:
            raise exc.PCSEError("Need one ParameterProvider per environment (%i != %i)" %
                                (len(self.providers), ctx.n))
        self._override = {}
        self._derived = {}
        self._cache = {}

    # ------------------------------------------------------------------ mapping-like API
    def __contains__(self, key):
        if key in self._override or key in self._derived:
            return True
        r = [key in p for p in self.providers]
        if all(r):
            return True
        if not any(r):
            return False
        raise exc.PCSEError("Parameter '%s' is defined for some environments only." % key)

    def __getitem__(self, key):
        if key in self._override:
            return self._override[key]
        if key in self._derived:
            return self._derived[key]
        return [p[key] for p in self.providers]

    def per_env(self, key):
        """List of the N scalar values of a parameter."""
        return [p[key] for p in self.providers]

    def tensor(self, key, dtype=None):
        """A float parameter as an (N,) tensor (cached; honours overrides)."""
        from pcse.batch.traits import Float
        return self.batch_value(key, Float())

    def set_derived(self, varname, value):
        self._derived[varname] = value

    def set_override(self, varname, value, check=True):
        if check and varname not in self:
            raise exc.PCSEError("Cannot override '%s', parameter does not already exist." % varname)
        self._override[varname] = value
        for k in [k for k in self._cache if k[0] == varname]:
            self._cache.pop(k)

    def clear_override(self, varname=None):
        if varname is None:
            self._override.clear()
            self._cache.clear()
        else:
            self._override.pop(varname, None)
            for k in [k for k in self._cache if k[0] == varname]:
                self._cache.pop(k)

    # ------------------------------------------------------------------ conversion
    def batch_value(self, name, decl):
        key = (name, decl.kind)
        if key in self._cache:
            return self._cache[key]
        v = self._build(name, decl)
        self._cache[key] = v
        return v

    def _build(self, name, decl):
        import torch
        from pcse.batch.afgen import BatchAfgen
        from pcse.batch.traits import coerce
        ctx = self.ctx
        k = decl.kind
        if name in self._override:
            ov = self._override[name]
            if k == "afgen":
                if isinstance(ov, BatchAfgen):
                    return ov
                if isinstance(ov, torch.Tensor):
                    return BatchAfgen.from_tensor(flat=ov.to(device=ctx.device))
                if isinstance(ov, (tuple, list)) and len(ov) == 2 and isinstance(ov[0], torch.Tensor):
                    return BatchAfgen.from_tensor(x=ov[0], y=ov[1])
                tables = ov if (isinstance(ov, (list, tuple)) and isinstance(ov[0], (list, tuple))) \
                    else [ov] * ctx.n
                return BatchAfgen.from_tables(list(tables), dtype=ctx.dtype, device=ctx.device)
            if isinstance(ov, (list, tuple)) and k in ("float", "int", "bool") and len(ov) == ctx.n:
                return ctx.tensor(list(ov), torch.bool if k == "bool" else ctx.dtype)
            if k == "tensor" and not isinstance(ov, torch.Tensor):
                return torch.tensor(ov, dtype=ctx.dtype, device=ctx.device)
            return coerce(decl, ov, ctx)
        if name in self._derived:
            return self._derived[name]
        values = [p[name] for p in self.providers]
        if k == "afgen":
            return BatchAfgen.from_tables(values, dtype=ctx.dtype, device=ctx.device)
        if k in ("float", "int"):
            return torch.tensor([float("nan") if v is None else float(v) for v in values],
                                dtype=ctx.dtype, device=ctx.device)
        if k == "bool":
            return torch.tensor([bool(v) for v in values], dtype=torch.bool, device=ctx.device)
        if k == "enum":
            return torch.tensor([-1 if v is None else decl.values.index(v) for v in values],
                                dtype=torch.int64, device=ctx.device)
        if k == "date":
            return torch.tensor([-1 if v is None else v.toordinal() for v in values],
                                dtype=torch.int64, device=ctx.device)
        if k == "tensor":
            return torch.tensor(values, dtype=ctx.dtype, device=ctx.device)
        return values

    def __str__(self):
        return "BatchParameterProvider for %i environments, %i overrides" % (self.ctx.n, len(self._override))
