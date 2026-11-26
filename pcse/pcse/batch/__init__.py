"""Batched / device-agnostic / differentiable building blocks for PCSE (WOFOST 8.1).

See CropBench/PLAN_batched_pcse.md.
"""
from .context import BatchContext, date_to_ord, ord_to_date
from .afgen import BatchAfgen
from . import ops
from .traits import Float, Int, Bool, Date, Enum, Tensor, Object, Instance, Unicode
