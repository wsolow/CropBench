"""Batched / device-agnostic / differentiable building blocks for PCSE (WOFOST 8.1).

See CropBench/PLAN_batched_pcse.md.
"""
from pcse.batch.context import BatchContext, date_to_ord, ord_to_date
from pcse.batch.afgen import BatchAfgen
from pcse.batch import ops
from pcse.batch.traits import Float, Int, Bool, Date, Enum, Tensor, Object, Instance, Unicode
