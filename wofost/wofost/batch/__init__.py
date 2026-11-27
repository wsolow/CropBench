"""Batched / device-agnostic / differentiable building blocks for WOFOST (WOFOST 8.1).

See CropBench/PLAN_batched_wofost.md.
"""

from wofost.batch import ops as ops
from wofost.batch.afgen import BatchAfgen as BatchAfgen
from wofost.batch.context import BatchContext as BatchContext
from wofost.batch.context import date_to_ord as date_to_ord
from wofost.batch.context import ord_to_date as ord_to_date
from wofost.batch.traits import Bool as Bool
from wofost.batch.traits import Date as Date
from wofost.batch.traits import Enum as Enum
from wofost.batch.traits import Float as Float
from wofost.batch.traits import Instance as Instance
from wofost.batch.traits import Int as Int
from wofost.batch.traits import Object as Object
from wofost.batch.traits import Tensor as Tensor
from wofost.batch.traits import Unicode as Unicode
