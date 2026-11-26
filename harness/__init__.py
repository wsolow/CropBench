"""CropBench verification harness for the batched/tensor PCSE conversion.

Phase 0 of PLAN_batched_pcse.md. It contains:
- ``scenarios``: the scenario matrix (all six WOFOST 8.1 configs, several crops and management types).
- ``inputs``: builds parameter, weather and agromanagement inputs for any pcse-like package.
- ``recorder``: runs the frozen oracle ``pcse_ref`` and records full traces.
- ``compare``: compares traces.
- ``audit``: lists hidden (non-template) state and kiosk-membership checks.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"
GOLDEN_DIR = ROOT / "golden"
CROP_PARAM_DIR = DATA_DIR / "wofost81_crop_params"

# The PCSE checkout at ROOT/pcse would shadow the installed pcse package as an empty
# namespace package when ROOT is on sys.path (cwd or script dir). Remove it.
sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT]
