import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Keep ROOT off sys.path: the PCSE checkout folder ROOT/pcse would otherwise be imported as an
# empty namespace package and shadow the installed (editable) pcse. tests/ itself stays on the
# path (tests import the shared engine builder from tests/engines.py).
sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT]
sys.path.insert(0, str(ROOT / "tests"))

import logging  # noqa: E402

logging.disable(logging.WARNING)


def pytest_addoption(parser):
    parser.addoption(
        "--full",
        action="store_true",
        default=False,
        help="run the exhaustive (slow) variants, e.g. replay of every scenario",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: exhaustive checks, only with --full")


def pytest_collection_modifyitems(config, items):
    import pytest

    if config.getoption("--full"):
        return
    skip = pytest.mark.skip(reason="needs --full")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
