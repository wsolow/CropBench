import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Make `harness` importable, but keep ROOT itself off sys.path: the PCSE checkout at
# ROOT/pcse would otherwise shadow the installed pcse package (see harness/__init__.py).
sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT]
sys.path.insert(0, str(ROOT / "tests" / "_path"))

import logging  # noqa: E402

logging.disable(logging.WARNING)


def pytest_addoption(parser):
    parser.addoption("--full", action="store_true", default=False,
                     help="run the exhaustive (slow) variants, e.g. replay of every scenario")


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
