"""Shared test setup. Runs before any project module is imported."""

import itertools
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

TESTS_DIR = Path(__file__).resolve().parent

# Importing the package creates loggers that write, and prune, log files in
# the user's app-data dir, so the redirect below must run before any import.
_imported_early = sorted(name for name in sys.modules if name.split(".")[0] == "thm_gimp_toolset")
if _imported_early:
    raise RuntimeError(
        "thm_gimp_toolset was imported before tests/conftest.py could redirect "
        "user data: " + ", ".join(_imported_early)
    )

# Package __init__ files then import only GIMP-agnostic modules; GIMP-side
# modules stay importable by full path through the gi stub below.
os.environ["GIMP_TOOLSET_WORKER_MODE"] = "1"

# Logging and prompt history write under the user's app-data dir (APPDATA on
# Windows, ~/.local/share elsewhere), and log setup deletes old log files
# there. Point both at a throwaway dir, which worker subprocesses inherit.
# Off Windows, XDG_CACHE_HOME keeps caches that honour it (Hugging Face,
# torch hub) at their real location while HOME is moved.
USER_DATA_DIR = Path(tempfile.mkdtemp(prefix="thm_gimp_toolset_tests_"))
os.environ["APPDATA"] = str(USER_DATA_DIR)
if sys.platform != "win32":
    os.environ.setdefault("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    os.environ["HOME"] = str(USER_DATA_DIR)

from . import gi_stub  # noqa: E402

gi_stub.install()

_SUITES = ("unit", "integration")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Mark each test ``unit`` or ``integration`` from its directory."""
    for item in items:
        try:
            suite = item.path.resolve().relative_to(TESTS_DIR).parts[0]
        except ValueError:
            continue
        if suite in _SUITES:
            item.add_marker(getattr(pytest.mark, suite))


def pytest_unconfigure(config):
    """Close project log files (Windows can't delete open files), then remove the throwaway dir."""
    for name, logger in list(logging.Logger.manager.loggerDict.items()):
        if name.startswith("thm_gimp_toolset.") and isinstance(logger, logging.Logger):
            for handler in list(logger.handlers):
                if isinstance(handler, logging.FileHandler) and Path(
                    handler.baseFilename
                ).is_relative_to(USER_DATA_DIR):
                    handler.close()
                    logger.removeHandler(handler)
    shutil.rmtree(USER_DATA_DIR, ignore_errors=True)


@pytest.fixture(scope="session")
def user_data_dir():
    """Throwaway directory standing in for the user's app-data (and, off Windows, home) dir."""
    return USER_DATA_DIR


@pytest.fixture(autouse=True)
def _fresh_gi_mocks():
    """Give each test fresh auto-created gi mocks."""
    yield
    gi_stub.reset()


@pytest.fixture
def png_factory(tmp_path):
    """
    Return ``make(kind, size=(64, 64), name=None)``, which writes a PNG under
    ``tmp_path`` and returns its path.

    Kinds: ``noise`` (RGB), ``uniform`` (mid-grey RGB), ``sparse_dot`` (white
    RGB with a row of 10 black pixels), ``rgba_shape`` (transparent with an
    opaque red square, side 1/10 of the shorter edge), ``transparent``.
    """
    rng = np.random.default_rng(0)
    counter = itertools.count()

    def make(kind, size=(64, 64), name=None):
        width, height = size
        if kind == "noise":
            pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        elif kind == "uniform":
            pixels = np.full((height, width, 3), 128, dtype=np.uint8)
        elif kind == "sparse_dot":
            pixels = np.full((height, width, 3), 255, dtype=np.uint8)
            pixels[height // 2, : min(10, width)] = 0
        elif kind == "rgba_shape":
            pixels = np.zeros((height, width, 4), dtype=np.uint8)
            side = max(1, min(width, height) // 10)
            top, left = (height - side) // 2, (width - side) // 2
            pixels[top : top + side, left : left + side] = (255, 0, 0, 255)
        elif kind == "transparent":
            pixels = np.zeros((height, width, 4), dtype=np.uint8)
        else:
            raise ValueError(f"unknown png_factory kind: {kind}")
        path = tmp_path / (name or f"{kind}_{next(counter)}.png")
        Image.fromarray(pixels).save(path)
        return path

    return make
