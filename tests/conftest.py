"""Shared test setup. Runs before any project module is imported."""

import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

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
