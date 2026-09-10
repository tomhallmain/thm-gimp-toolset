"""Fixtures for integration tests: real worker subprocess or real ML dependencies."""

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOBILE_SAM_CHECKPOINT = PROJECT_ROOT / "models" / "clip-sam" / "sam" / "mobile_sam.pt"


@pytest.fixture
def child_python(monkeypatch):
    """
    Run the worker subprocess under the interpreter running the tests, with
    src/ on its PYTHONPATH so these tests don't depend on how the package
    was installed. The worker's own path handling has a unit test.
    """
    monkeypatch.setenv("GIMP_TOOLSET_PYTHON", sys.executable)
    pythonpath = [str(PROJECT_ROOT / "src"), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, pythonpath)))
    return sys.executable


@pytest.fixture
def model_opt_in():
    """
    Skip unless THM_RUN_MODEL_TESTS=1 and the MobileSAM checkpoint exists.
    open_clip can download CLIP weights on first use, so real-model tests
    never run by default.
    """
    if os.environ.get("THM_RUN_MODEL_TESTS") != "1":
        pytest.skip("set THM_RUN_MODEL_TESTS=1 to run real-model tests")
    if not MOBILE_SAM_CHECKPOINT.exists():
        pytest.skip(f"MobileSAM checkpoint not found: {MOBILE_SAM_CHECKPOINT}")
