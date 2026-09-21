"""Fixtures for integration tests: real worker subprocess or real ML dependencies."""

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOBILE_SAM_CHECKPOINT = PROJECT_ROOT / "models" / "clip-sam" / "sam" / "mobile_sam.pt"
REALESRGAN_DIR = PROJECT_ROOT / "models" / "realesrgan"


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


@pytest.fixture
def upscale_opt_in():
    """
    Skip unless THM_RUN_MODEL_TESTS=1 and the weights super-resolution's
    "auto" model uses are present, so these tests never download them.
    """
    if os.environ.get("THM_RUN_MODEL_TESTS") != "1":
        pytest.skip("set THM_RUN_MODEL_TESTS=1 to run real-model tests")
    from thm_gimp_toolset.tools.upscale_model import MODEL_FILES

    for name in ("realesrgan-x2plus", "realesrgan-x4plus"):
        path = REALESRGAN_DIR / MODEL_FILES[name][0]
        if not path.exists():
            pytest.skip(f"Real-ESRGAN weights not found: {path}")


@pytest.fixture
def gimp_console():
    """
    Path to gimp-console, found as the runner finds it. Skips unless
    THM_RUN_GIMP_TESTS=1, since these tests launch a real GIMP.
    """
    if os.environ.get("THM_RUN_GIMP_TESTS") != "1":
        pytest.skip("set THM_RUN_GIMP_TESTS=1 to run tests that launch gimp-console")
    from thm_gimp_toolset.cli.run_tool import MIN_GIMP_VERSION, console_version, find_gimp_console

    try:
        gimp = find_gimp_console()
    except FileNotFoundError as e:
        pytest.skip(str(e))
    version, required = console_version(gimp), MIN_GIMP_VERSION["randomize-filters"]
    if version and version < required:
        pytest.skip(f"found {gimp.name}; randomize-filters needs GIMP {required[0]}.{required[1]}+")
    return gimp
