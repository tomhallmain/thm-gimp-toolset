"""Fixtures for integration tests: real worker subprocess or real ML dependencies."""

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOBILE_SAM_CHECKPOINT = PROJECT_ROOT / "models" / "clip-sam" / "sam" / "mobile_sam.pt"
REALESRGAN_DIR = PROJECT_ROOT / "models" / "realesrgan"
REMBG_DIR = PROJECT_ROOT / "models" / "rembg"
OWLV2_DIR = PROJECT_ROOT / "models" / "owlv2"
HQ_SAM_TINY_CHECKPOINT = PROJECT_ROOT / "models" / "clip-sam" / "sam-hq" / "sam_hq_vit_tiny.pth"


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
def owlv2_opt_in(model_opt_in):
    """Like ``model_opt_in``, and skip unless OWLv2 is already downloaded, so tests never fetch it."""
    if not OWLV2_DIR.is_dir() or not any(OWLV2_DIR.iterdir()):
        pytest.skip(f"OWLv2 not downloaded to {OWLV2_DIR} (run scripts/download_models.py)")


@pytest.fixture
def hq_sam_opt_in(model_opt_in):
    """Like ``model_opt_in``, and skip unless the Light HQ-SAM checkpoint is already downloaded."""
    if not HQ_SAM_TINY_CHECKPOINT.exists():
        pytest.skip(f"HQ-SAM tiny checkpoint not found: {HQ_SAM_TINY_CHECKPOINT}")


@pytest.fixture
def rembg_opt_in(monkeypatch):
    """
    Skip unless THM_RUN_MODEL_TESTS=1 and background removal's "auto" model
    is already in models/rembg, so these tests never download it.
    """
    if os.environ.get("THM_RUN_MODEL_TESTS") != "1":
        pytest.skip("set THM_RUN_MODEL_TESTS=1 to run real-model tests")
    from thm_gimp_toolset.tools.rembg_model import DEFAULT_MODEL

    # rembg's layout under U2NET_HOME varies by version (2.0.69:
    # models/<name>/<name>.onnx), so search for the file.
    if not any(REMBG_DIR.rglob(f"{DEFAULT_MODEL}.onnx")):
        pytest.skip(f"rembg weights {DEFAULT_MODEL}.onnx not found under {REMBG_DIR}")
    monkeypatch.setenv("U2NET_HOME", str(REMBG_DIR))


@pytest.fixture
def subject_png(tmp_path):
    """200x160 PNG: a solid red disc (radius 40) centred on a plain white background."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (200, 160), "white")
    ImageDraw.Draw(image).ellipse((60, 40, 140, 120), fill=(200, 30, 30))
    path = tmp_path / "subject.png"
    image.save(path)
    return path


@pytest.fixture(scope="session")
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
