"""The real worker subprocess: generated script, package imports and JSON protocol."""

import re

import pytest

from tests.helpers import load_image
from thm_gimp_toolset.plugin.worker_interface import WorkerInterface


def _run(tool_name, input_path, output_dir, parameters=None):
    return WorkerInterface.run_tool_in_subprocess(
        tool_name, str(input_path), parameters or {}, str(output_dir)
    )


def test_super_resolution_round_trip(child_python, png_factory, tmp_path):
    outputs = _run(
        "super_resolution", png_factory("noise", size=(50, 40)), tmp_path, {"model": "bicubic"}
    )

    assert load_image(outputs["image"]).size == (100, 80)


@pytest.mark.parametrize("scale", [2.0, 3.0])
def test_super_resolution_real_model_round_trip(child_python, upscale_opt_in, png_factory, tmp_path, scale):
    outputs = _run(
        "super_resolution", png_factory("rgba_shape", size=(50, 40)), tmp_path, {"scale-factor": scale}
    )

    image = load_image(outputs["image"])
    assert image.size == (round(50 * scale), round(40 * scale))
    assert image.mode == "RGBA"


def test_background_remove_round_trip(child_python, png_factory, tmp_path):
    outputs = _run("background_remove", png_factory("noise", size=(50, 40)), tmp_path)

    image = load_image(outputs["image"])
    assert image.mode == "RGBA"
    assert image.size == (50, 40)


def test_unknown_tool_raises(child_python, png_factory, tmp_path):
    with pytest.raises(RuntimeError):
        _run("no_such_tool", png_factory("noise"), tmp_path)


def test_worker_error_reaches_caller(child_python, tmp_path):
    # Only the worker's own exception mentions the input path.
    missing = tmp_path / "missing-input.png"

    with pytest.raises(RuntimeError, match=re.escape(missing.name)):
        _run("super_resolution", missing, tmp_path, {"model": "bicubic"})
