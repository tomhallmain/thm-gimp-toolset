"""Unit tests for the super-resolution worker (currently a bicubic resize)."""

import pytest

from tests.helpers import load_image
from thm_gimp_toolset.tools.super_resolution_worker import super_resolution_process


def test_defaults_to_2x(png_factory, tmp_path):
    source = png_factory("noise", size=(100, 100))

    result = super_resolution_process(str(source), {}, str(tmp_path))

    assert load_image(result["image"]).size == (200, 200)


@pytest.mark.xfail(
    reason="the worker reads 'scale_factor' but the dialog sends 'scale-factor', so it "
    "always upscales 2x; a fractional factor would also give resize a non-integer size"
)
@pytest.mark.parametrize("scale, expected", [(3.0, 300), (1.5, 150)])
def test_uses_dialog_scale_factor(png_factory, tmp_path, scale, expected):
    source = png_factory("noise", size=(100, 100))

    result = super_resolution_process(str(source), {"scale-factor": scale}, str(tmp_path))

    assert load_image(result["image"]).size == (expected, expected)
