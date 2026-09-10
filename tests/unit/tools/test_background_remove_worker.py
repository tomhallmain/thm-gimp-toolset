"""Unit tests for the background-removal worker's output contract (its body is a placeholder)."""

from tests.helpers import load_image
from thm_gimp_toolset.tools.background_remove_worker import background_remove_process


def test_returns_rgba_image_of_input_size(png_factory, tmp_path):
    source = png_factory("noise", size=(40, 30))

    result = background_remove_process(str(source), {}, str(tmp_path))

    image = load_image(result["image"])
    assert image.mode == "RGBA"
    assert image.size == (40, 30)
