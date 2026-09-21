"""Unit tests for the super-resolution worker, with the model replaced by a nearest-neighbour fake."""

import numpy as np
import pytest
from PIL import Image

from tests.helpers import load_image, nearest_upscale_run
from thm_gimp_toolset.tools import upscale_model
from thm_gimp_toolset.tools.super_resolution_worker import super_resolution_process
from thm_gimp_toolset.tools.upscale_model import Upscaler


@pytest.fixture
def fake_models(monkeypatch):
    """Replace ``upscale_model.load``: models upscale by their name's 2x/4x. Read ``.loaded``."""
    loaded = []

    def fake_load(name, models_dir=None):
        loaded.append(name)
        scale = 2 if "x2" in name else 4
        return Upscaler(scale, nearest_upscale_run(scale))

    monkeypatch.setattr(upscale_model, "load", fake_load)
    return loaded


def test_bicubic_defaults_to_2x(png_factory, tmp_path, fake_models):
    source = png_factory("noise", size=(100, 100))

    result = super_resolution_process(str(source), {"model": "bicubic"}, str(tmp_path))

    assert load_image(result["image"]).size == (200, 200)
    assert fake_models == []


@pytest.mark.parametrize("scale, expected", [(3.0, 300), (1.5, 150)])
def test_bicubic_uses_dialog_scale_factor(png_factory, tmp_path, scale, expected):
    source = png_factory("noise", size=(100, 100))

    result = super_resolution_process(
        str(source), {"scale-factor": scale, "model": "bicubic"}, str(tmp_path)
    )

    assert load_image(result["image"]).size == (expected, expected)


@pytest.mark.parametrize(
    "scale, model",
    [(1.5, "realesrgan-x2plus"), (2.0, "realesrgan-x2plus"), (2.5, "realesrgan-x4plus"),
     (3.0, "realesrgan-x4plus"), (3.5, "realesrgan-x4plus"), (4.0, "realesrgan-x4plus")],
)
def test_model_output_is_resized_to_the_exact_factor(png_factory, tmp_path, fake_models, scale, model):
    source = png_factory("noise", size=(41, 30))

    result = super_resolution_process(str(source), {"scale-factor": scale}, str(tmp_path))

    assert load_image(result["image"]).size == (round(41 * scale), round(30 * scale))
    assert fake_models == [model]


def test_native_scale_keeps_model_pixels(png_factory, tmp_path, fake_models):
    source = png_factory("noise", size=(20, 16))

    result = super_resolution_process(
        str(source), {"scale-factor": 2.0, "model": "realesrgan-x2plus"}, str(tmp_path)
    )

    expected = np.asarray(load_image(source)).repeat(2, axis=0).repeat(2, axis=1)
    np.testing.assert_array_equal(np.asarray(load_image(result["image"])), expected)


def test_alpha_is_preserved(png_factory, tmp_path, fake_models):
    source = png_factory("rgba_shape", size=(60, 60))

    result = super_resolution_process(str(source), {"scale-factor": 2.0}, str(tmp_path))

    image = load_image(result["image"])
    assert image.mode == "RGBA"
    alpha = np.asarray(image.getchannel("A"))
    assert alpha[0, 0] == 0
    assert alpha[60, 60] == 255


def test_opaque_input_gives_rgb_output(png_factory, tmp_path, fake_models):
    result = super_resolution_process(str(png_factory("noise")), {}, str(tmp_path))

    assert load_image(result["image"]).mode == "RGB"


def test_greyscale_input_is_upscaled(tmp_path, fake_models):
    source = tmp_path / "grey.png"
    Image.new("L", (10, 10), 90).save(source)

    result = super_resolution_process(str(source), {"scale-factor": 4.0}, str(tmp_path))

    assert load_image(result["image"]).size == (40, 40)


def test_unknown_model_raises_before_loading(png_factory, tmp_path, fake_models):
    with pytest.raises(ValueError, match="nonsense"):
        super_resolution_process(str(png_factory("noise")), {"model": "nonsense"}, str(tmp_path))
    assert fake_models == []
