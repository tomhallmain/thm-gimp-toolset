"""Unit tests for the background-removal worker, with the rembg model replaced by a fixed mask."""

import numpy as np
import pytest
from PIL import Image

from tests.helpers import box_mask, load_image
from thm_gimp_toolset.tools import rembg_model
from thm_gimp_toolset.tools.background_remove_worker import background_remove_process

SIZE = (40, 30)
# Foreground box (top, left, bottom, right) the fake model predicts.
BOX = (10, 10, 20, 30)


@pytest.fixture
def fake_mask(monkeypatch):
    """Replace ``predict_mask`` with a hard box mask; read ``.models`` for the model names used."""
    models = []

    def predict_mask(image, name):
        models.append(name)
        return Image.fromarray(box_mask((image.height, image.width), BOX))

    monkeypatch.setattr(rembg_model, "predict_mask", predict_mask)
    predict_mask.models = models
    return predict_mask


def _run(source, tmp_path, **parameters):
    parameters.setdefault("edge-smoothing", 0.0)
    return load_image(background_remove_process(str(source), parameters, str(tmp_path))["image"])


def test_background_becomes_transparent(png_factory, tmp_path, fake_mask):
    source = png_factory("noise", size=SIZE)

    image = _run(source, tmp_path)

    assert image.mode == "RGBA"
    assert image.size == SIZE
    alpha = np.asarray(image.getchannel("A"))
    np.testing.assert_array_equal(alpha, box_mask((30, 40), BOX))
    rgb = np.asarray(image)[:, :, :3]
    np.testing.assert_array_equal(rgb, np.asarray(load_image(source)))


def test_input_transparency_is_kept(png_factory, tmp_path, fake_mask):
    # rgba_shape on 40x30: an opaque 3x3 square at rows 13-15, cols 18-20, inside BOX.
    image = _run(png_factory("rgba_shape", size=SIZE), tmp_path)

    alpha = np.asarray(image.getchannel("A"))
    assert alpha[14, 19] == 255
    assert alpha[12, 12] == 0


def test_replace_color_composites_onto_the_colour(png_factory, tmp_path, fake_mask):
    source = png_factory("noise", size=SIZE)

    image = _run(source, tmp_path, **{"replace-color": True, "background-color": "#00FF80"})

    assert image.mode == "RGB"
    pixels = np.asarray(image)
    assert tuple(pixels[0, 0]) == (0, 255, 128)
    np.testing.assert_array_equal(pixels[15, 20], np.asarray(load_image(source))[15, 20])


def test_invalid_colour_raises_before_running_the_model(png_factory, tmp_path, fake_mask):
    with pytest.raises(ValueError, match="#nothex"):
        _run(png_factory("noise"), tmp_path, **{"replace-color": True, "background-color": "#nothex"})
    assert fake_mask.models == []


def test_colour_is_ignored_when_not_replacing(png_factory, tmp_path, fake_mask):
    image = _run(png_factory("noise", size=SIZE), tmp_path, **{"background-color": "#nothex"})

    assert image.mode == "RGBA"


def test_edge_smoothing_softens_the_mask_edge(png_factory, tmp_path, fake_mask):
    source = png_factory("noise", size=(400, 300))

    hard = np.asarray(_run(source, tmp_path, **{"edge-smoothing": 0.0}).getchannel("A"))
    soft = np.asarray(_run(source, tmp_path, **{"edge-smoothing": 1.0}).getchannel("A"))

    assert set(np.unique(hard)) == {0, 255}
    assert ((soft > 0) & (soft < 255)).any()


@pytest.mark.parametrize("method, model", [("auto", "isnet-general-use"), ("u2net", "u2net")])
def test_method_selects_the_model(png_factory, tmp_path, fake_mask, method, model):
    _run(png_factory("noise"), tmp_path, method=method)

    assert fake_mask.models == [model]


def test_unknown_method_raises(png_factory, tmp_path, fake_mask):
    with pytest.raises(ValueError, match="nonsense"):
        _run(png_factory("noise"), tmp_path, method="nonsense")
    assert fake_mask.models == []
