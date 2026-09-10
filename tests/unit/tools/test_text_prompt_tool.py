"""Unit tests for create_selection_from_prompt and process_image_batch."""

import numpy as np
import pytest

from tests.helpers import box_mask
from thm_gimp_toolset.tools import model_manager, selection_converter
from thm_gimp_toolset.tools.text_prompt_tool import (
    create_selection_from_prompt,
    process_image_batch,
)


class _FakeModel:
    def __init__(self):
        self.mask = np.zeros((8, 8), dtype=np.uint8)

    def segment(self, image, prompt):
        return self.mask


@pytest.fixture
def fake_model(monkeypatch):
    """Replace ModelManager so get_model returns a fake whose ``mask`` tests set."""
    model = _FakeModel()

    class FakeManager:
        def get_model(self, model_name):
            return model

    monkeypatch.setattr(model_manager, "ModelManager", FakeManager)
    return model


def test_missing_image_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_selection_from_prompt(str(tmp_path / "missing.png"), "a dog")


@pytest.mark.parametrize("prompt", ["", "   "])
def test_blank_prompt_raises(png_factory, prompt):
    with pytest.raises(ValueError):
        create_selection_from_prompt(str(png_factory("noise")), prompt)


@pytest.mark.parametrize("mask", [None, np.array([])], ids=["none", "empty"])
def test_missing_or_empty_model_mask_raises(fake_model, png_factory, mask):
    fake_model.mask = mask
    with pytest.raises(RuntimeError):
        create_selection_from_prompt(str(png_factory("noise")), "a dog")


def test_result_contains_mask_polygons_and_confidence(fake_model, png_factory):
    fake_model.mask = box_mask((20, 20), (5, 5, 15, 15))

    result = create_selection_from_prompt(str(png_factory("noise")), "a dog")

    assert result["mask"] is fake_model.mask
    assert isinstance(result["polygons"], list)
    assert 0.0 <= result["confidence"] <= 1.0


def test_process_image_batch_returns_one_result_per_image(fake_model, png_factory):
    fake_model.mask = box_mask((20, 20), (5, 5, 15, 15))
    paths = [str(png_factory("noise")), str(png_factory("noise"))]

    results = process_image_batch(paths, "a dog")

    assert len(results) == 2


@pytest.mark.xfail(
    reason="a polygon-conversion failure is reported with print() on stdout, which "
    "the worker reserves for its JSON result"
)
def test_polygon_failure_writes_nothing_to_stdout(fake_model, png_factory, monkeypatch, capsys):
    fake_model.mask = box_mask((20, 20), (5, 5, 15, 15))

    def failing_conversion(mask, simplify=True):
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(selection_converter, "mask_to_polygon_coordinates", failing_conversion)

    result = create_selection_from_prompt(str(png_factory("noise")), "a dog")

    assert result["polygons"] == []
    assert capsys.readouterr().out == ""
