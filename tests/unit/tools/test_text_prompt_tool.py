"""Unit tests for create_selection_from_prompt and process_image_batch."""

import numpy as np
import pytest

from tests.helpers import box_mask
from thm_gimp_toolset.tools import model_manager, selection_converter, text_prompt_tool
from thm_gimp_toolset.tools.text_prompt_tool import (
    create_selection_from_prompt,
    process_image_batch,
)


class _FakeModel:
    """CLIP-SAM stand-in: ``segment`` returns ``mask``; ``segment_with_boxes`` records boxes and returns ``mask``."""

    def __init__(self):
        self.mask = np.zeros((8, 8), dtype=np.uint8)
        self.boxes = None
        self.decoders = []

    def segment(self, image, prompt, decoder="mobile-sam"):
        self.decoders.append(decoder)
        return self.mask

    def segment_with_boxes(self, image, boxes, decoder="mobile-sam"):
        self.boxes = boxes
        self.decoders.append(decoder)
        return self.mask


class _FakeDetector:
    """OWLv2 stand-in: ``detect`` returns ``detections`` and records its arguments."""

    def __init__(self):
        self.detections = []
        self.calls = []

    def detect(self, image, prompt, threshold):
        self.calls.append((prompt, threshold))
        return self.detections


@pytest.fixture
def fake_model(monkeypatch):
    """
    Replace ModelManager: "owlv2" gives ``fake_model.detector``, any other
    name gives ``fake_model`` itself, whose ``mask`` tests set.
    """
    model = _FakeModel()
    model.detector = _FakeDetector()

    class FakeManager:
        def get_model(self, model_name):
            return model.detector if model_name == "owlv2" else model

    monkeypatch.setattr(model_manager, "ModelManager", FakeManager)
    monkeypatch.setattr(text_prompt_tool, "_manager", None)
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


def test_polygon_failure_writes_nothing_to_stdout(fake_model, png_factory, monkeypatch, capsys):
    fake_model.mask = box_mask((20, 20), (5, 5, 15, 15))

    def failing_conversion(mask, simplify=True):
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(selection_converter, "mask_to_polygon_coordinates", failing_conversion)

    result = create_selection_from_prompt(str(png_factory("noise")), "a dog")

    assert result["polygons"] == []
    assert capsys.readouterr().out == ""


def test_owlv2_boxes_prompt_sam_with_the_detected_boxes(fake_model, png_factory):
    fake_model.mask = box_mask((20, 20), (5, 5, 15, 15)).astype(np.float32) / 255
    fake_model.detector.detections = [(0.6, (1.0, 2.0, 10.0, 12.0)), (0.3, (4.0, 4.0, 8.0, 8.0))]

    result = create_selection_from_prompt(
        str(png_factory("noise")), "a dog", prompt_mode="owlv2-boxes", detection_threshold=0.2
    )

    assert fake_model.detector.calls == [("a dog", 0.2)]
    assert fake_model.boxes == [(1.0, 2.0, 10.0, 12.0), (4.0, 4.0, 8.0, 8.0)]
    assert result["mask"] is fake_model.mask
    assert result["confidence"] == 0.6


def test_owlv2_without_a_match_returns_an_empty_mask(fake_model, png_factory):
    result = create_selection_from_prompt(str(png_factory("noise", size=(30, 20))), "a unicorn",
                                          prompt_mode="owlv2-boxes")

    assert result["mask"].shape == (20, 30)
    assert not result["mask"].any()
    assert result["confidence"] == 0.0
    assert fake_model.boxes is None


def test_unknown_prompt_mode_raises(fake_model, png_factory):
    with pytest.raises(ValueError, match="telepathy"):
        create_selection_from_prompt(str(png_factory("noise")), "a dog", prompt_mode="telepathy")


def test_models_are_loaded_once_per_process(monkeypatch, png_factory):
    created = []

    class CountingManager:
        def __init__(self):
            created.append(self)

        def get_model(self, model_name):
            model = _FakeModel()
            model.mask = box_mask((20, 20), (5, 5, 15, 15))
            return model

    monkeypatch.setattr(model_manager, "ModelManager", CountingManager)
    monkeypatch.setattr(text_prompt_tool, "_manager", None)

    create_selection_from_prompt(str(png_factory("noise")), "a dog")
    create_selection_from_prompt(str(png_factory("noise")), "a cat")

    assert len(created) == 1


@pytest.mark.parametrize("prompt_mode", ["clip-points", "owlv2-boxes"])
def test_mask_decoder_is_passed_to_sam(fake_model, png_factory, prompt_mode):
    fake_model.mask = box_mask((20, 20), (5, 5, 15, 15))
    fake_model.detector.detections = [(0.5, (1.0, 1.0, 9.0, 9.0))]

    create_selection_from_prompt(str(png_factory("noise")), "a dog", prompt_mode=prompt_mode,
                                 mask_decoder="hq-sam-vit-b")

    assert fake_model.decoders == ["hq-sam-vit-b"]


def test_unknown_mask_decoder_raises(fake_model, png_factory):
    with pytest.raises(ValueError, match="sam-9000"):
        create_selection_from_prompt(str(png_factory("noise")), "a dog", mask_decoder="sam-9000")
