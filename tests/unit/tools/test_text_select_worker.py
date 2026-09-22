"""Unit tests for the text-select worker function."""

from pathlib import Path

import numpy as np
import pytest

from tests.helpers import box_mask, load_image, selected_pixel_count
from thm_gimp_toolset.tools import text_prompt_tool
from thm_gimp_toolset.tools.text_select_worker import text_select_process


@pytest.fixture
def fake_segmentation(monkeypatch):
    """Make create_selection_from_prompt return ``state["mask"]``; record prompts and keyword arguments."""
    state = {"mask": None, "prompts": [], "kwargs": []}

    def fake(image_path, prompt, **kwargs):
        state["prompts"].append(prompt)
        state["kwargs"].append(kwargs)
        return {"mask": state["mask"], "polygons": [], "confidence": 0.4}

    monkeypatch.setattr(text_prompt_tool, "create_selection_from_prompt", fake)
    return state


def _run(parameters, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    return text_select_process("unused.png", parameters, str(output_dir))


def test_writes_greyscale_mask_matching_mask_size(fake_segmentation, tmp_path):
    fake_segmentation["mask"] = box_mask((20, 30), (5, 10, 15, 20))

    result = _run({}, tmp_path)

    assert Path(result["mask"]).parent == tmp_path
    assert result["confidence"] == 0.4
    saved = load_image(result["mask"])
    assert saved.mode == "L"
    assert saved.size == (30, 20)


def test_threshold_changes_float_mask_selection(fake_segmentation, tmp_path):
    fake_segmentation["mask"] = np.linspace(0.0, 1.0, 100).reshape(10, 10)

    low = _run({"threshold": 0.3}, tmp_path / "low")
    high = _run({"threshold": 0.7}, tmp_path / "high")

    assert selected_pixel_count(low["mask"]) > selected_pixel_count(high["mask"])


def test_threshold_does_not_change_binary_mask_selection(fake_segmentation, tmp_path):
    fake_segmentation["mask"] = box_mask((20, 30), (5, 10, 15, 20))

    low = _run({"threshold": 0.2}, tmp_path / "low")
    high = _run({"threshold": 0.8}, tmp_path / "high")

    assert selected_pixel_count(low["mask"]) == selected_pixel_count(high["mask"])


def test_empty_parameters_use_default_prompt_and_threshold(fake_segmentation, tmp_path):
    fake_segmentation["mask"] = np.linspace(0.0, 1.0, 100).reshape(10, 10)

    result = _run({}, tmp_path)

    assert fake_segmentation["prompts"] == ["a cat"]
    assert selected_pixel_count(result["mask"]) == 50  # values above the 0.5 default


def test_all_zero_mask_returns_no_mask(fake_segmentation, tmp_path):
    fake_segmentation["mask"] = np.zeros((20, 30), dtype=np.uint8)

    result = _run({}, tmp_path)

    assert "mask" not in result


def _speckled_mask():
    mask = box_mask((100, 100), (30, 30, 70, 70))
    mask[5, 5] = 255
    return mask


@pytest.mark.parametrize("refine, speckle", [(True, 0), (False, 255)])
def test_refine_edges_removes_speckle_only_when_on(fake_segmentation, tmp_path, refine, speckle):
    fake_segmentation["mask"] = _speckled_mask()

    result = _run({"refine-edges": refine}, tmp_path)

    assert np.asarray(load_image(result["mask"]))[5, 5] == speckle


def test_refine_edges_is_skipped_for_a_soft_mask(fake_segmentation, tmp_path):
    fake_segmentation["mask"] = _speckled_mask()

    result = _run({"refine-edges": True, "threshold": 0.0}, tmp_path)

    assert np.asarray(load_image(result["mask"]))[5, 5] == 255


def test_finder_and_decoder_settings_are_passed_on(fake_segmentation, tmp_path):
    fake_segmentation["mask"] = box_mask((20, 30), (5, 10, 15, 20))

    _run({"prompt-mode": "owlv2-boxes", "detection-threshold": 0.25, "mask-decoder": "hq-sam-tiny"}, tmp_path)

    assert fake_segmentation["kwargs"] == [
        {"prompt_mode": "owlv2-boxes", "detection_threshold": 0.25, "mask_decoder": "hq-sam-tiny"}
    ]


def test_defaults_use_clip_points(fake_segmentation, tmp_path):
    fake_segmentation["mask"] = box_mask((20, 30), (5, 10, 15, 20))

    _run({}, tmp_path)

    assert fake_segmentation["kwargs"] == [
        {"prompt_mode": "clip-points", "detection_threshold": 0.1, "mask_decoder": "mobile-sam"}
    ]
