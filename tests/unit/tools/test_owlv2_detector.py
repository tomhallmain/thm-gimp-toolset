"""Unit tests for OWLv2Detector's box handling, with the model call replaced."""

import sys

import pytest
from PIL import Image

from thm_gimp_toolset.tools.models import owlv2_detector
from thm_gimp_toolset.tools.models.owlv2_detector import OWLv2Detector
from tests.helpers import format_pattern
from thm_gimp_toolset.utils.translations import _


@pytest.fixture
def detector(monkeypatch, tmp_path):
    """Detector whose raw OWLv2 output is ``detector.raw``; records the threshold it was asked for."""
    instance = OWLv2Detector(tmp_path)
    instance.raw = []
    instance.thresholds = []

    def raw_detections(image, prompt, threshold):
        instance.thresholds.append(threshold)
        return instance.raw

    monkeypatch.setattr(instance, "_raw_detections", raw_detections)
    return instance


def test_boxes_are_sorted_best_first(detector):
    detector.raw = [(0.2, [1, 1, 5, 5]), (0.7, [10, 10, 20, 20]), (0.4, [2, 2, 8, 8])]

    detections = detector.detect(Image.new("RGB", (40, 30)), "a dog", 0.1)

    assert [score for score, _ in detections] == [0.7, 0.4, 0.2]
    assert detections[0][1] == (10.0, 10.0, 20.0, 20.0)
    assert detector.thresholds == [0.1]


def test_boxes_are_clipped_to_the_image(detector):
    # Boxes can extend into the square padding OWLv2 adds below/right of the image.
    detector.raw = [(0.5, [-3.0, 5.0, 50.0, 45.0])]

    ((_, box),) = detector.detect(Image.new("RGB", (40, 30)), "a dog", 0.1)

    assert box == (0.0, 5.0, 40.0, 30.0)


def test_boxes_entirely_in_the_padding_are_dropped(detector):
    detector.raw = [(0.5, [5.0, 32.0, 20.0, 40.0])]

    assert detector.detect(Image.new("RGB", (40, 30)), "a dog", 0.1) == []


def test_at_most_max_boxes_are_returned(detector):
    detector.raw = [(0.1 + i / 100, [i, i, i + 5, i + 5]) for i in range(owlv2_detector.MAX_BOXES + 5)]

    detections = detector.detect(Image.new("RGB", (40, 40)), "a dog", 0.1)

    assert len(detections) == owlv2_detector.MAX_BOXES
    assert detections[0][0] == pytest.approx(0.1 + (owlv2_detector.MAX_BOXES + 4) / 100)


def test_missing_transformers_raises_a_named_error(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "transformers", None)

    with pytest.raises(RuntimeError, match=format_pattern(_("OWLv2 needs torch and transformers 4.35 or newer: {0}"))):
        OWLv2Detector(tmp_path).load()
