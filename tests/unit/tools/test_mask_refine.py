"""Unit tests for refine_mask, text-select's "refine edges" clean-up."""

import numpy as np

from tests.helpers import box_mask
from thm_gimp_toolset.tools.mask_refine import refine_mask

SHAPE = (200, 300)
BODY = (50, 80, 150, 220)  # 100 x 140 selected rectangle


def test_empty_mask_stays_empty():
    refined = refine_mask(np.zeros(SHAPE, dtype=np.uint8))

    assert refined.dtype == np.uint8
    assert not refined.any()


def test_output_is_0_or_255_and_keeps_a_clean_shape():
    refined = refine_mask(box_mask(SHAPE, BODY, value=1))

    assert set(np.unique(refined)) == {0, 255}
    # Opening and closing with the 3x3 cross-shaped kernel only rounds off the four corner pixels.
    assert np.count_nonzero(refined != box_mask(SHAPE, BODY)) <= 4


def test_isolated_speckle_is_removed():
    mask = box_mask(SHAPE, BODY)
    mask[10, 10] = mask[190, 290] = 255

    refined = refine_mask(mask)

    assert refined[10, 10] == 0 and refined[190, 290] == 0
    assert refined[100, 150] == 255


def test_small_stray_region_is_dropped_but_a_large_one_kept():
    mask = box_mask(SHAPE, BODY)
    mask[5:15, 5:15] = 255  # 100 px: under 5% of the 14000 px body
    mask[160:195, 230:295] = 255  # 2275 px: over 5%

    refined = refine_mask(mask)

    assert not refined[5:15, 5:15].any()
    assert refined[175, 260] == 255


def test_small_hole_is_filled_but_a_large_one_kept():
    mask = box_mask(SHAPE, BODY)
    mask[70:78, 100:108] = 0  # 64 px hole: under 2% of the body
    mask[95:135, 160:210] = 0  # 2000 px hole: over 2%

    refined = refine_mask(mask)

    assert refined[74, 104] == 255
    assert refined[115, 185] == 0


def test_kernel_scales_with_the_image(monkeypatch):
    import cv2

    sizes = []
    original = cv2.getStructuringElement
    monkeypatch.setattr(cv2, "getStructuringElement", lambda shape, size: sizes.append(size) or original(shape, size))

    refine_mask(box_mask((100, 100), (20, 20, 80, 80)))
    refine_mask(box_mask((2000, 3000), (500, 500, 1500, 2500)))

    # 0.5% of the shorter side, at least 3 px, made odd: 100 px -> 3, 2000 px -> 10 -> 11.
    assert sizes == [(3, 3), (11, 11)]
