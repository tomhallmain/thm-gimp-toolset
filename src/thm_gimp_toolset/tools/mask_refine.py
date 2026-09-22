"""
Clean up a binary selection mask: text-select's "refine edges" option.

Steps, in order:
1. Morphological open, then close, with an elliptical kernel of about 0.5%
   of the shorter side (at least 3 px): removes speckle and smooths the
   outline, and closes narrow gaps.
2. Drop connected regions smaller than ``MIN_REGION_FRACTION`` of the
   largest one.
3. Fill holes smaller than ``MAX_HOLE_FRACTION`` of the selected area.
   Larger holes are kept, since they can be real (the gap between an arm
   and a body).
"""

KERNEL_FRACTION = 0.005
MIN_KERNEL = 3
MIN_REGION_FRACTION = 0.05
MAX_HOLE_FRACTION = 0.02


def refine_mask(mask):
    """``mask`` (uint8, non-zero = selected) refined, as a 0/255 uint8 array of the same shape."""
    import cv2
    import numpy as np

    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if not binary.any():
        return binary * 255

    size = max(MIN_KERNEL, round(KERNEL_FRACTION * min(binary.shape)))
    size += 1 - size % 2  # odd, so the kernel has a centre
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.flatnonzero(areas >= MIN_REGION_FRACTION * areas.max())
        binary = np.isin(labels, keep).astype(np.uint8)

    binary = _fill_small_holes(binary, MAX_HOLE_FRACTION * binary.sum())
    return binary * 255


def _fill_small_holes(binary, max_area):
    """Fill unselected regions that don't touch the border and are smaller than ``max_area``."""
    import cv2
    import numpy as np

    count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - binary, connectivity=4)
    border = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])))
    filled = binary.copy()
    for label in range(1, count):
        if label not in border and stats[label, cv2.CC_STAT_AREA] < max_area:
            filled[labels == label] = 1
    return filled
