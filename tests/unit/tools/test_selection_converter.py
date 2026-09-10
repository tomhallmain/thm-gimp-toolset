"""
Tests for selection converter module.
"""

import numpy as np
import pytest

from tests.helpers import box_mask
from thm_gimp_toolset.tools.selection_converter import (
    mask_to_polygon_coordinates,
    mask_to_selection_channel,
    simplify_polygon,
)


def test_mask_to_selection_channel():
    """Test conversion of mask to selection channel."""
    # Create a simple binary mask
    mask = np.array([[0, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 0]], dtype=np.uint8)

    selection = mask_to_selection_channel(mask)

    assert selection.shape == mask.shape
    assert selection.dtype == np.uint8
    assert np.all(selection[mask == 1] == 255)
    assert np.all(selection[mask == 0] == 0)


def test_mask_to_polygon_coordinates():
    """Test conversion of mask to polygon coordinates."""
    # Create a simple rectangular mask
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:6, 2:6] = 1

    polygons = mask_to_polygon_coordinates(mask)

    # Should return a list (may be empty in placeholder implementation)
    assert isinstance(polygons, list)


@pytest.mark.parametrize(
    "mask", [None, np.array([]), np.zeros((2, 2, 3))], ids=["none", "empty", "3d"]
)
def test_mask_to_polygon_coordinates_rejects_invalid_masks(mask):
    with pytest.raises(ValueError):
        mask_to_polygon_coordinates(mask)


def test_mask_to_polygon_coordinates_outlines_a_square():
    polygons = mask_to_polygon_coordinates(box_mask((20, 20), (5, 5, 15, 15)))

    assert polygons
    assert all(len(polygon) >= 3 for polygon in polygons)


def test_mask_to_polygon_coordinates_empty_selection():
    assert mask_to_polygon_coordinates(np.zeros((10, 10), dtype=np.uint8)) == []


def test_simplify_polygon_leaves_short_polygons_unchanged():
    polygon = [(0, 0), (5, 0), (5, 5)]
    assert simplify_polygon(polygon) == polygon


def test_simplify_polygon_drops_points_and_keeps_endpoints():
    # Holds for both the shapely path and the distance-based fallback.
    polygon = [(x, 0) for x in range(11)]

    simplified = simplify_polygon(polygon)

    assert len(simplified) < len(polygon)
    assert tuple(simplified[0]) == (0, 0)
    assert tuple(simplified[-1]) == (10, 0)
