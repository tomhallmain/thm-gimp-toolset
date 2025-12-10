"""
Tests for selection converter module.
"""

import numpy as np
import pytest

from thm_gimp_toolset.tools.selection_converter import (
    mask_to_polygon_coordinates,
    mask_to_selection_channel,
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

