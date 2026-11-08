"""
Convert segmentation masks to GIMP selection polygons.

This module handles the conversion from numpy mask arrays to
polygon coordinates that GIMP can use for selections.

Note: numpy is imported lazily to avoid loading it in GIMP's Python process.
"""

from __future__ import annotations  # Defer evaluation of type hints

from typing import List, Tuple, Any

from ..utils.translations import _


def mask_to_polygon_coordinates(mask, simplify: bool = True) -> List[List[Tuple[int, int]]]:
    # Lazy import numpy - only when actually converting
    import numpy as np
    """
    Convert a binary mask to polygon coordinates.

    Args:
        mask: Binary mask array (H, W) with values 0-255
        simplify: Whether to simplify polygons (default: True)

    Returns:
        List of polygons, where each polygon is a list of (x, y) tuples

    Raises:
        ValueError: If mask is invalid or empty
    """
    if mask is None:
        raise ValueError(_("Mask cannot be None"))

    if mask.size == 0:
        raise ValueError(_("Mask cannot be empty"))

    if len(mask.shape) != 2:
        raise ValueError(_("Mask must be 2D array, got shape {0}").format(mask.shape))

    polygons = []
    
    # Normalize mask to binary (0 or 1)
    if mask.max() > 1:
        binary_mask = (mask > 127).astype(np.uint8)
    else:
        binary_mask = (mask > 0.5).astype(np.uint8)
    
    # Try to use scikit-image for contour detection
    try:
        from skimage import measure
        
        # Find contours at 0.5 threshold
        contours = measure.find_contours(binary_mask, 0.5)
        
        for contour in contours:
            # Convert contour to polygon coordinates
            # Note: find_contours returns (row, col) = (y, x), so we swap
            polygon = [(int(x), int(y)) for y, x in contour]
            
            # Ensure polygon is closed (first point == last point)
            if len(polygon) > 0 and polygon[0] != polygon[-1]:
                polygon.append(polygon[0])
            
            # Simplify if requested
            if simplify and len(polygon) > 3:
                polygon = simplify_polygon(polygon)
            
            # Only add polygons with at least 3 points
            if len(polygon) >= 3:
                polygons.append(polygon)
    
    except ImportError:
        # Fallback: use OpenCV if available
        try:
            import cv2
            
            # Find contours
            contours, _hierarchy = cv2.findContours(
                binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            for contour in contours:
                # Convert contour to polygon
                polygon = [(int(point[0][0]), int(point[0][1])) for point in contour]
                
                if simplify and len(polygon) > 3:
                    polygon = simplify_polygon(polygon)
                
                if len(polygon) >= 3:
                    polygons.append(polygon)
        
        except ImportError:
            # No contour libraries available - return empty list
            # This maintains backward compatibility
            pass
    
    return polygons


def simplify_polygon(polygon: List[Tuple[int, int]], tolerance: float = 2.0) -> List[Tuple[int, int]]:
    """
    Simplify a polygon using Douglas-Peucker algorithm.

    Args:
        polygon: List of (x, y) coordinates
        tolerance: Simplification tolerance

    Returns:
        Simplified polygon
    """
    if len(polygon) <= 3:
        return polygon
    
    # Try to use shapely for simplification
    try:
        from shapely.geometry import LineString
        
        # Create LineString and simplify
        line = LineString(polygon)
        simplified = line.simplify(tolerance, preserve_topology=True)
        
        # Convert back to list of tuples
        if simplified.geom_type == 'LineString':
            return list(simplified.coords)
        elif simplified.geom_type == 'Polygon':
            return list(simplified.exterior.coords)
        else:
            return polygon
    
    except ImportError:
        # Fallback: simple distance-based simplification
        if len(polygon) <= 4:
            return polygon
        
        simplified = [polygon[0]]
        for i in range(1, len(polygon) - 1):
            # Calculate distance from previous point
            prev_x, prev_y = simplified[-1]
            curr_x, curr_y = polygon[i]
            dist = ((curr_x - prev_x) ** 2 + (curr_y - prev_y) ** 2) ** 0.5
            
            # Keep point if distance is significant
            if dist > tolerance:
                simplified.append(polygon[i])
        
        # Always include last point
        if len(simplified) == 0 or simplified[-1] != polygon[-1]:
            simplified.append(polygon[-1])
        
        return simplified


def mask_to_selection_channel(mask) -> Any:
    """
    Convert mask to GIMP selection channel format.

    Args:
        mask: Binary mask array (numpy array)

    Returns:
        Selection channel array (0-255, where 255 is fully selected)
    """
    # Lazy import numpy - only when actually converting
    import numpy as np
    # Convert binary mask to 8-bit selection channel
    selection_channel = (mask * 255).astype(np.uint8)
    return selection_channel

