"""
GIMP-specific utility functions.

This module contains helper functions for working with GIMP's API,
including image export, selection manipulation, and file handling.
"""

import tempfile
import os
from gi.repository import Gimp


def export_layer_to_temp_file(layer, suffix=".png"):
    """
    Export a GIMP layer to a temporary file.

    Args:
        layer: GIMP layer object
        suffix: File extension (default: ".png")

    Returns:
        Path to temporary file
    """
    # TODO: Implement proper layer export using GIMP's file procedures
    # This will use pdb.gimp_file_save() or similar
    temp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    temp_path = temp_file.name
    temp_file.close()
    return temp_path


def cleanup_temp_file(file_path):
    """
    Remove a temporary file if it exists.

    Args:
        file_path: Path to file to remove
    """
    if os.path.exists(file_path):
        try:
            os.unlink(file_path)
        except OSError:
            pass  # Ignore errors during cleanup

