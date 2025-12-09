"""
GIMP API interaction utilities.

This module provides helper functions for common GIMP operations
like saving layers, creating selections, and loading images.
"""

import os
from gi.repository import Gimp, GObject


class GimpBridge:
    """Bridge class for GIMP API interactions."""

    @staticmethod
    def _get_pdb():
        """Get the GIMP PDB (Procedure Database) instance."""
        return Gimp.get_pdb()

    @staticmethod
    def save_layer_to_file(image, drawable, file_path):
        """
        Save a GIMP layer to a PNG file.

        Args:
            image: GIMP image object
            drawable: GIMP drawable object
            file_path: Path to save the file

        Returns:
            True if successful, False otherwise
        """
        try:
            pdb = GimpBridge._get_pdb()

            # Use file-png-save procedure to save as PNG
            # Parameters: run-mode, image, drawable, filename, raw-filename
            config = pdb.run_procedure(
                "file-png-save",
                [
                    GObject.Value(Gimp.RunMode, Gimp.RunMode.NONINTERACTIVE),
                    GObject.Value(Gimp.Image, image),
                    GObject.Value(Gimp.Drawable, drawable),
                    GObject.Value(str, file_path),
                    GObject.Value(str, file_path),  # raw-filename (same as filename)
                    GObject.Value(bool, False),  # interlace
                    GObject.Value(int, 0),  # compression (0-9)
                    GObject.Value(bool, False),  # bkgd
                    GObject.Value(bool, False),  # gamma
                    GObject.Value(bool, False),  # offs
                    GObject.Value(bool, False),  # phys
                    GObject.Value(bool, False),  # time
                ],
            )

            success = config.index(0).get_boolean()
            return success

        except Exception as e:
            print(f"Error saving layer to file: {e}")
            return False

    @staticmethod
    def create_selection_from_polygons(image, polygons, operation=Gimp.ChannelOps.ADD):
        """
        Create a GIMP selection from polygon coordinates.

        Args:
            image: GIMP image object
            polygons: List of polygons, where each polygon is a list of (x, y) tuples
            operation: Selection operation (ADD, SUBTRACT, REPLACE, INTERSECT)
                      Default is ADD to combine multiple polygons

        Raises:
            ValueError: If polygons list is empty or invalid
            RuntimeError: If selection creation fails
        """
        if not polygons:
            raise ValueError("Cannot create selection from empty polygon list")

        if not image:
            raise ValueError("Invalid image object")

        valid_polygons = [p for p in polygons if p and len(p) >= 3]
        if not valid_polygons:
            raise ValueError("No valid polygons (need at least 3 points each)")

        try:
            pdb = GimpBridge._get_pdb()

            # First polygon replaces the selection, subsequent ones add to it
            for i, polygon in enumerate(valid_polygons):

                # Convert polygon to flat array [x1, y1, x2, y2, ...]
                points = []
                for x, y in polygon:
                    points.append(float(x))
                    points.append(float(y))

                # Determine operation: first polygon replaces, others add
                op = Gimp.ChannelOps.REPLACE if i == 0 else operation

                # Use gimp-image-select-polygon procedure
                # Parameters: run-mode, image, operation, num-points, points
                # Points need to be passed as a flat array
                import array
                points_array = array.array('d', points)  # 'd' for double/float
                
                config = pdb.run_procedure(
                    "gimp-image-select-polygon",
                    [
                        GObject.Value(Gimp.RunMode, Gimp.RunMode.NONINTERACTIVE),
                        GObject.Value(Gimp.Image, image),
                        GObject.Value(int, op),
                        GObject.Value(int, len(polygon)),
                        GObject.Value(type(points_array), points_array),
                    ],
                )

        except Exception as e:
            error_msg = f"Failed to create selection from polygons: {e}"
            print(error_msg)
            raise RuntimeError(error_msg) from e

    @staticmethod
    def create_selection_from_mask(image, mask_path):
        """
        Create a GIMP selection from a mask file.

        This method delegates to the simplified implementation which is
        more reliable for binary masks.

        Args:
            image: GIMP image object
            mask_path: Path to mask image file (grayscale image)
        """
        # Use the simplified method which works well for binary masks
        GimpBridge.create_selection_from_mask_file_simple(image, mask_path)

    @staticmethod
    def load_image_as_layer(image, file_path, layer_name=None):
        """
        Load an image file as a new layer.

        Args:
            image: GIMP image object
            file_path: Path to image file
            layer_name: Optional name for the new layer

        Returns:
            New layer object, or None if failed

        Raises:
            FileNotFoundError: If file doesn't exist
            RuntimeError: If loading fails
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Image file not found: {file_path}")

        if not image:
            raise ValueError("Invalid image object")

        try:
            pdb = GimpBridge._get_pdb()

            # Use gimp-file-load-layer procedure
            # Parameters: run-mode, image, filename, raw-filename
            config = pdb.run_procedure(
                "gimp-file-load-layer",
                [
                    GObject.Value(Gimp.RunMode, Gimp.RunMode.NONINTERACTIVE),
                    GObject.Value(Gimp.Image, image),
                    GObject.Value(str, file_path),
                    GObject.Value(str, file_path),
                ],
            )

            if config.length() > 0:
                layer = config.index(0).get_layer()
                if layer and layer_name:
                    layer.set_name(layer_name)
                return layer

            return None

        except Exception as e:
            print(f"Error loading image as layer: {e}")
            return None

    @staticmethod
    def create_selection_from_mask_file_simple(image, mask_path):
        """
        Simplified version: Create selection by loading mask and using threshold.

        This is a simpler alternative that loads the mask, converts it to a selection
        using threshold, which works well for binary masks.

        Args:
            image: GIMP image object
            mask_path: Path to mask image file

        Raises:
            FileNotFoundError: If mask file doesn't exist
            RuntimeError: If selection creation fails
        """
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Mask file not found: {mask_path}")

        if not image:
            raise ValueError("Invalid image object")

        try:
            pdb = GimpBridge._get_pdb()

            # Load the mask as a layer
            layer = GimpBridge.load_image_as_layer(image, mask_path, "Mask")
            if not layer:
                raise RuntimeError("Failed to load mask as layer")

            # Select all non-transparent/non-black pixels
            # Use gimp-by-color-select to select white/light pixels
            pdb.run_procedure(
                "gimp-by-color-select",
                [
                    GObject.Value(Gimp.Drawable, layer),
                    GObject.Value(Gimp.RGB, Gimp.RGB(1.0, 1.0, 1.0)),  # White
                    GObject.Value(float, 10.0),  # Threshold
                    GObject.Value(int, Gimp.ChannelOps.REPLACE),  # Operation
                    GObject.Value(bool, False),  # Antialias
                    GObject.Value(float, 0.0),  # Feather
                    GObject.Value(bool, False),  # Sample merged
                ],
            )

            # Remove the temporary mask layer
            pdb.run_procedure(
                "gimp-image-remove-layer",
                [
                    GObject.Value(Gimp.Image, image),
                    GObject.Value(Gimp.Layer, layer),
                ],
            )

        except Exception as e:
            error_msg = f"Failed to create selection from mask: {e}"
            print(error_msg)
            raise RuntimeError(error_msg) from e
