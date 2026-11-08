"""
Background removal tool.

This tool uses AI models to automatically remove backgrounds from images,
creating transparent backgrounds or replacing them with solid colors.
"""

import os
from gi.repository import GObject

from .base_tool import BaseTool
from ..utils.translations import _


class BackgroundRemoveTool(BaseTool):
    """AI-powered background removal tool."""

    def get_properties(self):
        """
        Return GObject properties for this tool's UI.

        Returns:
            Dictionary mapping property names to GObject property definitions
        """
        return {
            "method": (
                str,
                "Removal Method",
                "Method for background removal",
                "auto",
                GObject.ParamFlags.READWRITE,
            ),
            "replace-color": (
                bool,
                "Replace with color",
                "Replace background with solid color instead of transparency",
                False,
                GObject.ParamFlags.READWRITE,
            ),
            "background-color": (
                str,
                "Background Color",
                "Color to use if replacing background (hex format)",
                "#FFFFFF",
                GObject.ParamFlags.READWRITE,
            ),
            "edge-smoothing": (
                float,
                "Edge Smoothing",
                "Amount of edge smoothing to apply",
                0.5,
                0.0,
                1.0,
                0.1,
                GObject.ParamFlags.READWRITE,
            ),
        }

    def get_default_values(self):
        """
        Return default values for this tool's parameters.

        Returns:
            Dictionary mapping parameter names to default values
        """
        return {
            "method": "auto",
            "replace-color": False,
            "background-color": "#FFFFFF",
            "edge-smoothing": 0.5,
        }

    def create_dialog(self, procedure, run_mode, image, n_drawables, drawables):
        """
        Create dialog specific to background removal.

        Args:
            procedure: GIMP procedure object
            run_mode: GIMP run mode
            image: GIMP image object
            n_drawables: Number of drawables
            drawables: List of drawable objects

        Returns:
            Dictionary of parameters from dialog, or None if cancelled
        """
        from ..plugin.dialog_manager import DialogManager

        # Get properties and defaults
        properties = self.get_properties()
        defaults = self.get_default_values()

        # Create dialog
        result = DialogManager.create_parameter_dialog(
            title="Remove Background",
            properties=properties,
            default_values=defaults,
            parent_window=None,
        )

        # Type conversion
        if result:
            if "edge-smoothing" in result and isinstance(result["edge-smoothing"], str):
                try:
                    result["edge-smoothing"] = float(result["edge-smoothing"])
                except (ValueError, TypeError):
                    result["edge-smoothing"] = defaults["edge-smoothing"]

            if "replace-color" in result:
                if isinstance(result["replace-color"], str):
                    result["replace-color"] = result["replace-color"].lower() in (
                        "true",
                        "1",
                        "yes",
                        "on",
                    )

        return result

    def process(self, image_path, parameters, output_dir):
        """
        Execute background removal.

        Args:
            image_path: Path to input image file
            parameters: Dictionary containing:
                - method: Removal method ("auto", "semantic", "edge-based")
                - replace-color: Whether to replace with color
                - background-color: Color hex code if replacing
                - edge-smoothing: Smoothing amount (0.0-1.0)
            output_dir: Directory to save output files

        Returns:
            Dictionary mapping output type names to file paths
        """
        method = parameters.get("method", "auto")
        replace_color = parameters.get("replace-color", False)
        bg_color = parameters.get("background-color", "#FFFFFF")
        smoothing = parameters.get("edge-smoothing", 0.5)

        # TODO: Implement actual background removal using AI models
        # For now, this is a placeholder that can be enhanced with real AI models
        # Potential models: REMBG, U2Net, or similar segmentation models

        # Placeholder: Load image and create a simple mask
        from PIL import Image
        import numpy as np
        import os

        if not os.path.exists(image_path):
            raise FileNotFoundError(_("Image file not found: {0}").format(image_path))

        try:
            image = Image.open(image_path).convert("RGBA")
        except Exception as e:
            raise RuntimeError(_("Failed to load image: {0}").format(e)) from e

        width, height = image.size
        if width == 0 or height == 0:
            raise RuntimeError(_("Invalid image dimensions"))

        # Create a simple mask (center region is foreground)
        # This will be replaced with real AI-based background removal
        mask = np.zeros((height, width), dtype=np.uint8)
        margin_h, margin_w = int(height * 0.2), int(width * 0.2)
        mask[margin_h : height - margin_h, margin_w : width - margin_w] = 255

        # Apply mask to create transparent background
        image_array = np.array(image)
        alpha_channel = mask
        image_array[:, :, 3] = alpha_channel

        # If replacing with color, blend with background color
        if replace_color:
            # Parse hex color
            bg_rgb = tuple(int(bg_color[i : i + 2], 16) for i in (1, 3, 5))
            bg_array = np.zeros_like(image_array)
            bg_array[:, :, :3] = bg_rgb
            bg_array[:, :, 3] = 255

            # Blend foreground and background based on mask
            mask_normalized = mask.astype(np.float32) / 255.0
            mask_3d = np.stack([mask_normalized] * 4, axis=2)
            image_array = (image_array * mask_3d + bg_array * (1 - mask_3d)).astype(
                np.uint8
            )

        # Save result
        result_image = Image.fromarray(image_array, mode="RGBA")
        output_path = os.path.join(output_dir, "background_removed.png")
        result_image.save(output_path)

        # Save mask separately
        mask_image = Image.fromarray(mask, mode="L")
        mask_path = os.path.join(output_dir, "background_mask.png")
        mask_image.save(mask_path)

        return {
            "image": output_path,
            "mask": mask_path,
        }

    def _load_results_to_gimp(self, image, output_files):
        """
        Load processed image back into GIMP as a new layer.

        Args:
            image: GIMP image object
            output_files: Dictionary containing processed image path

        Raises:
            RuntimeError: If loading fails
        """
        from ..plugin.gimp_bridge import GimpBridge

        image_path = output_files.get("image")
        if not image_path:
            raise RuntimeError(_("No output image path in results"))

        if not os.path.exists(image_path):
            raise RuntimeError(_("Output image file not found: {0}").format(image_path))

        # Load as new layer
        layer = GimpBridge.load_image_as_layer(
            image, image_path, "Background Removed"
        )
        if not layer:
            raise RuntimeError(_("Failed to load processed image as layer"))

