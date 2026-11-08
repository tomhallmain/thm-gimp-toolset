"""
Super-resolution tool.

This tool uses AI models to enhance image resolution and quality,
upscaling images while preserving details.
"""

import os
from gi.repository import GObject

from .base_tool import BaseTool
from ..utils.translations import _


class SuperResolutionTool(BaseTool):
    """AI-powered super-resolution/upscaling tool."""

    def get_properties(self):
        """
        Return GObject properties for this tool's UI.

        Returns:
            Dictionary mapping property names to GObject property definitions
        """
        return {
            "scale-factor": (
                float,
                "Scale Factor",
                "How much to upscale the image",
                2.0,
                1.5,
                4.0,
                0.5,
                GObject.ParamFlags.READWRITE,
            ),
            "model": (
                str,
                "Model",
                "AI model to use for upscaling",
                "esrgan",
                GObject.ParamFlags.READWRITE,
            ),
            "preserve-details": (
                bool,
                "Preserve Details",
                "Try to preserve fine details during upscaling",
                True,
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
            "scale-factor": 2.0,
            "model": "esrgan",
            "preserve-details": True,
        }

    def create_dialog(self, procedure, run_mode, image, n_drawables, drawables):
        """
        Create dialog specific to super-resolution.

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
            title="Super Resolution / Upscale",
            properties=properties,
            default_values=defaults,
            parent_window=None,
        )

        # Type conversion
        if result:
            if "scale-factor" in result and isinstance(result["scale-factor"], str):
                try:
                    result["scale-factor"] = float(result["scale-factor"])
                except (ValueError, TypeError):
                    result["scale-factor"] = defaults["scale-factor"]

            if "preserve-details" in result:
                if isinstance(result["preserve-details"], str):
                    result["preserve-details"] = result["preserve-details"].lower() in (
                        "true",
                        "1",
                        "yes",
                        "on",
                    )

        return result

    def process(self, image_path, parameters, output_dir):
        """
        Execute super-resolution upscaling.

        Args:
            image_path: Path to input image file
            parameters: Dictionary containing:
                - scale-factor: Upscaling factor (1.5-4.0)
                - model: Model name ("esrgan", "real-esrgan", etc.)
                - preserve-details: Whether to preserve fine details
            output_dir: Directory to save output files

        Returns:
            Dictionary mapping output type names to file paths
        """
        scale_factor = parameters.get("scale-factor", 2.0)
        model_name = parameters.get("model", "esrgan")
        preserve_details = parameters.get("preserve-details", True)

        # TODO: Implement actual super-resolution using AI models
        # For now, use simple bicubic upscaling as placeholder
        # This will be replaced with real AI models in future phases

        from PIL import Image
        import os

        if not os.path.exists(image_path):
            raise FileNotFoundError(_("Image file not found: {0}").format(image_path))

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(_("Failed to load image: {0}").format(e)) from e

        width, height = image.size
        if width == 0 or height == 0:
            raise RuntimeError(_("Invalid image dimensions"))

        # Simple upscaling (will be replaced with AI model)
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)

        # Use high-quality resampling
        resample_method = Image.LANCZOS if preserve_details else Image.BILINEAR
        upscaled = image.resize((new_width, new_height), resample=resample_method)

        # Save result
        output_path = os.path.join(output_dir, "upscaled.png")
        upscaled.save(output_path)

        return {
            "image": output_path,
            "scale-factor": scale_factor,
        }

    def _load_results_to_gimp(self, image, output_files):
        """
        Load upscaled image back into GIMP as a new layer.

        Args:
            image: GIMP image object
            output_files: Dictionary containing upscaled image path

        Raises:
            RuntimeError: If loading fails
        """
        from ..plugin.gimp_bridge import GimpBridge

        image_path = output_files.get("image")
        if not image_path:
            raise RuntimeError(_("No output image path in results"))

        if not os.path.exists(image_path):
            raise RuntimeError(_("Output image file not found: {0}").format(image_path))

        scale_factor = output_files.get("scale-factor", 2.0)
        layer_name = f"Upscaled {scale_factor}x"
        layer = GimpBridge.load_image_as_layer(image, image_path, layer_name)
        if not layer:
            raise RuntimeError(_("Failed to load upscaled image as layer"))

