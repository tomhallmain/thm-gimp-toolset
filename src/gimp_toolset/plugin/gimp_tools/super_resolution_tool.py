"""
GIMP-specific wrapper for super resolution tool.
Handles GIMP UI and delegates AI processing to worker subprocess.
"""

import os
from gi.repository import GObject

from ...tools.base_tool import BaseAITool
from ..gimp_bridge import GimpBridge
from ..dialog_manager import DialogManager


class SuperResolutionTool(BaseAITool):
    """GIMP-specific wrapper for super resolution tool."""
    
    def get_properties(self):
        """Return GObject properties for this tool's UI."""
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
        """Return default values for this tool's parameters."""
        return {
            "scale-factor": 2.0,
            "model": "esrgan",
            "preserve-details": True,
        }
    
    def create_dialog(self, procedure, run_mode, image, n_drawables, drawables):
        """Create and show tool-specific dialog."""
        properties = self.get_properties()
        default_values = self.get_default_values()
        
        return DialogManager.create_parameter_dialog(
            title="Super Resolution / Upscale",
            properties=properties,
            default_values=default_values
        )
    
    def _load_results_to_gimp(self, image, output_files):
        """Load upscaled image back into GIMP as a new layer."""
        image_path = output_files.get("image")
        if not image_path or not os.path.exists(image_path):
            raise RuntimeError(f"Output image not found: {image_path}")
        
        layer_name = "Upscaled"
        layer = GimpBridge.load_image_as_layer(image, image_path, layer_name)
        if not layer:
            raise RuntimeError("Failed to load upscaled image as layer")

