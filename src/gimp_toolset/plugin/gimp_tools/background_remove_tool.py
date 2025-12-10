"""
GIMP-specific wrapper for background removal tool.
Handles GIMP UI and delegates AI processing to worker subprocess.
"""

import os
from gi.repository import GObject

from ...tools.base_tool import BaseAITool
from ..gimp_bridge import GimpBridge
from ..dialog_manager import DialogManager


class BackgroundRemoveTool(BaseAITool):
    """GIMP-specific wrapper for background removal tool."""
    
    def get_properties(self):
        """Return GObject properties for this tool's UI."""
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
        """Return default values for this tool's parameters."""
        return {
            "method": "auto",
            "replace-color": False,
            "background-color": "#FFFFFF",
            "edge-smoothing": 0.5,
        }
    
    def create_dialog(self, procedure, run_mode, image, n_drawables, drawables):
        """Create and show tool-specific dialog."""
        properties = self.get_properties()
        default_values = self.get_default_values()
        
        return DialogManager.create_parameter_dialog(
            title="Remove Background",
            properties=properties,
            default_values=default_values
        )
    
    def _load_results_to_gimp(self, image, output_files):
        """Load processed image back into GIMP as a new layer."""
        image_path = output_files.get("image")
        if not image_path or not os.path.exists(image_path):
            raise RuntimeError(f"Output image not found: {image_path}")
        
        layer_name = "Background Removed"
        layer = GimpBridge.load_image_as_layer(image, image_path, layer_name)
        if not layer:
            raise RuntimeError("Failed to load processed image as layer")

