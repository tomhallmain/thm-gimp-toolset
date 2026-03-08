"""
GIMP-specific wrapper for background removal tool.
Handles GIMP UI and delegates AI processing to worker subprocess.
"""

import os
from gi.repository import GObject

from ...tools.base_tool import BaseTool
from ..gimp_bridge import GimpBridge
from ..dialog_manager import DialogManager
from ..prompt_history_store import PromptHistoryStore


class BackgroundRemoveTool(BaseTool):
    """GIMP-specific wrapper for background removal tool."""
    
    HISTORY_PARAM_NAME = "method-history"
    HISTORY_TOOL_KEY = "background_remove"
    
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

        history_store = PromptHistoryStore(
            tool_key=self.HISTORY_TOOL_KEY,
            primary_field="method",
        )

        # Pre-populate all known fields from the last request.
        most_recent = history_store.get_most_recent_request()
        if most_recent:
            for key in default_values:
                if key in most_recent:
                    default_values[key] = most_recent[key]

        # Optional dropdown for quick method reuse.
        properties[self.HISTORY_PARAM_NAME] = (
            "select",
            "Method History",
            "Select a previously used removal method (optional)",
            "",
            GObject.ParamFlags.READWRITE,
        )
        default_values[self.HISTORY_PARAM_NAME] = ""
        method_options = [""] + history_store.get_most_frequent_values(
            limit=history_store.max_display_entries
        )

        result = DialogManager.create_parameter_dialog(
            title="Remove Background",
            properties=properties,
            default_values=default_values,
            select_options={self.HISTORY_PARAM_NAME: method_options},
            linked_fields={
                self.HISTORY_PARAM_NAME: {
                    "target": "method",
                    "ignore_empty": True,
                }
            },
        )

        if not result:
            return result

        result.pop(self.HISTORY_PARAM_NAME, None)

        try:
            history_store.record_request(result)
        except Exception:
            pass

        return result
    
    def _load_results_to_gimp(self, image, output_files):
        """Load processed image back into GIMP as a new layer."""
        image_path = output_files.get("image")
        if not image_path or not os.path.exists(image_path):
            raise RuntimeError(f"Output image not found: {image_path}")
        
        layer_name = "Background Removed"
        layer = GimpBridge.load_image_as_layer(image, image_path, layer_name)
        if not layer:
            raise RuntimeError("Failed to load processed image as layer")

