"""
GIMP-specific wrapper for super resolution tool.
Handles GIMP UI and delegates AI processing to worker subprocess.
"""

import os
from gi.repository import GObject

from ...tools.base_tool import BaseTool
from ..gimp_bridge import GimpBridge
from ..dialog_manager import DialogManager
from ..prompt_history_store import PromptHistoryStore


class SuperResolutionTool(BaseTool):
    """GIMP-specific wrapper for super resolution tool."""
    
    HISTORY_PARAM_NAME = "model-history"
    HISTORY_TOOL_KEY = "super_resolution"
    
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
                "Model to use for upscaling",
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

        history_store = PromptHistoryStore(
            tool_key=self.HISTORY_TOOL_KEY,
            primary_field="model",
        )

        # Pre-populate all known fields from the last request.
        most_recent = history_store.get_most_recent_request()
        if most_recent:
            for key in default_values:
                if key in most_recent:
                    default_values[key] = most_recent[key]

        # Optional dropdown for quick model reuse.
        properties[self.HISTORY_PARAM_NAME] = (
            "select",
            "Model History",
            "Select a previously used model (optional)",
            "",
            GObject.ParamFlags.READWRITE,
        )
        default_values[self.HISTORY_PARAM_NAME] = ""
        model_options = [""] + history_store.get_most_frequent_values(
            limit=history_store.max_display_entries
        )

        result = DialogManager.create_parameter_dialog(
            title="Super Resolution / Upscale",
            properties=properties,
            default_values=default_values,
            select_options={self.HISTORY_PARAM_NAME: model_options},
            linked_fields={
                self.HISTORY_PARAM_NAME: {
                    "target": "model",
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
        """Load upscaled image back into GIMP as a new layer."""
        image_path = output_files.get("image")
        if not image_path or not os.path.exists(image_path):
            raise RuntimeError(f"Output image not found: {image_path}")
        
        layer_name = "Upscaled"
        layer = GimpBridge.load_image_as_layer(image, image_path, layer_name)
        if not layer:
            raise RuntimeError("Failed to load upscaled image as layer")

