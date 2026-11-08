"""
GIMP-specific wrapper for super resolution tool.
Handles GIMP UI and delegates AI processing to worker subprocess.
"""

import os
from gi.repository import GObject

from ...tools.base_tool import BaseTool
from ...tools import tool_params
from ..gimp_bridge import GimpBridge
from ..dialog_manager import DialogManager
from ..prompt_history_store import PromptHistoryStore
from ...utils.translations import _


class SuperResolutionTool(BaseTool):
    """GIMP-specific wrapper for super resolution tool."""

    HISTORY_TOOL_KEY = "super_resolution"
    EXPORT_SELECTED_LAYER = True
    # A 4x model on CPU on a large image can take many minutes.
    WORKER_TIMEOUT_SECONDS = 1800
    
    def get_properties(self):
        """Return GObject properties for this tool's UI."""
        return tool_params.properties("super-resolution", GObject.ParamFlags.READWRITE)

    def get_default_values(self):
        """Return default values for this tool's parameters."""
        return tool_params.defaults("super-resolution")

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

        result = DialogManager.create_parameter_dialog(
            title=_("Super Resolution / Upscale"),
            properties=properties,
            default_values=default_values,
            select_options=tool_params.select_options("super-resolution"),
        )

        if not result:
            return result

        try:
            history_store.record_request(result)
        except Exception:
            pass

        return result
    
    def _load_results_to_gimp(self, image, output_files):
        """Open the upscaled image in its own GIMP image window."""
        image_path = output_files.get("image")
        if not image_path or not os.path.exists(image_path):
            raise RuntimeError(_("Output image not found: {0}").format(image_path))
        
        # The result is larger than the source canvas, so it opens as a new image.
        GimpBridge.open_image_in_new_display(image_path)

