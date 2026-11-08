"""
GIMP-specific wrapper for background removal tool.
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


class BackgroundRemoveTool(BaseTool):
    """GIMP-specific wrapper for background removal tool."""
    
    HISTORY_TOOL_KEY = "background_remove"
    EXPORT_SELECTED_LAYER = True
    # A first run can download the model; BiRefNet weights are large.
    WORKER_TIMEOUT_SECONDS = 900
    
    def get_properties(self):
        """Return GObject properties for this tool's UI."""
        return tool_params.properties("remove-background", GObject.ParamFlags.READWRITE)

    def get_default_values(self):
        """Return default values for this tool's parameters."""
        return tool_params.defaults("remove-background")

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

        result = DialogManager.create_parameter_dialog(
            title=_("Remove Background"),
            properties=properties,
            default_values=default_values,
            select_options=tool_params.select_options("remove-background"),
        )

        if not result:
            return result

        try:
            history_store.record_request(result)
        except Exception:
            pass

        return result
    
    def _load_results_to_gimp(self, image, output_files):
        """Load processed image back into GIMP as a new layer."""
        image_path = output_files.get("image")
        if not image_path or not os.path.exists(image_path):
            raise RuntimeError(_("Output image not found: {0}").format(image_path))
        
        layer_name = _("Background Removed")
        # The input was the selected layer alone, so the result goes where that layer is.
        offsets = GimpBridge.drawable_offsets(self.drawable)
        layer = GimpBridge.load_image_as_layer(image, image_path, layer_name, offsets=offsets)
        if not layer:
            raise RuntimeError(_("Failed to load processed image as layer"))

