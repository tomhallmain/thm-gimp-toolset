"""
GIMP wrapper for Randomize Filters: dialog and procedure arguments around
``gegl_randomize.randomize_filters``, which does the work inside GIMP.
"""

from gi.repository import Gimp, GObject

from ...tools.base_tool import BaseTool, ToolUserError
from ...tools import tool_params
from ..dialog_manager import DialogManager
from ..gegl_randomize import RandomizeError, randomize_filters
from ...utils.translations import _


class RandomizeFiltersTool(BaseTool):
    """Apply 1-4 random GEGL filters that keep the image recognisable."""

    TITLE = _("Randomize Filters")
    failure_prefix = _("Randomize Filters failed")

    def get_properties(self):
        """Return GObject properties for this tool's UI."""
        return tool_params.properties("randomize-filters", GObject.ParamFlags.READWRITE)

    def get_default_values(self):
        """Return default values for this tool's parameters."""
        return tool_params.defaults("randomize-filters")

    def create_dialog(self, procedure, run_mode, image, n_drawables, drawables):
        """Show the parameter dialog; None if cancelled."""
        return DialogManager.create_parameter_dialog(
            title=self.TITLE,
            properties=self.get_properties(),
            default_values=self.get_default_values(),
        )

    def _process(self, image, drawables, parameters):
        """Apply the filters in-process; no worker subprocess."""
        try:
            randomize_filters(
                image,
                drawables[0],
                intensity=parameters["intensity"],
                seed=parameters["seed"],
                new_layer=parameters["new-layer"],
                merge_filters=parameters["merge-filters"],
            )
        except RandomizeError as e:
            raise ToolUserError(self.TITLE, str(e)) from e
        Gimp.displays_flush()
