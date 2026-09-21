"""
GIMP wrapper for Randomize Filters: dialog and procedure arguments around
``gegl_randomize.randomize_filters``, which does the work inside GIMP.
"""

from gi.repository import Gimp, GObject

from ...tools.base_tool import BaseTool, ToolUserError
from ...tools.gegl_randomizer import MAX_INTENSITY, MIN_INTENSITY
from ..dialog_manager import DialogManager
from ..gegl_randomize import MAX_SEED, RandomizeError, randomize_filters


class RandomizeFiltersTool(BaseTool):
    """Apply 1-4 random GEGL filters that keep the image recognisable."""

    TITLE = "Randomize Filters"
    failure_prefix = "Randomize Filters failed"

    def get_properties(self):
        """Return GObject properties for this tool's UI."""
        return {
            "intensity": (
                float,
                "Intensity",
                "Strength of every filter; lower values stay closer to the original",
                1.0,
                MIN_INTENSITY,
                MAX_INTENSITY,
                0.05,
                GObject.ParamFlags.READWRITE,
            ),
            "seed": (
                int,
                "Seed",
                "0 picks a new random seed; the seed used is shown in the new layer's name",
                0,
                0,
                MAX_SEED,
                1,
                GObject.ParamFlags.READWRITE,
            ),
            "new-layer": (
                bool,
                "New Layer",
                "Apply to a copy of the layer, leaving the original untouched",
                True,
                GObject.ParamFlags.READWRITE,
            ),
            "merge-filters": (
                bool,
                "Merge Filters",
                "Bake the filters into the pixels instead of keeping them editable",
                False,
                GObject.ParamFlags.READWRITE,
            ),
        }

    def get_default_values(self):
        """Return default values for this tool's parameters."""
        return {name: definition[3] for name, definition in self.get_properties().items()}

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
