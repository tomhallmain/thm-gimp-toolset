"""
Master plugin class that registers all tools for GIMP 3.0.

This plugin acts as a registry and dispatcher for all tools in the toolset,
allowing multiple tools to be exposed through a single plugin installation.

Follows the official GIMP 3.0 Python plugin structure.
"""

import importlib
import sys

import gi
gi.require_version('Gimp', '3.0')
from gi.repository import Gimp
gi.require_version('GimpUi', '3.0')
from gi.repository import GimpUi
from gi.repository import GLib

from ..utils.logging_setup import get_logger
from ..utils.translations import _

logger = get_logger("plugin.toolset_plugin")


class ToolsetPlugin(Gimp.PlugIn):
    """Master plugin that registers all tools for GIMP 3.0."""

    # Tool registry - maps procedure names to tool modules
    # These are GIMP-specific wrappers in plugin/gimp_tools/
    _TOOL_REGISTRY = {
        "text-select": {
            "module": "thm_gimp_toolset.plugin.gimp_tools.text_select_tool",
            "class": "TextSelectTool",
            "menu_label": _("Select by Text Prompt..."),
            "menu_path": "<Image>/Tools/THM GIMP Toolset/",
        },
        "remove-background": {
            "module": "thm_gimp_toolset.plugin.gimp_tools.background_remove_tool",
            "class": "BackgroundRemoveTool",
            "menu_label": _("Remove Background..."),
            "menu_path": "<Image>/Tools/THM GIMP Toolset/",
        },
        "super-resolution": {
            "module": "thm_gimp_toolset.plugin.gimp_tools.super_resolution_tool",
            "class": "SuperResolutionTool",
            "menu_label": _("Super Resolution / Upscale..."),
            "menu_path": "<Image>/Tools/THM GIMP Toolset/",
        },
        "randomize-filters": {
            "module": "thm_gimp_toolset.plugin.gimp_tools.randomize_filters_tool",
            "class": "RandomizeFiltersTool",
            "menu_label": _("Randomize Filters..."),
            "menu_path": "<Image>/Tools/THM GIMP Toolset/",
        },
    }

    def do_query_procedures(self):
        """Return list of all procedures exposed by this plugin."""
        procedures = list(self._TOOL_REGISTRY.keys())
        logger.debug(_("do_query_procedures() called, returning {0} procedures: {1}").format(len(procedures), procedures))
        return procedures

    def do_set_i18n(self, name):
        """
        Disable GIMP's own gettext lookup for this plug-in: labels are
        translated in Python with ``_()`` before they are registered.
        """
        return False

    def do_create_procedure(self, name):
        """Create a procedure for the requested tool."""
        logger.debug(_("do_create_procedure() called with name: {0}").format(name))
        if name not in self._TOOL_REGISTRY:
            logger.warning(_("Unknown procedure name requested: {0}").format(name))
            return None

        tool_info = self._TOOL_REGISTRY[name]
        logger.debug(_("Creating procedure for tool: {0} (module: {1}, class: {2})").format(
            name, tool_info["module"], tool_info["class"]
        ))

        # Create procedure using Gimp.ImageProcedure.new (GIMP 3.0 style)
        procedure = Gimp.ImageProcedure.new(
            self,
            name,
            Gimp.PDBProcType.PLUGIN,
            self._create_tool_runner(name),
            None,
        )

        # Set procedure properties
        procedure.set_image_types("*")  # Accept any image type
        procedure.set_menu_label(tool_info["menu_label"])
        procedure.add_menu_path(tool_info["menu_path"])
        logger.info(_("Setting menu path: {0}").format(tool_info["menu_path"]))

        # A failure here leaves the procedure usable interactively.
        try:
            self._add_arguments(procedure, self._load_tool_class(name)().get_properties())
        except Exception as e:
            logger.warning(_("Could not register arguments for '{0}': {1}").format(name, e))

        procedure.set_documentation(
            _("{0} tool").format(name.replace("-", " ")),
            _("Part of THM GIMP Toolset"),
            name,
        )
        procedure.set_attribution("THM GIMP Toolset Plugin", "", "0.1.0")

        logger.info(_("Successfully created procedure '{0}' with menu path: {1}").format(name, tool_info["menu_path"]))
        return procedure

    def _load_tool_class(self, tool_name):
        """Import and return the GIMP tool wrapper class registered for ``tool_name``."""
        tool_info = self._TOOL_REGISTRY[tool_name]
        logger.debug(_("Loading {0} from {1}").format(tool_info["class"], tool_info["module"]))
        module = importlib.import_module(tool_info["module"])
        return getattr(module, tool_info["class"])

    @staticmethod
    def _add_arguments(procedure, properties):
        """
        Register a tool's parameters as procedure arguments, so scripted and
        Repeat Last runs can pass them. Property tuples are
        (type, nick, blurb, default, [min, max, step,] flags); "select"
        entries are dialog-only and are skipped.
        """
        for name, definition in properties.items():
            kind, nick, blurb, default = definition[:4]
            flags = definition[-1]
            if kind is str:
                procedure.add_string_argument(name, nick, blurb, default, flags)
            elif kind is float:
                minimum, maximum = definition[4], definition[5]
                procedure.add_double_argument(name, nick, blurb, minimum, maximum, default, flags)
            elif kind is int:
                minimum, maximum = definition[4], definition[5]
                procedure.add_int_argument(name, nick, blurb, minimum, maximum, default, flags)
            elif kind is bool:
                procedure.add_boolean_argument(name, nick, blurb, default, flags)

    def _create_tool_runner(self, tool_name):
        """
        Factory function that creates a closure for running a specific tool.

        Args:
            tool_name: Name of the tool to run

        Returns:
            Function that runs the tool (GIMP 3.0 signature)
        """

        def tool_runner(procedure, run_mode, image, drawables, config, run_data):
            """
            Run the specified tool.
            
            GIMP 3.0 signature: (procedure, run_mode, image, drawables, config, run_data)
            Tools currently use: (procedure, run_mode, image, n_drawables, drawables, args, data)
            We adapt between the two signatures here.
            """
            logger.info(_("tool_runner() called for tool: {0}, run_mode: {1}").format(tool_name, run_mode))
            try:
                # Dynamically load the tool module
                tool_info = self._TOOL_REGISTRY[tool_name]
                tool_class = self._load_tool_class(tool_name)

                # Create tool instance
                logger.debug(_("Instantiating {0}").format(tool_info["class"]))
                tool = tool_class()
                logger.info(_("Running tool: {0}").format(tool_name))

                # Adapt GIMP 3.0 signature to tool's expected signature
                # GIMP 3.0: drawables is already an array, config replaces args, run_data replaces data
                # Tools expect: n_drawables (int), drawables (array), args, data
                n_drawables = len(drawables) if drawables else 0
                
                # Call tool with adapted signature
                return tool.run(
                    procedure, run_mode, image, n_drawables, drawables, config, run_data
                )
            except Exception as e:
                logger.error(_("Error running tool {0}: {1}").format(tool_name, e), exc_info=True)
                Gimp.message(_("Error in {0}: {1}").format(tool_name, e))
                return procedure.new_return_values(
                    Gimp.PDBStatusType.EXECUTION_ERROR,
                    GLib.Error()
                )

        return tool_runner
