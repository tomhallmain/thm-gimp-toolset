"""
Master plugin class that registers all AI tools for GIMP.

This plugin acts as a registry and dispatcher for all tools in the toolset,
allowing multiple tools to be exposed through a single plugin installation.
"""

import importlib
from gi.repository import Gimp, GObject, GLib


class ToolsetPlugin(Gimp.PlugIn):
    """Master plugin that registers all AI tools for GIMP."""

    # Tool registry - maps procedure names to tool modules
    _TOOL_REGISTRY = {
        "text-select": {
            "module": "gimp_toolset.tools.text_select",
            "class": "TextSelectTool",
            "menu_label": "Select by Text Prompt...",
            "menu_path": "<Image>/Filters/AI Tools/Selection/",
        },
        "remove-background": {
            "module": "gimp_toolset.tools.background_remove",
            "class": "BackgroundRemoveTool",
            "menu_label": "Remove Background...",
            "menu_path": "<Image>/Filters/AI Tools/Editing/",
        },
        "super-resolution": {
            "module": "gimp_toolset.tools.super_resolution",
            "class": "SuperResolutionTool",
            "menu_label": "Super Resolution / Upscale...",
            "menu_path": "<Image>/Filters/AI Tools/Enhancement/",
        },
    }

    def __init__(self):
        """Initialize the plugin."""
        super().__init__()

    def do_query_procedures(self):
        """Return list of all procedures exposed by this plugin."""
        return list(self._TOOL_REGISTRY.keys())

    def do_create_procedure(self, name):
        """Create a procedure for the requested tool."""
        if name not in self._TOOL_REGISTRY:
            return None

        tool_info = self._TOOL_REGISTRY[name]

        # Create procedure with dynamic properties
        procedure = Gimp.Procedure.new(
            self,
            name,
            Gimp.PDBProcType.PLUGIN,
            self._create_tool_runner(name),
            None,
        )
        procedure.set_menu_label(tool_info["menu_label"])
        procedure.set_documentation(
            f"AI-powered {name.replace('-', ' ')} tool",
            "Part of GIMP AI Toolset",
            name,
        )
        procedure.set_attribution("GIMP Toolset Plugin", "", "0.1.0")

        # Add to appropriate menu
        procedure.set_menu_path(tool_info["menu_path"])

        # Add standard arguments
        procedure.add_argument(
            Gimp.ProcedureArgument.new(
                "run-mode",
                Gimp.RunMode,
                "Run mode",
                "The run mode",
                Gimp.RunMode.INTERACTIVE,
            )
        )
        procedure.add_argument(
            Gimp.ProcedureArgument.new(
                "image",
                Gimp.Image,
                "Image",
                "Input image",
            )
        )
        procedure.add_argument(
            Gimp.ProcedureArgument.new(
                "drawables",
                Gimp.ObjectArray,
                "Drawables",
                "Input drawables",
            )
        )

        # Tool-specific properties will be added dynamically by the tool class
        # when it's instantiated

        procedure.add_return_value(
            Gimp.ProcedureArgument.new(
                "image",
                Gimp.Image,
                "Image",
                "Output image",
            )
        )

        return procedure

    def _create_tool_runner(self, tool_name):
        """
        Factory function that creates a closure for running a specific tool.

        Args:
            tool_name: Name of the tool to run

        Returns:
            Function that runs the tool
        """

        def tool_runner(procedure, run_mode, image, n_drawables, drawables, args, data):
            """Run the specified tool."""
            try:
                # Dynamically load the tool module
                tool_info = self._TOOL_REGISTRY[tool_name]
                module = importlib.import_module(tool_info["module"])
                tool_class = getattr(module, tool_info["class"])

                # Create tool instance and run it
                tool = tool_class()
                return tool.run(
                    procedure, run_mode, image, n_drawables, drawables, args, data
                )
            except Exception as e:
                error = GLib.Error.new_literal(
                    Gimp.PDBStatusType.EXECUTION_ERROR, str(e), 0
                )
                return procedure.new_return_values(
                    Gimp.PDBStatusType.EXECUTION_ERROR, error
                )

        return tool_runner

