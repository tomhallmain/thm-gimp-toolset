"""
Minimal test plugin for GIMP 3.0.

This is a simple plugin that extends Gimp.PlugIn to test plugin loading.
It has minimal functionality - just logs and registers a simple procedure.
"""

from gi.repository import Gimp, GObject, GLib

# Try to import logging, but don't fail if it's not available
try:
    import sys
    from pathlib import Path
    # Add project src to path for logging
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root / "src"))
    from gimp_toolset.utils.logging_setup import get_logger
    logger = get_logger("test_plugin")
except ImportError:
    # Fallback if logging not available
    import logging
    logger = logging.getLogger("test_plugin")
    logger.setLevel(logging.DEBUG)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(handler)


class TestPlugin(Gimp.PlugIn):
    """Minimal test plugin for GIMP 3.0."""
    
    def __init__(self):
        """Initialize the plugin."""
        logger.info("TestPlugin.__init__() called")
        try:
            super().__init__()
            logger.info("TestPlugin initialized successfully")
        except Exception as e:
            logger.error(f"Error in super().__init__(): {e}", exc_info=True)
            raise
    
    def do_query_procedures(self):
        """Return list of procedures exposed by this plugin."""
        logger.info("do_query_procedures() called")
        return ["test-procedure"]
    
    def do_create_procedure(self, name):
        """Create a procedure for the requested name."""
        logger.info(f"do_create_procedure() called with name: {name}")
        
        if name != "test-procedure":
            logger.warning(f"Unknown procedure name: {name}")
            return None
        
        # Create a simple procedure
        procedure = Gimp.Procedure.new(
            self,
            name,
            Gimp.PDBProcType.PLUGIN,
            self._test_runner,
            None,
        )
        procedure.set_menu_label("Test Procedure...")
        procedure.set_documentation(
            "Test procedure for plugin loading",
            "A simple test to verify the plugin loads correctly",
            name,
        )
        procedure.set_attribution("GIMP Toolset Test", "", "0.1.0")
        procedure.set_menu_path("<Image>/Filters/AI Tools/Test/")
        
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
        
        procedure.add_return_value(
            Gimp.ProcedureArgument.new(
                "image",
                Gimp.Image,
                "Image",
                "Output image",
            )
        )
        
        logger.info(f"Successfully created procedure '{name}'")
        return procedure
    
    def _test_runner(self, procedure, run_mode, image, n_drawables, drawables, args, data):
        """Simple test runner that just logs and returns success."""
        logger.info("test_runner() called")
        logger.info(f"  run_mode: {run_mode}")
        logger.info(f"  image: {image}")
        logger.info(f"  n_drawables: {n_drawables}")
        
        # Just return success - this is just a test
        return procedure.new_return_values(Gimp.PDBStatusType.SUCCESS, GLib.Error())
