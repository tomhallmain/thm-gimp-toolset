"""
THM GIMP Toolset - Collection of tools for GIMP.

A plugin toolkit for GIMP that enables text-prompted image selection
and other tools.
"""

__version__ = "0.1.0"
__author__ = "GIMP Toolset Contributors"

# Initialize logging early
import os
from .utils.logging_setup import get_logger
from .utils.translations import _

logger = get_logger("__init__")
logger.info(_("GIMP Toolset v{0} initializing...").format(__version__))

# Only import GIMP-specific modules if we're running in GIMP's environment
# Worker subprocesses should not import GIMP bindings
# Check for worker mode environment variable first
if os.environ.get("GIMP_TOOLSET_WORKER_MODE") == "1":
    # We're in a worker subprocess, don't import GIMP-specific modules
    logger.debug(_("Running in worker mode, skipping GIMP imports"))
    __all__ = []
else:
    # Try to import GIMP bindings - only works in GIMP's environment
    try:
        import gi
        gi.require_version('Gimp', '3.0')
        # We're in GIMP's environment, safe to import plugin
        from .plugin.toolset_plugin import ToolsetPlugin
        logger.info(_("ToolsetPlugin imported successfully (GIMP environment)"))
        __all__ = ["ToolsetPlugin"]
    except (ImportError, ValueError):
        # We're in a non-GIMP environment (but not worker mode)
        # Don't import GIMP-specific modules
        logger.debug(_("Running in non-GIMP environment, skipping GIMP imports"))
        __all__ = []

