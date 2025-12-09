"""
GIMP AI Toolset - Collection of AI-powered tools for GIMP.

A plugin toolkit for GIMP that enables text-prompted image selection
and other AI-powered tools.
"""

__version__ = "0.1.0"
__author__ = "GIMP Toolset Contributors"

# Initialize logging early
from .utils.logging_setup import get_logger

logger = get_logger("__init__")
logger.info(f"GIMP Toolset v{__version__} initializing...")

# Register the plugin with GIMP
from .plugin.toolset_plugin import ToolsetPlugin

logger.info("ToolsetPlugin imported successfully")

__all__ = ["ToolsetPlugin"]

