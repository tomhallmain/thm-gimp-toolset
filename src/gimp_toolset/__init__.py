"""
GIMP AI Toolset - Collection of AI-powered tools for GIMP.

A plugin toolkit for GIMP that enables text-prompted image selection
and other AI-powered tools.
"""

__version__ = "0.1.0"
__author__ = "GIMP Toolset Contributors"

# Register the plugin with GIMP
from .plugin.toolset_plugin import ToolsetPlugin

__all__ = ["ToolsetPlugin"]

