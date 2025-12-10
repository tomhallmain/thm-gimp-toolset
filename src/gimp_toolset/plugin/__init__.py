"""
Plugin layer for GIMP interface.

This module contains the GIMP-specific plugin code that handles
user interaction, dialogs, and selection creation.
"""

from .toolset_plugin import ToolsetPlugin
from .dialog_manager import DialogManager
from .gimp_bridge import GimpBridge
from .worker_interface import WorkerInterface

__all__ = ["ToolsetPlugin", "DialogManager", "GimpBridge", "WorkerInterface"]

