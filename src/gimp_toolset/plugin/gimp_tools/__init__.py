"""
GIMP-specific tool implementations.

These classes extend BaseAITool and handle GIMP UI/interaction.
They delegate AI processing to worker subprocesses.
"""

from .text_select_tool import TextSelectTool
from .background_remove_tool import BackgroundRemoveTool
from .super_resolution_tool import SuperResolutionTool

__all__ = [
    "TextSelectTool",
    "BackgroundRemoveTool",
    "SuperResolutionTool",
]

