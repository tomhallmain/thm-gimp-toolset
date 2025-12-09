"""
Tool layer for ML processing.

This module contains the AI model integration code that handles
text-to-mask conversion and model management.
"""

from .base_tool import BaseAITool
from .text_select import TextSelectTool
from .background_remove import BackgroundRemoveTool
from .super_resolution import SuperResolutionTool
from .text_prompt_tool import create_selection_from_prompt
from .model_manager import ModelManager
from .selection_converter import mask_to_polygon_coordinates, simplify_polygon

__all__ = [
    "BaseAITool",
    "TextSelectTool",
    "BackgroundRemoveTool",
    "SuperResolutionTool",
    "create_selection_from_prompt",
    "ModelManager",
    "mask_to_polygon_coordinates",
    "simplify_polygon",
]

