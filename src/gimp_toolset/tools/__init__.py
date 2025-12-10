"""
Tool layer for ML processing.

This module contains the AI model integration code that handles
text-to-mask conversion and model management.
"""

import os

# Only import GIMP-dependent classes if not in worker mode
# Worker subprocesses should only import GIMP-agnostic modules
if os.environ.get("GIMP_TOOLSET_WORKER_MODE") == "1":
    # Worker mode - only import GIMP-agnostic modules
    from .text_prompt_tool import create_selection_from_prompt
    from .text_select_worker import text_select_process
    from .background_remove_worker import background_remove_process
    from .super_resolution_worker import super_resolution_process
    from .model_manager import ModelManager
    from .selection_converter import mask_to_polygon_coordinates, simplify_polygon
    
    __all__ = [
        "create_selection_from_prompt",
        "text_select_process",
        "background_remove_process",
        "super_resolution_process",
        "ModelManager",
        "mask_to_polygon_coordinates",
        "simplify_polygon",
    ]
else:
    # GIMP environment - import BaseAITool for GIMP wrappers to extend
    # Note: Actual tool implementations are in plugin/gimp_tools/
    from .base_tool import BaseAITool
    from .text_prompt_tool import create_selection_from_prompt
    from .model_manager import ModelManager
    from .selection_converter import mask_to_polygon_coordinates, simplify_polygon
    
    __all__ = [
        "BaseAITool",
        "create_selection_from_prompt",
        "ModelManager",
        "mask_to_polygon_coordinates",
        "simplify_polygon",
    ]

