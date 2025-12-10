"""
GIMP-specific wrapper for text selection tool.
Handles GIMP UI and delegates AI processing to worker subprocess.
"""

import os
import shutil
import datetime
from pathlib import Path
from gi.repository import GObject

from ...tools.base_tool import BaseAITool
from ..gimp_bridge import GimpBridge
from ..dialog_manager import DialogManager
from ...utils.logging_setup import get_logger

logger = get_logger("plugin.gimp_tools.text_select_tool")


class TextSelectTool(BaseAITool):
    """GIMP-specific wrapper for text-prompted selection tool."""
    
    def get_properties(self):
        """
        Return GObject properties for this tool's UI.
        
        Returns:
            Dictionary mapping property names to GObject property definitions
        """
        return {
            "text-prompt": (
                str,
                "Text Prompt",
                "Describe what to select",
                "a cat",
                GObject.ParamFlags.READWRITE,
            ),
            "threshold": (
                float,
                "Confidence Threshold",
                "Minimum confidence score",
                0.5,
                0.0,
                1.0,
                0.05,
                GObject.ParamFlags.READWRITE,
            ),
            "refine-edges": (
                bool,
                "Refine edges",
                "Apply edge refinement to selection",
                True,
                GObject.ParamFlags.READWRITE,
            ),
        }
    
    def get_default_values(self):
        """
        Return default values for this tool's parameters.
        
        Returns:
            Dictionary mapping parameter names to default values
        """
        return {
            "text-prompt": "a cat",
            "threshold": 0.5,
            "refine-edges": True,
        }
    
    def create_dialog(self, procedure, run_mode, image, n_drawables, drawables):
        """
        Create and show tool-specific dialog.
        
        Args:
            procedure: GIMP procedure object
            run_mode: GIMP run mode
            image: GIMP image object
            n_drawables: Number of drawables
            drawables: List of drawable objects
        
        Returns:
            Dictionary of parameters from dialog, or None if cancelled
        """
        from ..dialog_manager import DialogManager
        
        properties = self.get_properties()
        default_values = self.get_default_values()
        
        return DialogManager.create_parameter_dialog(
            title="Text Selection Tool",
            properties=properties,
            default_values=default_values
        )
    
    def _load_results_to_gimp(self, image, output_files):
        """
        Load selection mask back into GIMP as a selection.
        
        Args:
            image: GIMP image object
            output_files: Dictionary containing mask and polygon data
        
        Raises:
            RuntimeError: If no valid selection data is available
        """
        # Try to create selection from polygons first (more precise)
        polygons = output_files.get("polygons", [])
        if polygons and len(polygons) > 0:
            try:
                GimpBridge.create_selection_from_polygons(image, polygons)
                return
            except Exception as e:
                print(f"Warning: Failed to create selection from polygons: {e}")
                # Fall through to mask-based selection
        
        # Fallback: create selection from mask file
        mask_path = output_files.get("mask")
        if mask_path and os.path.exists(mask_path):
            # Copy mask to debug directory for inspection
            try:
                # Get project root (assuming we're in src/gimp_toolset/plugin/gimp_tools/)
                project_root = Path(__file__).parent.parent.parent.parent.parent
                debug_dir = project_root / "debug" / "masks"
                debug_dir.mkdir(parents=True, exist_ok=True)
                
                # Create a unique filename with timestamp
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                debug_mask_path = debug_dir / f"mask_{timestamp}.png"
                
                # Copy the mask file
                shutil.copy2(mask_path, debug_mask_path)
                logger.info(f"Debug: Copied mask to {debug_mask_path}")
            except Exception as e:
                logger.debug(f"Could not copy mask to debug directory: {e}")
            
            try:
                # Use the simplified method which works well for binary masks
                GimpBridge.create_selection_from_mask_file_simple(image, mask_path)
                return
            except Exception as e:
                logger.warning(f"Failed to create selection from mask: {e}")
        
        # If we get here, no selection was created
        # Show user-friendly message
        DialogManager.show_info_dialog(
            "No Selection Created",
            "The tool processed the image but could not create a selection.\n"
            "This may happen if:\n"
            "- The prompt didn't match anything in the image\n"
            "- The mask was empty\n"
            "- No contour libraries are available\n\n"
            "Try adjusting your text prompt or threshold settings."
        )
        raise RuntimeError("Failed to create selection from results")

