"""
GIMP-specific wrapper for text selection tool.
Handles GIMP UI and delegates AI processing to worker subprocess.
"""

import os
import shutil
import datetime
from pathlib import Path
from gi.repository import GObject

from ...tools.base_tool import BaseTool
from ..gimp_bridge import GimpBridge
from ..dialog_manager import DialogManager
from ..prompt_history_store import PromptHistoryStore
from ...utils.logging_setup import get_logger

logger = get_logger("plugin.gimp_tools.text_select_tool")


class TextSelectTool(BaseTool):
    """GIMP-specific wrapper for text-prompted selection tool."""
    
    HISTORY_PARAM_NAME = "prompt-history"
    HISTORY_TOOL_KEY = "text_select"
    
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
        properties = self.get_properties()
        default_values = self.get_default_values()

        # Load persisted request history to pre-populate the form.
        history_store = PromptHistoryStore(
            tool_key=self.HISTORY_TOOL_KEY,
            primary_field="text-prompt",
        )
        most_recent = history_store.get_most_recent_request()
        if most_recent:
            recent_prompt = str(most_recent.get("text-prompt", "")).strip()
            if recent_prompt:
                default_values["text-prompt"] = recent_prompt
            try:
                default_values["threshold"] = float(
                    most_recent.get("threshold", default_values["threshold"])
                )
            except (TypeError, ValueError):
                pass

        # Add dropdown control for historical prompts.
        # Keep default as empty string to avoid accidental selection confusion.
        properties[self.HISTORY_PARAM_NAME] = (
            "select",
            "Prompt History",
            "Select a previously used prompt (optional)",
            "",
            GObject.ParamFlags.READWRITE,
        )
        history_options = [""] + history_store.get_most_frequent_values(
            limit=history_store.max_display_entries
        )
        default_values[self.HISTORY_PARAM_NAME] = ""

        result = DialogManager.create_parameter_dialog(
            title="Text Selection Tool",
            properties=properties,
            default_values=default_values,
            select_options={self.HISTORY_PARAM_NAME: history_options},
            linked_fields={
                self.HISTORY_PARAM_NAME: {
                    "target": "text-prompt",
                    "ignore_empty": True,
                }
            },
        )

        if not result:
            return result

        # UI-only field should not be forwarded to worker parameters.
        result.pop(self.HISTORY_PARAM_NAME, None)

        # Persist request for future defaults and frequency-ranked history.
        try:
            history_store.record_request(result)
        except Exception as exc:
            logger.warning("Failed to persist prompt history: %s", exc)

        return result
    
    def _load_results_to_gimp(self, image, output_files):
        """
        Load selection mask back into GIMP as a selection.
        
        Args:
            image: GIMP image object
            output_files: Dictionary containing mask file path
        
        Raises:
            RuntimeError: If no valid selection data is available
        """
        # Create selection from mask file (preferred method)
        mask_path = output_files.get("mask")
        if not mask_path or not os.path.exists(mask_path):
            DialogManager.show_info_dialog(
                "No Selection Created",
                "The tool processed the image but no mask file was generated.\n"
                "This may happen if:\n"
                "- The prompt didn't match anything in the image\n"
                "- The mask was empty\n\n"
                "Try adjusting your text prompt or threshold settings."
            )
            raise RuntimeError("No mask file available")
        
        # Copy mask to debug directory for inspection
        try:
            # Get project root (assuming we're in src/thm_gimp_toolset/plugin/gimp_tools/)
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
            # Use the mask-based selection method
            GimpBridge.create_selection_from_mask(image, mask_path)
            logger.info("Successfully created selection from mask")
        except Exception as e:
            logger.error(f"Failed to create selection from mask: {e}", exc_info=True)
            DialogManager.show_info_dialog(
                "Selection Creation Failed",
                f"Could not create selection from mask:\n{str(e)}\n\n"
                "The mask file was generated but GIMP could not convert it to a selection.\n"
                "Please check the debug/masks directory for the generated mask."
            )
            raise RuntimeError(f"Failed to create selection from mask: {e}")

