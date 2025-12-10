"""
Text-prompt based object selection tool.

This tool uses AI models (CLIP-SAM, OWL-ViT, etc.) to create selections
based on natural language text prompts.
"""

import os
from gi.repository import GObject

from .base_tool import BaseAITool
# Note: text_prompt_tool imports are done inside process() method
# to avoid loading heavy dependencies in GIMP's Python process


class TextSelectTool(BaseAITool):
    """Text-prompt based object selection tool."""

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
        Create dialog specific to text selection.

        Args:
            procedure: GIMP procedure object
            run_mode: GIMP run mode
            image: GIMP image object
            n_drawables: Number of drawables
            drawables: List of drawable objects

        Returns:
            Dictionary of parameters from dialog, or None if cancelled
        """
        from ..plugin.dialog_manager import DialogManager

        # Get properties and defaults
        properties = self.get_properties()
        defaults = self.get_default_values()

        # Create dialog
        result = DialogManager.create_parameter_dialog(
            title="Select by Text Prompt",
            properties=properties,
            default_values=defaults,
            parent_window=None,  # GIMP will handle parent window
        )

        # Convert string values to appropriate types
        if result:
            # Convert threshold from string to float if needed
            if "threshold" in result and isinstance(result["threshold"], str):
                try:
                    result["threshold"] = float(result["threshold"])
                except (ValueError, TypeError):
                    result["threshold"] = defaults["threshold"]

            # Convert refine-edges from string to bool if needed
            if "refine-edges" in result:
                if isinstance(result["refine-edges"], str):
                    result["refine-edges"] = result["refine-edges"].lower() in (
                        "true",
                        "1",
                        "yes",
                        "on",
                    )
                elif isinstance(result["refine-edges"], bool):
                    pass  # Already bool
                else:
                    result["refine-edges"] = defaults["refine-edges"]

        return result

    def process(self, image_path, parameters, output_dir):
        """
        Execute text-prompted segmentation.

        Args:
            image_path: Path to input image file
            parameters: Dictionary containing:
                - text-prompt: Text description of what to select
                - threshold: Confidence threshold (0.0-1.0)
                - refine-edges: Whether to refine edges
            output_dir: Directory to save output files

        Returns:
            Dictionary mapping output type names to file paths
        """
        text_prompt = parameters.get("text-prompt", "a cat")
        threshold = parameters.get("threshold", 0.5)
        refine_edges = parameters.get("refine-edges", True)

        # Import here to avoid loading in GIMP's Python process
        # This method is called from the worker subprocess
        from .text_prompt_tool import create_selection_from_prompt
        
        # Call the text prompt tool to generate segmentation
        try:
            result = create_selection_from_prompt(image_path, text_prompt)
        except Exception as e:
            raise RuntimeError(f"Failed to create selection from prompt: {e}") from e

        # Validate result
        if not result or "mask" not in result:
            raise RuntimeError("Segmentation returned invalid result")

        # Apply threshold if needed
        mask = result["mask"]
        # Lazy import numpy - only when actually processing
        import numpy as np

        # Validate mask
        if mask is None or mask.size == 0:
            raise RuntimeError("Received empty or invalid mask")

        if threshold > 0.0:
            # Apply threshold to mask (assuming mask is normalized 0-1)
            if mask.max() <= 1.0:
                mask = (mask > threshold).astype(np.uint8) * 255
            else:
                # Mask is already 0-255, convert threshold
                threshold_255 = int(threshold * 255)
                mask = (mask > threshold_255).astype(np.uint8) * 255

        # Ensure mask is uint8
        if mask.dtype != np.uint8:
            mask = (mask * 255).astype(np.uint8)

        # Save mask to output directory
        output_mask = os.path.join(output_dir, "selection_mask.png")
        from PIL import Image

        Image.fromarray(mask, mode="L").save(output_mask)

        # TODO: Implement edge refinement if requested
        # if refine_edges:
        #     mask = self._refine_edges(mask)

        # Import here to avoid loading in GIMP's Python process
        from .selection_converter import mask_to_polygon_coordinates
        
        # Convert mask to polygon coordinates for GIMP selection
        try:
            polygons = mask_to_polygon_coordinates(mask)
        except Exception as e:
            print(f"Warning: Failed to convert mask to polygons: {e}")
            polygons = []

        return {
            "mask": output_mask,
            "polygons": polygons,
            "confidence": result.get("confidence", 0.0),
        }

    def _load_results_to_gimp(self, image, output_files):
        """
        Load selection mask back into GIMP as a selection.

        Args:
            image: GIMP image object
            output_files: Dictionary containing mask and polygon data

        Raises:
            RuntimeError: If no valid selection data is available
        """
        from ..plugin.gimp_bridge import GimpBridge
        from ..plugin.dialog_manager import DialogManager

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
            try:
                # Use the simplified method which works well for binary masks
                GimpBridge.create_selection_from_mask_file_simple(image, mask_path)
                return
            except Exception as e:
                print(f"Warning: Failed to create selection from mask: {e}")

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

