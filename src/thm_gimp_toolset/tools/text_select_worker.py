"""
Pure Python worker function for text selection tool.
No GIMP dependencies - runs in isolated subprocess.
"""

import os

from ..utils.translations import _


def text_select_process(image_path, parameters, output_dir):
    """
    Pure Python function for text-prompted segmentation.
    Runs in worker subprocess with AI dependencies.
    
    Args:
        image_path: Path to input image file
        parameters: Dictionary containing:
            - text-prompt: Text description of what to select
            - threshold: Confidence threshold (0.0-1.0)
            - refine-edges: Clean up the thresholded mask (``mask_refine``).
              Not applied at threshold 0, whose mask stays soft.
            - prompt-mode: ``clip-points`` or ``owlv2-boxes``
              (see ``create_selection_from_prompt``)
            - detection-threshold: Minimum OWLv2 box score (owlv2-boxes)
            - mask-decoder: SAM model that makes the mask (``MASK_DECODERS``)
        output_dir: Directory to save output files
    
    Returns:
        Dictionary mapping output type names to file paths:
        {
            "mask": "/path/to/mask.png",  # Omitted when nothing is selected
            "confidence": 0.0-1.0,  # Optional confidence score
        }
    """
    text_prompt = parameters.get("text-prompt", "a cat")
    threshold = parameters.get("threshold", 0.5)
    refine_edges = parameters.get("refine-edges", True)
    
    # Import here - these modules are available in worker subprocess
    from .text_prompt_tool import (
        CLIP_POINTS, DEFAULT_DETECTION_THRESHOLD, MASK_DECODERS, create_selection_from_prompt,
    )
    from .mask_refine import refine_mask
    from ..utils.logging_setup import get_logger
    import numpy as np
    from PIL import Image

    prompt_mode = parameters.get("prompt-mode", CLIP_POINTS)
    detection_threshold = float(parameters.get("detection-threshold", DEFAULT_DETECTION_THRESHOLD))
    mask_decoder = parameters.get("mask-decoder", MASK_DECODERS[0])
    
    # Call the text prompt tool to generate segmentation
    try:
        result = create_selection_from_prompt(
            image_path, text_prompt, prompt_mode=prompt_mode, detection_threshold=detection_threshold,
            mask_decoder=mask_decoder,
        )
    except Exception as e:
        raise RuntimeError(_("Failed to create selection from prompt: {0}").format(e)) from e
    
    # Validate result
    if not result or "mask" not in result:
        raise RuntimeError(_("Segmentation returned invalid result"))
    
    # Apply threshold if needed
    mask = result["mask"]
    
    # Validate mask
    if mask is None or mask.size == 0:
        raise RuntimeError(_("Received empty or invalid mask"))
    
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

    if refine_edges:
        if threshold > 0.0:
            mask = refine_mask(mask)
        else:
            get_logger("tools.text_select_worker").info(_("Refine edges skipped: threshold 0 keeps a soft mask"))
    
    # An empty selection is returned without a mask, so the GIMP side can
    # tell the user nothing was selected.
    if not mask.any():
        return {"confidence": result.get("confidence", 0.0)}

    # Save mask to output directory
    output_mask = os.path.join(output_dir, "selection_mask.png")
    Image.fromarray(mask, mode="L").save(output_mask)
    
    # Return only mask file - polygons are no longer used (mask-based selection is more reliable)
    return {
        "mask": output_mask,
        "confidence": result.get("confidence", 0.0),
    }

