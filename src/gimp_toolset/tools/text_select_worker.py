"""
Pure Python worker function for text selection tool.
No GIMP dependencies - runs in isolated subprocess.
"""

import os


def text_select_process(image_path, parameters, output_dir):
    """
    Pure Python function for text-prompted segmentation.
    Runs in worker subprocess with AI dependencies.
    
    Args:
        image_path: Path to input image file
        parameters: Dictionary containing:
            - text-prompt: Text description of what to select
            - threshold: Confidence threshold (0.0-1.0)
            - refine-edges: Whether to refine edges
        output_dir: Directory to save output files
    
    Returns:
        Dictionary mapping output type names to file paths:
        {
            "mask": "/path/to/mask.png",
            "polygons": [[(x1, y1), ...], ...],  # Optional
        }
    """
    text_prompt = parameters.get("text-prompt", "a cat")
    threshold = parameters.get("threshold", 0.5)
    refine_edges = parameters.get("refine-edges", True)
    
    # Import here - these modules are available in worker subprocess
    from .text_prompt_tool import create_selection_from_prompt
    import numpy as np
    from PIL import Image
    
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
    Image.fromarray(mask, mode="L").save(output_mask)
    
    # Convert mask to polygon coordinates (optional, for better selection quality)
    polygons = []
    try:
        from .selection_converter import mask_to_polygon_coordinates
        polygons = mask_to_polygon_coordinates(mask)
    except Exception as e:
        # Polygons are optional - log but don't fail
        print(f"Warning: Failed to convert mask to polygons: {e}")
        polygons = []
    
    return {
        "mask": output_mask,
        "polygons": polygons,
        "confidence": result.get("confidence", 0.0),
    }

