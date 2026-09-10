"""
Core AI logic for text-to-mask conversion.

This module provides the main interface for converting text prompts
into segmentation masks using AI models.

Note: Heavy dependencies (numpy, PIL, etc.) are imported lazily
to avoid loading them in GIMP's Python process until needed.
"""

from pathlib import Path

from ..utils.logging_setup import get_logger

logger = get_logger("tools.text_prompt_tool")


def create_selection_from_prompt(image_path, prompt, model_name="clip-sam"):
    """
    Create a segmentation mask from a text prompt.

    Args:
        image_path: Path to input image file
        prompt: Text description of what to select
        model_name: Name of the model to use (default: "clip-sam")

    Returns:
        Dictionary containing:
        - mask: numpy array of the segmentation mask
        - polygons: list of polygon coordinates for GIMP selection
        - confidence: confidence score (0-1)

    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If model_name is invalid
        RuntimeError: If segmentation fails
    """
    # Lazy imports - only load heavy dependencies when actually processing
    import numpy as np
    from PIL import Image
    import os
    
    from .model_manager import ModelManager
    from .selection_converter import mask_to_polygon_coordinates

    # Validate inputs
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    if not prompt or not prompt.strip():
        raise ValueError("Text prompt cannot be empty")

    # Load image
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise RuntimeError(f"Failed to load image: {e}") from e

    # Validate image loaded successfully
    if image.size[0] == 0 or image.size[1] == 0:
        raise RuntimeError("Invalid image dimensions")

    # Initialize model manager
    try:
        model_manager = ModelManager()
        model = model_manager.get_model(model_name)
    except ValueError as e:
        raise ValueError(f"Invalid model name '{model_name}': {e}") from e
    except Exception as e:
        raise RuntimeError(f"Failed to load model '{model_name}': {e}") from e

    # Generate segmentation mask
    try:
        mask = model.segment(image, prompt)
    except Exception as e:
        raise RuntimeError(f"Segmentation failed: {e}") from e

    # Validate mask
    if mask is None:
        raise RuntimeError("Model returned None mask")
    if mask.size == 0:
        raise RuntimeError("Model returned empty mask")

    # Convert mask to polygon coordinates
    try:
        polygons = mask_to_polygon_coordinates(mask)
    except Exception as e:
        # Log but don't fail - polygons are optional
        logger.warning(f"Failed to convert mask to polygons: {e}")
        polygons = []

    # Calculate confidence
    try:
        confidence = float(np.mean(mask)) / 255.0 if mask.max() > 1 else float(np.mean(mask))
    except Exception:
        confidence = 0.0

    return {
        "mask": mask,
        "polygons": polygons,
        "confidence": confidence,
    }


def process_image_batch(image_paths, prompt, model_name="clip-sam"):
    """
    Process multiple images with the same prompt.

    Args:
        image_paths: List of image file paths
        prompt: Text description of what to select
        model_name: Name of the model to use

    Returns:
        List of result dictionaries (one per image)
    """
    results = []
    for image_path in image_paths:
        result = create_selection_from_prompt(image_path, prompt, model_name)
        results.append(result)
    return results

