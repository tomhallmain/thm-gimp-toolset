"""
Core AI logic for text-to-mask conversion.

This module provides the main interface for converting text prompts
into segmentation masks using AI models.

Note: Heavy dependencies (numpy, PIL, etc.) are imported lazily
to avoid loading them in GIMP's Python process until needed.
"""

from pathlib import Path

from ..utils.logging_setup import get_logger
from ..utils.translations import _

logger = get_logger("tools.text_prompt_tool")

# How SAM is prompted: CLIP patch centres as points, or OWLv2 boxes.
CLIP_POINTS = "clip-points"
OWLV2_BOXES = "owlv2-boxes"
PROMPT_MODES = (CLIP_POINTS, OWLV2_BOXES)
DEFAULT_DETECTION_THRESHOLD = 0.1

# The SAM model that turns the prompt points or boxes into a mask
# (details in models.clip_sam_model.DECODERS).
MASK_DECODERS = ("mobile-sam", "hq-sam-tiny", "hq-sam-vit-b", "hq-sam-vit-l", "hq-sam-vit-h")

# One per process, so repeated calls (e.g. the evaluation script) reuse loaded models.
_manager = None


def _model_manager():
    global _manager
    if _manager is None:
        from .model_manager import ModelManager

        _manager = ModelManager()
    return _manager


def create_selection_from_prompt(image_path, prompt, model_name="clip-sam", prompt_mode=CLIP_POINTS,
                                 detection_threshold=DEFAULT_DETECTION_THRESHOLD, mask_decoder=MASK_DECODERS[0]):
    """
    Create a segmentation mask from a text prompt.

    Args:
        image_path: Path to input image file
        prompt: Text description of what to select
        model_name: Name of the model to use (default: "clip-sam")
        prompt_mode: ``CLIP_POINTS``: CLIP scores image patches and SAM gets
            the best patch centres as points. ``OWLV2_BOXES``: OWLv2 detects
            the prompt's boxes and SAM segments inside them; no box scoring
            ``detection_threshold`` or more gives an all-zero mask.
        detection_threshold: Minimum OWLv2 score for a box (OWLV2_BOXES only)
        mask_decoder: One of ``MASK_DECODERS``: the SAM model that makes the mask

    Returns:
        Dictionary containing:
        - mask: numpy array of the segmentation mask
        - polygons: list of polygon coordinates for GIMP selection
        - confidence: the best box's OWLv2 score (OWLV2_BOXES), or the
          mask's mean (CLIP_POINTS)

    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If model_name is invalid
        RuntimeError: If segmentation fails
    """
    # Lazy imports - only load heavy dependencies when actually processing
    import numpy as np
    from PIL import Image
    import os
    
    from .selection_converter import mask_to_polygon_coordinates

    # Validate inputs
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(
            _("Unknown prompt mode {0!r}; choose one of {1}").format(prompt_mode, ", ".join(PROMPT_MODES))
        )
    if mask_decoder not in MASK_DECODERS:
        raise ValueError(
            _("Unknown mask decoder {0!r}; choose one of {1}").format(mask_decoder, ", ".join(MASK_DECODERS))
        )
    if not os.path.exists(image_path):
        raise FileNotFoundError(_("Image file not found: {0}").format(image_path))

    if not prompt or not prompt.strip():
        raise ValueError(_("Text prompt cannot be empty"))

    # Load image
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise RuntimeError(_("Failed to load image: {0}").format(e)) from e

    # Validate image loaded successfully
    if image.size[0] == 0 or image.size[1] == 0:
        raise RuntimeError(_("Invalid image dimensions"))

    # Initialize model manager
    try:
        model_manager = _model_manager()
        model = model_manager.get_model(model_name)
    except ValueError as e:
        raise ValueError(_("Invalid model name '{0}': {1}").format(model_name, e)) from e
    except Exception as e:
        raise RuntimeError(_("Failed to load model '{0}': {1}").format(model_name, e)) from e

    if prompt_mode == OWLV2_BOXES:
        try:
            detections = model_manager.get_model("owlv2").detect(image, prompt, detection_threshold)
        except Exception as e:
            raise RuntimeError(_("Object detection failed: {0}").format(e)) from e
        logger.info(_("OWLv2 boxes for {0!r}: {1}").format(prompt, detections))
        if not detections:
            width, height = image.size
            return {"mask": np.zeros((height, width), dtype=np.float32), "polygons": [], "confidence": 0.0}
        try:
            mask = model.segment_with_boxes(image, [box for _score, box in detections], decoder=mask_decoder)
        except Exception as e:
            raise RuntimeError(_("Segmentation failed: {0}").format(e)) from e
        return {"mask": mask, "polygons": [], "confidence": detections[0][0]}

    # Generate segmentation mask
    try:
        mask = model.segment(image, prompt, decoder=mask_decoder)
    except Exception as e:
        raise RuntimeError(_("Segmentation failed: {0}").format(e)) from e

    # Validate mask
    if mask is None:
        raise RuntimeError(_("Model returned None mask"))
    if mask.size == 0:
        raise RuntimeError(_("Model returned empty mask"))

    # Convert mask to polygon coordinates
    try:
        polygons = mask_to_polygon_coordinates(mask)
    except Exception as e:
        # Log but don't fail - polygons are optional
        logger.warning(_("Failed to convert mask to polygons: {0}").format(e))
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

