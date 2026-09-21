"""
Pure Python worker function for super resolution tool.
No GIMP dependencies - runs in isolated subprocess.
"""

import os

from . import upscale_model


def super_resolution_process(image_path, parameters, output_dir):
    """
    Upscale the image by ``scale-factor`` with the chosen ``model``.

    The model's native scale (2x or 4x) is resized with Lanczos to exactly
    ``round(size * scale-factor)``. The models are RGB-only, so an alpha
    channel is resized separately with bicubic.

    Args:
        image_path: Path to input image file
        parameters: Dictionary containing tool parameters
        output_dir: Directory to save output files

    Returns:
        ``{"image": path}`` of the upscaled PNG

    Raises:
        ValueError: Unknown model.
        RuntimeError: The model can't be downloaded or loaded.
    """
    import numpy as np
    from PIL import Image

    scale_factor = float(parameters.get("scale-factor", 2))
    model_name = upscale_model.resolve_model(parameters.get("model", upscale_model.AUTO), scale_factor)

    with Image.open(image_path) as source:
        source.load()
        image = source.copy()
    width, height = image.size
    target = (max(1, round(width * scale_factor)), max(1, round(height * scale_factor)))
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    rgb = image.convert("RGB")

    if model_name is None:
        upscaled = rgb.resize(target, Image.Resampling.BICUBIC)
    else:
        upscaler = upscale_model.load(model_name)
        array = np.asarray(rgb, dtype=np.float32) / 255.0
        result = upscale_model.upscale(upscaler, array)
        upscaled = Image.fromarray(np.clip(np.round(result * 255.0), 0, 255).astype(np.uint8))
        if upscaled.size != target:
            upscaled = upscaled.resize(target, Image.Resampling.LANCZOS)

    if has_alpha:
        alpha = image.convert("RGBA").getchannel("A")
        upscaled.putalpha(alpha.resize(target, Image.Resampling.BICUBIC))

    output_path = os.path.join(output_dir, "upscaled.png")
    upscaled.save(output_path)
    return {"image": output_path}
