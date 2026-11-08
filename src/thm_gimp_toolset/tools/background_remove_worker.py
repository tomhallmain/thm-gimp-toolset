"""
Pure Python worker function for background removal tool.
No GIMP dependencies - runs in isolated subprocess.
"""

import os

from . import rembg_model
from ..utils.translations import _


def background_remove_process(image_path, parameters, output_dir):
    """
    Remove the background with the rembg model chosen by ``method``.

    - ``edge-smoothing`` (0-1) blurs the mask by up to 0.5% of the shorter
      side; 0 leaves it as predicted.
    - ``replace-color`` off: RGBA whose alpha is the mask times the input's
      own alpha, so already-transparent areas stay transparent.
    - ``replace-color`` on: RGB, composited onto ``background-color``.

    Args:
        image_path: Path to input image file
        parameters: Dictionary containing tool parameters
        output_dir: Directory to save output files

    Returns:
        ``{"image": path}`` of the result PNG

    Raises:
        ValueError: Unknown method, or an invalid background colour.
        RuntimeError: The model can't be downloaded or loaded.
    """
    import numpy as np
    from PIL import Image, ImageColor, ImageFilter

    model_name = rembg_model.resolve_method(parameters.get("method", rembg_model.AUTO))
    replace_color = bool(parameters.get("replace-color", False))
    if replace_color:
        color_text = parameters.get("background-color", "#FFFFFF")
        try:
            background = ImageColor.getrgb(color_text)[:3]
        except ValueError:
            raise ValueError(_("Invalid background colour {0!r}; use hex such as #FFFFFF").format(color_text)) from None
    smoothing = float(parameters.get("edge-smoothing", 0.0))

    with Image.open(image_path) as source:
        source.load()
        image = source.convert("RGBA")

    mask = rembg_model.predict_mask(image.convert("RGB"), model_name)
    radius = smoothing * 0.005 * min(image.size)
    if radius > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius))

    pixels = np.asarray(image, dtype=np.float32)
    alpha = np.asarray(mask, dtype=np.float32) / 255.0 * (pixels[:, :, 3] / 255.0)

    if replace_color:
        alpha = alpha[:, :, None]
        rgb = pixels[:, :, :3] * alpha + np.array(background, dtype=np.float32) * (1.0 - alpha)
        result = Image.fromarray(np.clip(np.round(rgb), 0, 255).astype(np.uint8))
    else:
        rgba = pixels.copy()
        rgba[:, :, 3] = alpha * 255.0
        result = Image.fromarray(np.clip(np.round(rgba), 0, 255).astype(np.uint8))

    output_path = os.path.join(output_dir, "background_removed.png")
    result.save(output_path)
    return {"image": output_path}
