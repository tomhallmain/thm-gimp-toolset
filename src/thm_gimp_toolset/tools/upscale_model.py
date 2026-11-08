"""
Real-ESRGAN upscaling for the super-resolution worker, loaded with spandrel.

torch, spandrel and numpy are imported inside functions: ``tool_params``
imports this module for ``MODEL_CHOICES`` on the GIMP side, where those
packages may be importable (the launcher adds the venv to ``sys.path``)
but are too heavy to load there.
"""

import os
import urllib.request
from pathlib import Path

from ..utils.logging_setup import get_logger
from ..utils.translations import _

logger = get_logger("tools.upscale_model")

_RELEASES = "https://github.com/xinntao/Real-ESRGAN/releases/download"

# Model choice -> (weights file name, download URL).
MODEL_FILES = {
    "realesrgan-x4plus": ("RealESRGAN_x4plus.pth", f"{_RELEASES}/v0.1.0/RealESRGAN_x4plus.pth"),
    "realesrgan-x2plus": ("RealESRGAN_x2plus.pth", f"{_RELEASES}/v0.2.1/RealESRGAN_x2plus.pth"),
    "realesr-general-x4v3": (
        "realesr-general-x4v3.pth", f"{_RELEASES}/v0.2.5.0/realesr-general-x4v3.pth"
    ),
}
AUTO = "auto"
BICUBIC = "bicubic"
MODEL_CHOICES = (AUTO, *MODEL_FILES, BICUBIC)
# Earlier default of the "model" parameter; stored last-values and history can still hold it.
LEGACY_ALIASES = {"esrgan": AUTO}

DEFAULT_TILE = 512
MIN_TILE = 64
TILE_OVERLAP = 32
# Tiles are padded to a multiple of this; the x2 model's pixel-unshuffle needs even sizes.
TILE_MULTIPLE = 4

_loaded = {}


def resolve_model(choice, scale_factor):
    """
    The ``MODEL_FILES`` key to run for a "model" parameter value, or None
    for plain bicubic resizing. ``auto`` uses the 2x model up to 2x and the
    4x model above that.

    Raises:
        ValueError: ``choice`` is not a known model.
    """
    choice = LEGACY_ALIASES.get(choice, choice)
    if choice == BICUBIC:
        return None
    if choice == AUTO:
        return "realesrgan-x2plus" if scale_factor <= 2 else "realesrgan-x4plus"
    if choice not in MODEL_FILES:
        raise ValueError(_("Unknown upscaling model {0!r}; choose one of {1}").format(choice, ', '.join(MODEL_CHOICES)))
    return choice


def default_models_dir():
    """``models/realesrgan`` under the project root."""
    from .model_manager import ModelManager

    return ModelManager().get_model_path("realesrgan")


def weights_path(name, models_dir=None):
    """Path to ``name``'s weights, downloading them first if missing."""
    file_name, url = MODEL_FILES[name]
    path = Path(models_dir or default_models_dir()) / file_name
    if not path.exists():
        download_weights(url, path)
    return path


def download_weights(url, path):
    """
    Download to ``<path>.part`` and move it into place only once complete,
    so an interrupted download never leaves a file that looks present.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    logger.info(_("Downloading {0} to {1}").format(url, path))
    try:
        urllib.request.urlretrieve(url, partial)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    logger.info(_("Download complete: {0}").format(path))


class Upscaler:
    """A loaded model: ``run(array)`` upscales an H x W x 3 float32 array in 0-1 by ``scale``."""

    def __init__(self, scale, run, on_gpu=False):
        self.scale = scale
        self.run = run
        self.on_gpu = on_gpu


def load(name, models_dir=None):
    """
    The ``Upscaler`` for ``name``, loaded once per process.

    Raises:
        RuntimeError: spandrel/torch are missing, or the weights don't load.
            The message names the weights file, so a corrupt one can be deleted.
    """
    if name in _loaded:
        return _loaded[name]
    try:
        import torch
        from spandrel import ImageModelDescriptor, ModelLoader
    except ModuleNotFoundError as e:
        raise RuntimeError(_("Upscaling dependencies are not installed: {0}").format(e)) from e
    except (ImportError, OSError) as e:
        # Installed, but a native library (e.g. a torch DLL) failed to load.
        raise RuntimeError(_("Upscaling dependencies are installed but failed to load: {0}").format(e)) from e

    path = weights_path(name, models_dir)
    try:
        descriptor = ModelLoader().load_from_file(str(path))
    except Exception as e:
        raise RuntimeError(_("Failed to load upscaling model from {0}: {1}").format(path, e)) from e
    if not isinstance(descriptor, ImageModelDescriptor):
        raise RuntimeError(_("{0} is not an image-to-image model").format(path))

    on_gpu = torch.cuda.is_available()
    device = torch.device("cuda" if on_gpu else "cpu")
    half = on_gpu and descriptor.supports_half
    descriptor.to(device)
    descriptor.eval()
    if half:
        descriptor.half()
    if half:
        logger.info(_("Loaded {0} ({1}x) on {2} fp16").format(name, descriptor.scale, device))
    else:
        logger.info(_("Loaded {0} ({1}x) on {2}").format(name, descriptor.scale, device))

    def run(array):
        import numpy as np

        padded, height, width = _pad_to_multiple(array, TILE_MULTIPLE)
        tensor = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1)))[None].to(device)
        if half:
            tensor = tensor.half()
        with torch.inference_mode():
            output = descriptor(tensor)
        output = output[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        return output[: height * descriptor.scale, : width * descriptor.scale]

    upscaler = Upscaler(descriptor.scale, run, on_gpu)
    _loaded[name] = upscaler
    return upscaler


def _pad_to_multiple(array, multiple):
    """Edge-pad ``array`` (H x W x C) so H and W are multiples; return it with the original H, W."""
    import numpy as np

    height, width = array.shape[:2]
    pad_bottom, pad_right = -height % multiple, -width % multiple
    if pad_bottom or pad_right:
        array = np.pad(array, ((0, pad_bottom), (0, pad_right), (0, 0)), mode="edge")
    return array, height, width


def upscale(upscaler, array, tile=DEFAULT_TILE):
    """
    Upscale ``array`` in tiles. On GPU out-of-memory, retry with half the
    tile size, down to ``MIN_TILE``.
    """
    while True:
        try:
            return upscale_tiled(upscaler.run, array, upscaler.scale, tile, TILE_OVERLAP)
        except RuntimeError as e:
            # torch.cuda.OutOfMemoryError subclasses RuntimeError.
            if not upscaler.on_gpu or "out of memory" not in str(e).lower() or tile // 2 < MIN_TILE:
                raise
            tile //= 2
            logger.warning(_("GPU out of memory; retrying with {0} px tiles").format(tile))
            _empty_cuda_cache()


def _empty_cuda_cache():
    import torch

    torch.cuda.empty_cache()


def upscale_tiled(run, array, scale, tile, overlap):
    """
    Apply ``run`` (H x W x C -> sH x sW x C) to ``array`` tile by tile.
    Each tile is run with ``overlap`` px of context on every side that has
    neighbours, and only its own area is kept, so tile edges don't show.
    """
    import numpy as np

    height, width, channels = array.shape
    output = np.zeros((height * scale, width * scale, channels), dtype=np.float32)
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            bottom, right = min(top + tile, height), min(left + tile, width)
            in_top, in_left = max(top - overlap, 0), max(left - overlap, 0)
            in_bottom, in_right = min(bottom + overlap, height), min(right + overlap, width)
            result = run(array[in_top:in_bottom, in_left:in_right])
            y, x = (top - in_top) * scale, (left - in_left) * scale
            output[top * scale : bottom * scale, left * scale : right * scale] = result[
                y : y + (bottom - top) * scale, x : x + (right - left) * scale
            ]
    return output
