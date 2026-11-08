"""
rembg background-matting models for the background-removal worker.

rembg is imported inside functions: ``tool_params`` imports this module for
``METHOD_CHOICES`` on the GIMP side, where rembg and onnxruntime may be
importable (the launcher adds the venv to ``sys.path``) but are too heavy
to load there.
"""

import os

from ..utils.logging_setup import get_logger
from ..utils.translations import _

logger = get_logger("tools.rembg_model")

AUTO = "auto"
DEFAULT_MODEL = "isnet-general-use"
# "method" choices other than auto are rembg model names.
REMBG_MODELS = ("birefnet-general", "u2net", "u2net_human_seg", "isnet-anime")
METHOD_CHOICES = (AUTO, DEFAULT_MODEL, *REMBG_MODELS)

CPU_PROVIDERS = ["CPUExecutionProvider"]

_sessions = {}


def resolve_method(method):
    """
    The rembg model name for a "method" parameter value.

    Raises:
        ValueError: ``method`` is not a known choice.
    """
    if method == AUTO:
        return DEFAULT_MODEL
    if method not in METHOD_CHOICES:
        raise ValueError(_("Unknown removal method {0!r}; choose one of {1}").format(method, ', '.join(METHOD_CHOICES)))
    return method


def models_dir():
    """``models/rembg`` under the project root."""
    from .model_manager import ModelManager

    return ModelManager().get_model_path("rembg")


def get_session(name, cpu_only=False):
    """
    The rembg session for model ``name``, created once per process. rembg
    downloads missing weights into ``U2NET_HOME``, which defaults here to
    ``models/rembg`` unless already set. ``cpu_only`` restricts ONNX Runtime
    to the CPU; otherwise it picks the best provider it has (CUDA first).

    Raises:
        RuntimeError: rembg or onnxruntime is missing, or the model doesn't load.
    """
    key = (name, cpu_only)
    if key in _sessions:
        return _sessions[key]
    os.environ.setdefault("U2NET_HOME", str(models_dir()))
    try:
        from rembg import new_session
    except ModuleNotFoundError as e:
        raise RuntimeError(
            _("Background removal dependencies are not installed: {0}. It needs rembg plus onnxruntime (CPU) or onnxruntime-gpu.").format(e)
        ) from e
    except (ImportError, OSError) as e:
        # Installed, but a native library (e.g. an onnxruntime DLL) failed to load.
        raise RuntimeError(_("Background removal dependencies are installed but failed to load: {0}").format(e)) from e
    if not cpu_only and _cuda_provider_available():
        _load_torch_cuda_libraries()
    try:
        session = new_session(name, providers=CPU_PROVIDERS) if cpu_only else new_session(name)
    except Exception as e:
        raise RuntimeError(
            _("Failed to load background removal model {0!r} from {1}: {2}").format(name, os.environ['U2NET_HOME'], e)
        ) from e
    if cpu_only:
        logger.info(_("Loaded rembg model {0} (CPU only)").format(name))
    else:
        logger.info(_("Loaded rembg model {0}").format(name))
    _sessions[key] = session
    return session


def _cuda_provider_available():
    import onnxruntime

    return "CUDAExecutionProvider" in onnxruntime.get_available_providers()


def _load_torch_cuda_libraries():
    """
    onnxruntime-gpu needs cuDNN 9 and CUDA 12 DLLs at inference time. CUDA
    builds of torch ship them, and importing torch loads them into the
    process, where ONNX Runtime then finds them.
    """
    try:
        import torch  # noqa: F401
    except Exception as e:
        logger.info(_("torch not importable ({0}); onnxruntime-gpu has to find CUDA and cuDNN itself").format(e))


def _is_gpu_failure(error):
    text = str(error)
    return "CUDA" in text or "cudnn" in text.lower()


def predict_mask(image, name):
    """
    Foreground mask ("L", same size) of PIL ``image`` from rembg model
    ``name``. If GPU inference fails (e.g. cuDNN is missing), it runs again
    on the CPU: same result, slower.
    """
    from rembg import remove

    try:
        mask = remove(image, session=get_session(name), only_mask=True)
    except Exception as e:
        if not _is_gpu_failure(e):
            raise
        logger.warning(_("GPU background removal failed; running on the CPU instead. GPU error: {0}").format(e))
        mask = remove(image, session=get_session(name, cpu_only=True), only_mask=True)
    return mask.convert("L")
