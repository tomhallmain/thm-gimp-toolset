"""
Model management and loading.

This module handles downloading, caching, and loading of AI models.
Models are stored in the models/ directory and cached locally.
"""

import os
from pathlib import Path
from typing import Optional

from ..utils.translations import _


class ModelManager:
    """Manages AI model loading and caching."""

    def __init__(self, models_dir: Optional[str] = None):
        """
        Initialize the model manager.

        Args:
            models_dir: Directory to store models (default: project models/)
        """
        if models_dir is None:
            # Get project root (assuming we're in src/thm_gimp_toolset/tools/)
            project_root = Path(__file__).parent.parent.parent.parent
            models_dir = project_root / "models"

        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self._loaded_models = {}

    def get_model(self, model_name: str):
        """
        Get a model instance, loading it if necessary.

        Args:
            model_name: Name of the model ("clip-sam" or "owlv2")

        Returns:
            Model instance

        Raises:
            ValueError: If model_name is not supported or invalid
            RuntimeError: If model loading fails unexpectedly
        """
        if not model_name or not isinstance(model_name, str):
            raise ValueError(_("Invalid model name: {0}").format(model_name))

        if model_name in self._loaded_models:
            model = self._loaded_models[model_name]
            if model is None:
                raise RuntimeError(_("Model '{0}' was previously loaded but is None").format(model_name))
            return model

        # Load model based on name
        if model_name == "clip-sam":
            model = self._load_clip_sam()
        elif model_name == "owlv2":
            model = self._load_owlv2()
        else:
            raise ValueError(
                _("Unsupported model: {0}. Available models: {1}").format(model_name, ', '.join(self.list_available_models()))
            )

        # Validate model loaded successfully
        if model is None:
            raise RuntimeError(_("Model '{0}' loaded but returned None").format(model_name))

        self._loaded_models[model_name] = model
        return model

    def _load_clip_sam(self):
        """
        Load the CLIP-SAM model. Failures raise, so the user sees an error
        rather than a made-up selection.
        """
        try:
            from .models.clip_sam_model import CLIPSAMModel
            # Pass the base models directory, CLIPSAMModel will create clip-sam subdirectory
            return CLIPSAMModel(models_dir=self.models_dir)
        except ImportError as e:
            raise RuntimeError(_("CLIP-SAM dependencies are not installed: {0}").format(e)) from e
        except Exception as e:
            raise RuntimeError(_("Failed to load CLIP-SAM model: {0}").format(e)) from e

    def _load_owlv2(self):
        """The OWLv2 detector. Its weights load on first ``detect``, so this doesn't download."""
        from .models.owlv2_detector import OWLv2Detector

        return OWLv2Detector(models_dir=self.models_dir)

    def list_available_models(self):
        """Return list of available model names."""
        return ["clip-sam", "owlv2"]

    def get_model_path(self, model_name: str) -> Path:
        """Get the path where a model should be stored."""
        return self.models_dir / model_name
