"""
Model management and loading.

This module handles downloading, caching, and loading of AI models.
Models are stored in the models/ directory and cached locally.
"""

import os
from pathlib import Path
from typing import Optional
import warnings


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
            model_name: Name of the model ("clip-sam", "owl-vit", "seem")

        Returns:
            Model instance

        Raises:
            ValueError: If model_name is not supported or invalid
            RuntimeError: If model loading fails unexpectedly
        """
        if not model_name or not isinstance(model_name, str):
            raise ValueError(f"Invalid model name: {model_name}")

        if model_name in self._loaded_models:
            model = self._loaded_models[model_name]
            if model is None:
                raise RuntimeError(f"Model '{model_name}' was previously loaded but is None")
            return model

        # Load model based on name
        if model_name == "clip-sam":
            model = self._load_clip_sam()
        elif model_name == "owl-vit":
            model = self._load_owl_vit()
        elif model_name == "seem":
            model = self._load_seem()
        else:
            raise ValueError(
                f"Unsupported model: {model_name}. "
                f"Available models: {', '.join(self.list_available_models())}"
            )

        # Validate model loaded successfully
        if model is None:
            raise RuntimeError(f"Model '{model_name}' loaded but returned None")

        self._loaded_models[model_name] = model
        return model

    def _load_clip_sam(self):
        """Load CLIP-SAM model."""
        try:
            from .models.clip_sam_model import CLIPSAMModel
            # Pass the base models directory, CLIPSAMModel will create clip-sam subdirectory
            model = CLIPSAMModel(models_dir=self.models_dir)
            return model
        except ImportError:
            warnings.warn(
                "CLIP-SAM dependencies not installed. Using placeholder model. "
                "Install with: pip install -e '.[models]'",
                UserWarning
            )
            return PlaceholderModel("clip-sam")
        except Exception as e:
            warnings.warn(
                f"Failed to load CLIP-SAM model: {e}. Using placeholder model.",
                UserWarning
            )
            return PlaceholderModel("clip-sam")

    def _load_owl_vit(self):
        """Load OWL-ViT model."""
        # TODO: Implement OWL-ViT loading in Phase 3
        return PlaceholderModel("owl-vit")

    def _load_seem(self):
        """Load SEEM model."""
        # TODO: Implement SEEM loading in Phase 3
        return PlaceholderModel("seem")

    def list_available_models(self):
        """Return list of available model names."""
        return ["clip-sam", "owl-vit", "seem"]

    def get_model_path(self, model_name: str) -> Path:
        """Get the path where a model should be stored."""
        return self.models_dir / model_name


class PlaceholderModel:
    """
    Placeholder model that provides fallback functionality.
    
    Used when actual models are not available or fail to load.
    Provides a simple rectangular selection as a fallback.
    """

    def __init__(self, name: str):
        """Initialize placeholder model."""
        self.name = name

    def segment(self, image, prompt: str):
        """
        Placeholder segmentation method.
        
        Returns a simple rectangular mask as fallback when
        actual models are not available.

        Args:
            image: PIL Image
            prompt: Text prompt

        Returns:
            Dummy mask array (simple rectangle in center)
        """
        import numpy as np

        # Return a simple rectangular mask in the center
        # This provides some visual feedback even without real models
        h, w = image.height, image.width
        mask = np.zeros((h, w), dtype=np.uint8)
        
        # Create a rectangle in the center (20% of image size)
        margin_h, margin_w = int(h * 0.4), int(w * 0.4)
        mask[margin_h:h-margin_h, margin_w:w-margin_w] = 255
        
        return mask

