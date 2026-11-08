"""
CLIP + MobileSAM model implementation.

This module provides text-prompted segmentation using CLIP for text-image
matching and MobileSAM for efficient segmentation.

Note: Heavy dependencies (numpy, PIL, torch, etc.) are imported lazily
to avoid loading them in GIMP's Python process until needed.
"""

import importlib
import os
from pathlib import Path
from typing import Optional

from ...utils.logging_setup import get_logger
from ...utils.translations import _
from ..text_prompt_tool import MASK_DECODERS

logger = get_logger("tools.models.clip_sam_model")

_HQ_SAM = "https://huggingface.co/lkeab/hq-sam/resolve/main"

# Mask decoder -> (package, sam_model_registry key, checkpoint path under
# models/clip-sam, download URL). Keys match text_prompt_tool.MASK_DECODERS.
# HQ-SAM adds an output token trained for boundary detail; "tiny" is Light
# HQ-SAM, on MobileSAM's TinyViT encoder. vit_b/l/h are progressively
# larger and slower, and practical on a GPU.
DECODERS = {
    "mobile-sam": ("mobile_sam", "vit_t", "sam/mobile_sam.pt",
                   "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"),
    "hq-sam-tiny": ("segment_anything_hq", "vit_tiny", "sam-hq/sam_hq_vit_tiny.pth", f"{_HQ_SAM}/sam_hq_vit_tiny.pth"),
    "hq-sam-vit-b": ("segment_anything_hq", "vit_b", "sam-hq/sam_hq_vit_b.pth", f"{_HQ_SAM}/sam_hq_vit_b.pth"),
    "hq-sam-vit-l": ("segment_anything_hq", "vit_l", "sam-hq/sam_hq_vit_l.pth", f"{_HQ_SAM}/sam_hq_vit_l.pth"),
    "hq-sam-vit-h": ("segment_anything_hq", "vit_h", "sam-hq/sam_hq_vit_h.pth", f"{_HQ_SAM}/sam_hq_vit_h.pth"),
}
INSTALL_HINTS = {
    "mobile_sam": "not on PyPI: pip install git+https://github.com/ChaoningZhang/MobileSAM.git",
    "segment_anything_hq": "pip install segment-anything-hq",
}

# torch, open_clip and mobile_sam (the default decoder) are required; HQ-SAM
# is checked when first used.
try:
    for _package in ("torch", "open_clip", "mobile_sam"):
        importlib.import_module(_package)
    MODELS_AVAILABLE = True
except ImportError:
    MODELS_AVAILABLE = False


class CLIPSAMModel:
    """
    CLIP + MobileSAM model for text-prompted segmentation.
    
    Uses CLIP to find regions matching the text prompt, then uses
    MobileSAM to generate precise segmentation masks.
    """

    def __init__(self, models_dir: Optional[Path] = None):
        """
        Initialize the CLIP-SAM model.
        
        Args:
            models_dir: Directory where models are stored
        """
        if not MODELS_AVAILABLE:
            raise ImportError(
                _("CLIP-SAM needs torch, open_clip and mobile_sam. MobileSAM is not on PyPI; install it with: pip install git+https://github.com/ChaoningZhang/MobileSAM.git")
            )
        
        if models_dir is None:
            # Get project root (assuming we're in src/thm_gimp_toolset/tools/models/)
            # Go up: models -> tools -> thm_gimp_toolset -> src -> project_root
            project_root = Path(__file__).parent.parent.parent.parent.parent
            models_dir = project_root / "models"
        
        # Create clip-sam subdirectory within models directory
        self.models_dir = Path(models_dir) / "clip-sam"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        self._clip_model = None
        self._clip_preprocess = None
        self._clip_tokenizer = None
        self._sam_predictors = {}
        self._device = None  # Will be determined lazily when needed
    
    def _get_device(self):
        """Get the device (cuda or cpu), determining it lazily."""
        if self._device is None:
            import torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._device
        
    def _load_clip(self):
        """Load CLIP model for text-image matching."""
        # Lazy imports
        import open_clip
        
        if self._clip_model is None:
            # Determine device if not already set
            device = self._get_device()
            
            # Use ViT-B/32 (equivalent to OpenAI's CLIP ViT-B/32)
            model_name = "ViT-B-32"
            pretrained = "openai"  # Use OpenAI pretrained weights
            
            self._clip_model, self._clip_preprocess, _ = open_clip.create_model_and_transforms(
                model_name, 
                pretrained=pretrained,
                cache_dir=str(self.models_dir / "clip")
            )
            self._clip_tokenizer = open_clip.get_tokenizer(model_name)
            self._clip_model = self._clip_model.to(device)
            self._clip_model.eval()
        return self._clip_model, self._clip_preprocess, self._clip_tokenizer
    
    def _load_sam(self, decoder="mobile-sam"):
        """
        SAM predictor for ``decoder`` (a ``DECODERS`` key), loaded once and
        downloading its checkpoint on first use.

        Raises:
            ValueError: Unknown decoder.
            RuntimeError: Its package is missing, or the checkpoint doesn't load.
        """
        if decoder in self._sam_predictors:
            return self._sam_predictors[decoder]
        if decoder not in DECODERS:
            raise ValueError(_("Unknown mask decoder {0!r}; choose one of {1}").format(decoder, ', '.join(DECODERS)))
        package, model_type, relative_path, url = DECODERS[decoder]
        try:
            module = importlib.import_module(package)
        except ImportError as e:
            raise RuntimeError(_("Mask decoder {0!r} needs the {1!r} package ({2}): {3}").format(decoder, package, INSTALL_HINTS[package], e)) from e

        checkpoint = self.models_dir / relative_path
        if not checkpoint.exists():
            self._download_checkpoint(url, checkpoint)
        try:
            sam = module.sam_model_registry[model_type](checkpoint=str(checkpoint))
            sam.to(device=self._get_device())
            sam.eval()
            predictor = module.SamPredictor(sam)
        except Exception as e:
            raise RuntimeError(_("Failed to load {0} checkpoint from {1}: {2}").format(decoder, checkpoint, e)) from e
        logger.info(f"Loaded mask decoder {decoder} ({package} {model_type}) on {self._get_device()}")
        self._sam_predictors[decoder] = predictor
        return predictor

    def _download_mobile_sam(self, checkpoint_path: Path):
        """Download the MobileSAM checkpoint to ``checkpoint_path``."""
        self._download_checkpoint(DECODERS["mobile-sam"][3], checkpoint_path)

    def _download_checkpoint(self, url, checkpoint_path: Path):
        """
        Download ``url`` to a ``.part`` file and move it into place only once
        complete, so an interrupted download never leaves a partial
        checkpoint that ``_load_sam`` would treat as present.
        """
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        import urllib.request

        partial_path = checkpoint_path.with_name(checkpoint_path.name + ".part")
        logger.info(f"Downloading {url} to {checkpoint_path}")
        try:
            urllib.request.urlretrieve(url, partial_path)
            os.replace(partial_path, checkpoint_path)
        finally:
            partial_path.unlink(missing_ok=True)
        logger.info(f"Download complete: {checkpoint_path}")

    def segment(self, image, prompt: str, decoder="mobile-sam"):
        """
        Generate segmentation mask from text prompt.
        
        Uses CLIP for text-image matching and SAM for segmentation.
        
        Args:
            image: PIL Image (RGB)
            prompt: Text description of what to select
            decoder: ``DECODERS`` key of the SAM model that makes the mask
            
        Returns:
            Probability mask array (float32, values 0-1)
        """
        # Lazy imports - only load when actually processing
        import numpy as np
        from PIL import Image
        # Use the CLIP-guided method for better results
        return self.segment_with_clip_guidance(image, prompt, decoder)
    
    def segment_with_clip_guidance(self, image, prompt: str, decoder="mobile-sam"):
        """
        Generate segmentation mask using CLIP for better text matching.
        
        This is a more advanced version that uses CLIP to find regions
        matching the text prompt before using SAM.
        
        Args:
            image: PIL Image (RGB)
            prompt: Text description of what to select
            
        Returns:
            Probability mask array (float32, values 0-1)
        """
        # Lazy imports - only load when actually processing
        import numpy as np
        from PIL import Image
        import torch
        # Load models
        clip_model, clip_preprocess, clip_tokenizer = self._load_clip()
        sam_predictor = self._load_sam(decoder)
        
        # Get device
        device = self._get_device()
        
        # Convert image to tensor
        image_tensor = clip_preprocess(image).unsqueeze(0).to(device)
        
        # Encode text prompt
        text_tokens = clip_tokenizer([prompt]).to(device)
        with torch.no_grad():
            text_features = clip_model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        # Convert image to numpy for SAM
        image_np = np.array(image)
        sam_predictor.set_image(image_np)
        
        h, w = image_np.shape[:2]
        
        # Implement CLIP-based region finding:
        # 1. Divide image into patches
        # 2. Compute CLIP features for each patch
        # 3. Find patches with high text similarity
        # 4. Use those as prompts for SAM
        
        # Determine patch grid size based on image dimensions
        # Use a grid that gives reasonable patch sizes (aim for ~64-128px patches)
        target_patch_size = 96
        grid_h = max(4, min(16, h // target_patch_size))
        grid_w = max(4, min(16, w // target_patch_size))
        
        patch_h = h // grid_h
        patch_w = w // grid_w
        
        # Extract patches and compute CLIP features
        patch_features = []
        patch_centers = []
        
        with torch.no_grad():
            for i in range(grid_h):
                for j in range(grid_w):
                    # Extract patch
                    y_start = i * patch_h
                    y_end = min((i + 1) * patch_h, h)
                    x_start = j * patch_w
                    x_end = min((j + 1) * patch_w, w)
                    
                    patch = image.crop((x_start, y_start, x_end, y_end))
                    
                    # Compute CLIP features for patch
                    patch_tensor = clip_preprocess(patch).unsqueeze(0).to(device)
                    patch_feat = clip_model.encode_image(patch_tensor)
                    patch_feat = patch_feat / patch_feat.norm(dim=-1, keepdim=True)
                    
                    patch_features.append(patch_feat)
                    
                    # Store patch center coordinates (for SAM point prompts)
                    center_x = (x_start + x_end) // 2
                    center_y = (y_start + y_end) // 2
                    patch_centers.append([center_x, center_y])
        
        # Stack patch features and compute similarities
        patch_features_tensor = torch.cat(patch_features, dim=0)  # [num_patches, feature_dim]
        
        # Calculate similarity between each patch and text prompt
        similarities = (patch_features_tensor @ text_features.T).squeeze(1)  # [num_patches]
        similarities_np = similarities.cpu().numpy()
        
        # Select top patches with highest similarity
        # Use top 5-10 patches, but ensure we have at least 3
        num_points = min(max(3, grid_h * grid_w // 4), 10)
        top_indices = np.argsort(similarities_np)[-num_points:][::-1]
        
        # Get center coordinates of top patches
        input_points = np.array([patch_centers[idx] for idx in top_indices])
        input_labels = np.ones(len(input_points), dtype=np.int32)
        
        # Generate mask with SAM using multiple high-similarity points
        masks, scores, logits = sam_predictor.predict(
            point_coords=input_points,
            point_labels=input_labels,
            multimask_output=True,  # Get multiple masks
            return_logits=True,  # Unthresholded, so the caller's threshold applies
        )
        
        # Select best mask based on score
        best_idx = np.argmax(scores)
        return _probability(masks[best_idx])

    def segment_with_boxes(self, image, boxes, decoder="mobile-sam"):
        """
        Probability mask (float32, 0-1) of PIL ``image`` from the SAM model
        ``decoder``, prompted with each box in ``boxes`` (``(x0, y0, x1, y1)``
        pixels). Several boxes are combined with a per-pixel maximum.
        """
        import numpy as np

        if not boxes:
            raise ValueError(_("segment_with_boxes needs at least one box"))
        predictor = self._load_sam(decoder)
        predictor.set_image(np.array(image))
        combined = None
        for box in boxes:
            # One mask per box: a box is not ambiguous the way a single point is.
            masks, _scores, _logits = predictor.predict(
                box=np.array(box, dtype=np.float32), multimask_output=False, return_logits=True
            )
            probability = _probability(masks[0])
            combined = probability if combined is None else np.maximum(combined, probability)
        return combined


def _probability(logits):
    """
    Sigmoid of SAM's mask logits (tanh form avoids overflow): per-pixel
    probability in [0, 1]. SAM's own binarisation, logits > 0, equals
    probability > 0.5, the default threshold.
    """
    import numpy as np

    return (0.5 * (1.0 + np.tanh(logits / 2.0))).astype(np.float32)

