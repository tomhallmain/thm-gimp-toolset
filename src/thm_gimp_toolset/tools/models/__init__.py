"""
AI Model implementations.

This module contains actual model implementations for segmentation.
Models are loaded lazily and cached for performance.
"""

# Import models - these will be available if dependencies are installed
try:
    from .clip_sam_model import CLIPSAMModel
    CLIP_SAM_AVAILABLE = True
except ImportError:
    CLIP_SAM_AVAILABLE = False

__all__ = ["CLIPSAMModel", "CLIP_SAM_AVAILABLE"]

