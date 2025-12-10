# Models Directory

This directory stores downloaded models for the THM GIMP Toolset plugin.

## Model Files

Model files will be automatically downloaded when first used (if model dependencies are installed). The following models are supported:

- **CLIP + MobileSAM**: CLIP + MobileSAM for open-vocabulary segmentation (lightweight, ~200MB total)
- **OWL-ViT**: Open-Vocabulary Detection with Vision Transformer (coming soon)
- **SEEM**: Segment Everything Everywhere Model (coming soon)

## Installation

To enable models, install the optional model dependencies:

```bash
# Activate venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Unix/Mac

# Install model dependencies
pip install -e '.[models]'
```

## Storage

Model files are stored in subdirectories:
- `clip-sam/clip/` - CLIP model files (downloaded automatically)
- `clip-sam/sam/` - MobileSAM checkpoint (`mobile_sam.pt`, ~40MB)
- `owl-vit/` - OWL-ViT model files (future)
- `seem/` - SEEM model files (future)

## Automatic Download

When you first use a model, it will be automatically downloaded:
- **CLIP**: Downloads from OpenAI (handled by `open-clip-torch` library)
- **MobileSAM**: Downloads from GitHub (~40MB, may take a few minutes)

## Manual Download

If automatic download fails, you can download MobileSAM manually:
1. Download from: https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt
2. Place it in: `models/clip-sam/sam/mobile_sam.pt`

## Fallback Behavior

If model dependencies are not installed, the plugin will use placeholder models that provide basic functionality (simple rectangular selections). This ensures the plugin works even without models installed.

## Size

Model files can be large:
- CLIP ViT-B/32: ~150MB (downloaded automatically)
- MobileSAM: ~40MB
- Total: ~200MB for CLIP-SAM

All model files are excluded from git via `.gitignore`.

