# Models Directory

This directory stores downloaded models for the THM GIMP Toolset plugin.

## Model Files

Model files will be automatically downloaded when first used (if model dependencies are installed). The following models are supported:

- **CLIP + MobileSAM**: CLIP + MobileSAM for open-vocabulary segmentation (lightweight, ~200MB total)
- **OWLv2**: open-vocabulary object detection, for text-select's owlv2-boxes mode (~600MB)
- **HQ-SAM**: higher-quality mask decoders for text-select (tiny ~40MB; vit-b/l/h about 0.4, 1.2 and 2.5GB)
- **rembg** (background removal) and **Real-ESRGAN** (super-resolution)

## Installation

To enable models, install the dependencies. Install PyTorch first; see the main README.

```bash
# Activate venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Unix/Mac

# Install dependencies
pip install -e .
# MobileSAM is not on PyPI
pip install git+https://github.com/ChaoningZhang/MobileSAM.git
```

## Storage

Model files are stored in subdirectories:
- `clip-sam/clip/` - CLIP model files (downloaded automatically)
- `clip-sam/sam/` - MobileSAM checkpoint (`mobile_sam.pt`, ~40MB)
- `rembg/` - background removal models, in rembg's own layout (e.g. `models/isnet-general-use/isnet-general-use.onnx`, ~170MB; others as chosen)
- `owlv2/` - OWLv2 detector for text-select's owlv2-boxes mode (Hugging Face cache layout, ~600MB)
- `realesrgan/` - Real-ESRGAN weights for super-resolution (`RealESRGAN_x2plus.pth`, `RealESRGAN_x4plus.pth`, ~64MB each; `realesr-general-x4v3.pth` if chosen)
- `clip-sam/sam-hq/` - HQ-SAM checkpoints (`sam_hq_vit_tiny.pth`, and `sam_hq_vit_b/l/h.pth` when chosen)

## Automatic Download

When you first use a model, it will be automatically downloaded:
- **CLIP**: Downloads from OpenAI (handled by `open-clip-torch` library)
- **MobileSAM**: Downloads from GitHub (~40MB, may take a few minutes)
- **Real-ESRGAN**: Downloads from the xinntao/Real-ESRGAN GitHub releases (~64MB per model)

## Manual Download

If automatic download fails, you can download MobileSAM manually:
1. Download from: https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt
2. Place it in: `models/clip-sam/sam/mobile_sam.pt`

## Missing Dependencies

If a model's dependencies are missing, or the model fails to load, the tool reports an error; there are no placeholder models.

## Size

Model files can be large:
- CLIP ViT-B/32: ~150MB (downloaded automatically)
- MobileSAM: ~40MB
- Total: ~200MB for CLIP-SAM
- Real-ESRGAN x2 + x4: ~130MB

All model files are excluded from git via `.gitignore`.

