# THM GIMP Toolset

A GIMP plugin toolkit that enables text-prompted image selection and other tools using modern models (CLIP or OWLv2 with MobileSAM or HQ-SAM, rembg, Real-ESRGAN).

## Features

- **Text-to-Selection**: Describe what you want to select in natural language
- **Background Removal**: Automatic background removal (rembg) with transparency or color replacement
- **Super Resolution**: Upscale images with Real-ESRGAN
- **Modern Models**: Uses state-of-the-art segmentation models (CLIP + MobileSAM)
- **Clean Architecture**: Bridge pattern with clear separation between plugin and tool layers
- **Easy Installation**: Automated setup with virtual environment management
- **Extensible**: Easy to add new tools

## Prerequisites

- **GIMP 3.0** (required - uses GIMP 3.0 API features)
- **Python 3.10+** (matches `.python-version`)

## Quick Start

```bash
# 1. Clone repository
git clone <repository-url>
cd gimp-toolset

# 2. Run installation script (creates venv, installs dependencies, sets up plugin)
python scripts/install_to_gimp.py

# 3. Restart GIMP
# Plugin appears in: Tools > THM GIMP Toolset > Select by Text Prompt...
```

The installation script automatically:
- ✅ Creates a virtual environment in `venv/`
- ✅ Detects your system's CUDA version and GPU availability
- ✅ Installs the appropriate PyTorch build (CUDA or CPU)
- ✅ Installs all other required dependencies from `pyproject.toml`
- ✅ Creates a plugin launcher in GIMP's plugins directory

**Note:** The script automatically detects NVIDIA GPUs and CUDA versions. If no GPU is detected, it installs the CPU-only version of PyTorch.

## Installation

### Quick Install (Recommended)

```bash
python scripts/install_to_gimp.py
```

Options:
- `--reinstall-deps`: reinstall dependencies into the existing venv.
- `--recreate-venv`: delete and recreate `venv/`. Run it with a Python from
  outside the venv; the script refuses to delete the venv it is running from.
- `--base-python PATH` (with `--recreate-venv`, or on first install): create
  the venv from that interpreter instead of the one running the script.
  On Windows, compiled packages in a venv load DLLs from the base
  interpreter's folder before `System32`. If `import onnxruntime` (or
  another compiled package) fails with "DLL initialization routine failed"
  and the base install contains stray DLLs such as `msvcp140.dll`, build the
  venv from a clean interpreter, e.g. a Conda or uv-managed Python 3.10.

### Manual Setup

If you prefer manual setup:

```bash
# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate  # Windows
source venv/bin/activate  # Unix/Mac

# Install dependencies (from pyproject.toml or requirements.txt)
pip install -e .
# OR
pip install -r requirements.txt

# Install models and plugin launcher
python scripts/install_to_gimp.py
```

### About Dependencies

This project uses **`pyproject.toml`** as the source of truth for dependencies (modern Python standard, PEP 621). A **`requirements.txt`** file is also provided for convenience. It mirrors `pyproject.toml`: the core dependencies followed by the `dev` extra (pytest and tools).

**Important: PyTorch Installation**

The installation script automatically detects your system's CUDA version and installs the appropriate PyTorch build. However, if you're installing manually, PyTorch (`torch` and `torchvision`) must be installed separately based on your system configuration.

**Automatic installation (recommended):**
The `install_to_gimp.py` script automatically:
- Detects NVIDIA GPU and CUDA version using `nvidia-smi`
- Installs PyTorch with CUDA support if GPU detected
- Falls back to CPU-only version if no GPU found

**Manual installation (if needed):**
```bash
# CPU-only (works everywhere):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# CUDA 11.8 (common):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CUDA 12.4 / 13.0:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Then install project dependencies:
pip install -e .

# Install MobileSAM package (required for CLIP + MobileSAM model):
pip install git+https://github.com/ChaoningZhang/MobileSAM.git  # or pip install -r requirements.txt

# Install exactly ONE ONNX Runtime (required for background removal):
pip install onnxruntime        # CPU
pip install onnxruntime-gpu    # NVIDIA GPU
```

**Dependency Categories:**
- **Core dependencies** (required): Listed in `pyproject.toml` under `[project.dependencies]` and `requirements.txt`
- **PyTorch** (required, install separately): Must be installed based on your system - see above
- **ONNX Runtime** (required, install separately): `onnxruntime` or `onnxruntime-gpu`, not both. The install script picks one
- **Development dependencies** (optional): Listed in `pyproject.toml` under `[project.optional-dependencies.dev]` and at the end of `requirements.txt` - only needed for development/testing (includes pytest)

**To add a dependency**: Update `pyproject.toml`, then `requirements.txt` to match (or regenerate it with `python scripts/generate_requirements.py`)


## Assigning a Keyboard Shortcut

In GIMP 3, complete the following steps to assign a tool from this plugin to a keyboard shortcut:
- Navigate to Edit > Keyboard Shortcuts
- In the popup window, search for the tool name, for example `text-select`
- Assign the shortcut by clicking into the shortcut column and save.

In choosing the keyboard shortcut, remember that GIMP has quite a few keybinds already registered for its internal methods. It is adviseable to find a keybind that will not conflict with any existing ones, for example `Ctrl+Alt+S` for text-select (in most cases).

| Category & Likelihood | Suggested Key Combinations |
|-----------------------|----------------------------|
| Most Available (Complex combos) | Ctrl+Alt+[Letter/Number], Ctrl+Shift+Alt+[Key] |
| Often Available (Ctrl+Shift combos) | Ctrl+Shift+[E, J, K, L, N, Q, U, Y], Ctrl+Shift+[F1-F12] |


## Project Structure

```
gimp-toolset/
├── venv/                    # Virtual environment (created automatically)
├── src/thm_gimp_toolset/   # Main package
│   ├── plugin/              # GIMP interface layer
│   └── tools/               # ML processing layer
├── models/                  # Local model storage (gitignored)
├── tests/                   # unit/ and integration/ tests
├── scripts/                 # Development utilities
└── thm_gimp_toolset_entry.py  # Plugin entry point
```

## Development

### Making Changes

Since the plugin uses your local source code and venv:

1. **Edit code** in `src/thm_gimp_toolset/`
2. **Restart GIMP** (or reload plugins if GIMP supports it)
3. Changes are immediately available - no reinstallation needed!

### Running Tests

```bash
# Activate venv first
venv\Scripts\activate  # Windows
source venv/bin/activate  # Unix/Mac

# Dev extras include pytest (install_to_gimp.py doesn't install them)
pip install -e ".[dev]"

# run_tests.py uses venv/'s Python whichever Python launches it
python scripts/run_tests.py                  # all tests
python scripts/run_tests.py tests/unit       # unit tests only
python scripts/run_tests.py -m integration   # integration tests only
```

Tests are split into two directories:
- `tests/unit/`: runs in-process, without GIMP. GIMP's Python bindings are
  replaced by `tests/gi_stub.py`.
- `tests/integration/`: runs the real worker subprocess or uses the real
  ML packages, and skips when they are absent.

The real-model text-select test is opt-in, because open_clip may download
CLIP weights on first use. To run it, set `THM_RUN_MODEL_TESTS=1` first. It
also needs `models/clip-sam/sam/mobile_sam.pt`. The same variable enables the
real-model super-resolution test, which needs `RealESRGAN_x2plus.pth` and
`RealESRGAN_x4plus.pth` in `models/realesrgan/`, the real-model
background-removal tests, which need `isnet-general-use.onnx` under `models/rembg/`,
the OWLv2 text-select test, which needs OWLv2 downloaded into `models/owlv2/`, and
the HQ-SAM test, which needs `models/clip-sam/sam-hq/sam_hq_vit_tiny.pth`.

### Evaluating text-select

`scripts/evaluate_segmentation.py` scores text-select variants (baseline,
refine-edges, OWLv2 boxes, both) against hand-drawn masks, with IoU for the
region and a boundary F-score for edge quality. A case folder holds the
images, their masks (white = selected, same size as the image) and a
`cases.json`:

```json
[{"image": "dog.jpg", "mask": "dog.mask.png", "prompt": "a dog"}]
```

```bash
venv\Scripts\python scripts/evaluate_segmentation.py eval_cases [--variant owlv2 ...] [--output-dir eval_out]
```

With `--output-dir`, the predicted masks and `results.json` are saved too.

The tests that launch `gimp-console` are opt-in: set `THM_RUN_GIMP_TESTS=1`.
They cover `run_tool.py randomize-filters` and the GEGL API check below, and
find GIMP the same way the runner does (`GIMP_CONSOLE`, or the default
install), skipping if it is not found.

### Checking the GEGL API

`scripts/check_gegl_api.py` checks, in a headless `gimp-console` (GIMP 3.2+),
the GIMP/GEGL calls Randomize Filters relies on:
- the GIMP version;
- that every catalogue operation and property exists, with sampled ranges
  inside GEGL's limits;
- each operation applied alone, which must change the image;
- editable (unmerged) filters;
- `randomize_filters` with a new layer;
- rejection of indexed images.

It writes one image per operation to `--output-dir` for a visual check,
plus `report.json`, and exits 0 when everything passes:

```bash
venv\Scripts\python scripts/check_gegl_api.py --output-dir gegl_check [--input photo.png] [--gimp PATH]
```

### Code Formatting

```bash
# With venv activated
black src/ tests/
```

### Adding Dependencies

```bash
# Activate venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Unix/Mac

# Install new package
pip install <package-name>

# Update pyproject.toml and requirements.txt
```

## Troubleshooting

### Plugin doesn't appear in GIMP

1. **Check GIMP version**: Must be GIMP 3.0
   ```bash
   gimp --version
   ```

2. **Check plugin launcher**: Verify `thm_gimp_toolset.py` exists in GIMP's plugins directory
   - Windows: `%APPDATA%\GIMP\3.0\plug-ins\`
   - Linux: `~/.config/GIMP/3.0/plug-ins/`
   - Mac: `~/Library/Application Support/GIMP/3.0/plug-ins/`

3. **Check Python path**: The launcher script should point to your project directory

4. **Check GIMP error log**: Look for Python import errors
   - Windows: Check GIMP's error console
   - Linux/Mac: Check terminal output when starting GIMP

### Import errors

If you see import errors, ensure:
- Virtual environment is set up correctly: `python -m venv venv`
- Dependencies are installed: `pip install -e .`
- The launcher script's paths are correct
- You've restarted GIMP after installation

### GIMP can't find the plugin

- Verify the launcher script exists in GIMP's plugins directory
- Check file permissions (Unix/Mac): `chmod +x thm_gimp_toolset.py`
- Restart GIMP completely
- Check that the launcher script points to the correct project path

## Why This Approach?

### Local Virtual Environment

- **Isolation**: Dependencies don't interfere with GIMP's Python or system Python
- **Development**: Easy to add/remove packages during development
- **Version Control**: `.gitignore` excludes `venv/`, keeping repo clean
- **Portability**: Each developer has their own venv

### Launcher Script

The installation creates a launcher script in GIMP's plugin directory that:
- Points to your project directory (not a fixed installation)
- Sets up Python path to include project source and venv
- Makes code changes immediately available (just restart GIMP)
- Doesn't modify GIMP's Python environment

## Available Tools

The plugin provides multiple tools accessible from GIMP's menu:

- **Select by Text Prompt** (`Tools > THM GIMP Toolset > Select by Text Prompt...`)
  - Describe what to select in natural language
  - Adjustable confidence threshold
  - Refine edges: removes speckle and small stray regions, fills small
    holes, and smooths the outline
  - Object Finder: `clip-points` (CLIP picks image patches as SAM points)
    or `owlv2-boxes` (OWLv2 finds the object's box, which gives SAM its
    extent and reports when nothing matches), with a detection threshold
    for OWLv2
  - Mask Model: `mobile-sam` (fast, the default) or HQ-SAM, trained for
    finer boundaries: `hq-sam-tiny` (about as fast), `hq-sam-vit-b`,
    `hq-sam-vit-l`, `hq-sam-vit-h` (larger and slower; use a GPU)

- **Remove Background** (`Tools > THM GIMP Toolset > Remove Background...`)
  - Automatic background removal with rembg matting models: `auto`
    (`isnet-general-use`), `birefnet-general` (best edges, slowest),
    `u2net`, `u2net_human_seg` (people), `isnet-anime` (illustrations)
  - Option to replace with solid color or transparency
  - Edge smoothing (blurs the mask edge; 0 = as predicted)
  - The result is added as a new layer, "Background Removed"

- **Super Resolution / Upscale** (`Tools > THM GIMP Toolset > Super Resolution / Upscale...`)
  - Upscale images 1.5x to 4x with Real-ESRGAN (loaded via `spandrel`)
  - Models: `auto` (2x model up to 2x, 4x model above), `realesrgan-x4plus`,
    `realesrgan-x2plus`, `realesr-general-x4v3`, or `bicubic` (no model)
  - The result opens in a new image window; the source image is unchanged
  - Uses the GPU when PyTorch has CUDA; on CPU a large image at 4x can take
    several minutes (the run is stopped after 30 minutes)

- **Randomize Filters** (`Tools > THM GIMP Toolset > Randomize Filters...`), GIMP 3.2+
  - Applies 1-4 random GEGL filters with bounded settings, so the image stays recognisable
  - Seeded: reuse a seed (shown in the new layer's name) to repeat a result
  - Runs inside GIMP, with no model or worker subprocess
  - Scripts can call `thm_gimp_toolset.plugin.gegl_randomize.randomize_filters(image, layer, ...)` directly

### Running tools from the command line

`scripts/run_tool.py` runs a tool on image files without opening GIMP's UI.
When every input is done, it prints one JSON line per input to stdout
(logs go to stderr):

```json
{"input": "photo.png", "outputs": {"image": "C:\\work\\out\\photo.super-resolution.png"}}
{"input": "missing.png", "error": "FileNotFoundError: input not found: missing.png"}
```

- Output files are absolute paths, and each one has been checked to exist
  after the run; a missing one turns that input's line into an error.
- Other output values are passed through, e.g. text-select's `confidence`.
  When text-select selects nothing, its line has no `mask` key.
- Exit code: 0 if every input succeeded, 1 if any failed, 2 for a usage
  error (bad `--param`, unknown tool), with no JSON lines.

```bash
venv\Scripts\python scripts/run_tool.py randomize-filters a.png b.png --output-dir out
venv\Scripts\python scripts/run_tool.py randomize-filters a.png --output-dir out --param seed=42 --param intensity=0.5
venv\Scripts\python scripts/run_tool.py text-select photo.png --output-dir out --param "text-prompt=a dog"
```

- `randomize-filters` launches `gimp-console` (GIMP 3.2+) once for all
  inputs. It is found via `--gimp PATH`, the `GIMP_CONSOLE` environment
  variable, or the default `C:\Program Files\GIMP 3\bin` install.
- The other tools run in the venv, without GIMP.
- Outputs are named `<input name>.<tool>.<ext>`.
- Run with `--help` to list the options.

## Models

The plugin uses models for core functionality:

- **CLIP + MobileSAM**: Text-prompted segmentation (lightweight, ~200MB total)
- **OWLv2** (`google/owlv2-base-patch16-ensemble`, ~600MB): text-select's
  `owlv2-boxes` Object Finder. The installer pre-downloads it into `models/owlv2/`
- **HQ-SAM** (`segment-anything-hq`): text-select's `hq-sam-*` mask models.
  The installer pre-downloads the tiny one into `models/clip-sam/sam-hq/`;
  vit-b/l/h (about 0.4, 1.2 and 2.5 GB) download when first chosen
- **Real-ESRGAN**: Super resolution. The installer pre-downloads the x2 and x4
  models into `models/realesrgan/`; other choices download on first use
- **rembg**: Background removal. The installer pre-downloads `isnet-general-use`
  into `models/rembg/`; other methods download on first use
- Models are automatically downloaded on first use
- Models are cached locally in the `models/` directory

Model dependencies are installed automatically with the plugin. If you need to install them separately:

```bash
# Activate venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Unix/Mac

# Install dependencies (includes model dependencies)
pip install -e .
```

## Documentation

- **Architecture**: See `ARCHITECTURE.md` for detailed architecture and design decisions
- **Getting Started**: This README covers installation and basic usage

## License

MIT License
