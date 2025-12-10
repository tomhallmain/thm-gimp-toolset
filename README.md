# GIMP Toolset

A GIMP plugin toolkit that enables text-prompted image selection and other AI-powered tools using modern AI models (CLIP-SAM, OWL-ViT, or SEEM).

## Features

- **Text-to-Selection**: Describe what you want to select in natural language
- **Background Removal**: AI-powered automatic background removal with transparency or color replacement
- **Super Resolution**: Upscale images while preserving details
- **Modern AI Models**: Uses state-of-the-art segmentation models (CLIP + MobileSAM)
- **Clean Architecture**: Bridge pattern with clear separation between plugin and tool layers
- **Easy Installation**: Automated setup with virtual environment management
- **Extensible**: Easy to add new AI-powered tools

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
# Plugin appears in: Filters > AI Tools > Selection > Select by Text Prompt...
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

# Install plugin launcher
python scripts/install_to_gimp.py
```

### About Dependencies

This project uses **`pyproject.toml`** as the source of truth for dependencies (modern Python standard, PEP 621). A **`requirements.txt`** file is also provided for convenience with core dependencies only.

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

# Install MobileSAM package (required for CLIP-SAM model):
pip install git+https://github.com/ChaoningZhang/MobileSAM.git  # or pip install -r requirements.txt
```

**Dependency Categories:**
- **Core dependencies** (required): Listed in `pyproject.toml` under `[project.dependencies]` and `requirements.txt`
- **PyTorch** (required, install separately): Must be installed based on your system - see above
- **Development dependencies** (optional): Listed in `pyproject.toml` under `[project.optional-dependencies.dev]` - only needed for development/testing

**To add a dependency**: Update `pyproject.toml` (and optionally `requirements.txt` for core dependencies)

## Project Structure

```
gimp-toolset/
├── venv/                    # Virtual environment (created automatically)
├── src/gimp_toolset/        # Main package
│   ├── plugin/              # GIMP interface layer
│   └── tools/               # ML processing layer
├── models/                  # Local model storage (gitignored)
├── tests/                   # Unit tests
├── scripts/                 # Development utilities
└── gimp_toolset.py          # Plugin entry point
```

## Development

### Making Changes

Since the plugin uses your local source code and venv:

1. **Edit code** in `src/gimp_toolset/`
2. **Restart GIMP** (or reload plugins if GIMP supports it)
3. Changes are immediately available - no reinstallation needed!

### Running Tests

```bash
# Activate venv first
venv\Scripts\activate  # Windows
source venv/bin/activate  # Unix/Mac

pytest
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

2. **Check plugin launcher**: Verify `gimp_toolset.py` exists in GIMP's plugins directory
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
- Check file permissions (Unix/Mac): `chmod +x gimp_toolset.py`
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

The plugin provides multiple AI-powered tools accessible from GIMP's menu:

- **Select by Text Prompt** (`Filters > AI Tools > Selection > Select by Text Prompt...`)
  - Describe what to select in natural language
  - Adjustable confidence threshold
  - Edge refinement options

- **Remove Background** (`Filters > AI Tools > Editing > Remove Background...`)
  - Automatic background removal
  - Option to replace with solid color or transparency
  - Edge smoothing controls

- **Super Resolution / Upscale** (`Filters > AI Tools > Enhancement > Super Resolution / Upscale...`)
  - Upscale images 1.5x to 4x
  - Preserve fine details option
  - Multiple model support

## AI Models

The plugin requires AI models for core functionality:

- **CLIP + MobileSAM**: Text-prompted segmentation (lightweight, ~200MB total)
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
