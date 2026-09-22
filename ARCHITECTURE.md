# THM GIMP Toolset Architecture

This document describes the architecture and design decisions for the THM GIMP Toolset plugin.

## Overview

The THM GIMP Toolset is built using a **Bridge Pattern** with clear separation between Plugin and Tool layers. This architecture allows for a single plugin installation that provides multiple tools, each with its own interface but sharing common infrastructure. Tools run in isolated subprocesses using a local virtual environment, keeping GIMP's Python environment clean.

## Architecture Principles

1. **One Plugin, Multiple Tools**: A single master plugin registers multiple procedures
2. **Clean Separation**: Plugin layer handles GIMP interaction, Tool layer handles processing
3. **Subprocess Isolation**: Tools run in separate Python processes (venv) to avoid dependency conflicts
4. **Extensibility**: Easy to add new tools by creating a class and registering it
5. **No Global State**: Avoid scattered cache files and configuration files
6. **Modern Standards**: Uses `pyproject.toml` for dependencies, Python 3.10+, GIMP 3.0 API

## Project Structure

```
gimp-toolset/
├── src/
│   └── thm_gimp_toolset/
│       ├── __init__.py           # Main plugin registration
│       ├── plugin/
│       │   ├── __init__.py
│       │   ├── toolset_plugin.py # Master plugin class
│       │   ├── dialog_manager.py # Handles tool-specific UIs
│       │   ├── gimp_bridge.py    # GIMP API interactions
│       │   ├── worker_interface.py # Subprocess management
│       │   ├── gimp_tools/       # GIMP-specific tool wrappers
│       │   │   ├── text_select_tool.py
│       │   │   ├── background_remove_tool.py
│       │   │   └── super_resolution_tool.py
│       │   └── utils.py          # GIMP-specific utilities
│       └── tools/
│           ├── __init__.py
│           ├── base_tool.py      # Abstract base class
│           ├── text_select.py    # Text prompt selection tool
│           ├── text_select_worker.py # Worker subprocess entry point
│           ├── background_remove.py
│           ├── background_remove_worker.py
│           ├── super_resolution.py
│           ├── super_resolution_worker.py
│           ├── model_manager.py  # Shared model loading
│           └── selection_converter.py # Mask → GIMP selection
├── models/                       # Local model storage (gitignored)
├── venv/                         # Local virtual environment (gitignored)
├── tests/                        # Unit tests
├── scripts/                      # Development utilities
└── pyproject.toml                # Modern Python packaging
```

## Core Data Flow

```mermaid
sequenceDiagram
    participant U as User
    participant G as GIMP (Python)
    participant P as ToolsetPlugin
    participant W as WorkerInterface
    participant V as Venv Subprocess
    participant T as Tool Worker
    participant M as Model (e.g., CLIP + MobileSAM)
    
    U->>G: Runs "Select by Text Prompt"
    G->>P: Calls plugin.run()
    P->>U: Shows dialog with text input
    U->>P: Enters "dog" and clicks OK
    P->>P: Saves current layer to temp file
    P->>W: run_tool_in_subprocess()
    W->>V: Spawns Python subprocess (venv)
    V->>T: Calls worker function
    T->>M: Loads model (cached locally)
    T->>M: Query: segment("dog", image)
    M-->>T: Returns segmentation mask
    T->>T: Saves mask to output file
    T-->>V: Returns output file paths (JSON)
    V-->>W: Subprocess completes
    W-->>P: Returns output files dict
    P->>G: Creates GIMP selection from mask
    G-->>U: Selection active on image
```

**Key Point**: Processing happens in an isolated subprocess using the project's venv, keeping GIMP's Python environment clean and allowing tools to use dependencies that may conflict with GIMP's requirements.

## Key Components

### 1. Plugin Layer (`src/thm_gimp_toolset/plugin/`)

#### ToolsetPlugin (Master Plugin)
- Extends `Gimp.PlugIn`
- Registers all tools via `_TOOL_REGISTRY`
- Dynamically loads and runs tools
- Handles procedure registration with GIMP's PDB
- Menu path: `Tools > THM GIMP Toolset`

#### DialogManager
- Creates consistent Gtk-based dialogs
- Supports text inputs, sliders, checkboxes
- Provides error and info dialogs

#### GimpBridge
- Saves layers to temporary files
- Creates selections from polygons or masks
- Loads images as layers
- Abstracts GIMP API interactions

#### WorkerInterface
- Manages subprocess execution of tools
- Finds and uses Python executable from venv
- Creates temporary worker scripts
- Handles JSON communication between GIMP and subprocess
- Provides timeout and error handling

### 2. Tool Layer (`src/thm_gimp_toolset/tools/`)

#### BaseTool (Abstract Base Class)
- Defines common interface for all tools
- Handles execution flow (dialog → subprocess → results)
- Manages temporary file workspace
- Provides error handling
- Delegates processing to worker subprocesses via WorkerInterface

#### Tool Structure
Each tool has two components:
1. **GIMP Tool Wrapper** (`plugin/gimp_tools/`): Handles UI, dialog, and GIMP integration
2. **Worker Function** (`tools/*_worker.py`): Pure Python function that runs in subprocess

#### TextSelectTool
- Implements text-prompted object selection
- Finds the object with CLIP patch points or OWLv2 boxes (Object Finder),
  then makes the mask with MobileSAM or an HQ-SAM model (Mask Model)
- Converts masks to GIMP selections
- Supports threshold and edge refinement (`tools/mask_refine.py`)
- `scripts/evaluate_segmentation.py` compares these options against
  hand-drawn masks
- Provides user feedback when no selection can be created

#### BackgroundRemoveTool
- Background removal with rembg matting models (`tools/rembg_model.py`),
  on ONNX Runtime
- Transparency or solid-colour replacement; edge smoothing blurs the mask
- Loads the result as a new layer

#### SuperResolutionTool
- Image upscaling by 1.5x-4x with Real-ESRGAN, loaded via `spandrel`
  (`tools/upscale_model.py`), or plain bicubic
- Runs the model in overlapping tiles and resizes its native 2x/4x output
  to the exact factor
- Opens the upscaled image in a new image window

#### ModelManager
- Handles model downloading and caching
- Manages model lifecycle
- Stores models in `models/` directory
- Raises an error if a model's dependencies are missing or loading fails; there are no placeholder models
- Validates model loading and provides clear error messages

#### SelectionConverter
- Converts segmentation masks to polygon coordinates
- Simplifies polygons for GIMP compatibility
- Creates selection channels
- Validates mask inputs (dimensions, type, non-empty)
- Falls back gracefully if contour libraries unavailable

## Master Plugin Architecture

The `ToolsetPlugin` uses a registry pattern to manage multiple tools:

```python
_TOOL_REGISTRY = {
    "text-select": {
        "module": "thm_gimp_toolset.plugin.gimp_tools.text_select_tool",
        "class": "TextSelectTool",
        "menu_label": "Select by Text Prompt...",
        "menu_path": "<Image>/Tools/THM GIMP Toolset/",
    },
    # Future tools can be added here easily
}
```

**Benefits:**
- Single installation provides all tools
- Easy to add new tools (just create class and register)
- Shared infrastructure (model loading, dialogs, utilities)
- Consistent user experience

## Tool Interface

All tools extend `BaseTool` and implement:

- `get_properties()`: Returns GObject property definitions for UI
- `get_default_values()`: Returns default parameter values
- `create_dialog()`: Creates and shows tool-specific dialog
- `process()`: Executes AI processing, returns output files
- `_load_results_to_gimp()`: Loads results back into GIMP (tool-specific)

## Error Handling & Validation

The codebase implements comprehensive error handling and validation:

- **Input Validation**: File existence, image dimensions, parameter ranges
- **Error Propagation**: Exceptions include context and chain properly
- **User Feedback**: Informative dialogs for failures and empty results
- **Empty State Handling**: Graceful handling of empty masks, no polygons, etc.
- **Model Loading**: A failed model load raises an error that is shown to the user

All tools validate inputs early and provide clear error messages to users.

## Design Decisions

### GIMP 3.0 Only
The plugin requires GIMP 3.0 for:
- Expanded scripting and API support
- Better Python integration
- More modern plugin architecture
- Future-proof for new features

### Local Virtual Environment & Subprocess Architecture
Dependencies are managed in a local `venv/` directory and tools run in isolated subprocesses:
- **Isolation**: Doesn't interfere with GIMP's Python or system Python
- **Subprocess Execution**: Tools run in separate Python processes using venv
- **Dependency Freedom**: Tools can use dependencies that conflict with GIMP's requirements
- **Development**: Easy to add/remove packages during development
- **Version Control**: `.gitignore` excludes `venv/`, keeping repo clean
- **Portability**: Each developer has their own venv

### Launcher Script Pattern
A launcher script in GIMP's plugin directory:
- Points to project directory (not a fixed installation)
- Sets up Python path dynamically
- Makes code changes immediately available
- Doesn't modify GIMP's Python environment

### Error Handling Strategy
- **Fail Fast**: Validate inputs early with clear error messages
- **User Feedback**: Informative dialogs explain failures and suggest solutions
- **Visible Failures**: A missing or broken model is reported as an error, not replaced by placeholder output
- **Exception Chaining**: Errors include context for debugging

## Development Guidelines

When adding new tools:

1. **Create GIMP Tool Wrapper**: Extend `BaseTool` in `plugin/gimp_tools/` and implement required methods
2. **Create Worker Function**: Implement pure Python worker function in `tools/*_worker.py` that runs in subprocess
3. **Register Tool**: Add entry to `ToolsetPlugin._TOOL_REGISTRY` pointing to GIMP tool wrapper
4. **Update Worker Interface**: Add tool name mapping in `WorkerInterface._create_worker_script()`
5. **Implement Processing**: Add model integration in worker function
6. **Handle Results**: Implement `_load_results_to_gimp()` in GIMP tool wrapper for tool-specific loading
7. **Add Validation**: Validate inputs and handle errors gracefully
8. **Test**: Ensure tool works with and without model dependencies

See existing tools (`TextSelectTool`, `BackgroundRemoveTool`, `SuperResolutionTool`) for examples.

### TODO: Future Enhancements

Potential additions to the toolset:

- **Style Transfer**: Apply artistic styles to images
- **Inpainting**: Content removal and filling
- **Colorization**: Colorize black & white photos
- **Progress Indicators**: Visual feedback for long-running operations (model loading, processing)
- **Performance Optimization**: Caching, batch processing, GPU acceleration
- **Additional Models**: further segmentation models, chosen with `scripts/evaluate_segmentation.py`

