# GIMP Toolset Architecture

This document describes the architecture and design decisions for the GIMP Toolset plugin.

## Overview

The GIMP Toolset is built using a **Bridge Pattern** with clear separation between Plugin and Tool layers. This architecture allows for a single plugin installation that provides multiple AI-powered tools, each with its own interface but sharing common infrastructure.

## Architecture Principles

1. **One Plugin, Multiple Tools**: A single master plugin registers multiple procedures
2. **Clean Separation**: Plugin layer handles GIMP interaction, Tool layer handles AI processing
3. **Extensibility**: Easy to add new tools by creating a class and registering it
4. **No Global State**: Avoid scattered cache files and configuration files
5. **Modern Standards**: Uses `pyproject.toml` for dependencies, Python 3.10+, GIMP 3.0 API

## Project Structure

```
gimp-toolset/
├── src/
│   └── gimp_toolset/
│       ├── __init__.py           # Main plugin registration
│       ├── plugin/
│       │   ├── __init__.py
│       │   ├── toolset_plugin.py # Master plugin class
│       │   ├── dialog_manager.py # Handles tool-specific UIs
│       │   ├── gimp_bridge.py    # GIMP API interactions
│       │   └── utils.py          # GIMP-specific utilities
│       └── tools/
│           ├── __init__.py
│           ├── base_tool.py      # Abstract base class
│           ├── text_select.py    # Text prompt selection tool
│           ├── text_prompt_tool.py    # Core AI logic
│           ├── model_manager.py  # Shared model loading
│           └── selection_converter.py # Mask → GIMP selection
├── models/                       # Local model storage (gitignored)
├── tests/                        # Unit tests
├── scripts/                      # Development utilities
└── pyproject.toml                # Modern Python packaging
```

## Core Data Flow

```mermaid
sequenceDiagram
    participant U as User
    participant G as GIMP
    participant P as ToolsetPlugin
    participant T as TextSelectTool
    participant M as AI Model (e.g., CLIP-SAM)
    
    U->>G: Runs "Select by Text Prompt"
    G->>P: Calls plugin.run()
    P->>U: Shows dialog with text input
    U->>P: Enters "dog" and clicks OK
    P->>P: Saves current layer to temp file
    P->>T: Calls tool.process()
    T->>M: Loads model (cached locally)
    T->>M: Query: segment("dog", image)
    M-->>T: Returns segmentation mask
    T->>T: Converts mask to polygon coordinates
    T->>P: Returns selection data
    P->>G: Creates GIMP selection channel
    G-->>U: Selection active on image
```

## Key Components

### 1. Plugin Layer (`src/gimp_toolset/plugin/`)

#### ToolsetPlugin (Master Plugin)
- Extends `Gimp.PlugIn`
- Registers all tools via `_TOOL_REGISTRY`
- Dynamically loads and runs tools
- Handles procedure registration with GIMP's PDB

#### DialogManager
- Creates consistent Gtk-based dialogs
- Supports text inputs, sliders, checkboxes
- Provides error and info dialogs

#### GimpBridge
- Saves layers to temporary files
- Creates selections from polygons or masks
- Loads images as layers
- Abstracts GIMP API interactions

### 2. Tool Layer (`src/gimp_toolset/tools/`)

#### BaseAITool (Abstract Base Class)
- Defines common interface for all tools
- Handles execution flow (dialog → processing → results)
- Manages temporary file workspace
- Provides error handling

#### TextSelectTool
- Implements text-prompted object selection
- Uses AI models (CLIP-SAM, OWL-ViT, SEEM)
- Converts masks to GIMP selections
- Supports threshold and edge refinement
- Provides user feedback when no selection can be created

#### BackgroundRemoveTool
- AI-powered background removal
- Supports transparency or color replacement
- Edge smoothing controls
- Loads results as new layer

#### SuperResolutionTool
- Image upscaling with configurable scale factors
- Preserve details option
- Multiple model support (ESRGAN, Real-ESRGAN, etc.)
- Loads upscaled image as new layer

#### ModelManager
- Handles model downloading and caching
- Manages model lifecycle
- Stores models in `models/` directory
- Falls back to placeholder models if dependencies unavailable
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
        "module": "gimp_toolset.tools.text_select",
        "class": "TextSelectTool",
        "menu_label": "Select by Text Prompt...",
        "menu_path": "<Image>/Filters/AI Tools/Selection/",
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

All tools extend `BaseAITool` and implement:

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
- **Model Loading**: Fallback to placeholder models if dependencies unavailable

All tools validate inputs early and provide clear error messages to users.

## Critical Improvements Over GIMP-ML

1. **No scattered cache files**: Uses `tempfile.NamedTemporaryFile()` with proper cleanup
2. **Single responsibility tools**: Each tool does one thing well
3. **Proper dependency management**: `pyproject.toml` with pinned versions
4. **No global state**: Avoids the `gimp_ml_config.pkl` pattern
5. **Modern model choices**: Uses 2023-2024 models, not outdated ones
6. **Multi-tool architecture**: One plugin, multiple tools (not separate plugins)
7. **Local venv**: Dependencies isolated in project directory

## Future Enhancements

Potential additions to the toolset:

- **Style Transfer**: Apply artistic styles to images
- **Inpainting**: AI-powered content removal and filling
- **Colorization**: Colorize black & white photos
- **Progress Indicators**: Visual feedback for long-running operations (model loading, processing)
- **Performance Optimization**: Caching, batch processing, GPU acceleration
- **Additional Models**: OWL-ViT, SEEM, and other segmentation models

## Design Decisions

### GIMP 3.0 Only
The plugin requires GIMP 3.0 for:
- Expanded scripting and API support
- Better Python integration
- More modern plugin architecture
- Future-proof for new features

### Local Virtual Environment
Dependencies are managed in a local `venv/` directory:
- **Isolation**: Doesn't interfere with GIMP's Python or system Python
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
- **Graceful Degradation**: Tools work with placeholder functionality if models unavailable
- **Exception Chaining**: Errors include context for debugging

## Development Guidelines

When adding new tools:

1. **Create Tool Class**: Extend `BaseAITool` and implement required methods
2. **Register Tool**: Add entry to `ToolsetPlugin._TOOL_REGISTRY`
3. **Implement Processing**: Add AI model integration in `process()` method
4. **Handle Results**: Implement `_load_results_to_gimp()` for tool-specific loading
5. **Add Validation**: Validate inputs and handle errors gracefully
6. **Test**: Ensure tool works with and without model dependencies

See existing tools (`TextSelectTool`, `BackgroundRemoveTool`, `SuperResolutionTool`) for examples.

