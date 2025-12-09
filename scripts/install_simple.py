#!/usr/bin/env python3
"""
Simplified installation script for GIMP Toolset Plugin.

This script follows the GIMP-ML approach:
- Creates a venv in the project directory
- Installs AI dependencies in the venv
- Creates a minimal launcher that runs in GIMP's Python
- AI tools will run in venv via subprocess (to be implemented)
"""

import os
import sys
import subprocess
import platform
import venv
import re
import shutil
from pathlib import Path


def find_gimp_plugins_dir():
    """Find GIMP's plugins directory."""
    system = platform.system()
    
    if system == "Windows":
        gimp_config_dir = os.path.expanduser(r"~\AppData\Roaming\GIMP\3.0")
        gimp_plugins_dir = os.path.join(gimp_config_dir, "plug-ins")
    elif system == "Linux":
        gimp_config_dir = os.path.expanduser("~/.config/GIMP/3.0")
        gimp_plugins_dir = os.path.join(gimp_config_dir, "plug-ins")
    elif system == "Darwin":  # macOS
        gimp_config_dir = os.path.expanduser("~/Library/Application Support/GIMP/3.0")
        gimp_plugins_dir = os.path.join(gimp_config_dir, "plug-ins")
    else:
        print(f"Unsupported platform: {system}")
        return None
    
    return gimp_plugins_dir


def setup_venv(project_root, recreate=False):
    """Set up virtual environment in project directory."""
    venv_dir = project_root / "venv"
    was_created = False
    
    if venv_dir.exists():
        if recreate:
            print(f"Removing existing virtual environment...")
            try:
                shutil.rmtree(venv_dir)
                print("Virtual environment removed.")
            except Exception as e:
                print(f"Error removing venv: {e}")
                return None, False
        else:
            print(f"Virtual environment already exists at: {venv_dir}")
            return venv_dir, False
    
    print(f"Creating virtual environment at: {venv_dir}")
    try:
        venv.create(venv_dir, with_pip=True)
        print("Virtual environment created successfully!")
        was_created = True
        return venv_dir, was_created
    except Exception as e:
        print(f"Error creating virtual environment: {e}")
        return None, False


def detect_cuda_version():
    """Detect CUDA version installed on the system."""
    has_gpu = False
    cuda_version = None
    
    # Try nvidia-smi
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            has_gpu = True
            match = re.search(r"CUDA Version:\s*(\d+\.\d+)", result.stdout)
            if match:
                cuda_version = match.group(1)
                print(f"Detected NVIDIA GPU with CUDA {cuda_version}")
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    
    # Check Windows CUDA paths
    if platform.system() == "Windows" and not cuda_version:
        cuda_paths = [
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA",
            r"C:\Program Files (x86)\NVIDIA GPU Computing Toolkit\CUDA",
        ]
        for base_path in cuda_paths:
            if os.path.exists(base_path):
                try:
                    versions = [d for d in os.listdir(base_path) 
                              if os.path.isdir(os.path.join(base_path, d)) 
                              and re.match(r'^\d+\.\d+$', d)]
                    if versions:
                        versions.sort(key=lambda x: tuple(map(int, x.split('.'))))
                        cuda_version = versions[-1]
                        has_gpu = True
                        print(f"Detected CUDA {cuda_version} installation")
                        break
                except OSError:
                    pass
    
    return cuda_version, has_gpu


def get_pytorch_index_url(cuda_version=None):
    """Determine PyTorch index URL based on CUDA version."""
    if cuda_version:
        major_minor = tuple(map(int, cuda_version.split('.')))
        
        if major_minor >= (13, 0):
            return ("https://download.pytorch.org/whl/cu124", "CUDA 13.0+")
        elif major_minor >= (12, 4):
            return ("https://download.pytorch.org/whl/cu124", "CUDA 12.4")
        elif major_minor >= (12, 1):
            return ("https://download.pytorch.org/whl/cu121", "CUDA 12.1")
        elif major_minor >= (11, 8):
            return ("https://download.pytorch.org/whl/cu118", "CUDA 11.8")
        elif major_minor >= (11, 7):
            return ("https://download.pytorch.org/whl/cu117", "CUDA 11.7")
        else:
            return ("https://download.pytorch.org/whl/cu118", f"CUDA {cuda_version} (using 11.8 build)")
    
    return ("https://download.pytorch.org/whl/cpu", "CPU-only")


def install_dependencies_to_venv(venv_python, project_root):
    """Install dependencies into the project's virtual environment."""
    print(f"\nInstalling dependencies to {venv_python}...")
    
    # Upgrade pip
    try:
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"], 
            check=True, capture_output=True, text=True, timeout=300
        )
    except subprocess.CalledProcessError as e:
        print(f"Warning: Could not upgrade pip: {e.stderr}")
    
    # Install PyTorch based on CUDA availability
    cuda_version, has_gpu = detect_cuda_version()
    index_url, description = get_pytorch_index_url(cuda_version)
    
    print(f"\nInstalling PyTorch ({description})...")
    try:
        subprocess.run([
            str(venv_python), "-m", "pip", "install", 
            "torch", "torchvision", "--index-url", index_url
        ], check=True, capture_output=True, text=True, timeout=600)
        print("✓ PyTorch installed")
    except subprocess.CalledProcessError as e:
        print(f"✗ PyTorch installation failed: {e.stderr}")
        print("Falling back to CPU-only PyTorch...")
        try:
            subprocess.run([
                str(venv_python), "-m", "pip", "install", 
                "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"
            ], check=True, capture_output=True, text=True, timeout=600)
            print("✓ CPU-only PyTorch installed")
        except subprocess.CalledProcessError as e2:
            print(f"✗ CPU PyTorch also failed: {e2.stderr}")
            return False
    
    # Install other dependencies from requirements.txt
    requirements = project_root / "requirements.txt"
    if requirements.exists():
        print("\nInstalling from requirements.txt...")
        try:
            subprocess.run([
                str(venv_python), "-m", "pip", "install", "-r", str(requirements)
            ], check=True, capture_output=True, text=True, timeout=300)
            print("✓ Requirements installed")
        except subprocess.CalledProcessError as e:
            print(f"✗ Requirements installation failed: {e.stderr}")
            return False
    
    # Install the package itself in development mode
    print("\nInstalling gimp-toolset package...")
    try:
        subprocess.run([
            str(venv_python), "-m", "pip", "install", "-e", str(project_root)
        ], check=True, capture_output=True, text=True, timeout=300)
        print("✓ Package installed in development mode")
    except subprocess.CalledProcessError as e:
        print(f"✗ Package installation failed: {e.stderr}")
        return False
    
    return True


def install_plugin(recreate_venv=False):
    """
    Install the plugin using the simplified approach.
    
    Creates venv, installs dependencies there, and creates a minimal launcher.
    """
    print("Installing GIMP Toolset Plugin (Simplified Approach)...")
    print("=" * 60)
    
    # Get project root
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    # Step 1: Set up venv
    print("\n[Step 1/3] Setting up virtual environment...")
    venv_dir, venv_was_created = setup_venv(project_root, recreate=recreate_venv)
    if not venv_dir:
        print("Failed to set up virtual environment")
        return False
    
    # Get venv Python path
    if platform.system() == "Windows":
        venv_python = venv_dir / "Scripts" / "python.exe"
    else:
        venv_python = venv_dir / "bin" / "python"
    
    if not venv_python.exists():
        print(f"Error: Python executable not found at {venv_python}")
        return False
    
    # Step 2: Install dependencies to venv
    if venv_was_created or recreate_venv:
        print("\n[Step 2/3] Installing dependencies to venv...")
        if not install_dependencies_to_venv(venv_python, project_root):
            print("Warning: Some dependencies failed to install")
            response = input("Continue with plugin installation? (y/n): ")
            if response.lower() != 'y':
                return False
    else:
        print("\n[Step 2/3] Skipping dependency installation (venv already exists)")
        print("  Use --recreate-venv to reinstall dependencies")
    
    # Step 3: Create minimal launcher
    print("\n[Step 3/3] Creating plugin launcher...")
    plugins_dir = find_gimp_plugins_dir()
    if not plugins_dir:
        print("Failed: Could not find GIMP plugins directory")
        return False
    
    # Create plugin subdirectory (GIMP 3.0 requirement)
    plugin_subdir = Path(plugins_dir) / "gimp_toolset"
    os.makedirs(plugin_subdir, exist_ok=True)
    
    # Remove old plugin file if exists
    old_plugin_file = Path(plugins_dir) / "gimp_toolset.py"
    if old_plugin_file.exists():
        try:
            old_plugin_file.unlink()
            print(f"Removed old plugin file: {old_plugin_file}")
        except Exception as e:
            print(f"Warning: Could not remove old plugin file: {e}")
    
    # Create minimal launcher (using __init__.py as recommended for GIMP 3.x)
    target_file = plugin_subdir / "__init__.py"
    
    # Calculate relative path from plugin to project
    # plugin is at: plug-ins/gimp_toolset/__init__.py
    # project is at: (two levels up from plug-ins)
    launcher_content = '''#!/usr/bin/env python3
"""
GIMP Toolset Plugin - Minimal Launcher
This runs in GIMP's Python, AI tools run in venv via subprocess
"""

import sys
from pathlib import Path

# Calculate paths relative to THIS file
plugin_dir = Path(__file__).parent
# Go up: plug-ins/gimp_toolset -> plug-ins -> GIMP config -> project root
# Actually, we need to go up to find the project
# For now, use absolute path that will be filled in
project_root = Path(r"{project_root}")

# Add ONLY the src directory to sys.path (for plugin code, not AI deps)
src_dir = project_root / "src"
if src_dir.exists():
    sys.path.insert(0, str(src_dir))

# Import GIMP bindings
import gi
gi.require_version('Gimp', '3.0')
from gi.repository import Gimp

try:
    # Import plugin class (lightweight, no AI deps at import time)
    # The plugin class itself doesn't import AI dependencies until tools are run
    from gimp_toolset.plugin.toolset_plugin import ToolsetPlugin
    
    # GIMP 3.0 entry point - register the plugin
    Gimp.main(ToolsetPlugin.__gtype__, sys.argv)
    
except ImportError as e:
    # Write error to home directory for debugging
    error_file = Path.home() / "gimp_toolset_error.txt"
    try:
        with open(error_file, 'w') as f:
            f.write("Import error: " + str(e) + "\\n")
            f.write("sys.path: " + str(sys.path) + "\\n")
            f.write("Looking for: " + str(src_dir) + "\\n")
            f.write("Project root: " + str(project_root) + "\\n")
            import traceback
            f.write("\\nTraceback:\\n" + traceback.format_exc() + "\\n")
    except Exception:
        pass
    raise
'''.format(project_root=project_root)
    
    try:
        with open(target_file, 'w', encoding='utf-8') as f:
            f.write(launcher_content)
        
        # Make executable on Unix-like systems
        if platform.system() != "Windows":
            os.chmod(target_file, 0o755)
        
        print(f"Created plugin launcher: {target_file}")
        print(f"  -> Points to project at: {project_root}")
    except Exception as e:
        print(f"Error creating plugin launcher: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("Installation complete!")
    print("\nNext steps:")
    print("  1. Restart GIMP")
    print("  2. The plugin should appear in: Filters > AI Tools > Selection > Select by Text Prompt...")
    print("\nNote: AI dependencies are in the project venv.")
    print("      The plugin launcher runs in GIMP's Python (no AI deps).")
    print("      AI tools will run in venv via subprocess (to be implemented).")
    
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Install GIMP Toolset Plugin (Simplified)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script uses a simplified approach:
- Creates venv in project directory
- Installs AI dependencies in venv
- Creates minimal launcher (no AI deps) for GIMP

Examples:
  python install_simple.py              # Use existing venv or create if missing
  python install_simple.py --recreate-venv    # Remove and recreate venv
        """
    )
    parser.add_argument(
        "--recreate-venv",
        action="store_true",
        help="Remove and recreate the virtual environment if it exists"
    )
    
    args = parser.parse_args()
    success = install_plugin(recreate_venv=args.recreate_venv)
    sys.exit(0 if success else 1)

