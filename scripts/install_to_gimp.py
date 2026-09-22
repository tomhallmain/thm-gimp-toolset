#!/usr/bin/env python3
"""
Installation script for GIMP Toolset Plugin.

This script sets up a local virtual environment, installs dependencies,
and creates a launcher script in GIMP's plugins directory.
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
    """
    Find GIMP's plugins directory.

    Returns:
        Path to GIMP's plugins directory, or None if not found
    """
    system = platform.system()

    if system == "Linux":
        # Common Linux locations for GIMP 3.0
        possible_paths = [
            "/usr/bin/gimp",
            "/usr/local/bin/gimp",
            os.path.expanduser("~/.local/bin/gimp"),
        ]
        gimp_config_dir = os.path.expanduser("~/.config/GIMP/3.0")
        gimp_plugins_dir = os.path.join(gimp_config_dir, "plug-ins")

    elif system == "Windows":
        # Common Windows locations for GIMP 3.0
        possible_paths = [
            r"C:\Program Files\GIMP 3\bin\gimp-3.0.exe",
            r"C:\Program Files (x86)\GIMP 3\bin\gimp-3.0.exe",
            os.path.expanduser(r"~\AppData\Local\Programs\GIMP\bin\gimp-3.0.exe"),
            # Also check for portable installations
            r"C:\Program Files\GIMP\bin\gimp.exe",
        ]
        gimp_config_dir = os.path.expanduser(r"~\AppData\Roaming\GIMP\3.0")
        gimp_plugins_dir = os.path.join(gimp_config_dir, "plug-ins")

    elif system == "Darwin":  # macOS
        possible_paths = [
            "/Applications/GIMP.app/Contents/MacOS/gimp",
            os.path.expanduser("~/Applications/GIMP.app/Contents/MacOS/gimp"),
        ]
        gimp_config_dir = os.path.expanduser("~/Library/Application Support/GIMP/3.0")
        gimp_plugins_dir = os.path.join(gimp_config_dir, "plug-ins")

    else:
        print(f"Unsupported platform: {system}")
        return None

    # Try to find GIMP installation
    gimp_exe = None
    for path in possible_paths:
        if os.path.exists(path):
            gimp_exe = path
            break

    if not gimp_exe:
        print("Could not find GIMP installation.")
        print("Please install GIMP 3.0 or specify the path manually.")
        return None

    print(f"Found GIMP at: {gimp_exe}")
    print(f"GIMP plugins directory: {gimp_plugins_dir}")

    return gimp_plugins_dir


def running_from(venv_dir):
    """Whether this script is running under the interpreter of the venv at ``venv_dir``."""
    return Path(sys.prefix).resolve() == Path(venv_dir).resolve()


def describe_interpreter(python):
    """``(version, base_prefix)`` of the interpreter at ``python``; raises if it can't run."""
    output = subprocess.check_output(
        [str(python), "-c", "import platform, sys; print(platform.python_version()); print(sys.base_prefix)"],
        text=True,
    )
    version, base_prefix = output.strip().splitlines()
    return version, base_prefix


def setup_venv(project_root, recreate=False, base_python=None):
    """
    Set up virtual environment if it doesn't exist.
    
    Args:
        project_root: Path to project root directory
        recreate: If True and venv exists, remove and recreate it
        base_python: Interpreter to create the venv from (default: the one
            running this script). On Windows, compiled packages in the venv
            load DLLs from the base interpreter's folder before System32, so
            a base install with stray or outdated DLLs affects the venv.
        
    Returns:
        Tuple of (Path to venv Python executable, was_created) where:
        - Path to venv Python executable, or None if failed
        - was_created: True if venv was just created, False if it already existed
    """
    venv_dir = project_root / "venv"
    was_created = False
    
    if venv_dir.exists():
        if recreate:
            print(f"Removing existing virtual environment at: {venv_dir}")
            try:
                shutil.rmtree(venv_dir)
                print("Virtual environment removed.")
            except Exception as e:
                print(f"Error removing virtual environment: {e}")
                return None, False
        else:
            print(f"Virtual environment already exists at: {venv_dir}")
            print("  (Use --recreate-venv to recreate it)")
            if base_python:
                print("  --base-python only applies when the venv is created; add --recreate-venv")
    
    if not venv_dir.exists():
        print(f"Creating virtual environment at: {venv_dir}")
        try:
            if base_python:
                version, base_prefix = describe_interpreter(base_python)
                print(f"  Using {base_python} (Python {version}, based on {base_prefix})")
                subprocess.check_call([str(base_python), "-m", "venv", str(venv_dir)])
            else:
                venv.create(venv_dir, with_pip=True)
            print("Virtual environment created successfully!")
            was_created = True
        except Exception as e:
            print(f"Error creating virtual environment: {e}")
            return None, False
    
    # Determine Python executable path based on platform
    system = platform.system()
    if system == "Windows":
        python_exe = venv_dir / "Scripts" / "python.exe"
    else:
        python_exe = venv_dir / "bin" / "python"
    
    if not python_exe.exists():
        print(f"Warning: Python executable not found at {python_exe}")
        return None, False
    
    return python_exe, was_created


def detect_cuda_version():
    """
    Detect CUDA version installed on the system.
    
    Returns:
        Tuple of (cuda_version, has_gpu) where:
        - cuda_version: String like "11.8", "12.1", "13.0", or None if not found
        - has_gpu: Boolean indicating if NVIDIA GPU is detected
    """
    has_gpu = False
    cuda_version = None
    
    # Try nvidia-smi to detect GPU and CUDA version
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            has_gpu = True
            # Extract CUDA version from nvidia-smi output
            # Format: "CUDA Version: 11.8" or similar
            match = re.search(r"CUDA Version:\s*(\d+\.\d+)", result.stdout)
            if match:
                cuda_version = match.group(1)
                print(f"Detected NVIDIA GPU with CUDA {cuda_version}")
            else:
                print("Detected NVIDIA GPU but could not determine CUDA version")
    except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
        # nvidia-smi not available or timed out
        pass
    
    # Try checking CUDA installation directly (Windows)
    if platform.system() == "Windows" and not cuda_version:
        cuda_paths = [
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA",
            r"C:\Program Files (x86)\NVIDIA GPU Computing Toolkit\CUDA",
        ]
        for base_path in cuda_paths:
            if os.path.exists(base_path):
                # Look for version directories
                try:
                    versions = [d for d in os.listdir(base_path) 
                              if os.path.isdir(os.path.join(base_path, d)) 
                              and re.match(r'^\d+\.\d+$', d)]
                    if versions:
                        # Get highest version
                        versions.sort(key=lambda x: tuple(map(int, x.split('.'))))
                        cuda_version = versions[-1]
                        has_gpu = True
                        print(f"Detected CUDA {cuda_version} installation")
                        break
                except OSError:
                    pass
    
    # Try checking CUDA in common Linux locations
    if platform.system() == "Linux" and not cuda_version:
        cuda_paths = [
            "/usr/local/cuda",
            "/opt/cuda",
        ]
        for base_path in cuda_paths:
            if os.path.exists(base_path):
                # Check version file
                version_file = os.path.join(base_path, "version.txt")
                if os.path.exists(version_file):
                    try:
                        with open(version_file, 'r') as f:
                            content = f.read()
                            match = re.search(r"CUDA Version\s+(\d+\.\d+)", content)
                            if match:
                                cuda_version = match.group(1)
                                has_gpu = True
                                print(f"Detected CUDA {cuda_version} installation")
                                break
                    except (OSError, IOError):
                        pass
    
    return cuda_version, has_gpu


def get_pytorch_index_url(cuda_version=None):
    """
    Determine the correct PyTorch index URL based on CUDA version.
    
    Args:
        cuda_version: CUDA version string (e.g., "11.8", "12.1", "13.0") or None
        
    Returns:
        Tuple of (index_url, description)
    """
    if cuda_version:
        # Map CUDA versions to PyTorch index URLs
        major_minor = tuple(map(int, cuda_version.split('.')))
        
        if major_minor >= (13, 0):
            # CUDA 13.0+ - PyTorch 2.9+ supports CUDA 13.0
            # PyTorch binaries include CUDA runtime, so cu124 build works with CUDA 13.x driver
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
            # Older CUDA versions - use 11.8 as fallback (most compatible)
            return ("https://download.pytorch.org/whl/cu118", f"CUDA {cuda_version} (using 11.8 build)")
    
    # No CUDA detected - use CPU version
    return ("https://download.pytorch.org/whl/cpu", "CPU-only")


def install_dependencies(venv_python, project_root):
    """
    Install project dependencies into the virtual environment.
    
    Args:
        venv_python: Path to venv Python executable
        project_root: Path to project root directory
        
    Returns:
        True if successful, False otherwise
    """
    print("\nInstalling dependencies into virtual environment...")
    try:
        # Upgrade pip first
        subprocess.check_call(
            [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"],
            cwd=project_root
        )
        
        # Detect CUDA version and GPU availability
        print("\nDetecting system configuration for PyTorch...")
        cuda_version, has_gpu = detect_cuda_version()
        
        # Determine PyTorch installation URL
        index_url, description = get_pytorch_index_url(cuda_version)
        
        print(f"\nInstalling PyTorch ({description})...")
        if has_gpu and cuda_version:
            print(f"  GPU detected with CUDA {cuda_version}")
        elif has_gpu:
            print("  GPU detected but CUDA version unclear - using CUDA 11.8 build")
        else:
            print("  No GPU detected - installing CPU-only version")
            print("  (For GPU support, install CUDA and reinstall PyTorch)")
        
        try:
            subprocess.check_call(
                [str(venv_python), "-m", "pip", "install", "torch", "torchvision", 
                 "--index-url", index_url],
                cwd=project_root
            )
            print("PyTorch installed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Warning: Failed to install PyTorch: {e}")
            print("You may need to install PyTorch manually based on your system.")
            print("Visit: https://pytorch.org/get-started/locally/")
            response = input("Continue with other dependencies? (y/n): ")
            if response.lower() != 'y':
                return False
        
        # Install the package in editable mode (other dependencies)
        subprocess.check_call(
            [str(venv_python), "-m", "pip", "install", "-e", str(project_root)],
            cwd=project_root
        )
        
        # ONNX Runtime for background removal (rembg). The CPU and GPU packages
        # conflict, so remove the other one first (a no-op if it is absent).
        runtime, other = ("onnxruntime-gpu", "onnxruntime") if has_gpu else ("onnxruntime", "onnxruntime-gpu")
        print(f"\nInstalling {runtime} (required for background removal)...")
        try:
            subprocess.call(
                [str(venv_python), "-m", "pip", "uninstall", "-y", other],
                cwd=project_root
            )
            subprocess.check_call(
                [str(venv_python), "-m", "pip", "install", runtime],
                cwd=project_root
            )
            print(f"{runtime} installed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Warning: Failed to install {runtime}: {e}")
            print("Background removal will report an error until it is installed.")
            print(f"Install manually with: pip install {runtime}")

        # Install MobileSAM package (required for CLIP + MobileSAM model)
        # Note: mobile_sam is not on PyPI, must install from GitHub
        print("\nInstalling MobileSAM package (required for CLIP-SAM model)...")
        try:
            subprocess.check_call(
                [str(venv_python), "-m", "pip", "install", 
                 "git+https://github.com/ChaoningZhang/MobileSAM.git"],
                cwd=project_root
            )
            print("MobileSAM package installed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Warning: Failed to install MobileSAM package: {e}")
            print("The plugin will use placeholder models until MobileSAM is installed.")
            print("Install manually with: pip install git+https://github.com/ChaoningZhang/MobileSAM.git")
            # Don't fail installation, just warn
        
        print("Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error installing dependencies: {e}")
        print("You may need to install them manually:")
        print(f"  {venv_python} -m pip install -e {project_root}")
        return False


def download_models_optional(venv_python):
    """
    Optionally download AI models during installation.
    
    Args:
        venv_python: Path to Python executable in venv
        
    Returns:
        True if models downloaded successfully, False otherwise
    """
    try:
        # Run the download script in the venv
        script_dir = Path(__file__).parent
        download_script = script_dir / "download_models.py"
        
        if not download_script.exists():
            # Script doesn't exist, skip
            return False
        
        # Run download script
        result = subprocess.run(
            [str(venv_python), str(download_script)],
            capture_output=True,
            text=True,
            timeout=1800  # 30 minutes: CLIP, MobileSAM, Real-ESRGAN, rembg and OWLv2
        )
        
        if result.returncode == 0:
            print(result.stdout)
            return True
        else:
            # Don't fail installation if model download fails
            print("Model download failed (will download on first use):")
            if result.stderr:
                print(result.stderr[:500])  # Print first 500 chars of error
            return False
            
    except subprocess.TimeoutExpired:
        print("Model download timed out (will download on first use)")
        return False
    except Exception as e:
        print(f"Could not download models: {e} (will download on first use)")
        return False


def install_plugin(recreate_venv=False, reinstall_deps=False, base_python=None):
    """
    Install the plugin to GIMP.
    
    Args:
        recreate_venv: If True, recreate the virtual environment even if it exists
        reinstall_deps: If True, reinstall dependencies even if venv already existed
        base_python: Interpreter to create the venv from (see setup_venv)
    """
    print("Installing GIMP Toolset Plugin...")
    print("=" * 60)

    # Get project root
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    # Deleting the venv this script runs from fails on Windows (its python.exe
    # is locked) and can leave it half-deleted.
    venv_dir = project_root / "venv"
    if recreate_venv and venv_dir.exists():
        if running_from(venv_dir):
            print(f"Error: --recreate-venv can't delete {venv_dir} while running from it.")
            print(f"  Run this script with a Python outside the venv, e.g. {Path(sys.base_prefix)}")
            return False
        if base_python and Path(base_python).resolve().is_relative_to(venv_dir.resolve()):
            print(f"Error: --base-python {base_python} is inside the venv being recreated.")
            return False

    # Step 1: Set up virtual environment
    print("\n[Step 1/3] Setting up virtual environment...")
    venv_python, venv_was_created = setup_venv(
        project_root, recreate=recreate_venv, base_python=base_python
    )
    if not venv_python:
        print("Warning: Could not set up virtual environment.")
        print("You may need to create it manually: python -m venv venv")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return False
    else:
        # Step 2: Install dependencies
        # Only install if venv was just created, or if explicitly requested
        should_install_deps = venv_was_created or reinstall_deps
        
        if should_install_deps:
            print("\n[Step 2/3] Installing dependencies...")
            if not install_dependencies(venv_python, project_root):
                print("Warning: Dependency installation failed.")
                response = input("Continue with plugin installation? (y/n): ")
                if response.lower() != 'y':
                    return False
        else:
            print("\n[Step 2/3] Skipping dependency installation...")
            print("  Dependencies already installed in existing virtual environment.")
            print("  (Use --reinstall-deps to reinstall dependencies)")

    # Step 3: Download models (optional, can be skipped)
    print("\n[Step 3/4] Downloading AI models (optional)...")
    download_models_success = download_models_optional(venv_python)
    if download_models_success:
        print("✓ Models downloaded successfully")
    else:
        print("⚠ Model download skipped or failed (models will download on first use)")
    
    # Step 4: Find GIMP plugins directory
    print("\n[Step 4/4] Installing plugin launcher to GIMP...")
    plugins_dir = find_gimp_plugins_dir()
    if not plugins_dir:
        print("Installation failed: Could not find GIMP plugins directory")
        return False

    # Create plugins directory if it doesn't exist
    os.makedirs(plugins_dir, exist_ok=True)

    # GIMP 3.0 requires plugins to be in subdirectories
    # Create plugin subdirectory
    plugin_subdir = Path(plugins_dir) / "thm_gimp_toolset"
    os.makedirs(plugin_subdir, exist_ok=True)

    # Remove old plugin files if they exist (from previous installations)
    old_plugin_file = Path(plugins_dir) / "gimp_toolset.py"
    if old_plugin_file.exists():
        try:
            old_plugin_file.unlink()
            print(f"Removed old plugin file: {old_plugin_file}")
        except Exception as e:
            print(f"Warning: Could not remove old plugin file: {e}")
    
    old_plugin_subdir = Path(plugins_dir) / "gimp_toolset"
    if old_plugin_subdir.exists():
        try:
            shutil.rmtree(old_plugin_subdir)
            print(f"Removed old plugin directory: {old_plugin_subdir}")
        except Exception as e:
            print(f"Warning: Could not remove old plugin directory: {e}")

    # Create launcher script in the subdirectory
    target_file = plugin_subdir / "thm_gimp_toolset.py"

    # Detect Python version for venv path
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    
    # Create a launcher script that sets up the Python path to include
    # the project directory and venv before importing the plugin
    launcher_content = '''#!/usr/bin/env python3
"""
THM GIMP Toolset Plugin Launcher

This launcher sets up the Python environment and loads the plugin.
It ensures the project's virtual environment and source code are accessible.
"""

import sys
import os
from pathlib import Path

# Initialize logging early (before importing plugin)
try:
    # Add project root to Python path first so we can import logging utils
    project_root = Path(r"{project_root}")
    sys.path.insert(0, str(project_root / "src"))
    
    # Try to set up logging
    try:
        from thm_gimp_toolset.utils.logging_setup import get_logger
        logger = get_logger("launcher")
        logger.info("=" * 60)
        logger.info("THM GIMP Toolset Plugin Launcher starting...")
        logger.info("Project root: " + str(project_root))
        logger.info("Python version: " + sys.version)
        logger.info("Python executable: " + sys.executable)
        logger.info("Initial sys.path: " + str(sys.path[:3]))
    except Exception as e:
        # If logging fails, at least print to stderr
        print("Warning: Could not initialize logging: " + str(e), file=sys.stderr)
        logger = None
except Exception as e:
    print("Error setting up project path: " + str(e), file=sys.stderr)
    logger = None
    project_root = Path(r"{project_root}")

# Add project root to Python path
sys.path.insert(0, str(project_root / "src"))
if logger:
    logger.debug("Added to sys.path: " + str(project_root / "src"))

# Add venv site-packages if it exists (Windows)
venv_site_packages_win = project_root / "venv" / "Lib" / "site-packages"
if venv_site_packages_win.exists():
    sys.path.insert(0, str(venv_site_packages_win))
    if logger:
        logger.debug("Added Windows venv site-packages: " + str(venv_site_packages_win))

# Add venv site-packages for Unix-like systems (check multiple Python versions)
for py_version in ["{python_version}", "3.10", "3.11", "3.12", "3.13"]:
    venv_site_packages_unix = project_root / "venv" / "lib" / ("python" + py_version) / "site-packages"
    if venv_site_packages_unix.exists():
        sys.path.insert(0, str(venv_site_packages_unix))
        if logger:
            logger.debug("Added Unix venv site-packages (Python " + py_version + "): " + str(venv_site_packages_unix))
        break

if logger:
    logger.info("Final sys.path (first 5 entries): " + str(sys.path[:5]))

# Import GIMP bindings
import gi
gi.require_version('Gimp', '3.0')
from gi.repository import Gimp

# Now import and register the plugin
try:
    if logger:
        logger.info("Importing ToolsetPlugin...")
    from thm_gimp_toolset.plugin.toolset_plugin import ToolsetPlugin
    if logger:
        logger.info("ToolsetPlugin imported successfully")
        logger.info("Calling Gimp.main() to register plugin...")
        logger.info("=" * 60)
    
    # GIMP 3.0 entry point - register the plugin
    Gimp.main(ToolsetPlugin.__gtype__, sys.argv)
    
except Exception as e:
    error_msg = "Failed to load plugin: " + str(e)
    if logger:
        logger.error(error_msg, exc_info=True)
    else:
        print(error_msg, file=sys.stderr)
        import traceback
        traceback.print_exc()
    raise
'''.format(project_root=project_root, python_version=python_version)

    try:
        # Write the launcher script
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
    print("  2. The plugin should appear in: Tools > THM GIMP Toolset > Select by Text Prompt...")
    print("\nTo activate the virtual environment for development:")
    if platform.system() == "Windows":
        print(f"     {project_root / 'venv' / 'Scripts' / 'activate'}")
    else:
        print(f"     source {project_root / 'venv' / 'bin' / 'activate'}")

    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Install GIMP Toolset Plugin",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python install_to_gimp.py                    # Use existing venv or create if missing
  python install_to_gimp.py --recreate-venv    # Remove and recreate venv
  python install_to_gimp.py --reinstall-deps   # Reinstall dependencies in existing venv
  python install_to_gimp.py --recreate-venv --base-python C:\\path\\to\\python.exe
                                               # Recreate the venv from another interpreter
        """
    )
    parser.add_argument(
        "--recreate-venv",
        action="store_true",
        help="Remove and recreate the virtual environment if it exists"
    )
    parser.add_argument(
        "--reinstall-deps",
        action="store_true",
        help="Reinstall dependencies even if virtual environment already exists"
    )
    
    parser.add_argument(
        "--base-python",
        metavar="PATH",
        help="Interpreter to create the venv from (default: the one running this script)"
    )
    
    args = parser.parse_args()
    success = install_plugin(
        recreate_venv=args.recreate_venv,
        reinstall_deps=args.reinstall_deps,
        base_python=args.base_python
    )
    sys.exit(0 if success else 1)

