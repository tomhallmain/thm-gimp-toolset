#!/usr/bin/env python3
"""
Installation script for GIMP Toolset Plugin.

This script finds GIMP's Python interpreter and installs the plugin
into GIMP's Python environment.
"""

import os
import sys
import subprocess
import platform
import venv
from pathlib import Path


def find_gimp_python():
    """
    Find GIMP's Python interpreter path.

    Returns:
        Path to GIMP's Python executable, or None if not found
    """
    system = platform.system()

    if system == "Linux":
        # Common Linux locations
        possible_paths = [
            "/usr/bin/gimp",
            "/usr/local/bin/gimp",
            os.path.expanduser("~/.local/bin/gimp"),
        ]
        # GIMP's Python is usually at gimp --version or via gimp-console
        # We'll need to check GIMP's plugin directory structure
        gimp_config_dir = os.path.expanduser("~/.config/GIMP")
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
        gimp_config_dir = os.path.expanduser("~/Library/Application Support/GIMP")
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
        print("Please install GIMP or specify the path manually.")
        return None

    print(f"Found GIMP at: {gimp_exe}")
    print(f"GIMP plugins directory: {gimp_plugins_dir}")

    return gimp_plugins_dir


def setup_venv(project_root):
    """
    Set up virtual environment if it doesn't exist.
    
    Args:
        project_root: Path to project root directory
        
    Returns:
        Path to venv Python executable, or None if failed
    """
    venv_dir = project_root / "venv"
    
    if venv_dir.exists():
        print(f"Virtual environment already exists at: {venv_dir}")
    else:
        print(f"Creating virtual environment at: {venv_dir}")
        try:
            venv.create(venv_dir, with_pip=True)
            print("Virtual environment created successfully!")
        except Exception as e:
            print(f"Error creating virtual environment: {e}")
            return None
    
    # Determine Python executable path based on platform
    system = platform.system()
    if system == "Windows":
        python_exe = venv_dir / "Scripts" / "python.exe"
    else:
        python_exe = venv_dir / "bin" / "python"
    
    if not python_exe.exists():
        print(f"Warning: Python executable not found at {python_exe}")
        return None
    
    return python_exe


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
        
        # Install the package in editable mode
        subprocess.check_call(
            [str(venv_python), "-m", "pip", "install", "-e", str(project_root)],
            cwd=project_root
        )
        
        print("Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error installing dependencies: {e}")
        print("You may need to install them manually:")
        print(f"  {venv_python} -m pip install -e {project_root}")
        return False


def install_plugin():
    """Install the plugin to GIMP."""
    print("Installing GIMP Toolset Plugin...")
    print("=" * 60)

    # Get project root
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    # Step 1: Set up virtual environment
    print("\n[Step 1/3] Setting up virtual environment...")
    venv_python = setup_venv(project_root)
    if not venv_python:
        print("Warning: Could not set up virtual environment.")
        print("You may need to create it manually: python -m venv venv")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return False
    else:
        # Step 2: Install dependencies
        print("\n[Step 2/3] Installing dependencies...")
        if not install_dependencies(venv_python, project_root):
            print("Warning: Dependency installation failed.")
            response = input("Continue with plugin installation? (y/n): ")
            if response.lower() != 'y':
                return False

    # Step 3: Find GIMP plugins directory
    print("\n[Step 3/3] Installing plugin launcher to GIMP...")
    plugins_dir = find_gimp_python()
    if not plugins_dir:
        print("Installation failed: Could not find GIMP plugins directory")
        return False

    # Create plugins directory if it doesn't exist
    os.makedirs(plugins_dir, exist_ok=True)

    # Create symlink or copy plugin file
    # The main plugin entry point is gimp_toolset.py in the project root
    plugin_file = project_root / "gimp_toolset.py"
    target_file = Path(plugins_dir) / "gimp_toolset.py"

    # Create a launcher script that sets up the Python path to include
    # the project directory and venv before importing the plugin
    launcher_content = f'''#!/usr/bin/env python3
"""
GIMP Toolset Plugin Launcher

This launcher sets up the Python environment and loads the plugin.
It ensures the project's virtual environment and source code are accessible.
"""

import sys
import os
from pathlib import Path

# Add project root to Python path
project_root = Path(r"{project_root}")
sys.path.insert(0, str(project_root / "src"))

# Add venv site-packages if it exists
venv_site_packages = project_root / "venv" / "Lib" / "site-packages"
if venv_site_packages.exists():
    sys.path.insert(0, str(venv_site_packages))

# Alternative venv path for Unix-like systems
venv_site_packages_unix = project_root / "venv" / "lib" / "python3.10" / "site-packages"
if venv_site_packages_unix.exists():
    sys.path.insert(0, str(venv_site_packages_unix))

# Now import and register the plugin
from gimp_toolset.plugin.toolset_plugin import ToolsetPlugin

# GIMP will instantiate this plugin
plugin = ToolsetPlugin()
'''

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
    print("  2. The plugin should appear in: Filters > AI Tools > Selection > Select by Text Prompt...")
    print("\nTo activate the virtual environment for development:")
    if platform.system() == "Windows":
        print(f"     {project_root / 'venv' / 'Scripts' / 'activate'}")
    else:
        print(f"     source {project_root / 'venv' / 'bin' / 'activate'}")

    return True


if __name__ == "__main__":
    success = install_plugin()
    sys.exit(0 if success else 1)

