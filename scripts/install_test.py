#!/usr/bin/env python3
"""
Simple test installation script for GIMP Toolset Plugin.

Creates a test plugin directory and launcher for testing purposes.
Assumes Windows and GIMP 3.0.
"""

import os
import sys
from pathlib import Path


def install_test_plugin():
    """Install a test version of the plugin to GIMP."""
    print("Installing GIMP Toolset Plugin (Test Version)...")
    print("=" * 60)
    
    # Get project root (assume script is in scripts/)
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    # GIMP plugins directory (Windows, GIMP 3.0)
    gimp_config_dir = os.path.expanduser(r"~\AppData\Roaming\GIMP\3.0")
    plugins_dir = Path(gimp_config_dir) / "plug-ins"
    
    # Create test plugin subdirectory
    test_plugin_module_name = "test_plugin"
    test_plugin_name = "diagnostic_plugin"
    class_name = "WorkingPlugin"
    test_plugin_dir = plugins_dir / test_plugin_module_name
    test_plugin_dir.mkdir(parents=True, exist_ok=True)
    print(f"Created test plugin directory: {test_plugin_dir}")
    
    # Create launcher file (for GIMP 3.x)
    launcher_file = test_plugin_dir / f"{test_plugin_module_name}.py"
    
    # Simple launcher content
    launcher_content = '''#!/usr/bin/env python3
"""
GIMP Toolset Plugin - Test Launcher
"""

import sys
from pathlib import Path

# Import GIMP bindings
import gi
gi.require_version('Gimp', '3.0')
from gi.repository import Gimp

# Add project root to path (for tests directory)
project_root = Path(r"{project_root}")
sys.path.insert(0, str(project_root))

# Also add src for logging utilities
sys.path.insert(0, str(project_root / "tests"))

try:
    from {test_plugin_name} import {class_name}
    # GIMP 3.0 entry point - register the plugin
    Gimp.main({class_name}.__gtype__, sys.argv)
except ImportError as e:
    # Write error to home directory
    error_file = Path.home() / "gimp_toolset_test_error.txt"
    try:
        with open(error_file, 'w') as f:
            f.write("Import error: " + str(e) + "\\n")
            f.write("sys.path: " + str(sys.path) + "\\n")
            f.write("Project root: " + str(project_root) + "\\n")
            import traceback
            f.write("\\nTraceback:\\n" + traceback.format_exc() + "\\n")
    except Exception:
        pass
    raise
'''.format(project_root=project_root, class_name=class_name, test_plugin_name=test_plugin_name)
    
    try:
        with open(launcher_file, 'w', encoding='utf-8') as f:
            f.write(launcher_content)
        print(f"Created test plugin launcher: {launcher_file}")
        print(f"  -> Points to project at: {project_root}")
    except Exception as e:
        print(f"Error creating launcher: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("Test installation complete!")
    print("\nNext steps:")
    print("  1. Restart GIMP")
    print("  2. Check if plugin loads (look for 'test_plugin' in GIMP's plugin list)")
    print("  3. The test procedure should appear in: Filters > AI Tools > Test > Test Procedure...")
    print("  4. Check error log if needed: %USERPROFILE%\\gimp_toolset_test_error.txt")
    print("  5. Check plugin logs: %APPDATA%\\gimp_toolset\\logs\\gimp_toolset_*.log")
    
    return True


if __name__ == "__main__":
    success = install_test_plugin()
    sys.exit(0 if success else 1)

