#!/usr/bin/env python3
"""
Generate requirements.txt from pyproject.toml.

This script extracts dependencies from pyproject.toml and generates
a requirements.txt file for convenience.

Note: For Python 3.10, install tomli first: pip install tomli
"""

from pathlib import Path

try:
    # Try tomllib (Python 3.11+)
    import tomllib
except ImportError:
    try:
        # Try tomli (needs to be installed: pip install tomli)
        import tomli as tomllib
    except ImportError:
        print("Error: Need tomli library for Python < 3.11")
        print("Install it with: pip install tomli")
        sys.exit(1)


def generate_requirements():
    """Generate requirements.txt from pyproject.toml."""
    project_root = Path(__file__).parent.parent
    pyproject_path = project_root / "pyproject.toml"
    requirements_path = project_root / "requirements.txt"
    
    if not pyproject_path.exists():
        print(f"Error: {pyproject_path} not found")
        return False
    
    # Read pyproject.toml
    with open(pyproject_path, 'rb') as f:
        data = tomllib.load(f)
    
    # Extract dependencies
    dependencies = []
    
    # Main dependencies
    if 'project' in data and 'dependencies' in data['project']:
        dependencies.extend(data['project']['dependencies'])
    
    # Dev dependencies (optional)
    if 'project' in data and 'optional-dependencies' in data['project']:
        if 'dev' in data['project']['optional-dependencies']:
            dev_deps = data['project']['optional-dependencies']['dev']
            # Add dev dependencies with comment
            dependencies.append("\n# Development dependencies (install with: pip install -e '.[dev]')")
            dependencies.extend(dev_deps)
    
    # Write requirements.txt
    with open(requirements_path, 'w', encoding='utf-8') as f:
        f.write("# Generated from pyproject.toml\n")
        f.write("# To regenerate: python scripts/generate_requirements.py\n")
        f.write("# Or manually update based on pyproject.toml dependencies\n\n")
        for dep in dependencies:
            f.write(f"{dep}\n")
    
    print(f"Generated {requirements_path}")
    print(f"  Found {len([d for d in dependencies if not d.startswith('#')])} dependencies")
    return True


if __name__ == "__main__":
    import sys
    generate_requirements()

