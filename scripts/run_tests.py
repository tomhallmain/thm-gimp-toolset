#!/usr/bin/env python3
"""
Run the project's tests with pytest.

Uses the pytest configuration in pyproject.toml ([tool.pytest.ini_options]).
Extra arguments are forwarded to pytest (e.g. -v, -k name, --cov).
Runs pytest with the project venv's Python if venv/ exists, whichever
Python runs this script, so the tests see the venv's packages.

Examples:
    python scripts/run_tests.py
    python scripts/run_tests.py -v
    python scripts/run_tests.py tests/unit
    python scripts/run_tests.py -m integration
    python scripts/run_tests.py --cov=thm_gimp_toolset
"""

import os
import subprocess
import sys
from pathlib import Path


def find_project_root() -> Path:
    """Return the repository root (parent of scripts/)."""
    return Path(__file__).resolve().parent.parent


def find_python(project_root: Path) -> str:
    """The venv's Python if venv/ has one, else the Python running this script."""
    if sys.platform == "win32":
        venv_python = project_root / "venv" / "Scripts" / "python.exe"
    else:
        venv_python = project_root / "venv" / "bin" / "python"
    return str(venv_python) if venv_python.is_file() else sys.executable


def main() -> int:
    project_root = find_project_root()
    os.chdir(project_root)

    python = find_python(project_root)
    has_pytest = subprocess.run([python, "-c", "import pytest"], capture_output=True).returncode == 0
    if not has_pytest:
        print(
            f"Error: pytest is not installed for {python}\n"
            "Install the dev dependencies with:\n"
            f'  "{python}" -m pip install -e ".[dev]"',
            file=sys.stderr,
        )
        return 1

    cmd = [python, "-m", "pytest", *sys.argv[1:]]
    print(f"Running: {' '.join(cmd)}")
    print(f"Working directory: {project_root}")
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
