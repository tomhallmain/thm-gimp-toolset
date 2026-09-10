#!/usr/bin/env python3
"""
Run the project's tests with pytest.

Uses the pytest configuration in pyproject.toml ([tool.pytest.ini_options]).
Extra arguments are forwarded to pytest (e.g. -v, -k name, --cov).

Examples:
    python scripts/run_tests.py
    python scripts/run_tests.py -v
    python scripts/run_tests.py tests/unit
    python scripts/run_tests.py -m integration
    python scripts/run_tests.py --cov=thm_gimp_toolset
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_project_root() -> Path:
    """Return the repository root (parent of scripts/)."""
    return Path(__file__).resolve().parent.parent


def find_pytest_executable(project_root: Path) -> list[str]:
    """
    Prefer pytest from a local venv if present; otherwise use current Python.

    Returns:
        Command list to invoke pytest (e.g. ["pytest"] or [python, "-m", "pytest"]).
    """
    if sys.platform == "win32":
        venv_pytest = project_root / "venv" / "Scripts" / "pytest.exe"
    else:
        venv_pytest = project_root / "venv" / "bin" / "pytest"

    if venv_pytest.is_file():
        return [str(venv_pytest)]

    # Fall back to whatever is on PATH, then to python -m pytest.
    path_pytest = shutil.which("pytest")
    if path_pytest:
        return [path_pytest]

    return [sys.executable, "-m", "pytest"]


def main() -> int:
    project_root = find_project_root()
    os.chdir(project_root)

    cmd = find_pytest_executable(project_root) + sys.argv[1:]
    print(f"Running: {' '.join(cmd)}")
    print(f"Working directory: {project_root}")

    try:
        result = subprocess.run(cmd, check=False)
    except FileNotFoundError:
        print(
            "Error: pytest is not installed.\n"
            "Install dev dependencies with:\n"
            "  pip install -e \".[dev]\"",
            file=sys.stderr,
        )
        return 1

    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
