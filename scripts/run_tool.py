#!/usr/bin/env python3
"""
Run a THM GIMP Toolset tool on image files from the command line.

Run with the project venv. Worker tools run in this process; randomize-filters
launches gimp-console (GIMP 3.2+). Prints one JSON line per input.

Examples:
    venv\\Scripts\\python scripts/run_tool.py randomize-filters a.png b.png --output-dir out
    venv\\Scripts\\python scripts/run_tool.py randomize-filters a.png --output-dir out --param seed=42 --param intensity=0.5
    venv\\Scripts\\python scripts/run_tool.py text-select photo.png --output-dir out --param "text-prompt=a dog"
    venv\\Scripts\\python scripts/run_tool.py --help
"""

import os
import sys
from pathlib import Path

# Worker mode keeps the package from importing GIMP bindings in this process.
os.environ["GIMP_TOOLSET_WORKER_MODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from thm_gimp_toolset.cli.run_tool import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
