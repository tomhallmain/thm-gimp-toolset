#!/usr/bin/env python3
"""
Check the GIMP/GEGL API that Randomize Filters relies on, in a headless
gimp-console (GIMP 3.2+). Applies each catalogue operation on its own and
writes the results to --output-dir for a visual check, plus report.json.
Exits 0 when every check passes.

Examples:
    venv\\Scripts\\python scripts/check_gegl_api.py --output-dir gegl_check
    venv\\Scripts\\python scripts/check_gegl_api.py --output-dir gegl_check --input photo.png --gimp "C:\\Program Files\\GIMP 3\\bin\\gimp-console-3.2.exe"
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Worker mode keeps the package from importing GIMP bindings in this process.
os.environ["GIMP_TOOLSET_WORKER_MODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from thm_gimp_toolset.cli import gegl_check  # noqa: E402
from thm_gimp_toolset.cli.run_tool import find_gimp_console  # noqa: E402
from thm_gimp_toolset.utils.translations import _  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=_(
        "Check the GIMP/GEGL API that Randomize Filters relies on, in a headless "
        "gimp-console (GIMP 3.2+). Applies each catalogue operation on its own and "
        "writes the results to --output-dir for a visual check, plus report.json. "
        "Exits 0 when every check passes."
    ))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--input", type=Path, help=_("image to filter (default: a generated test image)"))
    parser.add_argument("--gimp", help=_("path to gimp-console (default: GIMP_CONSOLE or the installed GIMP)"))
    parser.add_argument("--timeout", type=float, default=600, help=_("seconds to wait for gimp-console"))
    args = parser.parse_args()

    try:
        gimp = find_gimp_console(args.gimp)
    except FileNotFoundError as e:
        parser.error(str(e))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = args.input or gegl_check.write_test_image(args.output_dir / "input.png")

    try:
        results, completed = gegl_check.run_checks(source, args.output_dir, gimp, args.timeout)
    except subprocess.TimeoutExpired:
        print(_("gimp-console did not finish within {0} s").format(args.timeout), file=sys.stderr)
        return 1

    found = gegl_check.problems(results) + gegl_check.pixel_problems(source, results)
    (args.output_dir / "report.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(gegl_check.format_report(results, found))
    if found and not results:
        print("\n" + _("gimp-console exit code {0}").format(completed.returncode), file=sys.stderr)
        print("stdout:\n{0}\nstderr:\n{1}".format(completed.stdout, completed.stderr), file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
