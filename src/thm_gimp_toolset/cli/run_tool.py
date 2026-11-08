"""
Run a toolset tool on image files from the command line, with no GIMP window.

Two routes, by where a tool's work happens:
- Worker tools (text-select, remove-background, super-resolution) call their
  worker function in this process. GIMP is not involved.
- GIMP tools (randomize-filters) run in one ``gimp-console`` launch per call,
  via a generated ``python-fu-eval`` batch script that loops over the inputs.

stdout carries one JSON object per input, one per line, once every input
is done; logs go to stderr and the log file. Each line is either
``{"input", "outputs": {key: value}}`` or ``{"input", "error"}``. Every
output file is given as an absolute path and has been checked to exist;
a missing one turns that input's line into an error. The exit code is 0
only if every input succeeded. Run with the project venv
(``scripts/run_tool.py`` sets up ``sys.path`` and worker mode).
"""

import argparse
import glob
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ..tools import tool_params
from ..utils.logging_setup import get_logger
from ..utils.translations import _

logger = get_logger("cli.run_tool")

SRC_DIR = Path(__file__).resolve().parents[2]

# PDB procedure name -> (module, function) of the worker entry point.
WORKER_TOOLS = {
    "text-select": ("thm_gimp_toolset.tools.text_select_worker", "text_select_process"),
    "remove-background": ("thm_gimp_toolset.tools.background_remove_worker", "background_remove_process"),
    "super-resolution": ("thm_gimp_toolset.tools.super_resolution_worker", "super_resolution_process"),
}
GIMP_TOOLS = ("randomize-filters",)
# Oldest GIMP each GIMP tool runs on.
MIN_GIMP_VERSION = {"randomize-filters": (3, 2)}
# A scripted GIMP run exports one flat image per input, so these are fixed.
FIXED_PARAMS = {"randomize-filters": {"new-layer": False, "merge-filters": True}}

# GIMP writes its own messages to stdout, so batch results carry a prefix.
RESULT_MARKER = "THM_RESULT "

_RANDOMIZE_BATCH = '''\
import json
import sys
import traceback

sys.path.insert(0, {src!r})
JOBS = json.loads({jobs!r})
PARAMS = json.loads({params!r})
MARKER = {marker!r}
IMPORT_ERROR = {import_error!r}
EXPORT_ERROR = {export_error!r}


def emit(result):
    sys.stdout.write(MARKER + json.dumps(result) + "\\n")
    sys.stdout.flush()


try:
    from gi.repository import Gimp, Gio
    from thm_gimp_toolset.plugin.gegl_randomize import randomize_filters
except Exception:
    for job in JOBS:
        emit({{"index": job["index"], "error": IMPORT_ERROR.format(traceback.format_exc())}})
    JOBS = []

for job in JOBS:
    image = None
    try:
        image = Gimp.file_load(Gimp.RunMode.NONINTERACTIVE, Gio.File.new_for_path(job["input"]))
        # Merge (not flatten) so transparency survives.
        if len(image.get_layers()) > 1:
            image.merge_visible_layers(Gimp.MergeType.CLIP_TO_IMAGE)
        result = randomize_filters(
            image,
            image.get_layers()[0],
            intensity=PARAMS["intensity"],
            seed=PARAMS["seed"],
            new_layer=False,
            merge_filters=True,
        )
        if not Gimp.file_save(Gimp.RunMode.NONINTERACTIVE, image, Gio.File.new_for_path(job["output"]), None):
            raise RuntimeError(EXPORT_ERROR.format(job["output"]))
        emit({{
            "index": job["index"],
            "outputs": {{"image": job["output"]}},
            "seed": result.seed,
            "applied": [op.label for op in result.applied],
        }})
    except Exception as e:
        emit({{"index": job["index"], "error": type(e).__name__ + ": " + str(e)}})
    finally:
        if image is not None:
            image.delete()
'''


def parse_params(tool, pairs):
    """
    The tool's defaults, updated from ``KEY=VALUE`` strings.

    Raises:
        ValueError: Malformed pair, unknown or fixed key, or invalid value.
    """
    table = {param.key: param for param in tool_params.TOOL_PARAMS[tool]}
    fixed = FIXED_PARAMS.get(tool, {})
    params = tool_params.defaults(tool)
    params.update(fixed)
    for pair in pairs:
        key, separator, text = pair.partition("=")
        if not separator:
            raise ValueError(_("--param needs KEY=VALUE, got {0!r}").format(pair))
        if key in fixed:
            raise ValueError(_("{0} is fixed to {1} for scripted {2} runs").format(key, fixed[key], tool))
        if key not in table:
            known = ", ".join(sorted(set(table) - set(fixed)))
            raise ValueError(_("unknown parameter {0!r} for {1}; known: {2}").format(key, tool, known))
        params[key] = table[key].parse(text)
    return params


def output_name(input_path, tool, key, suffix):
    """``<stem>.<tool><suffix>`` for the main image, ``<stem>.<tool>.<key><suffix>`` otherwise."""
    label = tool if key == "image" else f"{tool}.{key}"
    return f"{Path(input_path).stem}.{label}{suffix}"


def check_unique_names(inputs):
    """Raise ValueError if two inputs share a file stem, so their outputs would collide."""
    seen = {}
    for path in inputs:
        stem = Path(path).stem.lower()
        if stem in seen:
            raise ValueError(_("inputs {0} and {1} share the name {2!r}; their outputs would overwrite each other").format(seen[stem], path, Path(path).stem))
        seen[stem] = path


def find_gimp_console(explicit=None, environ=None):
    """
    Path to ``gimp-console``: ``explicit``, else ``$GIMP_CONSOLE``, else the
    newest ``gimp-console-3.*.exe`` under ``%ProgramFiles%\\GIMP 3\\bin``,
    else ``gimp-console-3.2``/``gimp-console`` on ``PATH``.

    Raises:
        FileNotFoundError: Nothing found, or a given path does not exist.
    """
    environ = os.environ if environ is None else environ
    for source, value in (("--gimp", explicit), ("GIMP_CONSOLE", environ.get("GIMP_CONSOLE"))):
        if value:
            if not Path(value).is_file():
                raise FileNotFoundError(_("{0} points at {1}, which does not exist").format(source, value))
            return Path(value)
    program_files = environ.get("ProgramFiles")
    if program_files:
        pattern = os.path.join(glob.escape(program_files), "GIMP 3", "bin", "gimp-console-3.*.exe")
        candidates = glob.glob(pattern)
        if candidates:
            return Path(max(candidates, key=lambda path: console_version(path) or (0, 0)))
    for name in ("gimp-console-3.2", "gimp-console"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise FileNotFoundError(_("Could not find gimp-console. Pass --gimp PATH or set GIMP_CONSOLE."))


def console_version(path):
    """
    ``(major, minor)`` from a name like ``gimp-console-3.2.exe``, or None
    when the name carries no version. The Windows installer names the exe
    after GIMP's major.minor version.
    """
    match = re.search(r"(\d+)\.(\d+)", Path(path).name)
    return tuple(int(part) for part in match.groups()) if match else None


def run_worker_tool(tool, inputs, params, output_dir):
    """Run a worker tool on each input in turn; one result dict per input."""
    process = _worker_function(tool)
    results = []
    for path in inputs:
        try:
            if not Path(path).is_file():
                raise FileNotFoundError(_("input not found: {0}").format(path))
            with tempfile.TemporaryDirectory() as work_dir:
                outputs = process(str(path), dict(params), work_dir)
                results.append({"input": str(path), "outputs": _collect_outputs(outputs, path, tool, output_dir)})
        except Exception as e:
            logger.error(_("{0} failed on {1}: {2}").format(tool, path, e), exc_info=True)
            results.append({"input": str(path), "error": f"{type(e).__name__}: {e}"})
    return results


def _worker_function(tool):
    module_name, function_name = WORKER_TOOLS[tool]
    return getattr(importlib.import_module(module_name), function_name)


def _collect_outputs(outputs, input_path, tool, output_dir):
    """Move output files into ``output_dir``; keep non-file values as they are."""
    collected = {}
    for key, value in outputs.items():
        if isinstance(value, str) and os.path.isfile(value):
            destination = Path(output_dir).resolve() / output_name(input_path, tool, key, Path(value).suffix)
            shutil.move(value, destination)
            collected[key] = str(destination)
        else:
            collected[key] = value
    return collected


def check_output_files(result):
    """
    ``result``, or an error result if a file it reports is missing. File
    outputs are the ``outputs`` values that are absolute paths with an
    extension; other values (a confidence, labels) are left alone.
    """
    missing = [
        value for value in result.get("outputs", {}).values()
        if isinstance(value, str) and _looks_like_output_file(value) and not Path(value).is_file()
    ]
    if not missing:
        return result
    logger.error(_("{0}: reported output files are missing: {1}").format(result['input'], missing))
    return {"input": result["input"], "error": _("output file missing after the run: {0}").format(", ".join(missing))}


def _looks_like_output_file(value):
    return Path(value).is_absolute() and Path(value).suffix != ""


def build_gimp_batch(jobs, params):
    """
    Python source for ``python-fu-eval``: randomize and export each job.
    Its messages are translated here, since gettext extraction does not
    look inside the generated source.
    """
    return _RANDOMIZE_BATCH.format(
        src=str(SRC_DIR), jobs=json.dumps(jobs), params=json.dumps(params), marker=RESULT_MARKER,
        import_error=_("Could not import the toolset in GIMP: {0}"),
        export_error=_("GIMP could not export {0}"),
    )


def gimp_command(gimp, batch_path):
    """``gimp-console`` arguments that run ``batch_path`` headless, then quit."""
    return [
        str(gimp), "-idf",
        "--batch-interpreter", "python-fu-eval",
        "-b", f"exec(open({str(batch_path)!r}, encoding='utf-8').read())",
        "--quit",
    ]


def parse_result_lines(text, key="index"):
    """``{result[key]: result}`` (``key`` removed) from the ``RESULT_MARKER`` lines in GIMP's stdout."""
    results = {}
    for line in text.splitlines():
        if not line.startswith(RESULT_MARKER):
            continue
        try:
            result = json.loads(line[len(RESULT_MARKER):])
            results[result.pop(key)] = result
        except (ValueError, KeyError, AttributeError) as e:
            logger.warning(_("Ignoring malformed result line {0!r}: {1}").format(line, e))
    return results


def run_gimp_tool(tool, inputs, params, output_dir, gimp, timeout=None):
    """Run a GIMP tool on every input in one ``gimp-console`` launch."""
    results = [None] * len(inputs)
    jobs = []
    for index, path in enumerate(inputs):
        if Path(path).is_file():
            output = Path(output_dir).resolve() / output_name(path, tool, "image", Path(path).suffix)
            jobs.append({"index": index, "input": str(Path(path).resolve()), "output": str(output)})
        else:
            results[index] = {"input": str(path), "error": "FileNotFoundError: " + _("input not found: {0}").format(path)}
    if jobs:
        for index, result in _run_gimp_batch(jobs, params, gimp, timeout).items():
            results[index] = {"input": str(inputs[index]), **result}
    # Errors from inside GIMP are otherwise only in the JSON lines.
    for result in results:
        if "error" in result:
            logger.error(_("{0} failed on {1}: {2}").format(tool, result['input'], result['error']))
    return results


def run_gimp_script(source, gimp, timeout=None):
    """
    Run Python ``source`` in a headless ``gimp-console``; return the
    ``CompletedProcess`` (text stdout/stderr).

    Raises:
        subprocess.TimeoutExpired: GIMP ran longer than ``timeout`` seconds.
    """
    # GIMP's Python imports the full package, GIMP-side modules included.
    env = {key: value for key, value in os.environ.items() if key != "GIMP_TOOLSET_WORKER_MODE"}
    with tempfile.TemporaryDirectory() as work_dir:
        batch_path = Path(work_dir) / "thm_gimp_batch.py"
        batch_path.write_text(source, encoding="utf-8")
        command = gimp_command(gimp, batch_path)
        logger.info(_("Running {0}").format(command))
        return subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, env=env,
        )


def _run_gimp_batch(jobs, params, gimp, timeout):
    """``{index: result}`` for every job, with an error for jobs GIMP gave no result for."""
    try:
        completed = run_gimp_script(build_gimp_batch(jobs, params), gimp, timeout)
    except subprocess.TimeoutExpired:
        error = _("GIMP did not finish within {0} s").format(timeout)
        return {job["index"]: {"error": error} for job in jobs}
    parsed = parse_result_lines(completed.stdout)
    missing = [job["index"] for job in jobs if job["index"] not in parsed]
    if missing:
        logger.error(_("GIMP exited with code {0} and returned no result for {1} input(s).\nstdout:\n{2}\nstderr:\n{3}").format(completed.returncode, len(missing), completed.stdout, completed.stderr))
    for index in missing:
        parsed[index] = {"error": _("GIMP returned no result (exit code {0}); see the log").format(completed.returncode)}
    return parsed


def build_parser():
    parser = argparse.ArgumentParser(
        prog="run_tool.py",
        description=_("Run a THM GIMP Toolset tool on image files, without the GIMP UI."),
        epilog=_(
            "Worker tools run in this process: text-select, remove-background and "
            "super-resolution. "
            "randomize-filters runs in gimp-console (GIMP 3.2+); seed=0 picks a fresh "
            "seed per image. Prints one JSON line per input."
        ),
    )
    parser.add_argument("tool", choices=sorted(tool_params.TOOL_PARAMS))
    parser.add_argument("inputs", nargs="+", type=Path, metavar="INPUT")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                        help=_("tool parameter, repeatable (e.g. intensity=0.5)"))
    parser.add_argument("--gimp", help=_("path to gimp-console (GIMP tools only)"))
    parser.add_argument("--timeout", type=float, help=_("seconds to wait for gimp-console (default: no limit)"))
    return parser


def main(argv=None, stdout=None):
    """Entry point; returns the exit code (0 all succeeded, 1 any failed, 2 usage error)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    result_stream = stdout or sys.stdout
    try:
        params = parse_params(args.tool, args.param)
        check_unique_names(args.inputs)
        gimp = find_gimp_console(args.gimp) if args.tool in GIMP_TOOLS else None
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    required = MIN_GIMP_VERSION.get(args.tool)
    found = console_version(gimp) if gimp else None
    if required and found and found < required:
        logger.warning(_("{0} looks like GIMP {1}.{2}; {3} needs GIMP {4}.{5}+ and will fail in it").format(gimp.name, found[0], found[1], args.tool, required[0], required[1]))

    # Only the JSON result lines go to stdout, whatever the tools print.
    saved_stdout, sys.stdout = sys.stdout, sys.stderr
    try:
        if args.tool in GIMP_TOOLS:
            results = run_gimp_tool(args.tool, args.inputs, params, args.output_dir, gimp, args.timeout)
        else:
            results = run_worker_tool(args.tool, args.inputs, params, args.output_dir)
    finally:
        sys.stdout = saved_stdout

    results = [check_output_files(result) for result in results]
    for result in results:
        result_stream.write(json.dumps(result, default=str) + "\n")
    result_stream.flush()
    return 1 if any("error" in result for result in results) else 0
