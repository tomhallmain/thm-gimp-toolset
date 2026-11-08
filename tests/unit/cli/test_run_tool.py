"""Unit tests for the command-line tool runner."""

import io
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests import gi_stub
from tests.helpers import format_pattern
from thm_gimp_toolset.cli import run_tool
from thm_gimp_toolset.plugin import gegl_randomize
from thm_gimp_toolset.tools.tool_params import TOOL_PARAMS
from thm_gimp_toolset.utils.translations import _


@pytest.fixture
def fake_worker(monkeypatch):
    """
    Replace the worker function the runner loads. It writes ``out.png`` into
    its work dir and returns it with a confidence; set ``.error`` to raise.
    """
    state = SimpleNamespace(calls=[], error=None)

    def process(image_path, parameters, output_dir):
        state.calls.append((image_path, parameters))
        if state.error is not None:
            raise state.error
        mask = Path(output_dir) / "selection_mask.png"
        mask.write_bytes(b"png")
        return {"mask": str(mask), "confidence": 0.25}

    monkeypatch.setattr(run_tool, "_worker_function", lambda tool: process)
    return state


@pytest.fixture
def fake_gimp_run(monkeypatch):
    """
    Replace ``subprocess.run`` for gimp-console. ``.results`` maps job index
    to the result the batch would emit; ``.calls`` records command and env.
    """
    state = SimpleNamespace(calls=[], results={}, returncode=0, timeout=False)

    def run(command, **kwargs):
        state.calls.append(SimpleNamespace(command=command, **kwargs))
        if state.timeout:
            raise subprocess.TimeoutExpired(command, kwargs.get("timeout"))
        lines = ["GIMP chatter"] + [
            run_tool.RESULT_MARKER + json.dumps({"index": index, **result})
            for index, result in state.results.items()
        ]
        return subprocess.CompletedProcess(command, state.returncode, "\n".join(lines), "")

    monkeypatch.setattr(run_tool.subprocess, "run", run)
    return state


def _write(path, data=b"img"):
    path.write_bytes(data)
    return path


# --- parameters and naming ---------------------------------------------------


def test_every_tool_has_a_route():
    routed = set(run_tool.WORKER_TOOLS) | set(run_tool.GIMP_TOOLS)

    assert routed == set(TOOL_PARAMS)
    assert not set(run_tool.WORKER_TOOLS) & set(run_tool.GIMP_TOOLS)


@pytest.mark.parametrize("tool", sorted(run_tool.WORKER_TOOLS))
def test_worker_entry_points_resolve(tool):
    assert callable(run_tool._worker_function(tool))


def test_parse_params_starts_from_defaults_and_applies_overrides():
    params = run_tool.parse_params("randomize-filters", ["seed=42", "intensity=0.5"])

    assert params == {"intensity": 0.5, "seed": 42, "new-layer": False, "merge-filters": True}
    assert run_tool.parse_params("text-select", ["text-prompt=a dog=cat"])["text-prompt"] == "a dog=cat"


@pytest.mark.parametrize(
    "tool, pair",
    [
        ("randomize-filters", "seed"),
        ("randomize-filters", "colour=red"),
        ("randomize-filters", "seed=-1"),
        ("randomize-filters", "merge-filters=false"),
        ("text-select", "threshold=high"),
    ],
    ids=["no-equals", "unknown", "out-of-range", "fixed", "bad-type"],
)
def test_parse_params_rejects_bad_pairs(tool, pair):
    with pytest.raises(ValueError):
        run_tool.parse_params(tool, [pair])


def test_output_names():
    assert run_tool.output_name("dir/photo.jpg", "randomize-filters", "image", ".jpg") == (
        "photo.randomize-filters.jpg"
    )
    assert run_tool.output_name("photo.jpg", "text-select", "mask", ".png") == "photo.text-select.mask.png"


def test_inputs_sharing_a_name_are_rejected():
    run_tool.check_unique_names([Path("a/x.png"), Path("b/y.png")])

    with pytest.raises(ValueError):
        run_tool.check_unique_names([Path("a/x.png"), Path("b/X.jpg")])


# --- finding gimp-console ----------------------------------------------------


def test_explicit_gimp_path_wins(tmp_path):
    explicit = _write(tmp_path / "my-gimp.exe")
    env_gimp = _write(tmp_path / "env-gimp.exe")

    assert run_tool.find_gimp_console(str(explicit), {"GIMP_CONSOLE": str(env_gimp)}) == explicit
    assert run_tool.find_gimp_console(None, {"GIMP_CONSOLE": str(env_gimp)}) == env_gimp


def test_missing_explicit_or_env_path_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="--gimp"):
        run_tool.find_gimp_console(str(tmp_path / "nope.exe"), {})
    with pytest.raises(FileNotFoundError, match="GIMP_CONSOLE"):
        run_tool.find_gimp_console(None, {"GIMP_CONSOLE": str(tmp_path / "nope.exe")})


def test_newest_installed_console_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr(run_tool.shutil, "which", lambda name: None)
    bin_dir = tmp_path / "GIMP 3" / "bin"
    bin_dir.mkdir(parents=True)
    for name in ("gimp-console-3.0.exe", "gimp-console-3.10.exe", "gimp-console-3.2.exe"):
        _write(bin_dir / name)

    found = run_tool.find_gimp_console(None, {"ProgramFiles": str(tmp_path)})

    assert found.name == "gimp-console-3.10.exe"


@pytest.mark.parametrize(
    "name, expected",
    [("gimp-console-3.0.exe", (3, 0)), ("gimp-console-3.2.exe", (3, 2)), ("gimp-console", None)],
)
def test_console_version_comes_from_the_file_name(name, expected):
    assert run_tool.console_version(Path("C:/GIMP 3/bin") / name) == expected


def test_old_console_is_warned_about_before_running(tmp_path, fake_gimp_run, monkeypatch):
    # Project loggers don't propagate, so caplog can't see them; record calls instead.
    logger = MagicMock(name="logger")
    monkeypatch.setattr(run_tool, "logger", logger)
    gimp = _write(tmp_path / "gimp-console-3.0.exe")
    source = _write(tmp_path / "a.png")
    fake_gimp_run.results = {0: {"error": "RandomizeError: needs GIMP 3.2"}}

    code = run_tool.main(
        ["randomize-filters", str(source), "--output-dir", str(tmp_path / "out"), "--gimp", str(gimp)],
        stdout=io.StringIO(),
    )

    assert code == 1
    assert len(fake_gimp_run.calls) == 1
    assert logger.warning.call_args.args[0] == _(
        "{0} looks like GIMP {1}.{2}; {3} needs GIMP {4}.{5}+ and will fail in it"
    ).format("gimp-console-3.0.exe", 3, 0, "randomize-filters", 3, 2)
    assert "RandomizeError: needs GIMP 3.2" in logger.error.call_args.args[0]


def test_console_on_path_is_the_fallback(monkeypatch):
    monkeypatch.setattr(run_tool.shutil, "which", lambda name: "/usr/bin/" + name if name == "gimp-console" else None)

    assert run_tool.find_gimp_console(None, {}) == Path("/usr/bin/gimp-console")


def test_no_console_found_names_the_options(monkeypatch):
    monkeypatch.setattr(run_tool.shutil, "which", lambda name: None)

    with pytest.raises(FileNotFoundError, match=re.escape(
        _("Could not find gimp-console. Pass --gimp PATH or set GIMP_CONSOLE.")
    )):
        run_tool.find_gimp_console(None, {})


# --- worker route ------------------------------------------------------------


def test_worker_outputs_are_moved_and_named(tmp_path, fake_worker):
    photo = _write(tmp_path / "photo.jpg")
    out = tmp_path / "out"
    out.mkdir()

    (result,) = run_tool.run_worker_tool("text-select", [photo], {"text-prompt": "dog"}, out)

    mask = (out / "photo.text-select.mask.png").resolve()
    assert result == {"input": str(photo), "outputs": {"mask": str(mask), "confidence": 0.25}}
    assert mask.read_bytes() == b"png"
    assert fake_worker.calls == [(str(photo), {"text-prompt": "dog"})]


def test_worker_output_paths_are_absolute_for_a_relative_output_dir(tmp_path, fake_worker, monkeypatch):
    monkeypatch.chdir(tmp_path)
    photo = _write(tmp_path / "photo.jpg")
    Path("out").mkdir()

    (result,) = run_tool.run_worker_tool("text-select", [photo], {}, Path("out"))

    mask = Path(result["outputs"]["mask"])
    assert mask.is_absolute()
    assert mask == (tmp_path / "out" / "photo.text-select.mask.png").resolve()
    assert mask.is_file()


def test_worker_failures_are_per_input(tmp_path, fake_worker):
    good = _write(tmp_path / "good.png")
    out = tmp_path / "out"
    out.mkdir()

    results = run_tool.run_worker_tool("text-select", [tmp_path / "missing.png", good], {}, out)

    assert results[0]["error"].startswith("FileNotFoundError: ")
    assert _("input not found: {0}").format(tmp_path / "missing.png") in results[0]["error"]
    assert "outputs" in results[1]
    fake_worker.error = RuntimeError("model failed")
    assert "model failed" in run_tool.run_worker_tool("text-select", [good], {}, out)[0]["error"]


# --- GIMP route --------------------------------------------------------------


def test_gimp_route_runs_one_batch_and_maps_results(tmp_path, fake_gimp_run, monkeypatch):
    monkeypatch.setenv("GIMP_TOOLSET_WORKER_MODE", "1")
    first, second = _write(tmp_path / "a.png"), _write(tmp_path / "b.jpg")
    fake_gimp_run.results = {0: {"outputs": {"image": "a-out"}, "seed": 7, "applied": []}}

    results = run_tool.run_gimp_tool(
        "randomize-filters", [first, tmp_path / "missing.png", second], {"intensity": 1.0, "seed": 0},
        tmp_path / "out", Path("gimp-console.exe"), timeout=30,
    )

    (call,) = fake_gimp_run.calls
    assert call.command[0] == "gimp-console.exe"
    assert call.command[-1] == "--quit"
    assert call.timeout == 30
    assert "GIMP_TOOLSET_WORKER_MODE" not in call.env
    assert results[0] == {"input": str(first), "outputs": {"image": "a-out"}, "seed": 7, "applied": []}
    assert _("input not found: {0}").format(tmp_path / "missing.png") in results[1]["error"]
    assert re.search(format_pattern(_("GIMP returned no result (exit code {0}); see the log")), results[2]["error"])


def test_gimp_route_skips_gimp_when_no_input_exists(tmp_path, fake_gimp_run):
    results = run_tool.run_gimp_tool(
        "randomize-filters", [tmp_path / "missing.png"], {}, tmp_path, Path("gimp"),
    )

    assert fake_gimp_run.calls == []
    assert _("input not found: {0}").format(tmp_path / "missing.png") in results[0]["error"]


def test_gimp_timeout_fails_every_job(tmp_path, fake_gimp_run):
    fake_gimp_run.timeout = True
    inputs = [_write(tmp_path / "a.png"), _write(tmp_path / "b.png")]

    results = run_tool.run_gimp_tool("randomize-filters", inputs, {}, tmp_path, Path("gimp"), timeout=5)

    assert all(result["error"] == _("GIMP did not finish within {0} s").format(5) for result in results)


def test_parse_result_lines_can_key_by_another_field():
    text = run_tool.RESULT_MARKER + '{"probe": "version", "version": "3.2.6"}'

    assert run_tool.parse_result_lines(text, key="probe") == {"version": {"version": "3.2.6"}}


def test_parse_result_lines_ignores_other_and_malformed_lines():
    text = "\n".join([
        "GIMP-Warning: something",
        run_tool.RESULT_MARKER + '{"index": 1, "seed": 3}',
        run_tool.RESULT_MARKER + "not json",
        run_tool.RESULT_MARKER + '{"seed": 4}',
    ])

    assert run_tool.parse_result_lines(text) == {1: {"seed": 3}}


def test_command_quotes_the_batch_path():
    batch = Path("C:/Users/o'neil/tmp/batch.py")

    command = run_tool.gimp_command("gimp", batch)

    code = command[command.index("-b") + 1]
    compile(code, "<-b>", "eval")
    assert repr(str(batch)) in code


def _run_batch(jobs, params, monkeypatch):
    """Execute the generated batch script against the gi stub; return its result lines."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    exec(compile(run_tool.build_gimp_batch(jobs, params), "<batch>", "exec"), {"__name__": "__batch__"})
    return run_tool.parse_result_lines(stdout.getvalue())


def test_batch_randomizes_exports_and_reports_each_job(monkeypatch):
    calls = []

    def fake_randomize(image, layer, **kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise gegl_randomize.RandomizeError("Indexed images are not supported.")
        return SimpleNamespace(seed=99, applied=[SimpleNamespace(label="sepia scale=0.40")])

    monkeypatch.setattr(gegl_randomize, "randomize_filters", fake_randomize)
    jobs = [
        {"index": 0, "input": "C:/in/a.png", "output": "C:/out/a.randomize-filters.png"},
        {"index": 1, "input": "C:/in/o'b.png", "output": "C:/out/o'b.randomize-filters.png"},
    ]

    results = _run_batch(jobs, {"intensity": 0.5, "seed": 12}, monkeypatch)

    assert results[0] == {
        "outputs": {"image": "C:/out/a.randomize-filters.png"}, "seed": 99, "applied": ["sepia scale=0.40"]
    }
    assert results[1] == {"error": "RandomizeError: Indexed images are not supported."}
    assert calls[0] == {"intensity": 0.5, "seed": 12, "new_layer": False, "merge_filters": True}
    saved = gi_stub.Gimp.file_save.call_args.args
    assert saved[3] is None
    gi_stub.Gio.File.new_for_path.assert_any_call("C:/out/a.randomize-filters.png")
    assert gi_stub.Gimp.file_load.return_value.delete.call_count == 2


def test_batch_reports_a_failed_export(monkeypatch):
    monkeypatch.setattr(
        gegl_randomize, "randomize_filters", lambda *args, **kwargs: SimpleNamespace(seed=1, applied=[])
    )
    gi_stub.Gimp.file_save.return_value = False

    results = _run_batch([{"index": 0, "input": "a.png", "output": "out.png"}], {"intensity": 1.0, "seed": 0},
                         monkeypatch)

    assert results[0]["error"] == "RuntimeError: " + _("GIMP could not export {0}").format("out.png")


# --- main --------------------------------------------------------------------


def test_main_prints_one_json_line_per_input_and_sets_exit_code(tmp_path, fake_worker):
    photo = _write(tmp_path / "photo.png")
    stdout = io.StringIO()

    code = run_tool.main(
        ["text-select", str(photo), str(tmp_path / "missing.png"), "--output-dir", str(tmp_path / "out"),
         "--param", "text-prompt=a dog"],
        stdout=stdout,
    )

    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert code == 1
    assert [line["input"] for line in lines] == [str(photo), str(tmp_path / "missing.png")]
    assert "outputs" in lines[0] and "error" in lines[1]
    assert fake_worker.calls[0][1]["text-prompt"] == "a dog"


def test_main_succeeds_with_exit_code_zero(tmp_path, fake_worker):
    photo = _write(tmp_path / "photo.png")

    assert run_tool.main(["text-select", str(photo), "--output-dir", str(tmp_path / "out")], stdout=io.StringIO()) == 0


def test_main_usage_errors_exit_with_code_2(tmp_path, capsys):
    with pytest.raises(SystemExit) as exited:
        run_tool.main(["randomize-filters", "a.png", "--output-dir", str(tmp_path), "--param", "bogus=1"])

    assert exited.value.code == 2
    assert "bogus" in capsys.readouterr().err


# --- output files ------------------------------------------------------------


def test_existing_output_files_pass_the_check(tmp_path):
    output = _write(tmp_path / "a.text-select.mask.png")
    result = {"input": "a.png", "outputs": {"mask": str(output), "confidence": 0.5}}

    assert run_tool.check_output_files(result) is result


def test_missing_output_file_becomes_an_error(tmp_path):
    missing = tmp_path / "a.super-resolution.png"

    checked = run_tool.check_output_files({"input": "a.png", "outputs": {"image": str(missing)}})

    assert checked == {"input": "a.png", "error": _("output file missing after the run: {0}").format(missing)}


def test_non_file_outputs_are_not_checked():
    result = {"input": "a.png", "outputs": {"confidence": 0.5, "label": "dog", "points": [[1, 2]]}}

    assert run_tool.check_output_files(result) is result


def test_main_reports_a_worker_output_that_does_not_exist(tmp_path, monkeypatch):
    gone = tmp_path / "gone.png"
    monkeypatch.setattr(run_tool, "_worker_function", lambda tool: lambda image, params, work_dir: {"image": str(gone)})
    photo = _write(tmp_path / "photo.png")
    stdout = io.StringIO()

    code = run_tool.main(["super-resolution", str(photo), "--output-dir", str(tmp_path / "out")], stdout=stdout)

    (line,) = [json.loads(text) for text in stdout.getvalue().splitlines()]
    assert code == 1
    assert line["error"] == _("output file missing after the run: {0}").format(gone)


@pytest.mark.parametrize("exported", [True, False], ids=["exported", "not-exported"])
def test_main_checks_gimp_outputs_exist(tmp_path, fake_gimp_run, exported):
    gimp = _write(tmp_path / "gimp-console-3.2.exe")
    source = _write(tmp_path / "a.png")
    out = tmp_path / "out"
    output = out / "a.randomize-filters.png"
    if exported:
        out.mkdir()
        _write(output)
    fake_gimp_run.results = {0: {"outputs": {"image": str(output)}, "seed": 3, "applied": []}}
    stdout = io.StringIO()

    code = run_tool.main(
        ["randomize-filters", str(source), "--output-dir", str(out), "--gimp", str(gimp)], stdout=stdout
    )

    (line,) = [json.loads(text) for text in stdout.getvalue().splitlines()]
    assert code == (0 if exported else 1)
    assert ("outputs" in line) is exported


def test_gimp_output_paths_are_absolute_for_a_relative_output_dir(tmp_path, fake_gimp_run, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = _write(tmp_path / "a.png")
    batches = []
    real_build = run_tool.build_gimp_batch
    monkeypatch.setattr(run_tool, "build_gimp_batch", lambda jobs, params: batches.append(jobs) or real_build(jobs, params))

    run_tool.run_gimp_tool("randomize-filters", [source], {"intensity": 1.0, "seed": 0}, Path("out"), Path("gimp"))

    ((job,),) = batches
    assert Path(job["output"]) == (tmp_path / "out" / "a.randomize-filters.png").resolve()
    assert Path(job["input"]).is_absolute()
