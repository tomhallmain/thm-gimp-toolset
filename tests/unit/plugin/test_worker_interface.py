"""Unit tests for WorkerInterface with the subprocess mocked."""

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from thm_gimp_toolset.plugin import worker_interface
from thm_gimp_toolset.plugin.worker_interface import WorkerInterface
from thm_gimp_toolset.utils.translations import _

SRC_DIR = Path(worker_interface.__file__).resolve().parents[2]


class _FakeRun:
    """Stand-in for subprocess.run: records calls, returns ``reply(...)`` or raises ``error``."""

    def __init__(self):
        self.calls = []
        self.returncode = 0
        self.stdout = ""
        self.error = None

    def __call__(self, args, **kwargs):
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return subprocess.CompletedProcess(args, self.returncode, stdout=self.stdout, stderr="")

    def reply(self, payload, returncode=0):
        self.stdout = json.dumps(payload)
        self.returncode = returncode


@pytest.fixture
def fake_run(monkeypatch):
    fake = _FakeRun()
    monkeypatch.setattr(worker_interface.subprocess, "run", fake)
    monkeypatch.setattr(WorkerInterface, "get_python_executable", staticmethod(lambda: sys.executable))
    return fake


def _run_tool(tmp_path):
    return WorkerInterface.run_tool_in_subprocess(
        "text_select", str(tmp_path / "in.png"), {"text-prompt": "a dog"}, str(tmp_path)
    )


def test_success_returns_outputs(fake_run, tmp_path, png_factory):
    outputs = {
        "mask": str(png_factory("uniform")),
        "points": [[1, 2]],
        "missing": str(tmp_path / "not-written.png"),
    }
    fake_run.reply({"success": True, "outputs": outputs})

    assert _run_tool(tmp_path) == outputs


def test_worker_error_is_raised_with_its_message(fake_run, tmp_path):
    fake_run.reply({"success": False, "error": "boom"}, returncode=1)

    with pytest.raises(RuntimeError, match="boom"):
        _run_tool(tmp_path)


def test_unsuccessful_result_with_zero_exit_raises(fake_run, tmp_path):
    fake_run.reply({"success": False, "error": "boom"})

    with pytest.raises(RuntimeError):
        _run_tool(tmp_path)


def test_non_json_output_raises(fake_run, tmp_path):
    fake_run.stdout = "not json"

    with pytest.raises(RuntimeError):
        _run_tool(tmp_path)


def test_success_result_survives_a_crash_while_exiting(fake_run, tmp_path):
    # 0xC0000005, an access violation, as a Windows exit code.
    fake_run.reply({"success": True, "outputs": {"image": "out.png"}}, returncode=3221225477)

    assert _run_tool(tmp_path) == {"image": "out.png"}


def test_nonzero_exit_without_output_raises(fake_run, tmp_path):
    fake_run.returncode = 3221225477

    with pytest.raises(RuntimeError, match="3221225477"):
        _run_tool(tmp_path)


def test_timeout_raises(fake_run, tmp_path):
    fake_run.error = subprocess.TimeoutExpired(cmd="python", timeout=300)

    with pytest.raises(RuntimeError, match=re.escape(
        _("Tool '{0}' timed out after {1:g} seconds").format("text_select", worker_interface.DEFAULT_TIMEOUT_SECONDS)
    )):
        _run_tool(tmp_path)


def test_timeout_is_passed_to_the_subprocess(fake_run, tmp_path):
    fake_run.reply({"success": True, "outputs": {}})

    WorkerInterface.run_tool_in_subprocess("super_resolution", "in.png", {}, str(tmp_path), timeout=1800)

    assert fake_run.calls[0][1]["timeout"] == 1800


@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
def test_worker_script_is_removed(fake_run, tmp_path, fails):
    if fails:
        fake_run.reply({"success": False, "error": "boom"}, returncode=1)
    else:
        fake_run.reply({"success": True, "outputs": {}})

    try:
        _run_tool(tmp_path)
    except RuntimeError:
        pass

    script = fake_run.calls[0][0][1]
    assert not os.path.exists(script)


def test_python_executable_from_environment(monkeypatch):
    monkeypatch.setenv("GIMP_TOOLSET_PYTHON", sys.executable)

    assert WorkerInterface.get_python_executable() == sys.executable


def test_python_executable_falls_back_to_project_venv(monkeypatch):
    monkeypatch.delenv("GIMP_TOOLSET_PYTHON", raising=False)
    monkeypatch.setattr(
        worker_interface.Path,
        "exists",
        lambda self: self.parts[-3:] == ("venv", "Scripts", "python.exe"),
    )

    result = WorkerInterface.get_python_executable()

    assert result.endswith(os.path.join("venv", "Scripts", "python.exe"))


def test_no_python_executable_found(monkeypatch):
    monkeypatch.delenv("GIMP_TOOLSET_PYTHON", raising=False)
    monkeypatch.setattr(worker_interface.Path, "exists", lambda self: False)

    def no_interpreter(*args, **kwargs):
        raise FileNotFoundError(args[0][0])

    monkeypatch.setattr(worker_interface.subprocess, "run", no_interpreter)

    assert WorkerInterface.get_python_executable() is None


def test_run_without_python_executable_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(WorkerInterface, "get_python_executable", staticmethod(lambda: None))

    with pytest.raises(RuntimeError):
        _run_tool(tmp_path)


def test_worker_environment_points_at_src(fake_run, tmp_path):
    fake_run.reply({"success": True, "outputs": {}})

    _run_tool(tmp_path)

    env = fake_run.calls[0][1].get("env") or {}
    assert str(SRC_DIR) in env.get("PYTHONPATH", "").split(os.pathsep)
    assert env.get("GIMP_TOOLSET_WORKER_MODE") == "1"



class _FlushRecordingStream(io.StringIO):
    """StringIO that records what had been written when ``flush`` was last called."""

    def __init__(self):
        super().__init__()
        self.flushed = ""

    def flush(self):
        self.flushed = self.getvalue()
        super().flush()


def _exec_worker_script(monkeypatch, tmp_path, process, stream):
    """
    Run the generated worker script's ``main`` in-process, with ``process``
    as the super_resolution worker and ``stream`` as its stdout.
    """
    from thm_gimp_toolset.tools import super_resolution_worker

    monkeypatch.setattr(super_resolution_worker, "super_resolution_process", process)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "argv", [
        "worker", "--tool", "super_resolution", "--input", "in.png", "--output-dir", str(tmp_path),
        "--parameters", "{}",
    ])
    script = Path(WorkerInterface._create_worker_script())
    try:
        namespace = {"__name__": "worker_script"}
        exec(compile(script.read_text(), str(script), "exec"), namespace)
        namespace["main"]()
    finally:
        script.unlink()


def test_worker_script_flushes_its_result(monkeypatch, tmp_path):
    stream = _FlushRecordingStream()

    _exec_worker_script(monkeypatch, tmp_path, lambda *args: {"image": "x.png"}, stream)

    assert json.loads(stream.flushed) == {"success": True, "outputs": {"image": "x.png"}}


def test_worker_script_flushes_its_error(monkeypatch, tmp_path):
    def fail(*args):
        raise ValueError("bad input")

    stream = _FlushRecordingStream()

    with pytest.raises(SystemExit):
        _exec_worker_script(monkeypatch, tmp_path, fail, stream)

    flushed = json.loads(stream.flushed)
    assert flushed["success"] is False and flushed["error"] == "bad input"
