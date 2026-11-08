"""Unit tests for BaseTool.run and the wrapper-to-worker naming contract."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.gi_stub import PDBStatusType, RunMode
from tests.helpers import procedure_config
from thm_gimp_toolset.plugin.gimp_bridge import GimpBridge
from thm_gimp_toolset.plugin.gimp_tools.background_remove_tool import BackgroundRemoveTool
from thm_gimp_toolset.plugin.gimp_tools.super_resolution_tool import SuperResolutionTool
from thm_gimp_toolset.plugin.gimp_tools.text_select_tool import TextSelectTool
from thm_gimp_toolset.plugin.worker_interface import WorkerInterface
from thm_gimp_toolset.tools.base_tool import BaseTool, ToolUserError
from thm_gimp_toolset.utils.translations import _


class _Tool(BaseTool):
    """Minimal concrete tool; records what reaches _load_results_to_gimp."""

    def __init__(self, dialog_result=None):
        self.dialog_result = dialog_result
        self.loaded = None

    def get_properties(self):
        return {}

    def get_default_values(self):
        return {"text-prompt": "default"}

    def create_dialog(self, procedure, run_mode, image, n_drawables, drawables):
        return self.dialog_result

    def _load_results_to_gimp(self, image, output_files):
        self.loaded = output_files


class _FakeWorker:
    def __init__(self):
        self.calls = []
        self.outputs = {"image": "result.png"}
        self.error = None

    def __call__(self, tool_name, input_file, parameters, output_dir, timeout):
        self.calls.append({"tool_name": tool_name, "parameters": parameters, "timeout": timeout})
        if self.error is not None:
            raise self.error
        return self.outputs


@pytest.fixture
def worker(monkeypatch):
    """Replace the worker subprocess: set ``.outputs`` or ``.error``, read ``.calls``."""
    fake = _FakeWorker()
    monkeypatch.setattr(WorkerInterface, "run_tool_in_subprocess", staticmethod(fake))
    return fake


@pytest.fixture
def layer_export(monkeypatch, png_factory):
    """Make GimpBridge.save_layer_to_file write a valid PNG; set ``.succeed`` False to fail it."""
    state = SimpleNamespace(succeed=True)
    source = png_factory("noise")

    def save_layer_to_file(image, drawable, file_path):
        if not state.succeed:
            return False
        Path(file_path).write_bytes(source.read_bytes())
        return True

    monkeypatch.setattr(GimpBridge, "save_layer_to_file", staticmethod(save_layer_to_file))
    return state


def _run(tool, procedure, run_mode=RunMode.NONINTERACTIVE, drawables=None, config=None):
    drawables = [MagicMock(name="drawable")] if drawables is None else drawables
    return tool.run(
        procedure, run_mode, MagicMock(name="image"), len(drawables), drawables, config, None
    )


@pytest.mark.parametrize(
    "tool_class, expected",
    [
        (TextSelectTool, "text_select"),
        (BackgroundRemoveTool, "background_remove"),
        (SuperResolutionTool, "super_resolution"),
    ],
)
def test_worker_tool_name_matches_worker_dispatch(tool_class, expected):
    assert tool_class()._get_worker_tool_name() == expected


def test_cancelled_dialog_returns_cancel(fake_procedure, worker):
    status = _run(_Tool(dialog_result=None), fake_procedure, run_mode=RunMode.INTERACTIVE)

    assert status is PDBStatusType.CANCEL
    assert worker.calls == []


def test_no_drawables_is_a_calling_error(fake_procedure, worker):
    assert _run(_Tool(), fake_procedure, drawables=[]) is PDBStatusType.CALLING_ERROR


def test_failed_layer_export_reports_one_error(fake_procedure, worker, layer_export, dialog_calls):
    layer_export.succeed = False

    assert _run(_Tool(), fake_procedure, run_mode=RunMode.WITH_LAST_VALS) is PDBStatusType.EXECUTION_ERROR
    assert len(dialog_calls.error) == 1
    assert worker.calls == []


def test_success_passes_worker_outputs_to_load_results(fake_procedure, worker, layer_export):
    tool = _Tool()

    assert _run(tool, fake_procedure) is PDBStatusType.SUCCESS
    assert tool.loaded == worker.outputs
    assert worker.calls[0]["parameters"] == {"text-prompt": "default"}
    assert worker.calls[0]["timeout"] == BaseTool.WORKER_TIMEOUT_SECONDS


def test_tool_timeout_reaches_the_worker(fake_procedure, worker, layer_export):
    tool = _Tool()
    tool.WORKER_TIMEOUT_SECONDS = 42

    _run(tool, fake_procedure)

    assert worker.calls[0]["timeout"] == 42


def test_super_resolution_allows_longer_than_the_default():
    assert SuperResolutionTool.WORKER_TIMEOUT_SECONDS > BaseTool.WORKER_TIMEOUT_SECONDS


@pytest.mark.parametrize("outputs", [{}, ["not", "a", "dict"]], ids=["empty", "not-dict"])
def test_unusable_worker_outputs_fail(fake_procedure, worker, layer_export, dialog_calls, outputs):
    worker.outputs = outputs

    assert _run(_Tool(), fake_procedure) is PDBStatusType.EXECUTION_ERROR


def test_worker_error_reports_exactly_one_error(fake_procedure, worker, layer_export, dialog_calls):
    worker.error = RuntimeError("worker failed")

    assert _run(_Tool(), fake_procedure, run_mode=RunMode.WITH_LAST_VALS) is PDBStatusType.EXECUTION_ERROR
    assert dialog_calls.total == 1


def test_text_select_missing_mask_shows_one_dialog(fake_procedure, worker, layer_export, dialog_calls):
    worker.outputs = {"confidence": 0.1}

    status = _run(TextSelectTool(), fake_procedure, run_mode=RunMode.WITH_LAST_VALS)

    assert status is PDBStatusType.EXECUTION_ERROR
    assert dialog_calls.total == 1


def test_non_interactive_run_uses_config_values(fake_procedure, worker, layer_export, dialog_calls):
    config = procedure_config({"text-prompt": "dog", "threshold": 0.5, "refine-edges": True})

    _run(TextSelectTool(), fake_procedure, config=config)

    assert worker.calls[0]["parameters"]["text-prompt"] == "dog"


class _ToolWithArgument(_Tool):
    def get_properties(self):
        return {"text-prompt": (str, "Prompt", "", "default", None)}


def test_non_interactive_run_falls_back_to_defaults(fake_procedure, worker, layer_export):
    _run(_ToolWithArgument(), fake_procedure, config=procedure_config({}))

    assert worker.calls[0]["parameters"] == {"text-prompt": "default"}


def test_interactive_run_stores_dialog_values_in_config(fake_procedure, worker, layer_export):
    config = MagicMock(name="config")
    tool = _ToolWithArgument(dialog_result={"text-prompt": "dog", "dialog-only": 1})

    _run(tool, fake_procedure, run_mode=RunMode.INTERACTIVE, config=config)

    config.set_property.assert_called_once_with("text-prompt", "dog")


@pytest.mark.parametrize(
    "error",
    [RuntimeError("worker failed"), ToolUserError("Title", "message")],
    ids=["unexpected", "user-error"],
)
def test_non_interactive_failure_shows_no_dialog(fake_procedure, worker, layer_export, dialog_calls, error):
    worker.error = error

    assert _run(_Tool(), fake_procedure) is PDBStatusType.EXECUTION_ERROR
    assert dialog_calls.total == 0


class _InProcessTool(_Tool):
    def __init__(self, error=None):
        super().__init__()
        self.error = error
        self.processed = None

    def _process(self, image, drawables, parameters):
        self.processed = parameters
        if self.error is not None:
            raise self.error


def test_overridden_process_skips_export_and_worker(fake_procedure, worker, layer_export):
    layer_export.succeed = False
    tool = _InProcessTool()

    assert _run(tool, fake_procedure) is PDBStatusType.SUCCESS
    assert tool.processed == {"text-prompt": "default"}
    assert worker.calls == []


def test_overridden_process_failure_uses_failure_prefix(fake_procedure, dialog_calls):
    tool = _InProcessTool(error=RuntimeError("boom"))
    tool.failure_prefix = "Tool failed"

    assert _run(tool, fake_procedure, run_mode=RunMode.WITH_LAST_VALS) is PDBStatusType.EXECUTION_ERROR
    assert dialog_calls.error == [(_("Error"), "Tool failed: boom")]
