"""Unit tests for ToolsetPlugin procedure registration and the tool runner."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests import gi_stub
from thm_gimp_toolset.plugin.gimp_tools import text_select_tool
from thm_gimp_toolset.plugin.toolset_plugin import ToolsetPlugin

REGISTRY = ToolsetPlugin._TOOL_REGISTRY
ARGUMENT_METHODS = (
    "add_string_argument", "add_double_argument", "add_int_argument", "add_boolean_argument"
)


@pytest.fixture
def registered_tool(monkeypatch):
    """Replace TextSelectTool, as the runner loads it, with a recorder; set ``.error`` to raise."""
    state = SimpleNamespace(calls=[], error=None)

    class RecordingTool:
        def run(self, *args):
            state.calls.append(args)
            if state.error is not None:
                raise state.error
            return "tool-result"

    monkeypatch.setattr(text_select_tool, "TextSelectTool", RecordingTool)
    return state


def _arguments(procedure, method):
    """Argument name -> positional args, for each ``procedure.<method>(...)`` call."""
    return {call.args[0]: call.args for call in getattr(procedure, method).call_args_list}


def test_query_procedures_lists_every_registered_tool():
    assert set(ToolsetPlugin().do_query_procedures()) == set(REGISTRY)


def test_unknown_procedure_is_not_created():
    assert ToolsetPlugin().do_create_procedure("no-such-tool") is None


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_procedure_menu_comes_from_registry(name):
    procedure = ToolsetPlugin().do_create_procedure(name)

    procedure.set_menu_label.assert_called_once_with(REGISTRY[name]["menu_label"])
    procedure.add_menu_path.assert_called_once_with(REGISTRY[name]["menu_path"])


def test_runner_passes_drawable_count_to_tool(registered_tool, fake_procedure):
    drawables = [MagicMock(name="first"), MagicMock(name="second")]
    config = MagicMock(name="config")
    runner = ToolsetPlugin()._create_tool_runner("text-select")

    result = runner(fake_procedure, "run-mode", "image", drawables, config, "run-data")

    assert result == "tool-result"
    assert registered_tool.calls == [
        (fake_procedure, "run-mode", "image", 2, drawables, config, "run-data")
    ]


def test_runner_reports_tool_errors(registered_tool, fake_procedure):
    registered_tool.error = RuntimeError("tool failed")
    runner = ToolsetPlugin()._create_tool_runner("text-select")

    result = runner(fake_procedure, "run-mode", "image", [], None, None)

    assert result is gi_stub.PDBStatusType.EXECUTION_ERROR
    assert gi_stub.Gimp.message.call_count == 1


def test_text_select_registers_its_parameters_as_arguments():
    procedure = ToolsetPlugin().do_create_procedure("text-select")

    assert "text-prompt" in _arguments(procedure, "add_string_argument")
    threshold = _arguments(procedure, "add_double_argument")["threshold"]
    assert threshold[3:6] == (0.0, 1.0, 0.5)
    assert "refine-edges" in _arguments(procedure, "add_boolean_argument")
    registered = {name for method in ARGUMENT_METHODS for name in _arguments(procedure, method)}
    assert "prompt-history" not in registered


def test_argument_registration_failure_still_creates_procedure():
    procedure = gi_stub.Gimp.ImageProcedure.new.return_value
    procedure.add_string_argument.side_effect = AttributeError("no such method")

    assert ToolsetPlugin().do_create_procedure("text-select") is procedure
    procedure.add_menu_path.assert_called_once()


def test_randomize_filters_registers_int_arguments():
    procedure = ToolsetPlugin().do_create_procedure("randomize-filters")

    seed = _arguments(procedure, "add_int_argument")["seed"]
    assert seed[3:6] == (0, 2**31 - 1, 0)
    intensity = _arguments(procedure, "add_double_argument")["intensity"]
    assert intensity[3:6] == (0.1, 1.0, 1.0)
    assert {"new-layer", "merge-filters"} <= set(_arguments(procedure, "add_boolean_argument"))
