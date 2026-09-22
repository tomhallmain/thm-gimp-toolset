"""Unit tests for the GIMP tool wrappers' dialogs and result loading."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests import gi_stub
from tests.helpers import FakePDB, pdb_result
from thm_gimp_toolset.plugin.dialog_manager import DialogManager
from thm_gimp_toolset.plugin.gimp_bridge import GimpBridge
from thm_gimp_toolset.plugin.gegl_randomize import RandomizeError
from thm_gimp_toolset.plugin.gimp_tools import randomize_filters_tool
from thm_gimp_toolset.plugin.gimp_tools.background_remove_tool import BackgroundRemoveTool
from thm_gimp_toolset.plugin.gimp_tools.randomize_filters_tool import RandomizeFiltersTool
from thm_gimp_toolset.plugin.gimp_tools.super_resolution_tool import SuperResolutionTool
from thm_gimp_toolset.plugin.gimp_tools.text_select_tool import TextSelectTool
from thm_gimp_toolset.plugin.prompt_history_store import PromptHistoryStore
from thm_gimp_toolset.tools import tool_params
from thm_gimp_toolset.tools.base_tool import ToolUserError


@pytest.fixture
def parameter_dialog(monkeypatch):
    """Replace DialogManager.create_parameter_dialog: set ``.result``, read ``.kwargs``."""
    state = SimpleNamespace(result=None, kwargs=None)

    def fake(**kwargs):
        state.kwargs = kwargs
        return state.result

    monkeypatch.setattr(DialogManager, "create_parameter_dialog", staticmethod(fake))
    return state


def _open_dialog(tool):
    return tool.create_dialog(None, None, None, 0, [])


def _changed(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1
    return f"{value}-changed"


def _text_select_history():
    return PromptHistoryStore(tool_key=TextSelectTool.HISTORY_TOOL_KEY, primary_field="text-prompt")


# --- create_dialog ----------------------------------------------------------


def test_text_select_dialog_prefills_from_history_and_records_request(
    history_path, fake_clock, parameter_dialog
):
    _text_select_history().record_request({"text-prompt": "dog", "threshold": 0.3})
    history_key = TextSelectTool.HISTORY_PARAM_NAME
    parameter_dialog.result = {
        "text-prompt": "horse",
        "threshold": 0.6,
        "refine-edges": True,
        history_key: "dog",
    }

    result = _open_dialog(TextSelectTool())

    defaults = parameter_dialog.kwargs["default_values"]
    assert (defaults["text-prompt"], defaults["threshold"]) == ("dog", 0.3)
    options = parameter_dialog.kwargs["select_options"][history_key]
    assert options[0] == ""
    assert "dog" in options
    assert parameter_dialog.kwargs["select_options"]["prompt-mode"] == ["clip-points", "owlv2-boxes"]
    assert history_key not in result
    assert _text_select_history().get_most_recent_request()["text-prompt"] == "horse"


def test_cancelled_text_select_dialog_records_nothing(history_path, fake_clock, parameter_dialog):
    parameter_dialog.result = None

    assert _open_dialog(TextSelectTool()) is None
    assert _text_select_history().get_most_recent_request() is None


@pytest.mark.parametrize(
    "tool_class, primary_field",
    [(BackgroundRemoveTool, "method"), (SuperResolutionTool, "model")],
)
def test_dialog_prefills_every_known_field_from_history(
    history_path, fake_clock, parameter_dialog, tool_class, primary_field
):
    tool = tool_class()
    stored = {key: _changed(value) for key, value in tool.get_default_values().items()}
    PromptHistoryStore(tool_key=tool.HISTORY_TOOL_KEY, primary_field=primary_field).record_request(stored)
    parameter_dialog.result = dict(stored)

    result = _open_dialog(tool)

    defaults = parameter_dialog.kwargs["default_values"]
    assert {key: defaults[key] for key in stored} == stored
    assert result == stored


@pytest.mark.parametrize(
    "tool_class, pdb_name",
    [(BackgroundRemoveTool, "remove-background"), (SuperResolutionTool, "super-resolution")],
)
def test_dialog_offers_fixed_choices_and_no_history_dropdown(
    history_path, fake_clock, parameter_dialog, tool_class, pdb_name
):
    tool = tool_class()
    parameter_dialog.result = tool.get_default_values()

    _open_dialog(tool)

    kwargs = parameter_dialog.kwargs
    assert kwargs["select_options"] == tool_params.select_options(pdb_name)
    assert set(kwargs["properties"]) == set(tool_params.defaults(pdb_name))
    assert not kwargs.get("linked_fields")


# --- _load_results_to_gimp --------------------------------------------------


def test_text_select_loads_mask_as_selection(monkeypatch, png_factory):
    calls = []
    monkeypatch.setattr(
        GimpBridge,
        "create_selection_from_mask",
        staticmethod(lambda image, mask_path: calls.append((image, mask_path))),
    )
    image, mask_path = MagicMock(name="image"), str(png_factory("uniform"))

    TextSelectTool()._load_results_to_gimp(image, {"mask": mask_path})

    assert calls == [(image, mask_path)]


def test_text_select_selection_failure_is_a_user_error(monkeypatch, png_factory):
    def failing_selection(image, mask_path):
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(GimpBridge, "create_selection_from_mask", staticmethod(failing_selection))

    with pytest.raises(ToolUserError):
        TextSelectTool()._load_results_to_gimp(MagicMock(), {"mask": str(png_factory("uniform"))})


def test_background_remove_requires_output_image(tmp_path):
    with pytest.raises(RuntimeError):
        BackgroundRemoveTool()._load_results_to_gimp(
            MagicMock(), {"image": str(tmp_path / "missing.png")}
        )


@pytest.mark.parametrize("offsets", [(True, 30, 40), (30, 40)], ids=["with-status", "plain"])
def test_background_remove_places_result_at_the_source_layer(monkeypatch, png_factory, offsets):
    calls = []
    monkeypatch.setattr(
        GimpBridge,
        "load_image_as_layer",
        staticmethod(lambda image, path, name=None, offsets=None: calls.append((image, path, offsets)) or MagicMock()),
    )
    image, output = MagicMock(name="image"), str(png_factory("noise"))
    tool = BackgroundRemoveTool()
    tool.drawable = MagicMock(name="layer")
    tool.drawable.get_offsets.return_value = offsets

    tool._load_results_to_gimp(image, {"image": output})

    assert calls == [(image, output, (30, 40))]


@pytest.mark.parametrize(
    "tool_class, selected_layer_only",
    [(BackgroundRemoveTool, True), (SuperResolutionTool, True), (TextSelectTool, False)],
)
def test_which_tools_export_only_the_selected_layer(monkeypatch, tmp_path, tool_class, selected_layer_only):
    used = []
    monkeypatch.setattr(GimpBridge, "save_drawable_only", staticmethod(lambda *args: used.append("layer") or True))
    monkeypatch.setattr(GimpBridge, "save_layer_to_file", staticmethod(lambda *args: used.append("visible") or True))

    tool_class()._save_layer_to_temp(MagicMock(), MagicMock(), str(tmp_path))

    assert used == ["layer" if selected_layer_only else "visible"]


def test_super_resolution_opens_result_as_new_image(monkeypatch, png_factory):
    added_layers = []
    monkeypatch.setattr(
        GimpBridge,
        "load_image_as_layer",
        staticmethod(lambda *args: added_layers.append(args) or MagicMock()),
    )
    pdb = FakePDB({"file-png-load": pdb_result(gi_stub.PDBStatusType.SUCCESS, MagicMock())})
    monkeypatch.setattr(GimpBridge, "_get_pdb", staticmethod(lambda: pdb))

    SuperResolutionTool()._load_results_to_gimp(
        MagicMock(name="image"), {"image": str(png_factory("noise"))}
    )

    assert added_layers == []
    assert gi_stub.Gimp.Display.new.call_count == 1


# --- RandomizeFiltersTool ----------------------------------------------------


@pytest.fixture
def randomize_calls(monkeypatch):
    """Replace randomize_filters as the tool calls it: set ``.error``, read ``.calls``."""
    state = SimpleNamespace(calls=[], error=None)

    def fake(image, drawable, **kwargs):
        state.calls.append((image, drawable, kwargs))
        if state.error is not None:
            raise state.error

    monkeypatch.setattr(randomize_filters_tool, "randomize_filters", fake)
    return state


def test_randomize_dialog_uses_tool_properties_and_defaults(parameter_dialog):
    parameter_dialog.result = {"intensity": 0.5, "seed": 3, "new-layer": True, "merge-filters": False}

    assert _open_dialog(RandomizeFiltersTool()) == parameter_dialog.result
    tool = RandomizeFiltersTool()
    assert parameter_dialog.kwargs["properties"] == tool.get_properties()
    assert parameter_dialog.kwargs["default_values"] == tool.get_default_values()


def test_randomize_passes_parameters_to_randomize_filters(randomize_calls):
    image, layer = MagicMock(name="image"), MagicMock(name="layer")
    parameters = {"intensity": 0.4, "seed": 9, "new-layer": False, "merge-filters": True}

    RandomizeFiltersTool()._process(image, [layer], parameters)

    assert randomize_calls.calls == [
        (image, layer, {"intensity": 0.4, "seed": 9, "new_layer": False, "merge_filters": True})
    ]


def test_randomize_error_becomes_user_error(randomize_calls):
    randomize_calls.error = RandomizeError("Indexed images are not supported.")
    parameters = RandomizeFiltersTool().get_default_values()

    with pytest.raises(ToolUserError) as caught:
        RandomizeFiltersTool()._process(MagicMock(), [MagicMock()], parameters)

    assert caught.value.message == "Indexed images are not supported."


def test_text_select_dialog_prefills_finder_settings_from_history(history_path, fake_clock, parameter_dialog):
    _text_select_history().record_request(
        {"text-prompt": "dog", "refine-edges": False, "prompt-mode": "owlv2-boxes", "detection-threshold": 0.3}
    )
    parameter_dialog.result = None

    _open_dialog(TextSelectTool())

    defaults = parameter_dialog.kwargs["default_values"]
    assert (defaults["refine-edges"], defaults["prompt-mode"], defaults["detection-threshold"]) == (
        False, "owlv2-boxes", 0.3
    )
