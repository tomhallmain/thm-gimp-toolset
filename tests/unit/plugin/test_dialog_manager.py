"""Unit tests for DialogManager against the fake Gtk in tests/gi_stub.py."""

import pytest

from tests import gi_stub
from thm_gimp_toolset.plugin.dialog_manager import DialogManager

OK = gi_stub.ResponseType.OK
CANCEL = gi_stub.ResponseType.CANCEL

PROPERTIES = {
    "text-prompt": (str, "Prompt", "Prompt tooltip", "a cat", None),
    "threshold": (float, "Threshold", "Threshold tooltip", 0.5, 0.0, 1.0, 0.05, None),
    "refine-edges": (bool, "Refine", "Refine tooltip", True, None),
    "history": ("select", "History", "History tooltip", "", None),
}
DEFAULTS = {"text-prompt": "a cat", "threshold": 0.5, "refine-edges": True, "history": ""}
SELECT_OPTIONS = {"history": ["", "dog", "horse"]}


@pytest.fixture
def drive_dialog(monkeypatch):
    """Return ``set_hook(hook)``: ``hook(dialog)`` fills in the dialog and returns its response."""

    def set_hook(hook):
        monkeypatch.setattr(gi_stub.Dialog, "run_hook", hook)

    return set_hook


def _field(dialog, row):
    """The input widget in ``row`` of a parameter dialog (the scale, for float rows)."""
    widget = dialog.get_content_area().children[0].get_child_at(1, row)
    return widget.children[0] if isinstance(widget, gi_stub.Box) else widget


def _open_parameter_dialog(**kwargs):
    return DialogManager.create_parameter_dialog(
        "Title", PROPERTIES, DEFAULTS, select_options=SELECT_OPTIONS, **kwargs
    )


def test_parameter_dialog_shows_defaults(drive_dialog):
    shown = {}

    def inspect(dialog):
        shown["text-prompt"] = _field(dialog, 0).get_text()
        shown["threshold"] = _field(dialog, 1).get_value()
        shown["refine-edges"] = _field(dialog, 2).get_active()
        shown["history"] = _field(dialog, 3).get_active_id()
        return CANCEL

    drive_dialog(inspect)
    _open_parameter_dialog()

    assert shown == DEFAULTS


def test_parameter_dialog_returns_edited_values_on_ok(drive_dialog):
    def fill(dialog):
        _field(dialog, 0).set_text("dog")
        _field(dialog, 1).set_value(0.7)
        _field(dialog, 2).set_active(False)
        _field(dialog, 3).set_active_id("horse")
        return OK

    drive_dialog(fill)

    assert _open_parameter_dialog() == {
        "text-prompt": "dog",
        "threshold": 0.7,
        "refine-edges": False,
        "history": "horse",
    }


def test_parameter_dialog_returns_none_on_cancel(drive_dialog):
    drive_dialog(lambda dialog: CANCEL)

    assert _open_parameter_dialog() is None


def test_linked_select_updates_target_and_ignores_empty_choice(drive_dialog):
    def fill(dialog):
        _field(dialog, 3).set_active_id("horse")
        _field(dialog, 3).set_active_id("")
        return OK

    drive_dialog(fill)

    result = _open_parameter_dialog(
        linked_fields={"history": {"target": "text-prompt", "ignore_empty": True}}
    )

    assert result["text-prompt"] == "horse"
    assert result["history"] == ""


def test_str_parameter_with_select_options_is_a_combo(drive_dialog):
    properties = {"model": (str, "Model", "Model tooltip", "auto", None)}
    shown = {}

    def fill(dialog):
        shown["default"] = _field(dialog, 0).get_active_id()
        _field(dialog, 0).set_active_id("bicubic")
        return OK

    drive_dialog(fill)

    result = DialogManager.create_parameter_dialog(
        "Title", properties, {"model": "auto"}, select_options={"model": ["auto", "bicubic"]}
    )

    assert shown["default"] == "auto"
    assert result == {"model": "bicubic"}


def test_str_choice_default_outside_the_options_falls_back_to_the_first(drive_dialog):
    properties = {"model": (str, "Model", "", "auto", None)}
    drive_dialog(lambda dialog: OK)

    result = DialogManager.create_parameter_dialog(
        "Title", properties, {"model": "esrgan"}, select_options={"model": ["auto", "bicubic"]}
    )

    assert result == {"model": "auto"}


def test_unknown_parameter_type_falls_back_to_text_entry(drive_dialog):
    drive_dialog(lambda dialog: OK)

    result = DialogManager.create_parameter_dialog(
        "Title", {"items": (list, "Items", "", "a", None)}, {"items": "a"}
    )

    assert result == {"items": "a"}


def test_int_parameter_uses_spin_button_and_returns_int(drive_dialog):
    shown = {}

    def fill(dialog):
        spin = _field(dialog, 0)
        shown["widget"] = type(spin)
        shown["default"] = spin.get_value()
        spin.set_value(42)
        return OK

    drive_dialog(fill)

    result = DialogManager.create_parameter_dialog(
        "Title", {"seed": (int, "Seed", "", 7, 0, 100, 1, None)}, {"seed": 7}
    )

    assert shown == {"widget": gi_stub.SpinButton, "default": 7}
    assert result == {"seed": 42}
    assert type(result["seed"]) is int


def test_text_input_dialog_returns_text_on_ok(drive_dialog):
    def fill(dialog):
        dialog.get_content_area().children[-1].set_text("typed")
        return OK

    drive_dialog(fill)

    assert DialogManager.create_text_input_dialog("Title", "Message", default_value="x") == "typed"


def test_text_input_dialog_returns_none_on_cancel(drive_dialog):
    drive_dialog(lambda dialog: CANCEL)

    assert DialogManager.create_text_input_dialog("Title", "Message") is None


@pytest.mark.parametrize(
    "show, message_type",
    [
        (DialogManager.show_error_dialog, gi_stub.MessageType.ERROR),
        (DialogManager.show_info_dialog, gi_stub.MessageType.INFO),
    ],
    ids=["error", "info"],
)
def test_message_dialogs_show_title_and_details(monkeypatch, show, message_type):
    shown = []
    monkeypatch.setattr(gi_stub.MessageDialog, "run_hook", lambda dialog: shown.append(dialog) or OK)

    show("Title", "Details")

    (dialog,) = shown
    assert dialog.props["message_type"] is message_type
    assert dialog.props["text"] == "Title"
    assert dialog.props["secondary_text"] == "Details"
    assert dialog.destroyed
