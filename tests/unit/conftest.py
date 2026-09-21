"""Fixtures for unit tests: in-process, with external boundaries mocked."""

import itertools
import shutil
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def fake_procedure():
    """GIMP procedure stand-in whose ``new_return_values`` returns the status."""
    procedure = MagicMock(name="procedure")
    procedure.new_return_values.side_effect = lambda status, error: status
    return procedure


@dataclass
class DialogCalls:
    error: list = field(default_factory=list)
    info: list = field(default_factory=list)

    @property
    def total(self):
        return len(self.error) + len(self.info)


@pytest.fixture
def dialog_calls(monkeypatch):
    """Record DialogManager error/info dialogs instead of showing them."""
    from thm_gimp_toolset.plugin.dialog_manager import DialogManager

    calls = DialogCalls()

    def record_error(title, message, parent_window=None):
        calls.error.append((title, message))

    def record_info(title, message, parent_window=None):
        calls.info.append((title, message))

    monkeypatch.setattr(DialogManager, "show_error_dialog", staticmethod(record_error))
    monkeypatch.setattr(DialogManager, "show_info_dialog", staticmethod(record_info))
    return calls


@pytest.fixture(autouse=True)
def no_debug_copies(monkeypatch):
    """
    Stop tool code copying inputs/masks (user images) into the project's
    debug/ dir. Autouse; request it by name to read the recorded
    ``(src, dst)`` pairs.
    """
    copies = []
    monkeypatch.setattr(shutil, "copy2", lambda src, dst, *args, **kwargs: copies.append((src, dst)))
    return copies


@pytest.fixture
def history_path(monkeypatch, tmp_path):
    """Point PromptHistoryStore at a history file under ``tmp_path``."""
    from thm_gimp_toolset.plugin.prompt_history_store import PromptHistoryStore

    path = tmp_path / "prompt_history.json"
    monkeypatch.setattr(PromptHistoryStore, "_get_history_path", lambda self: path)
    return path


@pytest.fixture
def fake_clock(monkeypatch):
    """
    Give PromptHistoryStore a strictly increasing clock, so recency order
    doesn't depend on timer resolution (consecutive time.time() calls can
    return the same value on Windows).
    """
    from thm_gimp_toolset.plugin import prompt_history_store

    ticks = itertools.count(1_000_000.0)
    monkeypatch.setattr(prompt_history_store, "time", SimpleNamespace(time=lambda: next(ticks)))


@pytest.fixture
def gegl():
    """
    Configure the Gimp mock as GIMP 3.2 with every catalogue operation.
    Set ``.available`` / ``.pspecs`` (operation -> list of pspecs) to change
    what GEGL reports; ``.filters`` records each created filter.
    """
    from tests import gi_stub
    from tests.helpers import fake_pspecs
    from thm_gimp_toolset.tools.gegl_randomizer import CATALOGUE

    specs = {spec.operation: spec for spec in CATALOGUE}
    state = SimpleNamespace(
        available=set(specs),
        pspecs={op: fake_pspecs(spec.property_names()) for op, spec in specs.items()},
        filters=[],
    )
    gimp = gi_stub.Gimp
    gimp.version.return_value = "3.2.6"
    gimp.DrawableFilter.operation_get_available.side_effect = lambda: sorted(state.available)
    gimp.DrawableFilter.operation_get_pspecs.side_effect = lambda op: state.pspecs[op]

    def new_filter(layer, operation, label):
        drawable_filter = MagicMock(name=operation)
        drawable_filter.layer, drawable_filter.operation, drawable_filter.label = layer, operation, label
        state.filters.append(drawable_filter)
        return drawable_filter

    gimp.DrawableFilter.new.side_effect = new_filter
    return state
