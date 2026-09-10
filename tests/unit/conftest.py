"""Fixtures for unit tests: in-process, with external boundaries mocked."""

import itertools
import shutil
from dataclasses import dataclass, field
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def png_factory(tmp_path):
    """
    Return ``make(kind, size=(64, 64), name=None)``, which writes a PNG under
    ``tmp_path`` and returns its path.

    Kinds: ``noise`` (RGB), ``uniform`` (mid-grey RGB), ``sparse_dot`` (white
    RGB with a row of 10 black pixels), ``rgba_shape`` (transparent with an
    opaque red square, side 1/10 of the shorter edge), ``transparent``.
    """
    rng = np.random.default_rng(0)
    counter = itertools.count()

    def make(kind, size=(64, 64), name=None):
        width, height = size
        if kind == "noise":
            pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        elif kind == "uniform":
            pixels = np.full((height, width, 3), 128, dtype=np.uint8)
        elif kind == "sparse_dot":
            pixels = np.full((height, width, 3), 255, dtype=np.uint8)
            pixels[height // 2, : min(10, width)] = 0
        elif kind == "rgba_shape":
            pixels = np.zeros((height, width, 4), dtype=np.uint8)
            side = max(1, min(width, height) // 10)
            top, left = (height - side) // 2, (width - side) // 2
            pixels[top : top + side, left : left + side] = (255, 0, 0, 255)
        elif kind == "transparent":
            pixels = np.zeros((height, width, 4), dtype=np.uint8)
        else:
            raise ValueError(f"unknown png_factory kind: {kind}")
        path = tmp_path / (name or f"{kind}_{next(counter)}.png")
        Image.fromarray(pixels).save(path)
        return path

    return make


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
