"""
Stand-in for PyGObject's ``gi`` so GIMP-side modules import and run under
pytest without GIMP. ``tests/conftest.py`` always installs it, so tests
don't depend on whether a real ``gi`` happens to be installed.

``Gimp``, ``GimpUi``, ``GLib``, ``GObject``, ``Gio`` and ``Gegl`` return a
``MagicMock`` for any attribute not defined below; ``reset()`` discards
those between tests. ``Gtk`` is a small fake of what ``DialogManager`` uses,
with real widget classes because that code checks them with ``isinstance``.
"""

import enum
import sys
import types
from unittest.mock import MagicMock


class _MockingModule(types.ModuleType):
    """Module that creates a MagicMock for any attribute it doesn't define."""

    def __init__(self, name):
        super().__init__(name)
        self._auto_names = set()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        mock = MagicMock(name=f"{self.__name__}.{name}")
        setattr(self, name, mock)
        self._auto_names.add(name)
        return mock

    def reset(self):
        for name in self._auto_names:
            self.__dict__.pop(name, None)
        self._auto_names.clear()


# --- Gimp / GLib ---------------------------------------------------------


class PlugIn:
    """Base for ``Gimp.PlugIn`` subclasses; must be a real class to subclass."""


class RunMode(enum.Enum):
    INTERACTIVE = 0
    NONINTERACTIVE = 1
    WITH_LAST_VALS = 2


class PDBStatusType(enum.Enum):
    EXECUTION_ERROR = 0
    CALLING_ERROR = 1
    PASS_THROUGH = 2
    SUCCESS = 3
    CANCEL = 4


class GLibError(Exception):
    """``GLib.Error``."""

    @classmethod
    def new_literal(cls, domain, message, code):
        return cls(domain, message, code)


# --- Gtk -----------------------------------------------------------------


class ResponseType(enum.Enum):
    OK = -5
    CANCEL = -6


class Orientation(enum.Enum):
    HORIZONTAL = 0
    VERTICAL = 1


class Align(enum.Enum):
    FILL = 0
    START = 1
    END = 2
    CENTER = 3


class MessageType(enum.Enum):
    INFO = 0
    WARNING = 1
    QUESTION = 2
    ERROR = 3


class ButtonsType(enum.Enum):
    NONE = 0
    OK = 1
    CLOSE = 2
    CANCEL = 3


class _Widget:
    """Fake widget. ``set_<prop>(value)`` not defined by a subclass is stored in ``props``."""

    def __init__(self, **props):
        self.props = dict(props)
        self._handlers = {}
        self.destroyed = False

    def __getattr__(self, name):
        if name.startswith("set_"):
            key = name[len("set_"):]
            return lambda value, *_: self.props.__setitem__(key, value)
        raise AttributeError(name)

    def connect(self, signal, callback, *data):
        self._handlers.setdefault(signal, []).append((callback, data))

    def emit(self, signal):
        for callback, data in self._handlers.get(signal, []):
            callback(self, *data)

    def show_all(self):
        pass

    def grab_focus(self):
        pass

    def destroy(self):
        self.destroyed = True


class Label(_Widget):
    def __init__(self, label="", **props):
        super().__init__(**props)
        self._text = label

    def set_text(self, text):
        self._text = text

    def get_text(self):
        return self._text


class Button(_Widget):
    def __init__(self, label="", **props):
        super().__init__(**props)
        self.label = label


class Entry(_Widget):
    def __init__(self, **props):
        super().__init__(**props)
        self._text = ""

    def set_text(self, text):
        self._text = text

    def get_text(self):
        return self._text


class Adjustment:
    def __init__(self, value=0.0, lower=0.0, upper=0.0, step_increment=0.0, page_increment=0.0):
        self.lower = lower
        self.upper = upper
        self.step_increment = step_increment
        self.page_increment = page_increment
        self._value = lower
        self.set_value(value)

    def get_value(self):
        return self._value

    def set_value(self, value):
        self._value = min(max(value, self.lower), self.upper)


class Scale(_Widget):
    def __init__(self, orientation=None, adjustment=None, **props):
        super().__init__(orientation=orientation, **props)
        self._adjustment = adjustment or Adjustment()

    def get_adjustment(self):
        return self._adjustment

    def get_value(self):
        return self._adjustment.get_value()

    def set_value(self, value):
        old = self._adjustment.get_value()
        self._adjustment.set_value(value)
        if self._adjustment.get_value() != old:
            self.emit("value-changed")


class SpinButton(Entry):
    """Subclasses Entry, as in real Gtk, so isinstance checks see both."""

    def __init__(self, adjustment=None, **props):
        super().__init__(**props)
        self._adjustment = adjustment or Adjustment()

    def get_value(self):
        return self._adjustment.get_value()

    def get_value_as_int(self):
        return int(round(self._adjustment.get_value()))

    def set_value(self, value):
        self._adjustment.set_value(value)


class CheckButton(_Widget):
    def __init__(self, label="", **props):
        super().__init__(**props)
        self.label = label
        self._active = False

    def set_active(self, active):
        active = bool(active)
        if active != self._active:
            self._active = active
            self.emit("toggled")

    def get_active(self):
        return self._active


class ComboBoxText(_Widget):
    def __init__(self, **props):
        super().__init__(**props)
        self._rows = []  # (row_id, text)
        self._active = -1

    def append(self, row_id, text):
        self._rows.append((row_id, text))

    def append_text(self, text):
        self._rows.append((None, text))

    def set_active(self, index):
        if index != self._active:
            self._active = index
            self.emit("changed")

    def get_active(self):
        return self._active

    def set_active_id(self, active_id):
        # Gtk semantics: None unsets the active row; an unknown id changes nothing.
        if active_id is None:
            self.set_active(-1)
            return True
        for index, (row_id, _) in enumerate(self._rows):
            if row_id is not None and row_id == active_id:
                self.set_active(index)
                return True
        return False

    def get_active_id(self):
        return self._rows[self._active][0] if self._active >= 0 else None

    def get_active_text(self):
        return self._rows[self._active][1] if self._active >= 0 else None


class _Container(_Widget):
    def __init__(self, **props):
        super().__init__(**props)
        self.children = []

    def pack_start(self, child, expand=True, fill=True, padding=0):
        self.children.append(child)

    def add(self, child):
        self.children.append(child)


class Box(_Container):
    def __init__(self, orientation=None, spacing=0, **props):
        super().__init__(orientation=orientation, spacing=spacing, **props)


class Grid(_Container):
    def __init__(self, **props):
        super().__init__(**props)
        self._cells = {}

    def attach(self, child, left, top, width=1, height=1):
        self.children.append(child)
        self._cells[(left, top)] = child

    def get_child_at(self, left, top):
        return self._cells.get((left, top))


class Dialog(_Widget):
    # Tests set this (via monkeypatch) to drive a dialog: it is called with
    # the populated dialog, and its return value is the response.
    run_hook = None
    _default_response = ResponseType.CANCEL

    def __init__(self, **props):
        super().__init__(**props)
        self._content_area = Box()
        self._buttons = {}
        self.default_response = None

    def add_button(self, label, response):
        button = Button(label=label)
        self._buttons[response] = button
        return button

    def get_content_area(self):
        return self._content_area

    def get_widget_for_response(self, response):
        return self._buttons.get(response)

    def set_default_response(self, response):
        self.default_response = response

    def run(self):
        hook = type(self).run_hook
        return hook(self) if hook is not None else self._default_response


class MessageDialog(Dialog):
    run_hook = None
    _default_response = ResponseType.OK

    def format_secondary_text(self, text):
        self.props["secondary_text"] = text


# --- Modules -------------------------------------------------------------

Gimp = _MockingModule("gi.repository.Gimp")
Gimp.PlugIn = PlugIn
Gimp.RunMode = RunMode
Gimp.PDBStatusType = PDBStatusType

GLib = _MockingModule("gi.repository.GLib")
GLib.Error = GLibError

GimpUi = _MockingModule("gi.repository.GimpUi")
GObject = _MockingModule("gi.repository.GObject")
Gio = _MockingModule("gi.repository.Gio")
Gegl = _MockingModule("gi.repository.Gegl")

Gtk = types.ModuleType("gi.repository.Gtk")
Gtk.init_check = lambda argv=None: (True, [])
Gtk.init = lambda argv=None: None
for _cls in (
    ResponseType, Orientation, Align, MessageType, ButtonsType,
    Label, Button, Entry, Adjustment, Scale, SpinButton, CheckButton, ComboBoxText,
    Box, Grid, Dialog, MessageDialog,
):
    setattr(Gtk, _cls.__name__, _cls)

_REPOSITORY = {
    "Gimp": Gimp,
    "GimpUi": GimpUi,
    "GLib": GLib,
    "GObject": GObject,
    "Gio": Gio,
    "Gegl": Gegl,
    "Gtk": Gtk,
}


def install():
    """Register the stub as ``gi`` and ``gi.repository`` in ``sys.modules``."""
    gi = types.ModuleType("gi")
    gi.require_version = lambda namespace, version: None
    repository = types.ModuleType("gi.repository")
    for name, module in _REPOSITORY.items():
        setattr(repository, name, module)
        sys.modules[f"gi.repository.{name}"] = module
    gi.repository = repository
    sys.modules["gi"] = gi
    sys.modules["gi.repository"] = repository


def reset():
    """Discard auto-created mocks so the next test gets fresh ones."""
    for module in _REPOSITORY.values():
        if isinstance(module, _MockingModule):
            module.reset()
