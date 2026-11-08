"""
Shared test helpers: plain functions and fakes used by more than one test
module. Fixtures belong in the nearest conftest.py that covers every user.
"""

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from .gi_stub import PDBStatusType

# --- Messages --------------------------------------------------------------


def format_pattern(message):
    """
    Regex (for ``pytest.raises(match=...)``) matching ``message`` with each
    ``.format`` field, e.g. ``{0}`` or ``{1!r}``, standing for any text.
    Pass the translated msgid: ``format_pattern(_("Failed: {0}"))``.
    """
    parts = re.split(r"\{[^{}]*\}", message)
    return ".*".join(re.escape(part) for part in parts)


# --- Images and masks ------------------------------------------------------


def box_mask(shape, box, value=255):
    """uint8 mask of ``shape`` (H, W): zero except ``value`` inside ``box`` = (top, left, bottom, right)."""
    mask = np.zeros(shape, dtype=np.uint8)
    top, left, bottom, right = box
    mask[top:bottom, left:right] = value
    return mask


def load_image(path):
    """Load an image into memory and close the file (Windows can't delete open files)."""
    with Image.open(path) as image:
        image.load()
        return image.copy()


def selected_pixel_count(path):
    """Number of non-zero pixels in the image at ``path``."""
    return int(np.count_nonzero(np.array(load_image(path))))


def nearest_upscale_run(scale):
    """Stand-in for an upscaler's ``run``: nearest-neighbour H x W x C -> sH x sW x C."""
    return lambda array: array.repeat(scale, axis=0).repeat(scale, axis=1)


def is_under(path, directory):
    return Path(path).resolve().is_relative_to(Path(directory).resolve())


# --- GIMP drawables and GEGL ------------------------------------------------


def fake_layer(width, height):
    """Mock ``Gimp.Layer`` of the given size that reports being a layer."""
    layer = MagicMock(name="layer")
    layer.get_width.return_value = width
    layer.get_height.return_value = height
    layer.is_layer.return_value = True
    return layer


def fake_pspecs(names, minimum=None, maximum=None):
    """Stand-ins for the ``GParamSpec`` list ``DrawableFilter.operation_get_pspecs`` returns."""
    return [SimpleNamespace(name=name, minimum=minimum, maximum=maximum) for name in names]


# --- GIMP PDB --------------------------------------------------------------


def pdb_result(status, *values):
    """Stand-in for the value array a PDB procedure's ``run()`` returns; ``index(0)`` is the status."""
    items = [status, *values]
    result = MagicMock(name="pdb_result")
    result.length.return_value = len(items)
    result.index.side_effect = items.__getitem__
    return result


class FakePDB:
    """
    Stand-in for ``Gimp.get_pdb()``. ``lookup_procedure(name)`` returns one
    mock procedure per name, whose ``run()`` returns ``results[name]``: a
    ``pdb_result``, or an exception to raise. Unset names return SUCCESS;
    names in ``missing`` are not found.
    """

    def __init__(self, results=None, missing=()):
        self.results = dict(results or {})
        self.missing = set(missing)
        self.procedures = {}

    def lookup_procedure(self, name):
        if name in self.missing:
            return None
        if name not in self.procedures:
            procedure = MagicMock(name=name)
            procedure.run.side_effect = lambda config, name=name: self._run(name)
            self.procedures[name] = procedure
        return self.procedures[name]

    def _run(self, name):
        result = self.results.get(name) or pdb_result(PDBStatusType.SUCCESS)
        if isinstance(result, BaseException):
            raise result
        return result

    def ran(self, name):
        """Whether procedure ``name`` was looked up and run."""
        return name in self.procedures and self.procedures[name].run.called


def procedure_config(values):
    """Stand-in for a procedure config whose ``get_property(name)`` returns ``values[name]``."""
    config = MagicMock(name="config")
    config.get_property.side_effect = values.__getitem__
    return config
