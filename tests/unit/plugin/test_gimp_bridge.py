"""Unit tests for GimpBridge with the GIMP PDB mocked."""

from unittest.mock import MagicMock

import pytest

from tests import gi_stub
from tests.gi_stub import PDBStatusType
from tests.helpers import FakePDB, pdb_result
from thm_gimp_toolset.plugin.gimp_bridge import GimpBridge

FAILED = PDBStatusType.EXECUTION_ERROR
PNG_EXPORT = "file-png-export"
SELECT_BY_COLOR = "gimp-image-select-color"
SELECT_CONTIGUOUS = "gimp-image-select-contiguous-color"
SELECTION_LOAD = "gimp-selection-load"


@pytest.fixture
def pdb(monkeypatch):
    fake = FakePDB()
    monkeypatch.setattr(GimpBridge, "_get_pdb", staticmethod(lambda: fake))
    return fake


@pytest.fixture
def mask_layer(monkeypatch):
    """Make load_image_as_layer return a 20x20 mock layer."""
    layer = MagicMock(name="mask_layer")
    layer.get_width.return_value = 20
    layer.get_height.return_value = 20
    monkeypatch.setattr(
        GimpBridge, "load_image_as_layer", staticmethod(lambda image, path, name=None: layer)
    )
    return layer


# --- _validate_saved_image --------------------------------------------------


@pytest.mark.parametrize(
    "kind, valid", [("noise", True), ("uniform", False), ("transparent", False)]
)
def test_validate_saved_image(png_factory, kind, valid):
    assert GimpBridge._validate_saved_image(str(png_factory(kind))) is valid


def test_validate_saved_image_assumes_unreadable_files_are_valid(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not an image")

    assert GimpBridge._validate_saved_image(str(path)) is True


@pytest.mark.parametrize("kind", ["sparse_dot", "rgba_shape"])
def test_validate_saved_image_accepts_small_subjects(png_factory, kind):
    assert GimpBridge._validate_saved_image(str(png_factory(kind, size=(200, 200)))) is True


# --- save_layer_to_file -----------------------------------------------------


def test_save_layer_succeeds_when_export_leaves_a_valid_image(pdb, png_factory):
    path = png_factory("noise")  # stands in for what the export wrote

    assert GimpBridge.save_layer_to_file(MagicMock(), MagicMock(), str(path)) is True


def test_save_layer_fails_on_export_error_status(pdb, png_factory):
    pdb.results[PNG_EXPORT] = pdb_result(FAILED)

    assert GimpBridge.save_layer_to_file(MagicMock(), MagicMock(), str(png_factory("noise"))) is False


def test_save_layer_fails_without_export_procedure(pdb, png_factory):
    pdb.missing.add(PNG_EXPORT)

    assert GimpBridge.save_layer_to_file(MagicMock(), MagicMock(), str(png_factory("noise"))) is False


def test_save_layer_fails_when_export_raises(pdb, png_factory):
    pdb.results[PNG_EXPORT] = RuntimeError("export crashed")

    assert GimpBridge.save_layer_to_file(MagicMock(), MagicMock(), str(png_factory("noise"))) is False


# --- _get_file_load_procedure -----------------------------------------------


@pytest.mark.parametrize(
    "path, expected",
    [
        ("image.png", "file-png-load"),
        ("image.JPG", "file-jpeg-load"),
        ("image.jpeg", "file-jpeg-load"),
        ("image.tif", "file-tiff-load"),
        ("image.webp", "file-webp-load"),
        ("image.xyz", "file-png-load"),
        ("no_extension", "file-png-load"),
    ],
)
def test_file_load_procedure_by_extension(pdb, path, expected):
    assert GimpBridge._get_file_load_procedure(path) is pdb.lookup_procedure(expected)


# --- load_image_as_layer ----------------------------------------------------


def test_load_image_as_layer_requires_existing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        GimpBridge.load_image_as_layer(MagicMock(), str(tmp_path / "missing.png"))


def test_load_image_as_layer_requires_image(png_factory):
    with pytest.raises(ValueError):
        GimpBridge.load_image_as_layer(None, str(png_factory("noise")))


def test_load_image_as_layer_returns_none_when_loading_fails(monkeypatch, png_factory):
    def failing_load(image, file_path, layer_name=None):
        raise RuntimeError("load failed")

    monkeypatch.setattr(GimpBridge, "_load_image_as_layer_alternative", staticmethod(failing_load))

    assert GimpBridge.load_image_as_layer(MagicMock(), str(png_factory("noise"))) is None


# --- create_selection_from_mask ---------------------------------------------


def test_selection_requires_existing_mask(tmp_path):
    with pytest.raises(FileNotFoundError):
        GimpBridge.create_selection_from_mask(MagicMock(), str(tmp_path / "missing.png"))


def test_selection_uses_select_by_color_first(pdb, mask_layer, png_factory):
    assert GimpBridge.create_selection_from_mask(MagicMock(), str(png_factory("noise"))) is True
    assert pdb.ran(SELECT_BY_COLOR)
    assert not pdb.ran(SELECT_CONTIGUOUS)


def test_selection_falls_back_to_contiguous_select(pdb, mask_layer, png_factory):
    pdb.results[SELECT_BY_COLOR] = pdb_result(FAILED)

    assert GimpBridge.create_selection_from_mask(MagicMock(), str(png_factory("noise"))) is True
    assert pdb.ran(SELECT_CONTIGUOUS)


def test_selection_removes_mask_layer_in_one_undo_step(pdb, mask_layer, png_factory):
    image = MagicMock(name="image")

    GimpBridge.create_selection_from_mask(image, str(png_factory("noise")))

    image.remove_layer.assert_called_once_with(mask_layer)
    image.undo_group_start.assert_called_once()
    image.undo_group_end.assert_called_once()


def test_failed_selection_still_removes_mask_layer(pdb, mask_layer, png_factory):
    for name in (SELECT_BY_COLOR, SELECT_CONTIGUOUS, SELECTION_LOAD):
        pdb.results[name] = pdb_result(FAILED)
    image = MagicMock(name="image")

    with pytest.raises(RuntimeError):
        GimpBridge.create_selection_from_mask(image, str(png_factory("noise")))
    image.remove_layer.assert_called_once_with(mask_layer)
    image.undo_group_end.assert_called_once()


# --- open_image_in_new_display ----------------------------------------------


def test_open_image_in_new_display_shows_loaded_image(pdb, png_factory):
    loaded = MagicMock(name="loaded_image")
    pdb.results["file-png-load"] = pdb_result(PDBStatusType.SUCCESS, loaded)

    assert GimpBridge.open_image_in_new_display(str(png_factory("noise"))) is loaded
    gi_stub.Gimp.Display.new.assert_called_once_with(loaded)


def test_open_image_in_new_display_requires_existing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        GimpBridge.open_image_in_new_display(str(tmp_path / "missing.png"))


def test_open_image_in_new_display_raises_when_load_fails(pdb, png_factory):
    pdb.results["file-png-load"] = pdb_result(FAILED)

    with pytest.raises(RuntimeError):
        GimpBridge.open_image_in_new_display(str(png_factory("noise")))
