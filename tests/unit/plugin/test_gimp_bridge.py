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


# --- save_drawable_only / placement --------------------------------------------


def _layer(width=40, height=30):
    layer = MagicMock(name="layer")
    layer.get_width.return_value, layer.get_height.return_value = width, height
    return layer


def test_save_drawable_only_exports_a_temporary_image_holding_just_the_layer(monkeypatch):
    exported = []
    monkeypatch.setattr(GimpBridge, "save_layer_to_file",
                        staticmethod(lambda image, drawable, path: exported.append((image, drawable, path)) or True))
    image, layer = MagicMock(name="image"), _layer()

    assert GimpBridge.save_drawable_only(image, layer, "out.png") is True

    gi_stub.Gimp.Image.new.assert_called_once_with(40, 30, image.get_base_type.return_value)
    temp_image = gi_stub.Gimp.Image.new.return_value
    copy = gi_stub.Gimp.Layer.new_from_drawable.return_value
    gi_stub.Gimp.Layer.new_from_drawable.assert_called_once_with(layer, temp_image)
    temp_image.insert_layer.assert_called_once_with(copy, None, 0)
    copy.set_offsets.assert_called_once_with(0, 0)
    copy.set_visible.assert_called_once_with(True)
    copy.set_opacity.assert_called_once_with(100.0)
    assert exported == [(temp_image, copy, "out.png")]
    temp_image.delete.assert_called_once()


def test_save_drawable_only_cleans_up_when_the_copy_fails():
    gi_stub.Gimp.Layer.new_from_drawable.side_effect = RuntimeError("no copy")

    assert GimpBridge.save_drawable_only(MagicMock(), _layer(), "out.png") is False
    gi_stub.Gimp.Image.new.return_value.delete.assert_called_once()


@pytest.mark.parametrize("offsets", [(True, 5, 7), (5, 7)], ids=["with-status", "plain"])
def test_drawable_offsets(offsets):
    layer = MagicMock()
    layer.get_offsets.return_value = offsets

    assert GimpBridge.drawable_offsets(layer) == (5, 7)


@pytest.mark.parametrize("offsets", [(12, 34), None])
def test_load_image_as_layer_places_the_layer(monkeypatch, png_factory, offsets):
    new_layer = MagicMock(name="new_layer")
    monkeypatch.setattr(GimpBridge, "_load_image_as_layer_alternative", staticmethod(lambda *args: new_layer))

    assert GimpBridge.load_image_as_layer(MagicMock(), str(png_factory("noise")), "L", offsets=offsets) is new_layer
    if offsets:
        new_layer.set_offsets.assert_called_once_with(12, 34)
    else:
        new_layer.set_offsets.assert_not_called()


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
