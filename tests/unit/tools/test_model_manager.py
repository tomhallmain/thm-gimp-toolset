"""Unit tests for ModelManager and PlaceholderModel."""

from pathlib import Path

import pytest
from PIL import Image

from thm_gimp_toolset.tools.model_manager import ModelManager, PlaceholderModel
from thm_gimp_toolset.tools.models import clip_sam_model


@pytest.fixture
def manager(tmp_path):
    return ModelManager(models_dir=tmp_path / "models")


def test_creates_models_dir(tmp_path):
    models_dir = tmp_path / "models"
    ModelManager(models_dir=models_dir)
    assert models_dir.is_dir()


def test_custom_dir_is_used(tmp_path):
    manager = ModelManager(models_dir=str(tmp_path))
    assert manager.models_dir == Path(tmp_path)


def test_get_model_path_joins_name(manager):
    assert manager.get_model_path("seem") == manager.models_dir / "seem"


def test_list_available_models(manager):
    models = manager.list_available_models()
    assert isinstance(models, list)
    assert {"clip-sam", "owl-vit", "seem"} <= set(models)


@pytest.mark.parametrize("name", ["unsupported-model", "", None])
def test_get_model_rejects_invalid_names(manager, name):
    with pytest.raises(ValueError):
        manager.get_model(name)


@pytest.mark.parametrize("name", ["owl-vit", "seem"])
def test_unimplemented_models_return_cached_placeholder(manager, name):
    model = manager.get_model(name)
    assert isinstance(model, PlaceholderModel)
    assert manager.get_model(name) is model


def test_placeholder_segment_selects_centre_only():
    mask = PlaceholderModel("seem").segment(Image.new("RGB", (100, 50)), "anything")

    assert mask.shape == (50, 100)
    assert mask.dtype.name == "uint8"
    assert mask[25, 50] == 255
    assert mask[0, 0] == 0
    assert mask[-1, -1] == 0


@pytest.mark.xfail(
    reason="a clip-sam load failure is replaced by PlaceholderModel instead of raising, "
    "so text-select silently selects a centred rectangle"
)
@pytest.mark.parametrize("error", [ImportError, RuntimeError])
def test_clip_sam_load_failure_raises(manager, monkeypatch, error):
    def failing_model(*args, **kwargs):
        raise error("load failed")

    monkeypatch.setattr(clip_sam_model, "CLIPSAMModel", failing_model)

    with pytest.raises((ImportError, RuntimeError)):
        manager.get_model("clip-sam")
