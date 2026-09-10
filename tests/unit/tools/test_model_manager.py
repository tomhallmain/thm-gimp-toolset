"""Unit tests for ModelManager."""

from pathlib import Path

import pytest

from thm_gimp_toolset.tools.model_manager import ModelManager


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


def test_list_available_models(manager):
    models = manager.list_available_models()
    assert isinstance(models, list)
    assert {"clip-sam", "owl-vit", "seem"} <= set(models)


def test_get_model_unsupported(manager):
    with pytest.raises(ValueError):
        manager.get_model("unsupported-model")
