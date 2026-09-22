"""Unit tests for ModelManager."""

from pathlib import Path

import pytest

from thm_gimp_toolset.tools.model_manager import ModelManager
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
    assert manager.get_model_path("owlv2") == manager.models_dir / "owlv2"


def test_list_available_models(manager):
    models = manager.list_available_models()
    assert isinstance(models, list)
    assert models == ["clip-sam", "owlv2"]


@pytest.mark.parametrize("name", ["unsupported-model", "seem", "", None])
def test_get_model_rejects_invalid_names(manager, name):
    with pytest.raises(ValueError):
        manager.get_model(name)


def test_owlv2_is_a_cached_detector_that_downloads_nothing_yet(manager, tmp_path):
    from thm_gimp_toolset.tools.models.owlv2_detector import OWLv2Detector

    detector = manager.get_model("owlv2")

    assert isinstance(detector, OWLv2Detector)
    assert manager.get_model("owlv2") is detector
    assert detector.cache_dir == manager.models_dir / "owlv2"
    assert not detector.cache_dir.exists()


@pytest.mark.parametrize("error", [ImportError, RuntimeError])
def test_clip_sam_load_failure_raises(manager, monkeypatch, error):
    def failing_model(*args, **kwargs):
        raise error("load failed")

    monkeypatch.setattr(clip_sam_model, "CLIPSAMModel", failing_model)

    with pytest.raises((ImportError, RuntimeError)):
        manager.get_model("clip-sam")
