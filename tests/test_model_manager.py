"""
Tests for model manager module.
"""

import pytest
from pathlib import Path
import tempfile
import shutil

from thm_gimp_toolset.tools.model_manager import ModelManager


def test_model_manager_initialization():
    """Test model manager initialization."""
    manager = ModelManager()
    assert manager.models_dir.exists()


def test_model_manager_custom_dir():
    """Test model manager with custom directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ModelManager(models_dir=tmpdir)
        assert manager.models_dir == Path(tmpdir)


def test_list_available_models():
    """Test listing available models."""
    manager = ModelManager()
    models = manager.list_available_models()
    assert isinstance(models, list)
    assert "clip-sam" in models
    assert "owl-vit" in models
    assert "seem" in models


def test_get_model():
    """Test getting a model instance."""
    manager = ModelManager()
    model = manager.get_model("clip-sam")
    assert model is not None
    assert model.name == "clip-sam"


def test_get_model_unsupported():
    """Test getting an unsupported model raises error."""
    manager = ModelManager()
    with pytest.raises(ValueError):
        manager.get_model("unsupported-model")

