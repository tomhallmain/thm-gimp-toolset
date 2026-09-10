"""Unit tests for the parts of CLIPSAMModel that run without model weights."""

import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from thm_gimp_toolset.tools.models import clip_sam_model
from thm_gimp_toolset.tools.models.clip_sam_model import CLIPSAMModel


def _bare_model():
    """Instance built without __init__, which requires the ML packages."""
    return CLIPSAMModel.__new__(CLIPSAMModel)


def test_init_requires_model_dependencies(monkeypatch, tmp_path):
    monkeypatch.setattr(clip_sam_model, "MODELS_AVAILABLE", False)
    with pytest.raises(ImportError):
        CLIPSAMModel(models_dir=tmp_path)


@pytest.mark.xfail(
    reason="an interrupted MobileSAM download leaves a partial checkpoint at the final "
    "path, and an existing checkpoint is never re-downloaded"
)
def test_interrupted_download_leaves_no_checkpoint(monkeypatch, tmp_path):
    checkpoint = tmp_path / "sam" / "mobile_sam.pt"

    def interrupted(url, filename, *args, **kwargs):
        Path(filename).write_bytes(b"partial")
        raise OSError("connection reset")

    monkeypatch.setattr(urllib.request, "urlretrieve", interrupted)

    with pytest.raises(OSError):
        _bare_model()._download_mobile_sam(checkpoint)
    assert not checkpoint.exists()


@pytest.mark.xfail(
    reason="the MobileSAM download prints progress on stdout, which the worker reserves "
    "for its JSON result"
)
def test_download_writes_nothing_to_stdout(monkeypatch, tmp_path, capsys):
    def complete(url, filename, *args, **kwargs):
        Path(filename).write_bytes(b"weights")
        return str(filename), None

    monkeypatch.setattr(urllib.request, "urlretrieve", complete)

    _bare_model()._download_mobile_sam(tmp_path / "sam" / "mobile_sam.pt")

    assert capsys.readouterr().out == ""


class _FakeClip:
    def __init__(self, torch):
        self._torch = torch
        self._generator = torch.Generator().manual_seed(0)

    def encode_text(self, tokens):
        return self._torch.ones(tokens.shape[0], 4)

    def encode_image(self, tensor):
        return self._torch.rand(tensor.shape[0], 4, generator=self._generator)


class _FakePredictor:
    """Returns logits when asked to, otherwise SAM's default boolean masks."""

    def __init__(self):
        self.predict_kwargs = None

    def set_image(self, image):
        self._shape = image.shape[:2]

    def predict(self, **kwargs):
        self.predict_kwargs = kwargs
        height, width = self._shape
        logits = np.stack([np.linspace(-4.0, 4.0, height * width).reshape(height, width)] * 3)
        masks = logits if kwargs.get("return_logits") else logits > 0.0
        return masks, np.array([0.2, 0.9, 0.5]), logits


@pytest.mark.xfail(
    reason="SAM is asked for boolean masks, so the confidence threshold applied later "
    "has no probabilities to act on"
)
def test_segment_returns_probability_map(monkeypatch):
    torch = pytest.importorskip("torch")
    model = _bare_model()
    predictor = _FakePredictor()
    clip = (
        _FakeClip(torch),
        lambda image: torch.zeros(3, 8, 8),
        lambda texts: torch.zeros(len(texts), 4, dtype=torch.long),
    )
    monkeypatch.setattr(model, "_load_clip", lambda: clip)
    monkeypatch.setattr(model, "_load_sam", lambda: predictor)
    monkeypatch.setattr(model, "_get_device", lambda: "cpu")

    mask = model.segment(Image.new("RGB", (64, 64)), "a dog")

    assert predictor.predict_kwargs.get("return_logits") is True
    assert np.issubdtype(mask.dtype, np.floating)
    assert 0.0 <= mask.min() and mask.max() <= 1.0
