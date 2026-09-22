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


def test_interrupted_download_leaves_no_checkpoint(monkeypatch, tmp_path):
    checkpoint = tmp_path / "sam" / "mobile_sam.pt"

    def interrupted(url, filename, *args, **kwargs):
        Path(filename).write_bytes(b"partial")
        raise OSError("connection reset")

    monkeypatch.setattr(urllib.request, "urlretrieve", interrupted)

    with pytest.raises(OSError):
        _bare_model()._download_mobile_sam(checkpoint)
    assert not checkpoint.exists()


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
    monkeypatch.setattr(model, "_load_sam", lambda decoder="mobile-sam": predictor)
    monkeypatch.setattr(model, "_get_device", lambda: "cpu")

    mask = model.segment(Image.new("RGB", (64, 64)), "a dog")

    assert predictor.predict_kwargs.get("return_logits") is True
    assert np.issubdtype(mask.dtype, np.floating)
    assert 0.0 <= mask.min() and mask.max() <= 1.0


class _FakeBoxPredictor:
    """Box prompts: returns logits of +4 inside the box and -4 outside, so each box's mask is known."""

    def __init__(self):
        self.calls = []

    def set_image(self, image):
        self._shape = image.shape[:2]

    def predict(self, box=None, multimask_output=True, return_logits=False, **kwargs):
        self.calls.append({"box": box, "multimask_output": multimask_output, "return_logits": return_logits})
        logits = np.full(self._shape, -4.0)
        x0, y0, x1, y1 = (int(value) for value in box)
        logits[y0:y1, x0:x1] = 4.0
        return logits[None], np.array([0.9]), logits[None]


def test_segment_with_boxes_combines_one_mask_per_box(monkeypatch):
    model = _bare_model()
    predictor = _FakeBoxPredictor()
    monkeypatch.setattr(model, "_load_sam", lambda decoder="mobile-sam": predictor)

    mask = model.segment_with_boxes(Image.new("RGB", (40, 30)), [(0, 0, 10, 10), (20, 15, 40, 30)])

    assert mask.shape == (30, 40) and mask.dtype == np.float32
    assert mask[5, 5] > 0.9 and mask[20, 30] > 0.9
    assert mask[5, 30] < 0.1
    assert [call["multimask_output"] for call in predictor.calls] == [False, False]
    assert all(call["return_logits"] for call in predictor.calls)


def test_segment_with_boxes_needs_a_box():
    with pytest.raises(ValueError):
        _bare_model().segment_with_boxes(Image.new("RGB", (8, 8)), [])


def test_decoder_table_matches_the_parameter_choices():
    from thm_gimp_toolset.tools.text_prompt_tool import MASK_DECODERS

    assert tuple(clip_sam_model.DECODERS) == MASK_DECODERS


def test_segment_with_boxes_uses_the_requested_decoder(monkeypatch):
    model = _bare_model()
    requested = []

    def load_sam(decoder="mobile-sam"):
        requested.append(decoder)
        return _FakeBoxPredictor()

    monkeypatch.setattr(model, "_load_sam", load_sam)

    model.segment_with_boxes(Image.new("RGB", (20, 20)), [(0, 0, 10, 10)], decoder="hq-sam-tiny")

    assert requested == ["hq-sam-tiny"]


def test_unknown_decoder_is_rejected(tmp_path):
    model = _bare_model()
    model._sam_predictors = {}
    model.models_dir = tmp_path

    with pytest.raises(ValueError, match="sam-9000"):
        model._load_sam("sam-9000")


def test_missing_hq_sam_package_names_the_install_command(monkeypatch, tmp_path):
    import sys

    monkeypatch.setitem(sys.modules, "segment_anything_hq", None)
    model = _bare_model()
    model._sam_predictors = {}
    model.models_dir = tmp_path

    with pytest.raises(RuntimeError, match="pip install segment-anything-hq"):
        model._load_sam("hq-sam-tiny")
    assert not (tmp_path / "sam-hq").exists()


def test_decoder_checkpoint_is_downloaded_once_and_loaded(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    downloads, built = [], []

    def fake_download(url, path):
        downloads.append(url)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"weights")

    class FakeSam:
        def to(self, device):
            return self

        def eval(self):
            return self

    fake_package = SimpleNamespace(
        sam_model_registry={"vit_tiny": lambda checkpoint: built.append(checkpoint) or FakeSam()},
        SamPredictor=lambda sam: ("predictor", sam),
    )
    monkeypatch.setitem(sys.modules, "segment_anything_hq", fake_package)
    model = _bare_model()
    model._sam_predictors = {}
    model.models_dir = tmp_path
    monkeypatch.setattr(model, "_download_checkpoint", fake_download)
    monkeypatch.setattr(model, "_get_device", lambda: "cpu")

    first = model._load_sam("hq-sam-tiny")
    second = model._load_sam("hq-sam-tiny")

    assert first is second and first[0] == "predictor"
    assert downloads == [clip_sam_model.DECODERS["hq-sam-tiny"][3]]
    assert built == [str(tmp_path / "sam-hq" / "sam_hq_vit_tiny.pth")]
