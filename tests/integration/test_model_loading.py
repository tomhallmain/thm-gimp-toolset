"""ModelManager loading the real CLIP + MobileSAM model class."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("open_clip")
pytest.importorskip("mobile_sam")

from thm_gimp_toolset.tools.model_manager import ModelManager  # noqa: E402
from thm_gimp_toolset.tools.models.clip_sam_model import CLIPSAMModel  # noqa: E402


def test_get_clip_sam_returns_real_model(tmp_path):
    # Weights load lazily on first segment(), so this downloads nothing.
    model = ModelManager(models_dir=tmp_path).get_model("clip-sam")
    assert isinstance(model, CLIPSAMModel)
