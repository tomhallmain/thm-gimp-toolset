"""
Opt-in (THM_RUN_MODEL_TESTS=1): text-select through the worker subprocess with
the real CLIP + MobileSAM models. Checks the protocol and mask shape, not what
gets selected.
"""

from PIL import Image

from tests.helpers import load_image
from thm_gimp_toolset.plugin.worker_interface import WorkerInterface


def test_text_select_produces_mask_of_input_size(model_opt_in, child_python, tmp_path):
    source = tmp_path / "red_square.png"
    image = Image.new("RGB", (128, 128), "white")
    image.paste((255, 0, 0), (40, 40, 88, 88))
    image.save(source)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    outputs = WorkerInterface.run_tool_in_subprocess(
        "text_select", str(source), {"text-prompt": "a red square"}, str(output_dir)
    )

    mask = load_image(outputs["mask"])
    assert mask.mode == "L"
    assert mask.size == (128, 128)


def test_text_select_finds_the_described_object(model_opt_in, child_python, tmp_path):
    """A loose quality check: most of the red square is selected, and little of the white background."""
    import numpy as np

    source = tmp_path / "red_square.png"
    image = Image.new("RGB", (128, 128), "white")
    image.paste((255, 0, 0), (40, 40, 88, 88))
    image.save(source)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    outputs = WorkerInterface.run_tool_in_subprocess(
        "text_select", str(source), {"text-prompt": "a red square"}, str(output_dir)
    )

    assert "mask" in outputs, "nothing was selected"
    selected = np.asarray(load_image(outputs["mask"])) > 127
    square = np.zeros_like(selected)
    square[40:88, 40:88] = True
    assert selected[square].mean() > 0.5
    assert selected[~square].mean() < 0.25


def test_owlv2_boxes_find_the_described_object(owlv2_opt_in, child_python, tmp_path):
    """owlv2-boxes: the same loose quality check as for clip-points."""
    import numpy as np

    source = tmp_path / "red_square.png"
    image = Image.new("RGB", (128, 128), "white")
    image.paste((255, 0, 0), (40, 40, 88, 88))
    image.save(source)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    outputs = WorkerInterface.run_tool_in_subprocess(
        "text_select", str(source), {"text-prompt": "a red square", "prompt-mode": "owlv2-boxes"},
        str(output_dir), timeout=900,
    )

    assert "mask" in outputs, "OWLv2 found no box"
    assert 0.0 < outputs["confidence"] <= 1.0
    selected = np.asarray(load_image(outputs["mask"])) > 127
    square = np.zeros_like(selected)
    square[40:88, 40:88] = True
    assert selected[square].mean() > 0.5
    assert selected[~square].mean() < 0.25


def test_hq_sam_tiny_finds_the_described_object(hq_sam_opt_in, child_python, tmp_path):
    """mask-decoder=hq-sam-tiny: the same loose quality check as for MobileSAM."""
    import numpy as np

    source = tmp_path / "red_square.png"
    image = Image.new("RGB", (128, 128), "white")
    image.paste((255, 0, 0), (40, 40, 88, 88))
    image.save(source)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    outputs = WorkerInterface.run_tool_in_subprocess(
        "text_select", str(source), {"text-prompt": "a red square", "mask-decoder": "hq-sam-tiny"},
        str(output_dir), timeout=900,
    )

    assert "mask" in outputs, "nothing was selected"
    selected = np.asarray(load_image(outputs["mask"])) > 127
    square = np.zeros_like(selected)
    square[40:88, 40:88] = True
    assert selected[square].mean() > 0.5
    assert selected[~square].mean() < 0.25
