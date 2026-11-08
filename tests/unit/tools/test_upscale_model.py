"""Unit tests for the Real-ESRGAN upscaler helpers, with no torch, spandrel or weights."""

import sys
import urllib.request

import numpy as np
import pytest

from tests.helpers import format_pattern, nearest_upscale_run
from thm_gimp_toolset.tools import upscale_model
from thm_gimp_toolset.tools.upscale_model import Upscaler
from thm_gimp_toolset.utils.translations import _


@pytest.mark.parametrize(
    "choice, scale, expected",
    [
        ("auto", 1.5, "realesrgan-x2plus"),
        ("auto", 2.0, "realesrgan-x2plus"),
        ("auto", 2.5, "realesrgan-x4plus"),
        ("auto", 4.0, "realesrgan-x4plus"),
        ("esrgan", 3.0, "realesrgan-x4plus"),
        ("realesr-general-x4v3", 1.5, "realesr-general-x4v3"),
        ("bicubic", 4.0, None),
    ],
)
def test_resolve_model(choice, scale, expected):
    assert upscale_model.resolve_model(choice, scale) == expected


def test_resolve_model_rejects_unknown_names():
    with pytest.raises(ValueError, match="nonsense"):
        upscale_model.resolve_model("nonsense", 2.0)


def test_every_choice_resolves():
    for choice in upscale_model.MODEL_CHOICES:
        upscale_model.resolve_model(choice, 2.0)


@pytest.mark.parametrize("tile", [7, 16, 64, 1000])
@pytest.mark.parametrize("scale", [2, 4])
def test_tiled_output_matches_untiled(tile, scale):
    array = np.random.default_rng(0).random((37, 50, 3), dtype=np.float32)
    run = nearest_upscale_run(scale)

    tiled = upscale_model.upscale_tiled(run, array, scale, tile, overlap=4)

    np.testing.assert_array_equal(tiled, run(array))


def test_tiles_get_overlap_context():
    shapes = []
    run = nearest_upscale_run(2)

    def recording_run(tile):
        shapes.append(tile.shape[:2])
        return run(tile)

    upscale_model.upscale_tiled(recording_run, np.zeros((20, 20, 3), np.float32), 2, 10, overlap=3)

    assert shapes == [(13, 13), (13, 13), (13, 13), (13, 13)]


def test_pad_to_multiple_edge_pads_and_reports_original_size():
    array = np.arange(15, dtype=np.float32).reshape(3, 5, 1)

    padded, height, width = upscale_model._pad_to_multiple(array, 4)

    assert padded.shape == (4, 8, 1)
    assert (height, width) == (3, 5)
    np.testing.assert_array_equal(padded[:3, :5], array)
    np.testing.assert_array_equal(padded[3, :5], array[2])


def _oom_below(max_tile, scale=2):
    """A run that raises CUDA out-of-memory for tiles larger than ``max_tile``, recording sizes."""
    sizes = []
    run = nearest_upscale_run(scale)

    def oom_run(tile):
        sizes.append(max(tile.shape[:2]))
        if max(tile.shape[:2]) > max_tile:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return run(tile)

    return oom_run, sizes


def test_gpu_out_of_memory_retries_with_smaller_tiles(monkeypatch):
    monkeypatch.setattr(upscale_model, "_empty_cuda_cache", lambda: None)
    run, sizes = _oom_below(200)
    array = np.zeros((300, 300, 3), np.float32)

    result = upscale_model.upscale(Upscaler(2, run, on_gpu=True), array, tile=512)

    assert result.shape == (600, 600, 3)
    assert max(sizes) > 200
    assert sizes[-1] <= 200


def test_out_of_memory_gives_up_at_the_minimum_tile(monkeypatch):
    monkeypatch.setattr(upscale_model, "_empty_cuda_cache", lambda: None)
    run, _sizes = _oom_below(1)

    with pytest.raises(RuntimeError, match="out of memory"):
        upscale_model.upscale(Upscaler(2, run, on_gpu=True), np.zeros((300, 300, 3), np.float32))


def test_cpu_errors_are_not_retried():
    run, sizes = _oom_below(1)

    with pytest.raises(RuntimeError):
        upscale_model.upscale(Upscaler(2, run, on_gpu=False), np.zeros((100, 100, 3), np.float32))
    assert len(sizes) == 1


def test_weights_are_downloaded_via_a_part_file(monkeypatch, tmp_path):
    seen = []

    def fake_retrieve(url, path):
        seen.append((url, path))
        path.write_bytes(b"weights")

    monkeypatch.setattr(urllib.request, "urlretrieve", fake_retrieve)

    path = upscale_model.weights_path("realesrgan-x2plus", tmp_path)

    assert path == tmp_path / "RealESRGAN_x2plus.pth"
    assert path.read_bytes() == b"weights"
    ((url, written),) = seen
    assert url == upscale_model.MODEL_FILES["realesrgan-x2plus"][1]
    assert written.name == "RealESRGAN_x2plus.pth.part"
    assert list(tmp_path.iterdir()) == [path]


def test_failed_download_leaves_no_file(monkeypatch, tmp_path):
    def failing_retrieve(url, path):
        path.write_bytes(b"partial")
        raise OSError("connection reset")

    monkeypatch.setattr(urllib.request, "urlretrieve", failing_retrieve)

    with pytest.raises(OSError):
        upscale_model.weights_path("realesrgan-x4plus", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_existing_weights_are_not_downloaded(monkeypatch, tmp_path):
    (tmp_path / "RealESRGAN_x4plus.pth").write_bytes(b"weights")
    monkeypatch.setattr(urllib.request, "urlretrieve", pytest.fail)

    assert upscale_model.weights_path("realesrgan-x4plus", tmp_path).exists()


def test_missing_dependencies_raise_a_named_error(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "spandrel", None)
    monkeypatch.setattr(upscale_model, "_loaded", {})

    with pytest.raises(RuntimeError, match=format_pattern(_("Upscaling dependencies are not installed: {0}"))):
        upscale_model.load("realesrgan-x2plus", tmp_path)
