"""Unit tests for the rembg model helpers, with a fake ``rembg`` module."""

import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from tests.helpers import format_pattern
from thm_gimp_toolset.tools import rembg_model
from thm_gimp_toolset.utils.translations import _


@pytest.fixture
def fake_rembg(monkeypatch, tmp_path):
    """
    Install fake ``rembg`` and ``onnxruntime`` modules; read ``.sessions``
    ((name, providers) per created session), ``.removes`` and
    ``.torch_loads``. Set ``.providers`` for what ONNX Runtime reports, and
    ``.gpu_error`` to make inference on a non-CPU session raise it.
    Sessions are uncached per test.
    """
    state = SimpleNamespace(
        sessions=[], removes=[], fail=None, providers=["CPUExecutionProvider"], gpu_error=None, torch_loads=0
    )

    def new_session(name, providers=None):
        if state.fail:
            raise state.fail
        state.sessions.append((name, providers))
        return f"session:{name}" + (":cpu" if providers else "")

    def remove(image, session=None, only_mask=False):
        state.removes.append({"session": session, "only_mask": only_mask})
        if state.gpu_error and not session.endswith(":cpu"):
            raise state.gpu_error
        return Image.new("RGB", image.size, (255, 255, 255))

    def load_torch():
        state.torch_loads += 1

    monkeypatch.setitem(sys.modules, "rembg", SimpleNamespace(new_session=new_session, remove=remove))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=lambda: state.providers))
    monkeypatch.setattr(rembg_model, "_load_torch_cuda_libraries", load_torch)
    monkeypatch.setattr(rembg_model, "_sessions", {})
    monkeypatch.setattr(rembg_model, "models_dir", lambda: tmp_path / "rembg")
    # setenv first, so monkeypatch restores whatever get_session sets.
    monkeypatch.setenv("U2NET_HOME", "")
    monkeypatch.delenv("U2NET_HOME")
    return state


@pytest.mark.parametrize(
    "method, expected",
    [("auto", "isnet-general-use"), ("isnet-general-use", "isnet-general-use"),
     ("birefnet-general", "birefnet-general"), ("u2net_human_seg", "u2net_human_seg")],
)
def test_resolve_method(method, expected):
    assert rembg_model.resolve_method(method) == expected


def test_resolve_method_rejects_unknown_names():
    with pytest.raises(ValueError, match="nonsense"):
        rembg_model.resolve_method("nonsense")


def test_session_is_created_once_with_weights_under_models(fake_rembg, tmp_path):
    first = rembg_model.get_session("u2net")
    second = rembg_model.get_session("u2net")

    assert first == second == "session:u2net"
    assert fake_rembg.sessions == [("u2net", None)]
    assert rembg_model.os.environ["U2NET_HOME"] == str(tmp_path / "rembg")


def test_explicit_u2net_home_is_kept(fake_rembg, monkeypatch, tmp_path):
    monkeypatch.setenv("U2NET_HOME", str(tmp_path / "mine"))

    rembg_model.get_session("u2net")

    assert rembg_model.os.environ["U2NET_HOME"] == str(tmp_path / "mine")


def test_load_failure_names_the_model(fake_rembg):
    fake_rembg.fail = OSError("bad onnx file")

    with pytest.raises(RuntimeError, match="u2net.*bad onnx file"):
        rembg_model.get_session("u2net")


def test_missing_rembg_raises_a_named_error(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "rembg", None)
    monkeypatch.setattr(rembg_model, "_sessions", {})
    monkeypatch.setattr(rembg_model, "models_dir", lambda: tmp_path)
    # setenv first, so monkeypatch restores whatever get_session sets.
    monkeypatch.setenv("U2NET_HOME", "")
    monkeypatch.delenv("U2NET_HOME")

    with pytest.raises(RuntimeError, match=format_pattern(_(
        "Background removal dependencies are not installed: {0}. "
        "It needs rembg plus onnxruntime (CPU) or onnxruntime-gpu."
    ))):
        rembg_model.get_session("u2net")


def test_broken_rembg_install_is_not_reported_as_missing(monkeypatch, tmp_path):
    package = tmp_path / "site" / "rembg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        'raise ImportError("DLL load failed while importing onnxruntime_pybind11_state")\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.delitem(sys.modules, "rembg", raising=False)
    monkeypatch.setattr(rembg_model, "_sessions", {})
    monkeypatch.setattr(rembg_model, "models_dir", lambda: tmp_path)
    monkeypatch.setenv("U2NET_HOME", str(tmp_path))

    with pytest.raises(RuntimeError, match=format_pattern(
        _("Background removal dependencies are installed but failed to load: {0}")
    ) + "DLL load failed"):
        rembg_model.get_session("u2net")


def test_predict_mask_asks_for_the_mask_only(fake_rembg):
    mask = rembg_model.predict_mask(Image.new("RGB", (8, 6)), "isnet-anime")

    assert fake_rembg.removes == [{"session": "session:isnet-anime", "only_mask": True}]
    assert mask.mode == "L"
    assert mask.size == (8, 6)


GPU_ERROR = RuntimeError(
    "[ONNXRuntimeError] : 9 : NOT_IMPLEMENTED : cuDNN is unavailable or disabled for CUDA Execution Provider: "
    "LoadLibrary failed for cudnn64_9.dll with error 3"
)


def test_gpu_failure_falls_back_to_the_cpu(fake_rembg):
    fake_rembg.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    fake_rembg.gpu_error = GPU_ERROR

    mask = rembg_model.predict_mask(Image.new("RGB", (8, 6)), "u2net")

    assert mask.size == (8, 6)
    assert fake_rembg.sessions == [("u2net", None), ("u2net", ["CPUExecutionProvider"])]
    assert [call["session"] for call in fake_rembg.removes] == ["session:u2net", "session:u2net:cpu"]


def test_other_inference_errors_are_not_retried(fake_rembg):
    fake_rembg.gpu_error = ValueError("image has no pixels")

    with pytest.raises(ValueError, match="no pixels"):
        rembg_model.predict_mask(Image.new("RGB", (8, 6)), "u2net")
    assert len(fake_rembg.removes) == 1


@pytest.mark.parametrize(
    "providers, loads",
    [(["CUDAExecutionProvider", "CPUExecutionProvider"], 1), (["CPUExecutionProvider"], 0)],
    ids=["cuda", "cpu-only"],
)
def test_torch_cuda_libraries_are_loaded_only_for_cuda(fake_rembg, providers, loads):
    fake_rembg.providers = providers

    rembg_model.get_session("u2net")

    assert fake_rembg.torch_loads == loads


def test_cpu_only_session_skips_the_torch_load(fake_rembg):
    fake_rembg.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    assert rembg_model.get_session("u2net", cpu_only=True) == "session:u2net:cpu"
    assert fake_rembg.torch_loads == 0
