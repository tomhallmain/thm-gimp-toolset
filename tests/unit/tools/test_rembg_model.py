"""Unit tests for the rembg model helpers, with a fake ``rembg`` module."""

import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from thm_gimp_toolset.tools import rembg_model


@pytest.fixture
def fake_rembg(monkeypatch, tmp_path):
    """Install a fake ``rembg``; read ``.sessions`` and ``.removes``. Sessions are uncached per test."""
    state = SimpleNamespace(sessions=[], removes=[], fail=None)

    def new_session(name):
        if state.fail:
            raise state.fail
        state.sessions.append(name)
        return f"session:{name}"

    def remove(image, session=None, only_mask=False):
        state.removes.append({"session": session, "only_mask": only_mask})
        return Image.new("RGB", image.size, (255, 255, 255))

    monkeypatch.setitem(sys.modules, "rembg", SimpleNamespace(new_session=new_session, remove=remove))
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
    assert fake_rembg.sessions == ["u2net"]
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

    with pytest.raises(RuntimeError, match="onnxruntime"):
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

    with pytest.raises(RuntimeError, match="installed but failed to load.*DLL load failed"):
        rembg_model.get_session("u2net")


def test_predict_mask_asks_for_the_mask_only(fake_rembg):
    mask = rembg_model.predict_mask(Image.new("RGB", (8, 6)), "isnet-anime")

    assert fake_rembg.removes == [{"session": "session:isnet-anime", "only_mask": True}]
    assert mask.mode == "L"
    assert mask.size == (8, 6)
