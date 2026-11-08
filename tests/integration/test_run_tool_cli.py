"""
scripts/run_tool.py as a real subprocess: the launcher's path and worker-mode
setup, the real worker functions, and stdout carrying only JSON lines.
The randomize-filters tests launch gimp-console and are opt-in
(THM_RUN_GIMP_TESTS=1).
"""

import json
import subprocess
import sys
from pathlib import Path

from tests.helpers import load_image
from thm_gimp_toolset.utils.translations import _

RUN_TOOL = Path(__file__).resolve().parents[2] / "scripts" / "run_tool.py"


def _run_cli(*args, timeout=120, cwd=None):
    """Run the CLI; return (exit code, parsed stdout lines, stderr)."""
    completed = subprocess.run(
        [sys.executable, str(RUN_TOOL), *map(str, args)],
        capture_output=True, text=True, timeout=timeout, cwd=cwd,
    )
    lines = [json.loads(line) for line in completed.stdout.splitlines()]
    return completed.returncode, lines, completed.stderr


def test_super_resolution_writes_named_output(png_factory, tmp_path):
    source = png_factory("noise", size=(50, 40), name="photo.png")
    out = tmp_path / "out"

    code, lines, stderr = _run_cli("super-resolution", source, "--output-dir", out,
                                   "--param", "scale-factor=3", "--param", "model=bicubic")

    assert code == 0, stderr
    (line,) = lines
    assert line["input"] == str(source)
    assert Path(line["outputs"]["image"]) == (out / "photo.super-resolution.png").resolve()
    assert load_image(out / "photo.super-resolution.png").size == (150, 120)


def test_output_path_is_absolute_and_exists_for_a_relative_output_dir(png_factory, tmp_path):
    source = png_factory("noise", size=(20, 10), name="rel.png")
    work = tmp_path / "work"
    work.mkdir()

    code, lines, stderr = _run_cli(
        "super-resolution", source, "--output-dir", "out", "--param", "model=bicubic", cwd=work
    )

    assert code == 0, stderr
    output = Path(lines[0]["outputs"]["image"])
    assert output.is_absolute()
    assert output == (work / "out" / "rel.super-resolution.png").resolve()
    assert output.is_file()


def test_super_resolution_real_model_via_cli(upscale_opt_in, png_factory, tmp_path):
    source = png_factory("noise", size=(40, 30), name="small.png")

    code, lines, stderr = _run_cli("super-resolution", source, "--output-dir", tmp_path / "out", timeout=600)

    assert code == 0, stderr
    output = Path(lines[0]["outputs"]["image"])
    assert output.is_absolute() and output.is_file()
    assert load_image(output).size == (80, 60)


def test_text_select_real_model_via_cli(model_opt_in, tmp_path):
    from PIL import Image

    source = tmp_path / "square.png"
    image = Image.new("RGB", (128, 128), "white")
    image.paste((255, 0, 0), (40, 40, 88, 88))
    image.save(source)

    code, lines, stderr = _run_cli(
        "text-select", source, "--output-dir", tmp_path / "out", "--param", "text-prompt=a red square", timeout=600
    )

    assert code == 0, stderr
    outputs = lines[0]["outputs"]
    assert isinstance(outputs["confidence"], float)
    mask = Path(outputs["mask"])
    assert mask.is_absolute() and mask.is_file()
    assert load_image(mask).size == (128, 128)


def test_background_remove_writes_rgba(rembg_opt_in, subject_png, tmp_path):
    code, lines, stderr = _run_cli("remove-background", subject_png, "--output-dir", tmp_path / "out")

    assert code == 0, stderr
    image = load_image(lines[0]["outputs"]["image"])
    assert image.mode == "RGBA"
    assert image.size == (200, 160)


def test_unknown_removal_method_is_a_usage_error(png_factory, tmp_path):
    code, lines, stderr = _run_cli(
        "remove-background", png_factory("noise"), "--output-dir", tmp_path, "--param", "method=magic"
    )

    assert code == 2
    assert lines == []
    assert "method" in stderr


def test_unknown_model_is_a_usage_error(png_factory, tmp_path):
    code, lines, stderr = _run_cli(
        "super-resolution", png_factory("noise"), "--output-dir", tmp_path, "--param", "model=esrgan"
    )

    assert code == 2
    assert lines == []
    assert "model" in stderr


def test_failed_input_does_not_stop_the_others(png_factory, tmp_path):
    good = png_factory("noise", name="good.png")
    missing = tmp_path / "missing.png"

    code, lines, stderr = _run_cli(
        "super-resolution", missing, good, "--output-dir", tmp_path / "out", "--param", "model=bicubic"
    )

    assert code == 1
    assert [line["input"] for line in lines] == [str(missing), str(good)]
    assert "error" in lines[0]
    assert Path(lines[1]["outputs"]["image"]).is_file()


def test_bad_parameter_is_a_usage_error(png_factory, tmp_path):
    source = png_factory("noise")

    code, lines, stderr = _run_cli("super-resolution", source, "--output-dir", tmp_path, "--param", "scale-factor=9")

    assert code == 2
    assert lines == []
    assert "scale-factor" in stderr


# --- randomize-filters: launches gimp-console (opt-in) -----------------------------


def test_randomize_filters_is_reproducible_by_seed(gimp_console, png_factory, tmp_path):
    source = png_factory("noise", size=(200, 150), name="pic.png")
    runs = []
    for name in ("first", "second"):
        code, lines, stderr = _run_cli(
            "randomize-filters", source, "--output-dir", tmp_path / name,
            "--param", "seed=42", "--gimp", gimp_console, "--timeout", 300, timeout=360,
        )
        assert code == 0, (lines, stderr)
        runs.append(lines[0])

    assert runs[0]["seed"] == runs[1]["seed"] == 42
    assert 1 <= len(runs[0]["applied"]) <= 4
    assert runs[0]["applied"] == runs[1]["applied"]
    first, second = (load_image(run["outputs"]["image"]) for run in runs)
    assert first.size == (200, 150)
    assert first.tobytes() == second.tobytes()


def test_randomize_filters_batch_reports_each_input(gimp_console, png_factory, tmp_path):
    good = png_factory("noise", size=(120, 90), name="good.png")
    missing = tmp_path / "missing.png"

    code, lines, stderr = _run_cli(
        "randomize-filters", good, missing, "--output-dir", tmp_path / "out",
        "--gimp", gimp_console, "--timeout", 300, timeout=360,
    )

    assert code == 1, (lines, stderr)
    assert "seed" in lines[0], lines[0]
    assert lines[0]["seed"] > 0
    assert Path(lines[0]["outputs"]["image"]).name == "good.randomize-filters.png"
    assert _("input not found: {0}").format(missing) in lines[1]["error"]
