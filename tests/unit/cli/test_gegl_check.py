"""Unit tests for the headless GEGL API check: the probe script (against the gi stub) and its verdicts."""

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests import gi_stub
from tests.helpers import fake_layer
from thm_gimp_toolset.cli import gegl_check
from thm_gimp_toolset.cli.run_tool import parse_result_lines
from thm_gimp_toolset.tools.gegl_randomizer import CATALOGUE
from thm_gimp_toolset.utils.translations import _

OPERATIONS = [spec.operation for spec in CATALOGUE]
PROBES = {"version", "catalogue", "append", "randomize", "indexed", *(f"apply:{op}" for op in OPERATIONS)}
RANDOMIZED_NAME = _("Randomized (seed {0})").format(gegl_check.RANDOMIZE_SEED)


@pytest.fixture
def gimp_image(gegl):
    """The image ``Gimp.file_load`` returns: one 64x48 layer that lists two filters. Exports succeed."""
    image = gi_stub.Gimp.file_load.return_value
    layer = fake_layer(64, 48)
    layer.get_filters.return_value = ["filter", "filter"]
    image.get_layers.return_value = [layer]
    gi_stub.Gimp.file_save.return_value = True
    gi_stub.Gimp.Image.new.return_value.get_base_type.return_value = gi_stub.Gimp.ImageBaseType.INDEXED
    return image


def _run_probes(tmp_path, monkeypatch):
    """Execute the generated probe script against the gi stub; return ``{probe: result}``."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    source = gegl_check.build_probe_batch(tmp_path / "in.png", tmp_path / "out")
    exec(compile(source, "<probes>", "exec"), {"__name__": "__probes__"})
    return parse_result_lines(stdout.getvalue(), key="probe")


def _properties(drawable_filter):
    return {call.args[0]: call.args[1] for call in drawable_filter.get_config().set_property.call_args_list}


# --- the probe script ----------------------------------------------------------


def test_every_probe_reports(tmp_path, monkeypatch, gegl, gimp_image):
    results = _run_probes(tmp_path, monkeypatch)

    assert set(results) == PROBES
    assert not [name for name, result in results.items() if "error" in result]
    assert results["version"] == {"version": "3.2.6"}
    assert all(entry["available"] and not entry["missing_properties"]
               for entry in results["catalogue"]["operations"].values())
    assert results["append"]["filters"] == results["append"]["expected"] == 2
    assert results["randomize"]["seed"] == gegl_check.RANDOMIZE_SEED
    assert results["indexed"]["rejected"] == _(
        "Indexed images are not supported. Convert the image to RGB or grayscale first (Image > Mode)."
    )
    output = Path(results["apply:gegl:sepia"]["output"])
    assert output == (tmp_path / "out" / "gegl_sepia.png").resolve()


def test_each_operation_is_applied_alone_at_the_top_of_its_ranges(tmp_path, monkeypatch, gegl, gimp_image):
    _run_probes(tmp_path, monkeypatch)

    first_filter = {}
    for drawable_filter in gegl.filters:
        first_filter.setdefault(drawable_filter.operation, drawable_filter)
    assert set(first_filter) == set(OPERATIONS)
    for spec in CATALOGUE:
        properties = _properties(first_filter[spec.operation])
        for param in spec.params:
            if param.kind in (int, float) and not param.relative:
                expected = int(round(param.high)) if param.kind is int else param.high
                assert properties[param.name] == pytest.approx(max(expected, param.minimum or expected))
            elif param.kind is bool:
                assert properties[param.name] is True


def test_a_failing_probe_does_not_stop_the_others(tmp_path, monkeypatch, gegl, gimp_image):
    gi_stub.Gimp.Image.new.side_effect = RuntimeError("no indexed images here")

    results = _run_probes(tmp_path, monkeypatch)

    assert "no indexed images here" in results["indexed"]["error"]
    assert "traceback" in results["indexed"]
    assert set(results) == PROBES


def test_missing_operation_is_reported_and_not_applied(tmp_path, monkeypatch, gegl, gimp_image):
    gegl.available.discard("gegl:sepia")

    results = _run_probes(tmp_path, monkeypatch)

    assert "apply:gegl:sepia" not in results
    assert results["catalogue"]["operations"]["gegl:sepia"] == {"available": False, "similar": []}
    found = gegl_check.problems(results)
    assert _("catalogue: {0} is not available").format("gegl:sepia") in found
    assert _("{0}: no result (GIMP may have crashed; see its output)").format("apply:gegl:sepia") in found


def test_missing_operation_lists_similar_names(tmp_path, monkeypatch, gegl, gimp_image):
    gegl.available.discard("gegl:sepia")
    gegl.available.add("gimp:sepia")

    results = _run_probes(tmp_path, monkeypatch)

    assert results["catalogue"]["operations"]["gegl:sepia"] == {"available": False, "similar": ["gimp:sepia"]}
    assert _("catalogue: {0} is not available (similar: {1})").format("gegl:sepia", "gimp:sepia") in (
        gegl_check.problems(results)
    )


def test_probe_script_paths_survive_quotes(tmp_path):
    source = gegl_check.build_probe_batch(tmp_path / "o'neil" / "in.png", tmp_path / "out")

    compile(source, "<probes>", "exec")
    assert repr(str((tmp_path / "o'neil" / "in.png").resolve())) in source


# --- verdicts ------------------------------------------------------------------


def _passing_results(tmp_path):
    results = {
        "version": {"version": "3.2.6"},
        "catalogue": {"operations": {
            spec.operation: {"available": True, "missing_properties": [], "limits": {}} for spec in CATALOGUE
        }},
        "append": {"filters": 2, "expected": 2},
        "randomize": {"seed": 42, "layers": 2, "name": RANDOMIZED_NAME, "applied": ["a", "b"], "filters": 2},
        "indexed": {"rejected": "Indexed images are not supported."},
    }
    for spec in CATALOGUE:
        output = tmp_path / f"{spec.operation.replace(':', '_')}.png"
        output.write_bytes(b"png")
        results[f"apply:{spec.operation}"] = {"label": spec.operation, "output": str(output)}
    return results


def test_passing_results_have_no_problems(tmp_path):
    assert gegl_check.problems(_passing_results(tmp_path)) == []


@pytest.mark.parametrize(
    "probe, change, expected",
    [
        ("version", {"version": "3.0.4"}, _("version: GIMP {0} is older than {1}").format("3.0.4", "3.2")),
        ("append", {"filters": 0}, _("append: layer lists {0} filters, expected {1}").format(0, 2)),
        ("randomize", {"layers": 1}, _("randomize: image has {0} layers, expected 2").format(1)),
        ("randomize", {"name": "Layer"},
         _("randomize: new layer is named {0!r}, expected {1!r}").format("Layer", RANDOMIZED_NAME)),
        ("randomize", {"applied": [], "filters": 0}, _("randomize: applied {0} operations").format(0)),
        ("randomize", {"filters": 5}, _("randomize: layer lists {0} filters for {1} applied operations").format(5, 2)),
        ("indexed", {"rejected": None}, _("indexed: randomize_filters accepted an indexed image")),
        ("append", {"error": "AttributeError: no get_filters"}, "append: AttributeError: no get_filters"),
    ],
)
def test_each_failure_is_named(tmp_path, probe, change, expected):
    results = _passing_results(tmp_path)
    results[probe] = {**results[probe], **change}

    assert gegl_check.problems(results) == [expected]


def test_missing_results_and_import_errors_are_problems(tmp_path):
    results = _passing_results(tmp_path)
    del results["version"]
    results["import"] = {"error": "Could not import the toolset in GIMP"}

    found = gegl_check.problems(results)

    assert _("{0}: no result (GIMP may have crashed; see its output)").format("version") in found
    assert "import: Could not import the toolset in GIMP" in found


def test_missing_export_is_a_problem(tmp_path):
    results = _passing_results(tmp_path)
    Path(results["apply:gegl:sepia"]["output"]).unlink()

    assert gegl_check.problems(results) == [
        _("apply:{0}: exported file missing: {1}").format("gegl:sepia", results["apply:gegl:sepia"]["output"])
    ]


def test_catalogue_ranges_outside_gegl_limits_are_flagged():
    operations = {spec.operation: {"available": True, "missing_properties": [], "limits": {}} for spec in CATALOGUE}
    operations["gegl:saturation"]["limits"] = {"scale": [0.0, 1.0]}
    # Relative ranges are pixels of the layer size, so GEGL's limits don't apply to them directly.
    operations["gegl:gaussian-blur"]["limits"] = {"std-dev-x": [0.0, 0.001]}
    operations["gegl:exposure"]["missing_properties"] = ["black-level"]

    found = gegl_check.catalogue_problems(operations)

    assert len(found) == 2
    assert _("catalogue: {0} {1} range {2}-{3} is outside GEGL's {4}-{5}").format(
        "gegl:saturation", "scale", 0.5, 1.5, 0.0, 1.0
    ) in found
    assert _("catalogue: {0} has no properties {1}").format("gegl:exposure", ["black-level"]) in found


# --- pixels and the test image -------------------------------------------------


def _png(path, array):
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(path)
    return path


def test_pixel_change_measures_the_mean_difference(tmp_path):
    source = _png(tmp_path / "a.png", np.full((4, 4, 3), 100))

    assert gegl_check.pixel_change(source, _png(tmp_path / "b.png", np.full((4, 4, 3), 104))) == (True, 3.0)
    assert gegl_check.pixel_change(source, _png(tmp_path / "c.png", np.full((5, 4, 3), 100))) == (False, None)


def test_pixel_problems_flags_unchanged_and_resized_outputs(tmp_path):
    source = _png(tmp_path / "in.png", np.full((8, 8, 3), 100))
    results = {
        "apply:gegl:sepia": {"output": str(_png(tmp_path / "same.png", np.full((8, 8, 3), 100)))},
        "apply:gegl:pixelize": {"output": str(_png(tmp_path / "small.png", np.full((4, 4, 3), 100)))},
        "apply:gimp:posterize": {"output": str(_png(tmp_path / "changed.png", np.full((8, 8, 3), 60)))},
    }

    found = gegl_check.pixel_problems(source, results)

    assert len(found) == 2
    _same_size, change = gegl_check.pixel_change(source, results["apply:gegl:sepia"]["output"])
    assert _("apply:{0}: output barely differs from the input (mean change {1:.2f})").format(
        "gegl:sepia", change
    ) in found
    assert _("apply:{0}: output size differs from the input").format("gegl:pixelize") in found


def test_test_image_has_structure(tmp_path):
    path = gegl_check.write_test_image(tmp_path / "input.png", size=(80, 60))

    pixels = np.asarray(Image.open(path))
    assert pixels.shape == (60, 80, 3)
    assert pixels.std() > 20


@pytest.mark.parametrize("text, expected", [("3.2.6", (3, 2)), ("3.10", (3, 10)), ("dev", None)])
def test_parse_version(text, expected):
    assert gegl_check.parse_version(text) == expected
