"""
Opt-in (THM_RUN_GIMP_TESTS=1): the GIMP/GEGL API Randomize Filters relies on,
checked in one headless gimp-console run (``cli/gegl_check.py``). The same
check runs standalone as ``scripts/check_gegl_api.py``.
"""

from types import SimpleNamespace

import pytest

from thm_gimp_toolset.cli import gegl_check
from thm_gimp_toolset.tools.gegl_randomizer import CATALOGUE, MAX_OPERATIONS
from thm_gimp_toolset.utils.translations import _


@pytest.fixture(scope="module")
def checks(gimp_console, tmp_path_factory):
    """One gimp-console run shared by every test here."""
    out = tmp_path_factory.mktemp("gegl_check")
    source = gegl_check.write_test_image(out / "input.png")
    results, completed = gegl_check.run_checks(source, out, gimp_console, timeout=600)
    return SimpleNamespace(source=source, results=results, completed=completed)


def _result(checks, name):
    assert name in checks.results, (
        f"no {name!r} result; gimp-console exited {checks.completed.returncode}\n"
        f"stdout:\n{checks.completed.stdout}\nstderr:\n{checks.completed.stderr}"
    )
    result = checks.results[name]
    assert "error" not in result, result.get("traceback", result["error"])
    return result


def test_toolset_imports_inside_gimp(checks):
    assert "import" not in checks.results, checks.results.get("import", {}).get("error")


def test_gimp_is_new_enough(checks):
    version = _result(checks, "version")["version"]

    assert gegl_check.parse_version(version) >= gegl_check.MIN_VERSION


def test_catalogue_matches_gegl(checks):
    assert gegl_check.catalogue_problems(_result(checks, "catalogue")["operations"]) == []


@pytest.mark.parametrize("operation", [spec.operation for spec in CATALOGUE])
def test_each_operation_changes_the_image(checks, operation):
    output = _result(checks, f"apply:{operation}")["output"]

    same_size, change = gegl_check.pixel_change(checks.source, output)
    assert same_size
    assert change >= gegl_check.MIN_MEAN_CHANGE, f"{operation} changed the image by only {change:.2f}"


def test_unmerged_filters_stay_listed_on_the_layer(checks):
    append = _result(checks, "append")

    assert append["filters"] == append["expected"]


def test_randomize_adds_a_named_layer_carrying_its_filters(checks):
    randomize = _result(checks, "randomize")

    assert randomize["layers"] == 2
    assert randomize["name"] == _("Randomized (seed {0})").format(gegl_check.RANDOMIZE_SEED)
    assert 1 <= len(randomize["applied"]) <= MAX_OPERATIONS
    assert randomize["filters"] == len(randomize["applied"])


def test_indexed_images_are_rejected(checks):
    assert "Indexed" in (_result(checks, "indexed")["rejected"] or "")
