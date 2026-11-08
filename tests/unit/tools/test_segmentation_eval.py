"""Unit tests for the text-select evaluation: metrics, case loading, and the run loop with a fake worker."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.helpers import box_mask, format_pattern
from thm_gimp_toolset.tools import segmentation_eval
from thm_gimp_toolset.tools.segmentation_eval import boundary_f_score, iou
from thm_gimp_toolset.utils.translations import _

SHAPE = (60, 80)


def _bool(box):
    return box_mask(SHAPE, box) > 0


# --- metrics ---------------------------------------------------------------------


def test_iou_values():
    a, b = _bool((0, 0, 10, 10)), _bool((0, 5, 10, 15))

    assert iou(a, a) == 1.0
    assert iou(a, b) == pytest.approx(50 / 150)
    assert iou(a, _bool((20, 20, 30, 30))) == 0.0
    assert iou(np.zeros(SHAPE, bool), np.zeros(SHAPE, bool)) == 1.0


def test_boundary_is_the_edge_ring():
    edge = segmentation_eval.boundary(_bool((10, 10, 20, 20)))

    assert edge.sum() == 36  # the 10x10 square's outer ring
    assert edge[10, 15] and not edge[15, 15]


def test_boundary_counts_the_image_border_as_outside():
    assert segmentation_eval.boundary(np.ones((5, 5), bool)).sum() == 16


def test_boundary_f_score_tolerates_small_shifts_only():
    truth = _bool((10, 10, 40, 40))

    assert boundary_f_score(truth, truth) == 1.0
    assert boundary_f_score(_bool((11, 11, 41, 41)), truth) == 1.0  # 1 px off, within tolerance
    assert boundary_f_score(_bool((20, 20, 50, 50)), truth) < 0.5
    assert boundary_f_score(_bool((45, 45, 55, 55)), _bool((0, 0, 10, 10))) == 0.0


def test_boundary_f_score_with_empty_masks():
    empty = np.zeros(SHAPE, bool)

    assert boundary_f_score(empty, empty) == 1.0
    assert boundary_f_score(empty, _bool((0, 0, 10, 10))) == 0.0


# --- cases -----------------------------------------------------------------------


def _write_case(folder, name, box):
    Image.new("RGB", SHAPE[::-1], "white").save(folder / f"{name}.png")
    Image.fromarray(box_mask(SHAPE, box)).save(folder / f"{name}.mask.png")
    return {"image": f"{name}.png", "mask": f"{name}.mask.png", "prompt": f"a {name}"}


@pytest.fixture
def cases_dir(tmp_path):
    entries = [_write_case(tmp_path, "dog", (10, 10, 30, 30)), _write_case(tmp_path, "cat", (20, 40, 50, 70))]
    (tmp_path / "cases.json").write_text(json.dumps(entries))
    return tmp_path


def test_load_cases(cases_dir):
    cases = segmentation_eval.load_cases(cases_dir)

    assert [(case.name, case.prompt) for case in cases] == [("dog", "a dog"), ("cat", "a cat")]
    assert cases[0].mask == cases_dir / "dog.mask.png"


@pytest.mark.parametrize(
    "listing, pattern",
    [
        (None, lambda folder: re.escape(_("{0} not found").format(folder / "cases.json"))),
        ("not json", lambda folder: format_pattern(_("{0} is not valid JSON: {1}"))),
        ("[]", lambda folder: re.escape(_("{0} must be a non-empty list of cases").format(folder / "cases.json"))),
        ('[{"image": "dog.png"}]', lambda folder: re.escape(
            _("case {0} in {1} is missing {2}").format(1, folder / "cases.json", ["mask", "prompt"])
        )),
        ('[{"image": "gone.png", "mask": "dog.mask.png", "prompt": "a dog"}]',
         lambda folder: re.escape(_("case {0}: {1} not found").format(1, folder / "gone.png"))),
    ],
)
def test_bad_case_folders_are_rejected(cases_dir, listing, pattern):
    if listing is None:
        (cases_dir / "cases.json").unlink()
    else:
        (cases_dir / "cases.json").write_text(listing)

    with pytest.raises(ValueError, match=pattern(cases_dir)):
        segmentation_eval.load_cases(cases_dir)


# --- evaluate ----------------------------------------------------------------------


class _FakeWorker:
    """Writes the true mask for "baseline" runs, a shifted one otherwise; records parameters."""

    def __init__(self, cases_dir):
        self.cases_dir = cases_dir
        self.calls = []

    def __call__(self, image_path, parameters, output_dir):
        self.calls.append(parameters)
        if parameters.get("fail"):
            raise RuntimeError("model exploded")
        if parameters.get("nothing"):
            return {"confidence": 0.0}
        truth = np.asarray(Image.open(Path(image_path).with_suffix(".mask.png")))
        mask = truth if parameters["prompt-mode"] == "clip-points" and not parameters["refine-edges"] \
            else np.roll(truth, 5, axis=1)
        path = Path(output_dir) / "selection_mask.png"
        Image.fromarray(mask).save(path)
        return {"mask": str(path), "confidence": 0.5}


def test_evaluate_scores_each_variant_on_each_case(cases_dir, tmp_path):
    cases = segmentation_eval.load_cases(cases_dir)
    variants = {name: segmentation_eval.VARIANTS[name] for name in ("baseline", "refine")}
    worker = _FakeWorker(cases_dir)

    rows = segmentation_eval.evaluate(cases, variants, worker, masks_dir=tmp_path / "masks")

    assert [(row["variant"], row["case"]) for row in rows] == [
        ("baseline", "dog"), ("baseline", "cat"), ("refine", "dog"), ("refine", "cat")
    ]
    assert all(row["iou"] == 1.0 and row["boundary_f"] == 1.0 for row in rows[:2])
    assert all(row["iou"] < 1.0 for row in rows[2:])
    assert worker.calls[0] == {"threshold": 0.5, "prompt-mode": "clip-points", "refine-edges": False,
                               "text-prompt": "a dog"}
    assert (tmp_path / "masks" / "refine" / "cat.png").is_file()


def test_failures_and_empty_selections_score_zero(cases_dir):
    cases = segmentation_eval.load_cases(cases_dir)[:1]
    variants = {"broken": {"fail": True}, "empty": {"nothing": True}}

    broken, empty = segmentation_eval.evaluate(cases, variants, _FakeWorker(cases_dir))

    assert broken["iou"] == 0.0 and "model exploded" in broken["error"]
    assert empty["iou"] == 0.0 and "error" not in empty


def test_summary_and_table(cases_dir):
    rows = [
        {"variant": "a", "case": "dog", "iou": 1.0, "boundary_f": 0.5, "seconds": 2.0},
        {"variant": "a", "case": "cat", "iou": 0.5, "boundary_f": 0.5, "seconds": 4.0, "error": "boom"},
        {"variant": "b", "case": "dog", "iou": 0.2, "boundary_f": 0.1, "seconds": 1.0},
    ]

    summary = segmentation_eval.summarize(rows)
    table = segmentation_eval.format_table(rows)

    assert summary["a"] == {"iou": 0.75, "boundary_f": 0.5, "seconds": 3.0, "errors": 1}
    assert summary["b"]["errors"] == 0
    assert "boom" in table and _("mean IoU") in table
