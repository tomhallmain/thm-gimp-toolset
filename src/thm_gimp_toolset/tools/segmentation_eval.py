"""
Score text-select against hand-drawn masks: IoU for the overall region, and
boundary F-score for edge quality.

A case folder holds the images, their masks (white = selected, same size as
the image) and a ``cases.json``::

    [{"image": "dog.jpg", "mask": "dog.mask.png", "prompt": "a dog"}, ...]

``scripts/evaluate_segmentation.py`` runs each variant in ``VARIANTS`` over
every case and prints the scores.
"""

import json
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .text_prompt_tool import CLIP_POINTS, OWLV2_BOXES
from ..utils.translations import _

# Edge pixels within this many pixels of the true edge count as correct.
BOUNDARY_TOLERANCE = 2

# Worker parameters shared by every variant.
BASE_PARAMETERS = {"threshold": 0.5}

# The larger HQ-SAM decoders (vit-l, vit-h) download 1-2.5 GB, so they are
# left out here; the script's --mask-decoder runs any variant with one.
VARIANTS = {
    "baseline": {"prompt-mode": CLIP_POINTS, "refine-edges": False},
    "refine": {"prompt-mode": CLIP_POINTS, "refine-edges": True},
    "owlv2": {"prompt-mode": OWLV2_BOXES, "refine-edges": False},
    "owlv2-refine": {"prompt-mode": OWLV2_BOXES, "refine-edges": True},
    "owlv2-hq-tiny": {"prompt-mode": OWLV2_BOXES, "refine-edges": False, "mask-decoder": "hq-sam-tiny"},
    "owlv2-hq-vit-b": {"prompt-mode": OWLV2_BOXES, "refine-edges": False, "mask-decoder": "hq-sam-vit-b"},
}


@dataclass(frozen=True)
class Case:
    name: str
    image: Path
    mask: Path
    prompt: str


def load_cases(folder):
    """
    The cases listed in ``<folder>/cases.json``.

    Raises:
        ValueError: ``cases.json`` is missing or malformed, or names a file that doesn't exist.
    """
    folder = Path(folder)
    listing = folder / "cases.json"
    if not listing.is_file():
        raise ValueError(_("{0} not found").format(listing))
    try:
        entries = json.loads(listing.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(_("{0} is not valid JSON: {1}").format(listing, e)) from None
    if not isinstance(entries, list) or not entries:
        raise ValueError(_("{0} must be a non-empty list of cases").format(listing))
    cases = []
    for number, entry in enumerate(entries, 1):
        missing = {"image", "mask", "prompt"} - set(entry if isinstance(entry, dict) else {})
        if missing:
            raise ValueError(_("case {0} in {1} is missing {2}").format(number, listing, sorted(missing)))
        image, mask = folder / entry["image"], folder / entry["mask"]
        for path in (image, mask):
            if not path.is_file():
                raise ValueError(_("case {0}: {1} not found").format(number, path))
        cases.append(Case(Path(entry["image"]).stem, image, mask, entry["prompt"]))
    return cases


def load_mask(path):
    """Boolean mask: pixels brighter than mid-grey."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 127


def iou(predicted, truth):
    """Intersection over union of two boolean masks; 1.0 when both are empty."""
    union = (predicted | truth).sum()
    return 1.0 if union == 0 else float((predicted & truth).sum() / union)


def boundary(mask):
    """The mask's edge pixels: selected pixels with an unselected 4-neighbour (image border counts)."""
    import cv2
    import numpy as np

    padded = np.pad(mask.astype(np.uint8), 1)
    eroded = cv2.erode(padded, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))[1:-1, 1:-1]
    return mask & ~eroded.astype(bool)


def boundary_f_score(predicted, truth, tolerance=BOUNDARY_TOLERANCE):
    """
    F-score of the predicted edge against the true edge: an edge pixel is
    correct if the other edge is within ``tolerance`` pixels.
    1.0 when both masks are empty; 0.0 when only one is.
    """
    import cv2

    predicted_edge, true_edge = boundary(predicted), boundary(truth)
    if not predicted_edge.any() and not true_edge.any():
        return 1.0
    if not predicted_edge.any() or not true_edge.any():
        return 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1, 2 * tolerance + 1))
    near_true = cv2.dilate(true_edge.astype("uint8"), kernel).astype(bool)
    near_predicted = cv2.dilate(predicted_edge.astype("uint8"), kernel).astype(bool)
    precision = (predicted_edge & near_true).sum() / predicted_edge.sum()
    recall = (true_edge & near_predicted).sum() / true_edge.sum()
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def evaluate(cases, variants, run, masks_dir=None, base_parameters=None):
    """
    Score each variant on each case.

    Args:
        cases: ``Case`` list.
        variants: ``{name: worker parameters}``, e.g. a subset of ``VARIANTS``.
        run: ``run(image_path, parameters, output_dir) -> outputs``, the
            text-select worker function or a stand-in.
        masks_dir: If given, each predicted mask is copied to
            ``<masks_dir>/<variant>/<case>.png`` for inspection.
        base_parameters: Parameters every variant starts from (default ``BASE_PARAMETERS``).

    Returns:
        One dict per (variant, case): ``variant``, ``case``, ``iou``,
        ``boundary_f``, ``seconds``, and ``error`` if the run failed (it
        then scores 0). No mask (nothing selected) scores as an empty mask.
    """
    import numpy as np

    base = BASE_PARAMETERS if base_parameters is None else base_parameters
    rows = []
    for variant, parameters in variants.items():
        for case in cases:
            truth = load_mask(case.mask)
            row = {"variant": variant, "case": case.name}
            started = time.perf_counter()
            with tempfile.TemporaryDirectory() as work_dir:
                try:
                    outputs = run(str(case.image), {**base, **parameters, "text-prompt": case.prompt}, work_dir)
                    predicted = load_mask(outputs["mask"]) if "mask" in outputs else np.zeros_like(truth)
                    if predicted.shape != truth.shape:
                        raise ValueError(_("mask is {0}, truth is {1}").format(predicted.shape[::-1], truth.shape[::-1]))
                    row.update(iou=iou(predicted, truth), boundary_f=boundary_f_score(predicted, truth))
                    if masks_dir and "mask" in outputs:
                        destination = Path(masks_dir) / variant / f"{case.name}.png"
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy(outputs["mask"], destination)
                except Exception as e:
                    row.update(iou=0.0, boundary_f=0.0, error=f"{type(e).__name__}: {e}")
            row["seconds"] = round(time.perf_counter() - started, 2)
            rows.append(row)
    return rows


def summarize(rows):
    """``{variant: {"iou", "boundary_f", "seconds", "errors"}}``: means over cases, and the error count."""
    summary = {}
    for variant in dict.fromkeys(row["variant"] for row in rows):
        own = [row for row in rows if row["variant"] == variant]
        summary[variant] = {
            key: sum(row[key] for row in own) / len(own) for key in ("iou", "boundary_f", "seconds")
        }
        summary[variant]["errors"] = sum("error" in row for row in own)
    return summary


def format_table(rows):
    """Per-case scores, then the mean per variant, as aligned text."""
    lines = ["{0:<14} {1:<24} {2:>6} {3:>7} {4:>6}".format(_("variant"), _("case"), _("IoU"), _("edge F"), _("sec"))]
    for row in rows:
        note = f"  {row['error']}" if "error" in row else ""
        lines.append(f"{row['variant']:<14} {row['case']:<24} {row['iou']:6.3f} {row['boundary_f']:7.3f} "
                     f"{row['seconds']:6.1f}{note}")
    lines.append("")
    lines.append("{0:<14} {1:>9} {2:>12} {3:>9} {4:>7}".format(
        _("variant"), _("mean IoU"), _("mean edge F"), _("mean sec"), _("errors")
    ))
    for variant, scores in summarize(rows).items():
        lines.append(f"{variant:<14} {scores['iou']:9.3f} {scores['boundary_f']:12.3f} "
                     f"{scores['seconds']:9.1f} {scores['errors']:7d}")
    return "\n".join(lines)
