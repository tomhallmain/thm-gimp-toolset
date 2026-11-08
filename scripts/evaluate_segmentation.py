#!/usr/bin/env python3
"""
Score text-select variants against hand-drawn masks (IoU and boundary
F-score). See ``thm_gimp_toolset/tools/segmentation_eval.py`` for the case
folder layout (images, masks and cases.json).

Examples:
    venv\\Scripts\\python scripts/evaluate_segmentation.py eval_cases
    venv\\Scripts\\python scripts/evaluate_segmentation.py eval_cases --variant baseline --variant owlv2 --output-dir eval_out
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Worker mode keeps the package from importing GIMP bindings in this process.
os.environ["GIMP_TOOLSET_WORKER_MODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from thm_gimp_toolset.tools import segmentation_eval  # noqa: E402
from thm_gimp_toolset.tools.text_prompt_tool import MASK_DECODERS  # noqa: E402
from thm_gimp_toolset.tools.text_select_worker import text_select_process  # noqa: E402
from thm_gimp_toolset.utils.translations import _  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=_(
        "Score text-select variants against hand-drawn masks (IoU and boundary "
        "F-score). See thm_gimp_toolset/tools/segmentation_eval.py for the case "
        "folder layout (images, masks and cases.json)."
    ))
    parser.add_argument("cases_dir", type=Path, help=_("folder with cases.json, images and masks"))
    parser.add_argument("--variant", action="append", choices=sorted(segmentation_eval.VARIANTS),
                        help=_("variant to run, repeatable (default: all)"))
    parser.add_argument("--threshold", type=float, default=0.5, help=_("mask threshold for every variant"))
    parser.add_argument("--detection-threshold", type=float, help=_("OWLv2 box score threshold"))
    parser.add_argument("--mask-decoder", choices=MASK_DECODERS,
                        help=_("use this SAM model in every variant (e.g. hq-sam-vit-h)"))
    parser.add_argument("--output-dir", type=Path, help=_("save predicted masks and results.json here"))
    args = parser.parse_args()

    try:
        cases = segmentation_eval.load_cases(args.cases_dir)
    except ValueError as e:
        parser.error(str(e))
    names = args.variant or list(segmentation_eval.VARIANTS)
    variants = {name: dict(segmentation_eval.VARIANTS[name]) for name in names}
    if args.mask_decoder:
        variants = {f"{name}@{args.mask_decoder}": {**parameters, "mask-decoder": args.mask_decoder}
                    for name, parameters in variants.items()}
    base = {"threshold": args.threshold}
    if args.detection_threshold is not None:
        base["detection-threshold"] = args.detection_threshold

    rows = segmentation_eval.evaluate(
        cases, variants, text_select_process,
        masks_dir=args.output_dir / "masks" if args.output_dir else None, base_parameters=base,
    )
    print(segmentation_eval.format_table(rows))
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        results = {"parameters": base, "rows": rows, "summary": segmentation_eval.summarize(rows)}
        (args.output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 1 if any("error" in row for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
