"""
Check the GIMP/GEGL API that Randomize Filters relies on, in a headless
``gimp-console`` (GIMP 3.2+).

One ``gimp-console`` launch runs a generated ``python-fu-eval`` script with
a list of probes, each reporting one result line:
- ``version``: ``Gimp.version()``.
- ``catalogue``: per catalogue operation, whether GEGL has it (if not,
  similarly named operations that it does have), which of its properties
  are missing, and each property's GEGL min/max.
- ``apply:<operation>``: that operation alone, at the top of every sampled
  range, merged into the input and exported to ``<output-dir>``.
- ``append``: two filters kept editable; how many the layer lists.
- ``randomize``: ``randomize_filters`` with a new layer and seed 42.
- ``indexed``: ``randomize_filters`` on an indexed image, which must raise.

A probe that raises reports its error; the others still run.
``scripts/check_gegl_api.py`` prints the results, and
``tests/integration/test_gegl_api.py`` asserts on them.
"""

from pathlib import Path

from ..tools.gegl_randomizer import CATALOGUE, MAX_OPERATIONS, ParamSpec
from .run_tool import RESULT_MARKER, SRC_DIR, parse_result_lines, run_gimp_script
from ..utils.translations import _

MIN_VERSION = (3, 2)
RANDOMIZE_SEED = 42
# Mean absolute per-channel change (0-255) below which an applied filter
# counts as having done nothing.
MIN_MEAN_CHANGE = 0.5

_PROBE_BATCH = '''\
import json
import os
import sys
import traceback

sys.path.insert(0, {src!r})
INPUT = {input!r}
OUTPUT_DIR = {output_dir!r}
MARKER = {marker!r}
SEED = {seed!r}
IMPORT_ERROR = {import_error!r}
EXPORT_ERROR = {export_error!r}


def emit(result):
    sys.stdout.write(MARKER + json.dumps(result, default=str) + "\\n")
    sys.stdout.flush()


def run_probe(name, probe):
    try:
        emit({{"probe": name, **(probe() or {{}})}})
    except Exception as e:
        emit({{"probe": name, "error": type(e).__name__ + ": " + str(e), "traceback": traceback.format_exc()}})


class HighEnd:
    """RNG stand-in that samples the top of every range, so each filter visibly changes the image."""

    def uniform(self, low, high):
        return high

    def random(self):
        return 0.0  # bool properties come out True

    def randrange(self, stop):
        return 1


def load():
    return Gimp.file_load(Gimp.RunMode.NONINTERACTIVE, Gio.File.new_for_path(INPUT))


def save(image, name):
    path = os.path.join(OUTPUT_DIR, name)
    if not Gimp.file_save(Gimp.RunMode.NONINTERACTIVE, image, Gio.File.new_for_path(path), None):
        raise RuntimeError(EXPORT_ERROR.format(path))
    return path


def short_side(layer):
    return min(layer.get_width(), layer.get_height())


def probe_version():
    return {{"version": str(Gimp.version())}}


def probe_catalogue():
    available = set(Gimp.DrawableFilter.operation_get_available())
    operations = {{}}
    for spec in gegl_randomizer.CATALOGUE:
        entry = {{"available": spec.operation in available}}
        if not entry["available"]:
            suffix = spec.operation.split(":", 1)[-1]
            entry["similar"] = sorted(name for name in available if suffix in name)
        else:
            pspecs = gegl_randomize._pspecs(spec.operation)
            entry["missing_properties"] = sorted(spec.property_names() - set(pspecs))
            entry["limits"] = {{
                name: [getattr(pspecs[name], "minimum", None), getattr(pspecs[name], "maximum", None)]
                for name in sorted(spec.property_names() & set(pspecs))
            }}
        operations[spec.operation] = entry
    return {{"operations": operations}}


def apply_probe(spec, limits):
    def probe():
        image = load()
        try:
            layer = image.get_layers()[0]
            op = gegl_randomizer.sample_op(HighEnd(), spec, short_side(layer), 1.0)
            gegl_randomize._apply(layer, op, limits, merge=True)
            return {{"label": op.label, "output": save(image, spec.operation.replace(":", "_") + ".png")}}
        finally:
            image.delete()
    return probe


def probe_append():
    image = load()
    try:
        layer = image.get_layers()[0]
        specs = gegl_randomizer.CATALOGUE[:2]
        _, limits = gegl_randomize._available_catalogue()
        for spec in specs:
            op = gegl_randomizer.sample_op(HighEnd(), spec, short_side(layer), 1.0)
            gegl_randomize._apply(layer, op, limits[spec.operation], merge=False)
        return {{"expected": len(specs), "filters": len(layer.get_filters()), "output": save(image, "append.png")}}
    finally:
        image.delete()


def probe_randomize():
    image = load()
    try:
        result = gegl_randomize.randomize_filters(image, image.get_layers()[0], seed=SEED, new_layer=True)
        return {{
            "seed": result.seed,
            "layers": len(image.get_layers()),
            "name": result.layer.get_name(),
            "applied": [op.label for op in result.applied],
            "filters": len(result.layer.get_filters()),
            "output": save(image, "randomize.png"),
        }}
    finally:
        image.delete()


def probe_indexed():
    image = Gimp.Image.new(16, 16, Gimp.ImageBaseType.INDEXED)
    try:
        layer = Gimp.Layer.new(image, "indexed", 16, 16, Gimp.ImageType.INDEXED_IMAGE, 100.0, Gimp.LayerMode.NORMAL)
        image.insert_layer(layer, None, 0)
        try:
            gegl_randomize.randomize_filters(image, layer)
        except gegl_randomize.RandomizeError as e:
            return {{"rejected": str(e)}}
        return {{"rejected": None}}
    finally:
        image.delete()


try:
    from gi.repository import Gimp, Gio
    from thm_gimp_toolset.plugin import gegl_randomize
    from thm_gimp_toolset.tools import gegl_randomizer
except Exception:
    emit({{"probe": "import", "error": IMPORT_ERROR.format(traceback.format_exc())}})
else:
    run_probe("version", probe_version)
    run_probe("catalogue", probe_catalogue)
    try:
        catalogue, all_limits = gegl_randomize._available_catalogue()
    except Exception as e:
        emit({{"probe": "apply", "error": type(e).__name__ + ": " + str(e), "traceback": traceback.format_exc()}})
        catalogue = []
    for spec in catalogue:
        run_probe("apply:" + spec.operation, apply_probe(spec, all_limits[spec.operation]))
    run_probe("append", probe_append)
    run_probe("randomize", probe_randomize)
    run_probe("indexed", probe_indexed)
'''


def write_test_image(path, size=(320, 240)):
    """
    Write a PNG with smooth gradients, fine noise and a hard-edged shape,
    so tone, colour, blur and geometric filters all change it visibly.
    """
    import numpy as np
    from PIL import Image

    width, height = size
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    rgb = np.stack([x / width, y / height, 1.0 - x / width], axis=-1) * 200 + 20
    rgb += np.random.default_rng(0).normal(0, 12, rgb.shape)
    rgb[height // 4 : height // 2, width // 4 : width // 2] = (240, 240, 40)
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)
    return Path(path)


def build_probe_batch(input_path, output_dir):
    """
    Python source for ``python-fu-eval`` that runs every probe on
    ``input_path``. Its messages are translated here, since gettext
    extraction does not look inside the generated source.
    """
    return _PROBE_BATCH.format(
        src=str(SRC_DIR), input=str(Path(input_path).resolve()), output_dir=str(Path(output_dir).resolve()),
        marker=RESULT_MARKER, seed=RANDOMIZE_SEED,
        import_error=_("Could not import the toolset in GIMP: {0}"),
        export_error=_("GIMP could not export {0}"),
    )


def run_checks(input_path, output_dir, gimp, timeout=None):
    """
    Run every probe in one ``gimp-console`` launch.

    Returns:
        ``(results, completed)``: ``{probe name: result}`` and the
        ``CompletedProcess``, whose stdout/stderr help when a probe is missing.

    Raises:
        subprocess.TimeoutExpired: GIMP ran longer than ``timeout`` seconds.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    completed = run_gimp_script(build_probe_batch(input_path, output_dir), gimp, timeout)
    return parse_result_lines(completed.stdout, key="probe"), completed


def problems(results):
    """
    What is wrong in ``results``, as readable strings; empty when every
    check passed. ``pixel_problems`` checks the exported images.
    """
    found = []

    def passed(name):
        if name not in results:
            found.append(_("{0}: no result (GIMP may have crashed; see its output)").format(name))
            return None
        if "error" in results[name]:
            found.append("{0}: {1}".format(name, results[name]["error"]))
            return None
        return results[name]

    for name in ("import", "apply"):
        if name in results:
            found.append("{0}: {1}".format(name, results[name].get("error")))

    version = passed("version")
    if version:
        parsed = parse_version(version["version"])
        if parsed is None or parsed < MIN_VERSION:
            found.append(_("version: GIMP {0} is older than {1}").format(version['version'], '.'.join(map(str, MIN_VERSION))))

    catalogue = passed("catalogue")
    if catalogue:
        found.extend(catalogue_problems(catalogue["operations"]))

    for spec in CATALOGUE:
        applied = passed(f"apply:{spec.operation}")
        if applied and not Path(applied["output"]).is_file():
            found.append(_("apply:{0}: exported file missing: {1}").format(spec.operation, applied['output']))

    append = passed("append")
    if append and append["filters"] != append["expected"]:
        found.append(_("append: layer lists {0} filters, expected {1}").format(append['filters'], append['expected']))

    randomize = passed("randomize")
    if randomize:
        # The layer name gegl_randomize._duplicate_layer gives, in the same language
        expected_name = _("Randomized (seed {0})").format(RANDOMIZE_SEED)
        if randomize["layers"] != 2:
            found.append(_("randomize: image has {0} layers, expected 2").format(randomize['layers']))
        if randomize["name"] != expected_name:
            found.append(_("randomize: new layer is named {0!r}, expected {1!r}").format(randomize['name'], expected_name))
        if not 1 <= len(randomize["applied"]) <= MAX_OPERATIONS:
            found.append(_("randomize: applied {0} operations").format(len(randomize['applied'])))
        if randomize["filters"] != len(randomize["applied"]):
            found.append(_("randomize: layer lists {0} filters for {1} applied operations").format(randomize['filters'], len(randomize['applied'])))

    indexed = passed("indexed")
    if indexed and not indexed["rejected"]:
        found.append(_("indexed: randomize_filters accepted an indexed image"))
    return found


def pixel_change(input_path, output_path):
    """``(same_size, mean absolute RGBA change 0-255)`` between two images."""
    import numpy as np
    from PIL import Image

    with Image.open(input_path) as before, Image.open(output_path) as after:
        a = np.asarray(before.convert("RGBA"), dtype=np.float32)
        b = np.asarray(after.convert("RGBA"), dtype=np.float32)
    if a.shape != b.shape:
        return False, None
    return True, float(np.abs(a - b).mean())


def pixel_problems(input_path, results):
    """Exported ``apply:`` images that changed size, or barely differ from the input."""
    found = []
    for spec in CATALOGUE:
        output = results.get(f"apply:{spec.operation}", {}).get("output")
        if not output or not Path(output).is_file():
            continue
        same_size, change = pixel_change(input_path, output)
        if not same_size:
            found.append(_("apply:{0}: output size differs from the input").format(spec.operation))
        elif change < MIN_MEAN_CHANGE:
            found.append(_("apply:{0}: output barely differs from the input (mean change {1:.2f})").format(spec.operation, change))
    return found


def catalogue_problems(operations):
    """
    Catalogue rows that don't match GEGL: missing operations or properties,
    and fixed sampled ranges outside GEGL's limits (they would be clamped).
    """
    found = []
    for spec in CATALOGUE:
        entry = operations.get(spec.operation)
        if not entry or not entry["available"]:
            similar = (entry or {}).get("similar")
            if similar:
                found.append(_("catalogue: {0} is not available (similar: {1})").format(
                    spec.operation, ", ".join(similar)
                ))
            else:
                found.append(_("catalogue: {0} is not available").format(spec.operation))
            continue
        if entry["missing_properties"]:
            found.append(_("catalogue: {0} has no properties {1}").format(spec.operation, entry['missing_properties']))
        for param in spec.params:
            if not _range_is_fixed(param):
                continue
            minimum, maximum = entry["limits"].get(param.name, (None, None))
            for value in (param.low, param.high):
                if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
                    found.append(_("catalogue: {0} {1} range {2}-{3} is outside GEGL's {4}-{5}").format(spec.operation, param.name, param.low, param.high, minimum, maximum))
                    break
    return found


def _range_is_fixed(param: ParamSpec):
    """Whether ``param``'s low/high are values GEGL sees (not pixels of the layer size, or ignored)."""
    return param.kind in (int, float) and not param.relative


def parse_version(text):
    try:
        return tuple(int(part) for part in str(text).split(".")[:2])
    except ValueError:
        return None


def format_report(results, found):
    """Human-readable summary of ``run_checks`` results and their ``problems``."""
    lines = [f"GIMP {results.get('version', {}).get('version', '?')}"]
    for spec in CATALOGUE:
        applied = results.get(f"apply:{spec.operation}", {})
        if "output" in applied:
            lines.append("  {0:<5} {1}  ->  {2}".format(_("ok"), applied["label"], applied["output"]))
        else:
            lines.append("  {0:<5} {1}: {2}".format(_("FAIL"), spec.operation, applied.get("error", _("no result"))))
    lines.append("")
    lines.extend(_("PROBLEM: {0}").format(problem) for problem in found)
    lines.append(_("All checks passed.") if not found else _("{0} problem(s).").format(len(found)))
    return "\n".join(lines)
