"""
Apply a random, bounded set of GEGL filters to a layer (GIMP 3.2+).

``randomize_filters`` is the entry point for scripts, such as headless
``gimp-console`` runs through ``python-fu-eval``. The Randomize Filters menu
tool calls it too. It never opens a dialog: failures raise, so a headless
run cannot block on one.
"""

import random
from dataclasses import dataclass
from typing import List

from gi.repository import Gimp

from ..tools import gegl_randomizer
from ..tools.gegl_randomizer import MAX_SEED
from ..utils.logging_setup import get_logger
from ..utils.translations import _

logger = get_logger("plugin.gegl_randomize")

# DrawableFilter.operation_get_available/operation_get_pspecs are 3.2+.
MIN_GIMP_VERSION = (3, 2)


class RandomizeError(Exception):
    """A failure with a message written for the caller."""


@dataclass
class RandomizeResult:
    seed: int
    layer: object
    applied: List[gegl_randomizer.PlannedOp]


def randomize_filters(image, drawable, intensity=1.0, seed=0, new_layer=True, merge_filters=False):
    """
    Apply 1-4 random GEGL filters to ``drawable`` as one undo step.

    Args:
        image: The ``Gimp.Image`` holding ``drawable``.
        drawable: A layer; masks and channels are rejected.
        intensity: 0.1-1.0; scales every filter toward no effect.
        seed: 0 picks a fresh seed. Any other value repeats a run on a layer
            of the same size in the same GIMP build.
        new_layer: Apply to a copy placed above ``drawable``.
        merge_filters: Bake the filters into the pixels; otherwise they stay
            editable in the layer's filter list.

    Returns:
        ``RandomizeResult`` with the seed used, the filtered layer, and the
        applied plan.

    Raises:
        ValueError: ``intensity`` or ``seed`` is out of range.
        RandomizeError: Unsupported GIMP version, drawable or image.
    """
    _check_gimp_version()
    if not gegl_randomizer.MIN_INTENSITY <= intensity <= gegl_randomizer.MAX_INTENSITY:
        raise ValueError(
            _("intensity must be between {0} and {1}, got {2}").format(
                gegl_randomizer.MIN_INTENSITY, gegl_randomizer.MAX_INTENSITY, intensity
            )
        )
    seed = int(seed)
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(_("seed must be between 0 and {0}, got {1}").format(MAX_SEED, seed))
    if not drawable.is_layer():
        raise RandomizeError(_("Randomize Filters works on layers, not on layer masks or channels."))
    if image.get_base_type() == Gimp.ImageBaseType.INDEXED:
        raise RandomizeError(
            _("Indexed images are not supported. Convert the image to RGB or grayscale first (Image > Mode).")
        )

    catalogue, limits = _available_catalogue()
    if seed == 0:
        seed = random.SystemRandom().randint(1, MAX_SEED)
    short_side = min(drawable.get_width(), drawable.get_height())
    planned = gegl_randomizer.plan(random.Random(seed), short_side, intensity, catalogue)
    logger.info(_("Randomize seed {0}: {1}").format(seed, [op.label for op in planned]))

    image.undo_group_start()
    try:
        target = _duplicate_layer(image, drawable, seed) if new_layer else drawable
        for op in planned:
            _apply(target, op, limits[op.operation], merge_filters)
    finally:
        image.undo_group_end()
    return RandomizeResult(seed=seed, layer=target, applied=planned)


def _check_gimp_version():
    version = Gimp.version()
    try:
        parsed = tuple(int(part) for part in str(version).split(".")[:2])
    except ValueError:
        raise RandomizeError(_("Could not read the GIMP version ({0!r}).").format(version)) from None
    if parsed < MIN_GIMP_VERSION:
        required = ".".join(str(part) for part in MIN_GIMP_VERSION)
        raise RandomizeError(_("Randomize Filters needs GIMP {0} or newer; this is GIMP {1}.").format(required, version))


def _available_catalogue():
    """
    Catalogue entries whose operation and properties exist in the running
    GEGL, and each kept operation's ``{property: (minimum, maximum)}``.
    A catalogue row that no longer matches GEGL is dropped with a warning.
    """
    available = set(Gimp.DrawableFilter.operation_get_available())
    kept = []
    limits = {}
    for spec in gegl_randomizer.CATALOGUE:
        if spec.operation not in available:
            logger.warning(_("Skipping {0}: not available in this GIMP build").format(spec.operation))
            continue
        pspecs = _pspecs(spec.operation)
        missing = spec.property_names() - set(pspecs)
        if missing:
            logger.warning(_("Skipping {0}: unknown properties {1}").format(spec.operation, sorted(missing)))
            continue
        kept.append(spec)
        limits[spec.operation] = {
            name: (getattr(pspecs[name], "minimum", None), getattr(pspecs[name], "maximum", None))
            for name in spec.property_names()
        }
    if not kept:
        raise RandomizeError(_("None of the GEGL operations Randomize Filters uses are available."))
    return kept, limits


def _pspecs(operation):
    """Property name -> ``GParamSpec`` for a GEGL operation."""
    values = Gimp.DrawableFilter.operation_get_pspecs(operation)
    if isinstance(values, (list, tuple)):
        items = values
    else:  # Gimp.ValueArray
        items = [values.index(i) for i in range(values.length())]
    return {pspec.name: pspec for pspec in items}


def _clamp(name, value, bounds):
    """Keep ``value`` within the GEGL property's limits."""
    minimum, maximum = bounds
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    clamped = value
    if isinstance(minimum, (int, float)):
        clamped = max(clamped, minimum)
    if isinstance(maximum, (int, float)):
        clamped = min(clamped, maximum)
    if clamped != value:
        logger.warning(_("Clamped {0}={1} to GEGL's limits {2}").format(name, value, bounds))
    return type(value)(clamped)


def _duplicate_layer(image, layer, seed):
    """Copy ``layer`` directly above itself; the name carries the seed."""
    copy = layer.copy()
    copy.set_name(_("Randomized (seed {0})").format(seed))
    image.insert_layer(copy, layer.get_parent(), image.get_item_position(layer))
    return copy


def _apply(layer, op, limits, merge):
    drawable_filter = Gimp.DrawableFilter.new(layer, op.operation, op.label)
    config = drawable_filter.get_config()
    for name, value in op.properties.items():
        config.set_property(name, _clamp(name, value, limits[name]))
    drawable_filter.set_opacity(op.opacity)
    drawable_filter.update()
    if merge:
        layer.merge_filter(drawable_filter)
    else:
        layer.append_filter(drawable_filter)
