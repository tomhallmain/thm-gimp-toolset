"""
Random GEGL filter plans that keep the image recognisable.

GIMP-agnostic: produces a list of operations and property values, which
``plugin/gegl_randomize.py`` applies as GIMP drawable filters. All
randomness comes from the ``random.Random`` passed to ``plan``, so a seed
reproduces a plan for the same catalogue, layer size and intensity.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from ..utils.translations import _

MIN_OPERATIONS = 1
MAX_OPERATIONS = 4
MIN_INTENSITY = 0.1
MAX_INTENSITY = 1.0
MAX_SEED = 2**31 - 1

# Plans run in this order: tone and colour are adjusted before texture is
# added, so noise is not blurred away and posterize does not hide a later
# colour change. At most one operation is picked per category.
CATEGORY_ORDER = ("tone", "color", "detail", "noise", "stylize", "finish")


@dataclass(frozen=True)
class ParamSpec:
    """
    One sampled property, drawn uniformly from ``low..high``.

    - ``kind``: ``float``, ``int``, ``bool`` (ignores the range), or
      ``"seed"`` (a random int for the operation's own RNG).
    - ``neutral``: the value with no effect; intensity *k* maps a sample
      *v* to ``neutral + k * (v - neutral)``. ``None``: not scaled.
    - ``relative``: ``low``/``high`` are fractions of the layer's shorter
      side, giving pixels.
    - ``minimum``: floor applied after scaling.
    - ``aliases``: other properties set to the same value.
    """

    name: str
    low: float = 0.0
    high: float = 0.0
    kind: object = float
    neutral: Optional[float] = None
    relative: bool = False
    minimum: Optional[float] = None
    aliases: Tuple[str, ...] = ()


@dataclass(frozen=True)
class OpSpec:
    """
    A catalogue entry. ``fixed`` properties are set as given. With
    ``intensity_via_opacity``, samples are not scaled and intensity sets
    the filter's opacity; for operations without a single neutral value.
    """

    operation: str
    category: str
    params: Tuple[ParamSpec, ...]
    fixed: Dict[str, object] = field(default_factory=dict)
    intensity_via_opacity: bool = False

    def property_names(self):
        names = set(self.fixed)
        for param in self.params:
            names.add(param.name)
            names.update(param.aliases)
        return names


@dataclass(frozen=True)
class PlannedOp:
    operation: str
    label: str
    properties: Dict[str, object]
    opacity: float = 1.0


# Ranges are a narrowed subset of each operation's GEGL range, picked so a
# single operation changes the image visibly but not beyond recognition.
# Left out on purpose: operations that reliably make the image
# unrecognisable (cubism, mosaic, polar-coordinates, whirl-pinch, alien-map,
# edge-*, emboss, value-invert, threshold), noise generators (perlin,
# plasma, ...), and anything that needs auxiliary inputs or has a
# load/save/sink role.
CATALOGUE = (
    OpSpec("gegl:brightness-contrast", "tone", (
        ParamSpec("brightness", -0.15, 0.15, neutral=0.0),
        ParamSpec("contrast", 0.8, 1.3, neutral=1.0),
    )),
    OpSpec("gegl:exposure", "tone", (
        ParamSpec("exposure", -0.5, 0.5, neutral=0.0),
        ParamSpec("black-level", -0.02, 0.02, neutral=0.0),
    )),
    OpSpec("gegl:hue-chroma", "color", (
        ParamSpec("hue", -30.0, 30.0, neutral=0.0),
        ParamSpec("chroma", -20.0, 20.0, neutral=0.0),
        ParamSpec("lightness", -10.0, 10.0, neutral=0.0),
    )),
    OpSpec("gegl:saturation", "color", (
        ParamSpec("scale", 0.5, 1.5, neutral=1.0),
    )),
    OpSpec("gegl:color-temperature", "color", (
        ParamSpec("intended-temperature", 4500.0, 8500.0, neutral=6500.0),
    ), fixed={"original-temperature": 6500.0}),
    OpSpec("gegl:sepia", "color", (
        ParamSpec("scale", 0.2, 0.7, neutral=0.0),
    )),
    OpSpec("gegl:gaussian-blur", "detail", (
        ParamSpec("std-dev-x", 0.001, 0.004, neutral=0.0, relative=True,
                  minimum=0.5, aliases=("std-dev-y",)),
    )),
    # Only the amount is scaled; scaling the radius too would weaken low
    # intensities twice over.
    OpSpec("gegl:unsharp-mask", "detail", (
        ParamSpec("std-dev", 1.0, 5.0),
        ParamSpec("scale", 0.3, 1.5, neutral=0.0),
    ), fixed={"threshold": 0.0}),
    OpSpec("gegl:noise-rgb", "noise", (
        ParamSpec("red", 0.03, 0.10, neutral=0.0, aliases=("green", "blue")),
        ParamSpec("independent", kind=bool),
        ParamSpec("seed", kind="seed"),
    )),
    # GIMP's own operation: GEGL has no posterize. Banding is barely visible
    # at 64 levels, so 64 counts as no effect.
    OpSpec("gimp:posterize", "stylize", (
        ParamSpec("levels", 6, 16, kind=int, neutral=64),
    )),
    OpSpec("gegl:pixelize", "stylize", (
        ParamSpec("size-x", 0.003, 0.01, kind=int, neutral=1, relative=True,
                  minimum=2, aliases=("size-y",)),
    )),
    OpSpec("gegl:waves", "stylize", (
        ParamSpec("amplitude", 0.002, 0.008, neutral=0.0, relative=True),
        ParamSpec("period", 0.05, 0.15, relative=True),
    )),
    OpSpec("gegl:vignette", "finish", (
        ParamSpec("radius", 1.0, 1.6),
        ParamSpec("softness", 0.6, 0.9),
    ), intensity_via_opacity=True),
    OpSpec("gegl:softglow", "finish", (
        ParamSpec("glow-radius", 5.0, 20.0),
        ParamSpec("brightness", 0.1, 0.35, neutral=0.0),
    ), fixed={"sharpness": 0.85}),
)


def plan(rng, short_side, intensity, catalogue=CATALOGUE):
    """
    Pick 1-4 operations (count uniform over that range) from distinct
    categories and sample their properties.

    Args:
        rng: ``random.Random``; the only source of randomness.
        short_side: The layer's shorter side in pixels.
        intensity: ``MIN_INTENSITY..MAX_INTENSITY``; scales samples toward
            their neutral values.
        catalogue: ``OpSpec`` entries to choose from.

    Returns:
        ``PlannedOp`` list in ``CATEGORY_ORDER``. The count is capped at the
        number of categories in ``catalogue``.
    """
    if not MIN_INTENSITY <= intensity <= MAX_INTENSITY:
        raise ValueError(_("intensity must be between {0} and {1}, got {2}").format(MIN_INTENSITY, MAX_INTENSITY, intensity))
    if short_side < 1:
        raise ValueError(_("short_side must be at least 1, got {0}").format(short_side))

    by_category = {}
    for spec in catalogue:
        by_category.setdefault(spec.category, []).append(spec)
    categories = sorted(by_category, key=CATEGORY_ORDER.index)
    if not categories:
        raise ValueError(_("catalogue is empty"))

    # Draw the count before capping it, so the RNG sequence does not depend
    # on the catalogue size.
    count = min(rng.randint(MIN_OPERATIONS, MAX_OPERATIONS), len(categories))
    chosen = sorted(rng.sample(categories, count), key=CATEGORY_ORDER.index)
    return [sample_op(rng, rng.choice(by_category[category]), short_side, intensity)
            for category in chosen]


def sample_op(rng, spec, short_side, intensity):
    """``PlannedOp`` for catalogue entry ``spec``, with properties drawn from ``rng``."""
    properties = dict(spec.fixed)
    shown = []
    scale = 1.0 if spec.intensity_via_opacity else intensity
    for param in spec.params:
        value = _sample_param(rng, param, short_side, scale)
        for name in (param.name, *param.aliases):
            properties[name] = value
        if param.kind != "seed":
            shown.append(f"{param.name}={_format(value)}")
    label = " ".join([spec.operation.split(":", 1)[-1], *shown])
    opacity = intensity if spec.intensity_via_opacity else 1.0
    return PlannedOp(spec.operation, label, properties, opacity)


def _sample_param(rng, param, short_side, intensity):
    if param.kind is bool:
        return rng.random() < 0.5
    if param.kind == "seed":
        return rng.randrange(2**31)
    value = rng.uniform(param.low, param.high)
    if param.relative:
        value *= short_side
    if param.neutral is not None:
        value = param.neutral + intensity * (value - param.neutral)
    if param.minimum is not None:
        value = max(value, param.minimum)
    if param.kind is int:
        return int(round(value))
    return value


def _format(value):
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, int):
        return str(value)
    return f"{value:.2f}"
