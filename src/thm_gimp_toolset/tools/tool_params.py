"""
Each tool's parameters: key, type, label, tooltip, default and range.

GIMP-agnostic, so the GIMP tool wrappers (dialog and procedure arguments)
and the command-line runner (``--param KEY=VALUE``) share one definition.
Tables are keyed by PDB procedure name.
"""

from dataclasses import dataclass
from typing import Optional

from .gegl_randomizer import MAX_INTENSITY, MAX_SEED, MIN_INTENSITY
from .rembg_model import METHOD_CHOICES as REMBG_METHOD_CHOICES
from .text_prompt_tool import DEFAULT_DETECTION_THRESHOLD, MASK_DECODERS, PROMPT_MODES
from .upscale_model import MODEL_CHOICES as UPSCALE_MODEL_CHOICES


@dataclass(frozen=True)
class Param:
    """
    One tool parameter. ``minimum``/``maximum``/``step`` apply to int and
    float; ``choices``, if set, lists the only valid values of a str.
    """

    key: str
    kind: type
    nick: str
    blurb: str
    default: object
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    step: Optional[float] = None
    choices: Optional[tuple] = None

    def property_tuple(self, flags):
        """The ``(type, nick, blurb, default, [min, max, step,] flags)`` tuple wrappers use."""
        if self.kind in (int, float):
            return (self.kind, self.nick, self.blurb, self.default,
                    self.minimum, self.maximum, self.step, flags)
        return (self.kind, self.nick, self.blurb, self.default, flags)

    def parse(self, text):
        """
        Convert command-line text to this parameter's type.

        Raises:
            ValueError: The text is not a valid value, or is out of range.
        """
        if self.kind is bool:
            lowered = text.strip().lower()
            if lowered in ("1", "true", "yes", "on"):
                return True
            if lowered in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"{self.key} must be true or false, got {text!r}")
        if self.kind is str:
            if self.choices is not None and text not in self.choices:
                raise ValueError(f"{self.key} must be one of {', '.join(self.choices)}, got {text!r}")
            return text
        try:
            value = self.kind(text)
        except ValueError:
            raise ValueError(f"{self.key} must be {self.kind.__name__}, got {text!r}") from None
        if not self.minimum <= value <= self.maximum:
            raise ValueError(f"{self.key} must be between {self.minimum} and {self.maximum}, got {value}")
        return value


TOOL_PARAMS = {
    "text-select": (
        Param("text-prompt", str, "Text Prompt", "Describe what to select", "a cat"),
        Param("threshold", float, "Confidence Threshold", "Minimum confidence score",
              0.5, 0.0, 1.0, 0.05),
        Param("refine-edges", bool, "Refine edges",
              "Remove speckle and small stray regions, fill small holes, and smooth the outline", True),
        Param("prompt-mode", str, "Object Finder",
              "clip-points: CLIP picks image patches as SAM points. owlv2-boxes: OWLv2 finds "
              "the object's box, which gives SAM its extent and reports when nothing matches",
              PROMPT_MODES[0], choices=PROMPT_MODES),
        Param("detection-threshold", float, "Detection Threshold",
              "owlv2-boxes only: minimum OWLv2 score for a box; lower finds more, including wrong objects",
              DEFAULT_DETECTION_THRESHOLD, 0.01, 0.9, 0.01),
        Param("mask-decoder", str, "Mask Model",
              "mobile-sam: fast. hq-sam-*: HQ-SAM, trained for finer boundaries; tiny is about as fast "
              "as mobile-sam, vit-b/l/h are larger and slower (use a GPU; first use downloads the weights)",
              MASK_DECODERS[0], choices=MASK_DECODERS),
    ),
    "remove-background": (
        Param("method", str, "Removal Method",
              "auto uses isnet-general-use; birefnet-general has the best edges but is slowest",
              "auto", choices=REMBG_METHOD_CHOICES),
        Param("replace-color", bool, "Replace with color",
              "Replace background with solid color instead of transparency", False),
        Param("background-color", str, "Background Color",
              "Color to use if replacing background (hex format)", "#FFFFFF"),
        Param("edge-smoothing", float, "Edge Smoothing", "Amount of edge smoothing to apply",
              0.5, 0.0, 1.0, 0.1),
    ),
    "super-resolution": (
        Param("scale-factor", float, "Scale Factor", "How much to upscale the image",
              2.0, 1.5, 4.0, 0.5),
        Param("model", str, "Model",
              "auto picks the 2x model up to 2x and the 4x model above; bicubic uses no model",
              "auto", choices=UPSCALE_MODEL_CHOICES),
    ),
    "randomize-filters": (
        Param("intensity", float, "Intensity",
              "Strength of every filter; lower values stay closer to the original",
              1.0, MIN_INTENSITY, MAX_INTENSITY, 0.05),
        Param("seed", int, "Seed",
              "0 picks a new random seed; the seed used is shown in the new layer's name",
              0, 0, MAX_SEED, 1),
        Param("new-layer", bool, "New Layer",
              "Apply to a copy of the layer, leaving the original untouched", True),
        Param("merge-filters", bool, "Merge Filters",
              "Bake the filters into the pixels instead of keeping them editable", False),
    ),
}


def properties(tool, flags):
    """``{key: property tuple}`` for ``tool``, as ``BaseTool.get_properties`` returns."""
    return {param.key: param.property_tuple(flags) for param in TOOL_PARAMS[tool]}


def defaults(tool):
    """A fresh ``{key: default}`` dict for ``tool``."""
    return {param.key: param.default for param in TOOL_PARAMS[tool]}


def select_options(tool):
    """``{key: [choices]}`` for ``tool``'s params that have choices, as the dialog's ``select_options``."""
    return {param.key: list(param.choices) for param in TOOL_PARAMS[tool] if param.choices}
