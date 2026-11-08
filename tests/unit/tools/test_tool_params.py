"""Unit tests for the shared tool parameter tables."""

import pytest

from thm_gimp_toolset.tools import tool_params
from thm_gimp_toolset.tools.tool_params import TOOL_PARAMS, Param
from thm_gimp_toolset.utils.translations import _

FLAGS = object()


@pytest.mark.parametrize("tool", sorted(TOOL_PARAMS))
def test_defaults_are_within_range_and_fresh(tool):
    for param in TOOL_PARAMS[tool]:
        assert isinstance(param.default, param.kind)
        if param.kind in (int, float):
            assert param.minimum <= param.default <= param.maximum
        if param.choices is not None:
            assert param.default in param.choices
    first = tool_params.defaults(tool)
    first.clear()
    assert tool_params.defaults(tool)


def test_property_tuples_match_the_wrapper_format():
    props = tool_params.properties("text-select", FLAGS)

    assert props["text-prompt"] == (str, _("Text Prompt"), _("Describe what to select"), "a cat", FLAGS)
    assert props["threshold"] == (
        float, _("Confidence Threshold"), _("Minimum confidence score"), 0.5, 0.0, 1.0, 0.05, FLAGS
    )
    assert tool_params.properties("randomize-filters", FLAGS)["seed"][:7] == (
        int, _("Seed"), TOOL_PARAMS["randomize-filters"][1].blurb, 0, 0, 2**31 - 1, 1
    )


@pytest.mark.parametrize(
    "param, text, expected",
    [
        (Param("n", int, "", "", 0, 0, 10, 1), "7", 7),
        (Param("x", float, "", "", 0.5, 0.0, 1.0, 0.1), "0.25", 0.25),
        (Param("s", str, "", "", ""), "a dog", "a dog"),
        (Param("b", bool, "", "", False), "true", True),
        (Param("b", bool, "", "", True), "Off", False),
        (Param("c", str, "", "", "a", choices=("a", "b")), "b", "b"),
    ],
)
def test_parse_converts_to_the_parameter_type(param, text, expected):
    value = param.parse(text)

    assert value == expected
    assert type(value) is param.kind


@pytest.mark.parametrize(
    "param, text",
    [
        (Param("n", int, "", "", 0, 0, 10, 1), "11"),
        (Param("n", int, "", "", 0, 0, 10, 1), "1.5"),
        (Param("x", float, "", "", 0.5, 0.0, 1.0, 0.1), "nan"),
        (Param("x", float, "", "", 0.5, 0.0, 1.0, 0.1), "high"),
        (Param("b", bool, "", "", False), "maybe"),
        (Param("c", str, "", "", "a", choices=("a", "b")), "c"),
    ],
)
def test_parse_rejects_invalid_values(param, text):
    with pytest.raises(ValueError):
        param.parse(text)


def test_select_options_lists_choice_params_only():
    assert tool_params.select_options("super-resolution") == {
        "model": ["auto", "realesrgan-x4plus", "realesrgan-x2plus", "realesr-general-x4v3", "bicubic"]
    }
    assert tool_params.select_options("remove-background") == {
        "method": ["auto", "isnet-general-use", "birefnet-general", "u2net", "u2net_human_seg", "isnet-anime"]
    }
    assert tool_params.select_options("text-select") == {
        "prompt-mode": ["clip-points", "owlv2-boxes"],
        "mask-decoder": ["mobile-sam", "hq-sam-tiny", "hq-sam-vit-b", "hq-sam-vit-l", "hq-sam-vit-h"],
    }
    assert tool_params.select_options("randomize-filters") == {}
