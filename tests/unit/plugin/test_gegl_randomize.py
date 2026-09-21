"""Unit tests for randomize_filters: applying planned GEGL filters through the GIMP API."""

import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests import gi_stub
from thm_gimp_toolset.plugin import gegl_randomize
from thm_gimp_toolset.plugin.gegl_randomize import MAX_SEED, RandomizeError, randomize_filters
from thm_gimp_toolset.tools.gegl_randomizer import CATALOGUE, plan

SPECS = {spec.operation: spec for spec in CATALOGUE}
WIDTH, HEIGHT = 800, 600


@pytest.fixture
def gegl():
    """
    Configure the Gimp mock as GIMP 3.2 with every catalogue operation.
    Set ``.available`` / ``.pspecs`` (operation -> list of pspecs) to change
    what GEGL reports; ``.filters`` records each created filter.
    """
    state = SimpleNamespace(
        available=set(SPECS),
        pspecs={op: _pspecs(spec.property_names()) for op, spec in SPECS.items()},
        filters=[],
    )
    gimp = gi_stub.Gimp
    gimp.version.return_value = "3.2.6"
    gimp.DrawableFilter.operation_get_available.side_effect = lambda: sorted(state.available)
    gimp.DrawableFilter.operation_get_pspecs.side_effect = lambda op: state.pspecs[op]

    def new_filter(layer, operation, label):
        drawable_filter = MagicMock(name=operation)
        drawable_filter.layer, drawable_filter.operation, drawable_filter.label = layer, operation, label
        state.filters.append(drawable_filter)
        return drawable_filter

    gimp.DrawableFilter.new.side_effect = new_filter
    return state


def _pspecs(names, minimum=None, maximum=None):
    return [SimpleNamespace(name=name, minimum=minimum, maximum=maximum) for name in names]


def _layer():
    layer = MagicMock(name="layer")
    layer.get_width.return_value = WIDTH
    layer.get_height.return_value = HEIGHT
    layer.is_layer.return_value = True
    return layer


def _properties(drawable_filter):
    return {call.args[0]: call.args[1] for call in drawable_filter.get_config().set_property.call_args_list}


def _randomize(image=None, layer=None, **kwargs):
    kwargs.setdefault("seed", 1234)
    image = image or MagicMock(name="image")
    layer = layer or _layer()
    return image, layer, randomize_filters(image, layer, **kwargs)


def test_applies_the_seeded_plan_to_a_new_layer(gegl):
    image, layer, result = _randomize(seed=1234, intensity=0.8)

    expected = plan(random.Random(1234), min(WIDTH, HEIGHT), 0.8, CATALOGUE)
    assert result.seed == 1234
    assert result.applied == expected
    assert result.layer is layer.copy.return_value
    result.layer.set_name.assert_called_once_with("Randomized (seed 1234)")
    image.insert_layer.assert_called_once_with(
        result.layer, layer.get_parent.return_value, image.get_item_position.return_value
    )
    assert [(f.layer, f.operation, f.label) for f in gegl.filters] == [
        (result.layer, op.operation, op.label) for op in expected
    ]
    for drawable_filter, op in zip(gegl.filters, expected):
        assert _properties(drawable_filter) == op.properties
        drawable_filter.set_opacity.assert_called_once_with(op.opacity)
        result.layer.append_filter.assert_any_call(drawable_filter)
    result.layer.merge_filter.assert_not_called()


def test_merge_filters_bakes_each_filter(gegl):
    _, _, result = _randomize(merge_filters=True)

    assert result.layer.merge_filter.call_count == len(gegl.filters)
    result.layer.append_filter.assert_not_called()


def test_without_new_layer_filters_the_original(gegl):
    image, layer, result = _randomize(new_layer=False)

    assert result.layer is layer
    layer.copy.assert_not_called()
    image.insert_layer.assert_not_called()
    assert all(f.layer is layer for f in gegl.filters)


def test_run_is_one_undo_group_even_on_failure(gegl):
    gi_stub.Gimp.DrawableFilter.new.side_effect = RuntimeError("filter failed")
    image = MagicMock(name="image")

    with pytest.raises(RuntimeError):
        _randomize(image=image)

    image.undo_group_start.assert_called_once()
    image.undo_group_end.assert_called_once()


def test_seed_zero_picks_and_returns_a_fresh_seed(gegl):
    _, _, result = _randomize(seed=0)

    assert 1 <= result.seed <= MAX_SEED
    assert result.applied == plan(random.Random(result.seed), min(WIDTH, HEIGHT), 1.0, CATALOGUE)


def test_indexed_image_is_rejected(gegl):
    image = MagicMock(name="image")
    image.get_base_type.return_value = gi_stub.Gimp.ImageBaseType.INDEXED

    with pytest.raises(RandomizeError, match="Indexed"):
        _randomize(image=image)
    image.undo_group_start.assert_not_called()


def test_non_layer_drawable_is_rejected(gegl):
    layer = _layer()
    layer.is_layer.return_value = False

    with pytest.raises(RandomizeError, match="layers"):
        _randomize(layer=layer)


@pytest.mark.parametrize("version", ["3.0.4", "2.10.38", "unknown"])
def test_gimp_before_3_2_is_rejected(gegl, version):
    gi_stub.Gimp.version.return_value = version

    with pytest.raises(RandomizeError, match="GIMP"):
        _randomize()
    assert gegl.filters == []


@pytest.mark.parametrize("kwargs", [{"intensity": 0.0}, {"intensity": 1.1}, {"seed": -1}, {"seed": MAX_SEED + 1}])
def test_out_of_range_arguments_are_rejected(gegl, kwargs):
    with pytest.raises(ValueError):
        _randomize(**kwargs)


def test_operations_missing_from_gegl_are_never_planned(gegl):
    gegl.available.discard("gegl:sepia")
    gegl.pspecs["gegl:hue-chroma"] = _pspecs(["hue", "chroma"])  # no "lightness"

    used = set()
    for seed in range(1, 200):
        used.update(op.operation for op in _randomize(seed=seed)[2].applied)

    assert not used & {"gegl:sepia", "gegl:hue-chroma"}
    assert "gegl:saturation" in used


def test_no_usable_operations_is_an_error(gegl):
    gegl.available.clear()

    with pytest.raises(RandomizeError, match="None of the GEGL operations"):
        _randomize()


def test_values_are_clamped_to_gegl_limits(gegl):
    gegl.pspecs = {
        op: _pspecs(spec.property_names(), minimum=0, maximum=0.5) for op, spec in SPECS.items()
    }

    for seed in range(1, 100):
        gegl.filters.clear()
        _, _, result = _randomize(seed=seed)
        for drawable_filter, op in zip(gegl.filters, result.applied):
            for name, value in _properties(drawable_filter).items():
                assert type(value) is type(op.properties[name])
                if not isinstance(value, bool):
                    assert 0 <= value <= 0.5


def test_pspecs_are_read_from_a_value_array(gegl):
    items = _pspecs(["a", "b"])
    value_array = MagicMock(name="value_array")
    value_array.length.return_value = len(items)
    value_array.index.side_effect = items.__getitem__
    gi_stub.Gimp.DrawableFilter.operation_get_pspecs.side_effect = lambda op: value_array

    assert set(gegl_randomize._pspecs("gegl:anything")) == {"a", "b"}
