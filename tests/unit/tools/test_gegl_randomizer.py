"""Unit tests for the GIMP-agnostic GEGL filter planner."""

import random
from collections import Counter

import pytest

from thm_gimp_toolset.tools import gegl_randomizer
from thm_gimp_toolset.tools.gegl_randomizer import (
    CATALOGUE,
    CATEGORY_ORDER,
    MAX_OPERATIONS,
    MIN_OPERATIONS,
    plan,
)

SPECS = {spec.operation: spec for spec in CATALOGUE}
SEEDS = range(500)


def _plan(seed, short_side=1000, intensity=1.0, catalogue=CATALOGUE):
    return plan(random.Random(seed), short_side, intensity, catalogue)


def _param(operation, name):
    return next(param for param in SPECS[operation].params if param.name == name)


def _expected_bounds(param, short_side, intensity):
    """(low, high) of ``param`` after relative scaling, intensity and minimum."""
    bounds = []
    for value in (param.low, param.high):
        if param.relative:
            value *= short_side
        if param.neutral is not None:
            value = param.neutral + intensity * (value - param.neutral)
        if param.minimum is not None:
            value = max(value, param.minimum)
        bounds.append(value)
    low, high = sorted(bounds)
    if param.kind is int:
        low, high = round(low), round(high)
    return low, high


def test_catalogue_categories_are_known_and_operations_unique():
    assert {spec.category for spec in CATALOGUE} <= set(CATEGORY_ORDER)
    assert len(SPECS) == len(CATALOGUE)


def test_plans_obey_count_category_and_order_rules():
    for seed in SEEDS:
        planned = _plan(seed)
        categories = [SPECS[op.operation].category for op in planned]

        assert MIN_OPERATIONS <= len(planned) <= MAX_OPERATIONS
        assert len(set(categories)) == len(categories)
        assert categories == sorted(categories, key=CATEGORY_ORDER.index)


def test_operation_count_is_uniform_over_one_to_four():
    counts = Counter(len(_plan(seed)) for seed in range(4000))

    assert set(counts) == set(range(MIN_OPERATIONS, MAX_OPERATIONS + 1))
    # Each count's expected share is 1/4 (1000 of 4000); allow sampling noise.
    assert all(850 <= n <= 1150 for n in counts.values()), counts


def test_same_seed_gives_same_plan_and_seeds_differ():
    assert _plan(7) == _plan(7)
    assert len({repr(_plan(seed)) for seed in range(50)}) > 40


@pytest.mark.parametrize("intensity", [0.1, 0.5, 1.0])
@pytest.mark.parametrize("short_side", [64, 1000, 6000])
def test_sampled_values_stay_within_catalogue_ranges(short_side, intensity):
    for seed in SEEDS:
        for op in _plan(seed, short_side, intensity):
            spec = SPECS[op.operation]
            for name, value in spec.fixed.items():
                assert op.properties[name] == value
            for param in spec.params:
                value = op.properties[param.name]
                for alias in param.aliases:
                    assert op.properties[alias] == value
                if param.kind is bool:
                    assert isinstance(value, bool)
                elif param.kind == "seed":
                    assert 0 <= value < 2**31
                else:
                    scale = 1.0 if spec.intensity_via_opacity else intensity
                    low, high = _expected_bounds(param, short_side, scale)
                    assert low - 1e-9 <= value <= high + 1e-9, (op.operation, param.name, value)
                    if param.kind is int:
                        assert isinstance(value, int)


def test_low_intensity_stays_near_neutral():
    for seed in SEEDS:
        for op in _plan(seed, intensity=0.1):
            spec = SPECS[op.operation]
            if spec.intensity_via_opacity:
                assert op.opacity == 0.1
                continue
            for param in spec.params:
                if param.neutral is None or param.minimum is not None or param.kind is int:
                    continue
                full_low, full_high = _expected_bounds(param, 1000, 1.0)
                span = max(abs(full_low - param.neutral), abs(full_high - param.neutral))
                assert abs(op.properties[param.name] - param.neutral) <= 0.1 * span + 1e-9


def test_pixel_sizes_scale_with_layer_and_respect_minimums():
    blur = _param("gegl:gaussian-blur", "std-dev-x")
    pixelize = _param("gegl:pixelize", "size-x")

    assert _expected_bounds(blur, 100, 1.0) == (0.5, 0.5)
    assert _expected_bounds(pixelize, 100, 1.0) == (2, 2)
    for seed in SEEDS:
        for op in _plan(seed, short_side=100):
            if op.operation == "gegl:gaussian-blur":
                assert op.properties["std-dev-x"] == 0.5
            if op.operation == "gegl:pixelize":
                assert op.properties["size-x"] == 2
    big = [op for seed in SEEDS for op in _plan(seed, short_side=6000)
           if op.operation == "gegl:pixelize"]
    assert big and all(18 <= op.properties["size-x"] <= 60 for op in big)


def test_reduced_catalogue_caps_count_and_keeps_rules():
    catalogue = [SPECS["gegl:saturation"], SPECS["gegl:sepia"], SPECS["gegl:vignette"]]

    for seed in SEEDS:
        planned = _plan(seed, catalogue=catalogue)
        categories = [SPECS[op.operation].category for op in planned]
        assert 1 <= len(planned) <= 2
        assert len(set(categories)) == len(categories)


def test_labels_name_operation_and_omit_seed():
    for seed in SEEDS:
        for op in _plan(seed):
            assert op.label.split()[0] == op.operation.split(":", 1)[1]
            assert "seed=" not in op.label


@pytest.mark.parametrize("intensity", [0.0, 0.05, 1.5])
def test_intensity_out_of_range_is_rejected(intensity):
    with pytest.raises(ValueError):
        _plan(1, intensity=intensity)


def test_empty_catalogue_is_rejected():
    with pytest.raises(ValueError):
        _plan(1, catalogue=[])


def test_plan_uses_only_the_given_rng(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("module-level random used")

    monkeypatch.setattr(random, "random", fail)
    monkeypatch.setattr(random, "uniform", fail)
    monkeypatch.setattr(random, "randint", fail)
    monkeypatch.setattr(random, "choice", fail)

    assert gegl_randomizer.plan(random.Random(3), 500, 1.0)
