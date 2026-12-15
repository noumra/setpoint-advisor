"""Input normalisation and box checks."""

from __future__ import annotations

import pytest
import torch

from bo_engine.config import load_config
from bo_engine.space import (
    DTYPE,
    clip_to_box,
    float64_default,
    from_unit,
    in_box,
    initial_box_unit,
    to_unit,
    unit_bounds,
)


@pytest.fixture
def cfg(make_config):
    return load_config(make_config())


def test_unit_bounds_are_float64(cfg):
    b = unit_bounds(cfg.d)
    assert b.dtype == DTYPE == torch.float64 and b.tolist() == [[0.0, 0.0], [1.0, 1.0]]


def test_formula(cfg):
    # x_norm = (x − low) / (high − low) per knob, with the search-box bounds
    assert to_unit(cfg, {"a": 2.5, "b": 0.5}) == pytest.approx([0.25, 0.75])
    assert to_unit(cfg, {"a": 0.0, "b": 1.0}) == [0.0, 1.0]


def test_g_round_trip_returns_same_setting(cfg):
    g = torch.Generator().manual_seed(0)
    lows = torch.tensor([i.low for i in cfg.inputs], dtype=DTYPE)
    highs = torch.tensor([i.high for i in cfg.inputs], dtype=DTYPE)
    for _ in range(200):
        x = lows + torch.rand(cfg.d, generator=g, dtype=DTYPE) * (highs - lows)
        settings = dict(zip(cfg.knob_names, x.tolist()))
        back = from_unit(cfg, to_unit(cfg, settings))
        for k in cfg.knob_names:
            assert back[k] == pytest.approx(settings[k], rel=0, abs=1e-12)


def test_g_from_unit_never_leaves_search_box(cfg):
    # Round-off just outside the unit box is clipped: a setting outside the box is never proposed.
    s = from_unit(cfg, [1.0 + 1e-15, -1e-15])
    assert in_box(s, cfg.search_box)


def test_box_helpers(cfg):
    assert in_box({"a": 10.0, "b": -1.0}, cfg.search_box)  # bounds inclusive
    assert not in_box({"a": 10.5, "b": 0.0}, cfg.search_box) and not in_box({"a": 0.0, "b": -1.5}, cfg.search_box)
    assert clip_to_box({"a": 10.5, "b": -2.0}, cfg.search_box) == {"a": 10.0, "b": -1.0}


def test_initial_box_unit(cfg):
    lo, hi = initial_box_unit(cfg)
    assert lo == pytest.approx([0.4, 0.4]) and hi == pytest.approx([0.6, 0.6])


def test_float64_default_restores_the_previous_default_even_on_error():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        with pytest.raises(RuntimeError):
            with float64_default():
                assert torch.get_default_dtype() == torch.float64 and torch.zeros(1).dtype == DTYPE
                raise RuntimeError("inside the block")
        assert torch.get_default_dtype() == torch.float32
    finally:
        torch.set_default_dtype(before)
