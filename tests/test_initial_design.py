"""Initial design: u0, then a seeded Latin hypercube in initial_box."""

from __future__ import annotations

import pytest

from bo_engine.config import load_config
from bo_engine.initial_design import draw_block, initial_point
from bo_engine.space import in_box, initial_box_unit


@pytest.fixture
def cfg(example_config_path):
    return load_config(example_config_path)


def test_trial_one_is_u0(cfg):
    block = draw_block(cfg, first_trial=2, n=cfg.n_initial)
    settings, unit = initial_point(cfg, [block], 1)
    assert settings == cfg.u0
    assert unit == pytest.approx([0.5, 0.5, 0.5])


def test_lhs_points_lie_in_initial_box(cfg, make_config):
    for c in (cfg, load_config(make_config())):
        blocks = [draw_block(c, 2, c.n_initial)]
        for t in range(2, c.n_initial_trials + 1):
            settings, _ = initial_point(c, blocks, t)
            assert in_box(settings, c.initial_box)  # the initial design never leaves initial_box
            assert in_box(settings, c.search_box)


def test_one_point_per_stratum(cfg):
    # Latin hypercube: in every knob, each of the n equal slices of initial_box holds one point.
    n = cfg.n_initial
    block = draw_block(cfg, 2, n)
    lo, hi = initial_box_unit(cfg)
    for j in range(cfg.d):
        strata = sorted(int((p[j] - lo[j]) / (hi[j] - lo[j]) * n) for p in block["points_unit"])
        assert strata == list(range(n))


def test_same_seed_same_points_and_other_seed_other_points(cfg, make_config):
    a = draw_block(cfg, 2, cfg.n_initial)
    assert a == draw_block(cfg, 2, cfg.n_initial)
    other = load_config({**cfg.to_dict(), "seed": cfg.seed + 1})
    assert draw_block(other, 2, other.n_initial)["points_unit"] != a["points_unit"]


def test_extension_block_is_a_new_draw(cfg):
    # Extra initial points after raising n_initial are a new seeded LHS (first trial 8 here).
    first = draw_block(cfg, 2, cfg.n_initial)
    extra = draw_block(cfg, 2 + cfg.n_initial, 2)
    assert extra["first_trial"] == 8 and extra["n"] == 2
    s, _ = initial_point(cfg, [first, extra], 9)
    assert in_box(s, cfg.initial_box)
    assert extra["points_unit"][0] not in first["points_unit"]


def test_trial_outside_design_raises(cfg):
    with pytest.raises(ValueError):
        initial_point(cfg, [draw_block(cfg, 2, cfg.n_initial)], 2 + cfg.n_initial)
