"""Stop signals."""

from __future__ import annotations

import pytest

from bo_engine.config import load_config
from bo_engine.stopping import (
    SIGNALS,
    Stagnation,
    budget_used,
    fired,
    little_left_to_gain,
    stop_signals,
    target_reached,
    update_stagnation,
)
from bo_engine.trials import EXPLOIT, EXPLORE, EXPLORE_FALLBACK, INITIAL, SAFE_SET_EMPTY, make_record


@pytest.fixture
def cfg(make_config):
    return load_config(make_config())  # f (log) minimise, target 0.5; s >= 10 soft; h <= 50 hard


def rec(cfg, n, f, s=11.0, h=40.0, mode=EXPLOIT):
    return make_record(cfg, n, {"a": 5.0, "b": 0.0}, {"f": f, "s": s, "h": h}, mode)[0]


# ----------------------------------------------------------------- signals 1 and 2


def test_target_reached_needs_a_measured_objective_and_every_constraint_met(cfg):
    t = cfg.objective.target
    above, below = 1.5 * t, 0.9 * t
    assert not target_reached(cfg, [rec(cfg, 1, above)])
    assert target_reached(cfg, [rec(cfg, 1, above), rec(cfg, 2, t)])  # ≤ target
    assert not target_reached(cfg, [rec(cfg, 1, below, s=9.0)])  # soft constraint missed
    assert not target_reached(cfg, [rec(cfg, 1, below, h=51.0)])  # hard constraint missed
    assert not target_reached(cfg, [rec(cfg, 1, below, s=None)])  # missing reading: not met
    assert not target_reached(cfg, [rec(cfg, 1, None)])  # no measured objective


def test_target_reached_for_maximise(make_config):
    cfg = load_config(make_config(edit=lambda c: c["objective"].update(direction="maximise", target=3.0)))
    assert not target_reached(cfg, [rec(cfg, 1, 2.9)])
    assert target_reached(cfg, [rec(cfg, 1, 3.0)])  # ≥ target


def test_budget_used(cfg, make_config):
    assert not budget_used(cfg, 29) and budget_used(cfg, 30)  # max_trials default 30
    timed = load_config(make_config(time_budget=2.0))
    assert not budget_used(timed, 5, elapsed_hours=1.9) and budget_used(timed, 5, elapsed_hours=2.0)
    assert not budget_used(cfg, 5, elapsed_hours=1000.0)  # no time budget by default


# ----------------------------------------------------------------- signal 3


def test_little_left_to_gain(cfg):
    assert little_left_to_gain(cfg, None) is None  # not computed with an empty safe set
    assert little_left_to_gain(cfg, -4.7) == {"active": True, "max_log_ei": -4.7, "threshold": -4.6}
    assert little_left_to_gain(cfg, -4.5)["active"] is False


# ----------------------------------------------------------------- signal 4


@pytest.mark.parametrize("mode", [EXPLORE, SAFE_SET_EMPTY, INITIAL])
def test_s_other_modes_leave_the_streak_unchanged(cfg, mode):
    state = Stagnation(streak=3, reference=0.5)
    assert update_stagnation(cfg, state, mode, 0.1) == state  # even a large improvement
    assert update_stagnation(cfg, state, mode, 0.9) == state


@pytest.mark.parametrize("mode", [EXPLOIT, EXPLORE_FALLBACK])
def test_streak_updates_after_exploit_and_explore_fallback(cfg, mode):
    state = Stagnation(streak=3, reference=0.5)
    assert update_stagnation(cfg, state, mode, 0.495) == Stagnation(4, 0.5)  # within min_improvement
    assert update_stagnation(cfg, state, mode, 0.48) == Stagnation(0, 0.48)  # beats it by > 0.01: reset
    assert update_stagnation(cfg, state, mode, 0.6) == Stagnation(4, 0.5)  # worse
    assert update_stagnation(cfg, state, mode, None) == Stagnation(4, 0.5)  # no recommendation
    assert update_stagnation(cfg, Stagnation(0, None), mode, 0.7) == Stagnation(0, 0.7)  # first reference


def test_streak_direction_for_maximise(make_config):
    cfg = load_config(make_config(edit=lambda c: c["objective"].update(direction="maximise")))
    state = Stagnation(streak=1, reference=0.5)
    assert update_stagnation(cfg, state, EXPLOIT, 0.52) == Stagnation(0, 0.52)
    assert update_stagnation(cfg, state, EXPLOIT, 0.48) == Stagnation(2, 0.5)


def test_stagnation_signal_and_all_four_signals(cfg):
    assert Stagnation(4, 0.5).signal(cfg) == {"active": False, "streak": 4}
    assert Stagnation(5, 0.5).signal(cfg) == {"active": True, "streak": 5}  # k_stagnation default 5
    signals = stop_signals(cfg, [rec(cfg, 1, 0.9 * cfg.objective.target)], Stagnation(2, 0.5), little_left={"active": False})
    assert signals == {
        "target_reached": True,
        "budget_used": False,
        "little_left_to_gain": {"active": False},
        "stagnation": {"active": False, "streak": 2},
    }


def test_fired_lists_the_active_signals_in_the_order_of_section_11():
    signals = {
        "target_reached": True,
        "budget_used": False,
        "little_left_to_gain": None,  # not computed: not active
        "stagnation": {"active": True, "streak": 5},
    }
    assert fired(signals) == ["target_reached", "stagnation"]
    assert fired({"little_left_to_gain": {"active": True, "max_log_ei": -5.0, "threshold": -4.6}}) == ["little_left_to_gain"]
    assert fired({}) == [] and SIGNALS == ("target_reached", "budget_used", "little_left_to_gain", "stagnation")
