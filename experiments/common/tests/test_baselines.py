"""One-factor-at-a-time and random search, on a synthetic 2-knob configuration and simulator."""

from __future__ import annotations

import copy

import pytest
from bo_engine import load_config

from common.baselines import constraints_met, one_factor_at_a_time, random_search, recommend

BASE = {
    "mode": "cold_start",
    "seed": 0,
    "inputs": [
        {"name": "a", "unit": "u", "low": 0.0, "high": 10.0},
        {"name": "b", "unit": "u", "low": 0.0, "high": 10.0},
    ],
    "u0": {"a": 5.0, "b": 5.0},
    "initial_box": {"a": [4.0, 6.0], "b": [4.0, 6.0]},
    "outputs": [
        {"name": "f", "unit": "u", "transform": "none", "noise": {"value": 0.1, "type": "absolute"}},
        {"name": "q", "unit": "u", "transform": "none", "noise": {"value": 0.1, "type": "absolute"}},
        {"name": "g", "unit": "u", "transform": "none", "noise": {"value": 0.1, "type": "absolute"}},
    ],
    "objective": {"output": "f", "direction": "minimise", "target": 0.0},
    "constraints": [
        {"output": "q", "sense": ">=", "limit": 0.0, "kind": "soft"},
        {"output": "g", "sense": "<=", "limit": 100.0, "kind": "hard"},
    ],
}


def config(**changes):
    raw = copy.deepcopy(BASE)
    raw.update(changes)
    return load_config(raw)


def bowl(setting, *, g_slope=0.0):
    """Minimum at (8, 2); q always met; g = g_slope · a."""
    a, b = setting["a"], setting["b"]
    return {"f": (a - 8.0) ** 2 + (b - 2.0) ** 2, "q": 1.0, "g": g_slope * a}


def path(log):
    return [(round(t["setting"]["a"], 9), round(t["setting"]["b"], 9)) for t in log["trials"]]


# ----------------------------------------------------------------- one-factor-at-a-time


def test_ofat_path_on_a_bowl():
    """Keep stepping while it improves; try down only if the first step up was not kept; halve
    the step after a cycle with no kept step, down to 2.5 % of the range; full budget."""
    log = one_factor_at_a_time(config(), bowl, 22)
    expected = [
        (5, 5),
        (6, 5), (7, 5), (8, 5), (9, 5),  # a up: kept ×3, then not kept (no step down after a kept step)
        (8, 6), (8, 4), (8, 3), (8, 2), (8, 1),  # b up not kept, so b down: kept ×3, then not kept
        (9, 2), (7, 2), (8, 3), (8, 1),  # a full cycle with no kept step: halve
        (8.5, 2), (7.5, 2), (8, 2.5), (8, 1.5),  # again: halve
        (8.25, 2), (7.75, 2), (8, 2.25), (8, 1.75),  # the minimum step is 2.5 % of the range
    ]
    assert path(log) == [pytest.approx(p) for p in expected]
    assert [t.get("step") for t in log["trials"]][1:] == [0.1] * 13 + [0.05] * 4 + [0.025] * 4
    assert [t["mode"] for t in log["trials"]] == ["u0"] + ["step"] * 21
    assert [t.get("kept") for t in log["trials"][1:10]] == [True, True, True, False, False, True, True, True, False]


def test_ofat_stays_at_the_minimum_step():
    log = one_factor_at_a_time(config(), bowl, 30)
    assert [t["step"] for t in log["trials"][22:]] == [0.025] * 8


def test_ofat_does_not_keep_a_step_that_misses_a_measured_constraint():
    log = one_factor_at_a_time(config(), lambda s: bowl(s, g_slope=10.0) | {"g": 10.0 * s["a"] + 35.0}, 6)
    # g ≤ 100 ⇔ a ≤ 6.5: the step to a = 7 improves f but misses g, so it is not kept
    assert path(log)[:4] == [pytest.approx(p) for p in [(5, 5), (6, 5), (7, 5), (6, 6)]]
    assert [t.get("kept") for t in log["trials"][1:3]] == [True, False]


def test_ofat_skips_a_step_outside_the_box_without_a_trial():
    cfg = config(u0={"a": 10.0, "b": 5.0}, initial_box={"a": [9.0, 10.0], "b": [4.0, 6.0]})
    log = one_factor_at_a_time(cfg, bowl, 3)
    assert path(log) == [pytest.approx(p) for p in [(10, 5), (9, 5), (8, 5)]]  # a = 11 is skipped


def test_ofat_maximise():
    cfg = config(objective={"output": "f", "direction": "maximise", "target": 0.0})
    log = one_factor_at_a_time(cfg, lambda s: bowl(s) | {"f": -bowl(s)["f"]}, 5)
    assert path(log) == [pytest.approx(p) for p in [(5, 5), (6, 5), (7, 5), (8, 5), (9, 5)]]


# ----------------------------------------------------------------- random search


def test_random_search_starts_at_u0_stays_in_the_box_and_is_seeded():
    cfg = config()
    log = random_search(cfg, bowl, 25, seed=4)
    assert len(log["trials"]) == 25 and log["trials"][0]["setting"] == cfg.u0
    assert [t["mode"] for t in log["trials"]] == ["u0"] + ["random"] * 24
    assert all(0.0 <= t["setting"][k] <= 10.0 for t in log["trials"] for k in "ab")
    assert path(random_search(cfg, lambda s: {"f": 0.0, "q": 1.0, "g": 0.0}, 25, seed=4)) == path(log)  # draws don't depend on outputs
    assert path(random_search(cfg, bowl, 25, seed=5)) != path(log)


# ----------------------------------------------------------------- the recommendation rule


def test_recommendation_is_the_best_measured_setting_meeting_every_constraint():
    cfg = config()
    outs = iter(
        [
            {"f": 5.0, "q": 1.0, "g": 0.0},
            {"f": 1.0, "q": -1.0, "g": 0.0},  # best f, misses the soft constraint
            {"f": 2.0, "q": 1.0, "g": 101.0},  # misses the hard constraint
            {"f": 3.0, "q": 1.0, "g": None},  # missing reading: not met
            {"f": 4.0, "q": 1.0, "g": 50.0},
            {"f": 4.0, "q": 1.0, "g": 50.0},  # a tie goes to the earlier trial
        ]
    )
    log = random_search(cfg, lambda s: next(outs), 6, seed=0)
    assert [e["recommendation"]["trial"] for e in log["after_trial"]] == [1, 1, 1, 1, 5, 5]
    rec = log["after_trial"][-1]["recommendation"]
    assert rec["setting"] == log["trials"][4]["setting"] and rec["measured"] == log["trials"][4]["outputs"]


def test_no_recommendation_when_no_trial_meets_the_constraints():
    cfg = config()
    log = random_search(cfg, lambda s: {"f": 1.0, "q": -1.0, "g": 0.0}, 3, seed=0)
    assert all(e["recommendation"] == {"trial": None, "flag": "no_feasible_trial"} for e in log["after_trial"])
    assert recommend(cfg, []) == {"trial": None, "flag": "no_feasible_trial"}
    assert not constraints_met(cfg, {"f": 0.0, "q": 0.0})  # g missing
    assert constraints_met(cfg, {"f": 0.0, "q": 0.0, "g": 100.0})  # limits are inclusive
