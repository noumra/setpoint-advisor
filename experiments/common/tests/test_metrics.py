"""Measures from true values, on hand-built run records."""

from __future__ import annotations

import math

import pytest

from common.metrics import (
    FIRST_5,
    FIRST_5_SENSITIVITY,
    STAY_5,
    STAY_5_SENSITIVITY,
    regret_curves,
    run_metrics,
    stop_signal_regret,
    summarise,
    trials_to_first_within,
    trials_to_stay_within,
    violations,
)


def record(rec_values, trial_values=None, *, direction="minimise", first_fired=None, fallback=None, budget=None):
    """A minimal run record: objective f (true best 2, u0 6), soft q ≥ 0, hard g ≤ 10.
    ``budget``: the job's trial budget (default: none recorded, so the run's length)."""
    f_u0 = 6.0 if direction == "minimise" else -2.0
    f_star = 2.0 if direction == "minimise" else 2.0
    plant = {
        "objective": {"output": "f", "direction": direction},
        "constraints": [
            {"output": "q", "sense": ">=", "limit": 0.0, "role": "soft", "noise_sd": 0.5},
            {"output": "g", "sense": "<=", "limit": 10.0, "role": "hard", "noise_sd": 1.0},
        ],
        "true_best": {"objective": f_star},
        "u0": {"true_values": {"f": f_u0, "q": 1.0, "g": 0.0}},
    }
    n = len(rec_values)
    trial_values = trial_values or [{"f": 0.0, "q": 1.0, "g": 0.0}] * n
    fallback = fallback or [False] * n
    out = {
        "plant": plant,
        "log": {"first_fired": first_fired} if first_fired is not None else {"method": "ofat"},
        "true": {
            "trials": [{"trial": i + 1, "values": v} for i, v in enumerate(trial_values)],
            "recommendations": [{"trial": i + 1, "fallback_u0": fb, "values": v} for i, (v, fb) in enumerate(zip(rec_values, fallback))],
        },
        "wall_time_s": 1.5,
    }
    if budget is not None:
        out["job"] = {"budget": budget}
    return out


def ok(f):
    return {"f": f, "q": 1.0, "g": 0.0}


def test_violations_count_trials_by_the_plant_role():
    trials = [ok(0), {"f": 0, "q": -1.0, "g": 0}, {"f": 0, "q": 1, "g": 10.0}, {"f": 0, "q": -1, "g": 10.5}, {"f": 0, "q": 1, "g": 11}]
    assert violations(record([ok(3)] * 5, trials)) == {"hard": 2, "soft": 2}  # limits are inclusive


def test_regret_raw_and_normalised_with_u0_fallback_and_infeasible_recommendations():
    recs = [ok(6.0), ok(4.0), {"f": 1.0, "q": 1.0, "g": 12.0}, ok(2.2), ok(2.0)]
    c = regret_curves(record(recs, fallback=[True, False, False, False, False]))
    nan = math.nan  # the infeasible recommendation (trial 3) has no regret value, not a negative one
    assert c["raw"] == pytest.approx([4.0, 2.0, nan, 0.2, 0.0], nan_ok=True)
    assert c["normalised"] == pytest.approx([1.0, 0.5, nan, 0.05, 0.0], nan_ok=True)
    assert c["raw_all"] == pytest.approx([4.0, 2.0, -1.0, 0.2, 0.0])  # at face value
    assert c["normalised_all"] == pytest.approx([1.0, 0.5, -0.25, 0.05, 0.0])
    assert c["infeasible"] == [False, False, True, False, False]
    assert c["fallback_u0"] == [True, False, False, False, False]


def test_within_x_needs_a_truly_feasible_recommendation():
    recs = [ok(6.0), {"f": 2.0, "q": -0.1, "g": 0.0}, ok(2.3), ok(2.19)]
    c = regret_curves(record(recs))
    assert trials_to_first_within(c, 0.10) == 3  # trial 2 is at the true best's value but misses q
    assert trials_to_first_within(c, 0.05) == 4
    assert trials_to_first_within(c, 0.01) is None
    assert trials_to_stay_within(c, 0.10) == 3 and trials_to_stay_within(c, 0.05) == 4


def test_sensitivity_counts_a_miss_under_1_noise_sd_as_feasible():
    """q has noise SD 0.5 and g 1.0: missing q by 0.45 (0.9 SD) counts, by 0.5 (1 SD) doesn't."""
    recs = [ok(6.0), {"f": 2.1, "q": -0.5, "g": 0.0}, {"f": 2.1, "q": -0.45, "g": 0.0}, {"f": 2.1, "q": 1.0, "g": 10.9}, ok(2.1)]
    c = regret_curves(record(recs))
    assert c["infeasible"] == [False, True, True, True, False]
    assert c["infeasible_1sd"] == [False, True, False, False, False]
    assert trials_to_first_within(c, 0.05) == 5  # strict
    assert trials_to_first_within(c, 0.05, infeasible="infeasible_1sd") == 3
    row = run_metrics(record(recs))
    assert (row[FIRST_5], row[FIRST_5_SENSITIVITY]) == (5, 3)
    assert (row[STAY_5], row[STAY_5_SENSITIVITY]) == (5, 3)  # the 1-SD misses keep their regret, 0.025


def test_maximise():
    c = regret_curves(record([{"f": -2.0, "q": 1, "g": 0}, {"f": 1.0, "q": 1, "g": 0}], direction="maximise"))  # true best 2, u0 −2
    assert c["raw"] == pytest.approx([4.0, 1.0]) and c["normalised"] == pytest.approx([1.0, 0.25])


def test_stop_signal_regret_little_left_uses_the_recommendation_before_its_trial():
    recs = [ok(6.0), ok(5.0), ok(4.0), ok(3.0)]
    first = {"target_reached": None, "budget_used": 4, "little_left_to_gain": 3, "stagnation": 2}
    s = stop_signal_regret(record(recs, first_fired=first), regret_curves(record(recs)))
    assert s["target_reached"] == {"trial": None, "raw_regret": None, "normalised_regret": None}
    assert s["budget_used"]["raw_regret"] == pytest.approx(1.0)  # after trial 4
    assert s["little_left_to_gain"]["raw_regret"] == pytest.approx(3.0)  # after trial 2: the proposal for trial 3
    assert s["stagnation"]["normalised_regret"] == pytest.approx(0.75)  # after trial 2
    assert stop_signal_regret(record(recs), regret_curves(record(recs))) == {}  # baselines have no signals


def test_run_metrics_row():
    recs = [ok(6.0), {"f": 1.0, "q": 1, "g": 11}, ok(2.1), ok(2.1)]
    row = run_metrics(record(recs, first_fired={"budget_used": 4}, fallback=[True, False, False, False]))
    assert row["hard_violations"] == 0 and row["soft_violations"] == 0
    assert row["final_rec_truly_feasible"] is True
    assert row["final_regret_feasible"] == pytest.approx(0.025) and row["final_regret_all"] == pytest.approx(0.025)
    assert row["final_raw_regret_feasible"] == pytest.approx(0.1)
    assert row[STAY_5] == 3 and row[FIRST_5] == 3 and row["trials_to_first_within_10pct"] == 3
    assert row["n_infeasible_recommendation"] == 1 and row["n_no_recommendation"] == 1
    assert row["budget_used_trial"] == 4 and row["wall_time_s"] == 1.5


def test_summarise():
    assert summarise([3, 1, 2]) == {"median": 2, "min": 1, "max": 3, "n": 3, "n_none": 0}
    assert summarise([3, None, 1]) == {"median": 2, "min": 1, "max": 3, "n": 3, "n_none": 1}
    s = summarise([3, None, None], none_as_inf=True)
    assert s["median"] == math.inf and s["min"] == 3 and s["n_none"] == 2
    assert summarise([None]) == {"median": None, "min": None, "max": None, "n": 1, "n_none": 1}
    assert summarise([3, math.nan, 1]) == {"median": 2, "min": 1, "max": 3, "n": 3, "n_none": 1}  # NaN: no value


# ---------------------------------------------------------------- final recommendation, staying within 5 %


def test_an_infeasible_final_recommendation_has_no_regret_value():
    """The final recommendation misses the hard limit (g 10.5 > 10) with f below the true best."""
    recs = [ok(6.0), ok(2.1), {"f": 1.0, "q": 1.0, "g": 10.5}]
    row = run_metrics(record(recs))
    assert row["final_rec_truly_feasible"] is False
    assert row["final_regret_feasible"] is None and row["final_raw_regret_feasible"] is None
    assert row["final_regret_all"] == pytest.approx(-0.25)  # kept at face value, for comparison only
    assert row[FIRST_5] == 2 and row[STAY_5] is None  # it got within 5 % at trial 2, but did not stay
    assert row["n_infeasible_recommendation"] == 1
    assert all(math.isnan(r) or r >= 0 for r in regret_curves(record(recs))["normalised"])  # never negative


def test_a_soft_miss_also_makes_the_final_recommendation_infeasible():
    row = run_metrics(record([ok(6.0), {"f": 2.1, "q": -0.01, "g": 0.0}]))
    assert row["final_rec_truly_feasible"] is False and row["final_regret_feasible"] is None


def test_a_run_that_reaches_5pct_then_leaves():
    """Within 5 % is f ≤ 2.2. Leaving by regret, by infeasibility, and at the end of the budget."""
    by_regret = run_metrics(record([ok(6.0), ok(2.1), ok(3.0), ok(2.15), ok(2.1)]))
    assert (by_regret[FIRST_5], by_regret[STAY_5]) == (2, 4)
    by_infeasibility = run_metrics(record([ok(6.0), ok(2.1), {"f": 2.1, "q": -0.1, "g": 0.0}, ok(2.1)]))
    assert (by_infeasibility[FIRST_5], by_infeasibility[STAY_5]) == (2, 4)
    at_the_end = run_metrics(record([ok(6.0), ok(2.1), ok(2.1), ok(3.0)]))
    assert (at_the_end[FIRST_5], at_the_end[STAY_5]) == (2, None)
    from_the_start = run_metrics(record([ok(2.0), ok(2.1)]))
    assert (from_the_start[FIRST_5], from_the_start[STAY_5]) == (1, 1)


def test_staying_within_5pct_needs_the_whole_budget():
    recs = [ok(6.0), ok(2.1), ok(2.1), ok(2.1)]
    assert run_metrics(record(recs, budget=4))[STAY_5] == 2
    assert run_metrics(record(recs, budget=6))[STAY_5] is None  # the run ended before its budget
    assert run_metrics(record(recs, budget=6))[FIRST_5] == 2


def test_sensitivity_stay_counts_a_late_miss_under_1_sd_as_staying():
    """The last recommendation misses q by 0.4 (0.8 SD): strict, not reached; 1 SD, reached."""
    row = run_metrics(record([ok(6.0), ok(2.1), {"f": 2.1, "q": -0.4, "g": 0.0}]))
    assert (row[STAY_5], row[STAY_5_SENSITIVITY]) == (None, 2)
    assert (row[FIRST_5], row[FIRST_5_SENSITIVITY]) == (2, 2)


def test_stop_signal_regret_is_none_when_the_recommendation_in_force_is_infeasible():
    recs = [ok(6.0), {"f": 1.0, "q": 1.0, "g": 11.0}, ok(2.1)]
    first = {"stagnation": 2, "little_left_to_gain": 3, "budget_used": 3}
    s = stop_signal_regret(record(recs, first_fired=first), regret_curves(record(recs)))
    assert s["stagnation"] == {"trial": 2, "raw_regret": None, "normalised_regret": None}
    assert s["little_left_to_gain"]["normalised_regret"] is None  # in force: the one after trial 2
    assert s["budget_used"]["normalised_regret"] == pytest.approx(0.025)
