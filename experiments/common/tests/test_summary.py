"""Summary tables, on hand-built run records."""

from __future__ import annotations

import csv
import math

import pytest

from common.metrics import FIRST_5, STAY_5
from common.summary import RUN_COLUMNS, SUMMARY_COLUMNS, fmt, lookup, missing_record, run_rows, summary_rows, write_csv


def record(seed, rec_f, hard_values, *, rec_g=None, status="ok", wall=2.0):
    """f: true best 2, u0 6; hard g ≤ 10 (trial values; ``rec_g`` at the recommendations,
    default 0), soft q ≥ 0 always met."""
    plant = {
        "objective": {"output": "f", "direction": "minimise"},
        "constraints": [
            {"output": "q", "sense": ">=", "limit": 0.0, "role": "soft", "noise_sd": 0.5},
            {"output": "g", "sense": "<=", "limit": 10.0, "role": "hard", "noise_sd": 1.0},
        ],
        "true_best": {"objective": 2.0},
        "u0": {"true_values": {"f": 6.0, "q": 1.0, "g": 0.0}},
    }
    if status != "ok":
        return {"job": {"seed": seed}, "status": status, "error": "Traceback ...\nValueError: boom\n", "wall_time_s": wall, "code_version": {"commit": "abc", "dirty": True}}
    return {
        "job": {"seed": seed},
        "status": "ok",
        "error": None,
        "wall_time_s": wall,
        "code_version": {"commit": "abc", "dirty": False},
        "plant": plant,
        "log": {"first_fired": {"stagnation": None, "budget_used": len(rec_f)}},
        "true": {
            "trials": [{"trial": i + 1, "values": {"f": 0.0, "q": 1.0, "g": g}} for i, g in enumerate(hard_values)],
            "recommendations": [
                {"trial": i + 1, "fallback_u0": False, "values": {"f": f, "q": 1.0, "g": g}}
                for i, (f, g) in enumerate(zip(rec_f, rec_g or [0.0] * len(rec_f), strict=True))
            ],
        },
    }


GROUPS = {
    ("a", "safe_bo"): [record(0, [6, 2.1], [0, 11]), record(1, [6, 5], [0, 0], wall=3.0), record(2, [], [], status="failed")],
}


def test_summary_rows():
    rows = summary_rows(GROUPS)
    hv = lookup(rows, "a", "safe_bo", "hard_violations")
    assert (hv["n_runs"], hv["n_failed"], hv["median"], hv["min"], hv["max"], hv["total"]) == (3, 1, 0.5, 0, 1, 1)
    for m in (STAY_5, FIRST_5):  # seed 1 never gets there; the failed seed 2 counts as not reached
        t5 = lookup(rows, "a", "safe_bo", m)
        assert t5["n_none"] == 2 and t5["min"] == 2 and t5["median"] == math.inf and t5["max"] == math.inf and t5["total"] is None
    stag = lookup(rows, "a", "safe_bo", "stagnation_trial")
    assert stag["n_none"] == 2 and stag["median"] is None  # never fired: left out
    assert lookup(rows, "a", "safe_bo", "wall_time_s")["total"] == 5.0  # failed runs' metrics are left out


def test_run_rows_and_csv(tmp_path):
    rows = run_rows(GROUPS)
    assert [r["status"] for r in rows] == ["ok", "ok", "failed"]
    assert rows[2]["error"] == "ValueError: boom" and rows[2]["dirty"] is True
    path = write_csv(rows, RUN_COLUMNS, tmp_path / "runs.csv")
    lines = list(csv.reader(path.open()))
    assert lines[0] == list(RUN_COLUMNS) and lines[3][3:6] == ["failed", "2", "ValueError: boom"]
    write_csv(summary_rows(GROUPS), SUMMARY_COLUMNS, tmp_path / "summary.csv")
    assert (fmt(None), fmt(math.inf), fmt(True), fmt(0.123456789), fmt(3)) == ("", "inf", "true", "0.123457", "3")


def test_a_missing_seed_counts_as_failed_and_as_not_reached(tmp_path):
    groups = {("a", "safe_bo"): [record(0, [6, 2.1], [0, 0]), missing_record(1, "results/a/safe_bo/seed_1.json")]}
    rows = summary_rows(groups)
    hv = lookup(rows, "a", "safe_bo", "hard_violations")
    assert (hv["n_runs"], hv["n_failed"], hv["n_none"], hv["total"]) == (2, 1, 0, 0)  # left out of the others
    stay = lookup(rows, "a", "safe_bo", STAY_5)
    assert (stay["n_runs"], stay["n_failed"], stay["n_none"], stay["min"], stay["max"]) == (2, 1, 1, 2, math.inf)
    runs = run_rows(groups)
    assert [r["status"] for r in runs] == ["ok", "missing"]
    assert runs[1]["error"] == "no result file: results/a/safe_bo/seed_1.json" and runs[1]["commit"] is None
    write_csv(runs, RUN_COLUMNS, tmp_path / "runs.csv")  # a missing run's row is written like any other


def test_final_recommendation_feasibility_in_the_summary():
    """Seed 1's final recommendation is over the hard limit (g 10.5) with f below the true best."""
    groups = {
        ("b", "constrained_bo"): [
            record(0, [6, 2.1], [0, 0]),
            record(1, [6, 1.8], [0, 0], rec_g=[0.0, 10.5]),
            record(2, [6, 2.2], [0, 0]),
        ]
    }
    rows = summary_rows(groups)
    feasible = lookup(rows, "b", "constrained_bo", "final_rec_truly_feasible")
    assert (feasible["n_runs"], feasible["total"]) == (3, 2)  # n_final_rec_feasible of n_runs
    regret = lookup(rows, "b", "constrained_bo", "final_regret_feasible")
    assert regret["n_none"] == 1 and regret["median"] == pytest.approx(0.0375)
    assert (regret["min"], regret["max"]) == (pytest.approx(0.025), pytest.approx(0.05))
    every = lookup(rows, "b", "constrained_bo", "final_regret_all")  # at face value, infeasible or not
    assert every["n_none"] == 0 and every["median"] == pytest.approx(0.025) and every["min"] == pytest.approx(-0.05)
    assert lookup(rows, "b", "constrained_bo", "final_normalised_regret") is None  # renamed
