"""Measures computed from true (noise-free) values only, read from a run record (see runner.py).

Per run:

- **Violations:** the number of trials whose true values miss a constraint, counted separately
  for the plant's hard and soft constraints (the plant's roles, whatever kind the arm's
  configuration gave the constraint). Every trial counts, initial trials included.
- **Regret** of the recommendation after every trial. Raw: ``f(rec) − f*`` for a minimised
  objective (``f* − f(rec)`` when maximised), with ``f*`` the true best meeting every constraint.
  Normalised: raw divided by the same quantity at ``u0``, so 0 is the true best and 1 is
  ``u0``. With no recommendation yet the plant stays at ``u0``. Regret is defined only for a
  recommendation that truly meets every constraint: a truly infeasible one has no regret
  value (NaN), never a negative one, and is counted. The one exception is
  ``final_regret_all``, the final recommendation's normalised regret at face value, kept for
  comparison (it can be negative).
- **Final recommendation:** ``final_rec_truly_feasible`` (its true values meet every hard and
  soft limit) and its regret, ``final_regret_feasible`` (``None`` when it is infeasible).
- **Trials to stay within x** (``trials_to_stay_within_5pct``, the main measure): the first
  trial n such that the recommendation after every trial from n to the last trial of the
  budget is truly feasible with normalised regret ≤ x; ``None`` (not reached) otherwise.
- **Trials to first within x** (``trials_to_first_within_5pct``, ``…_10pct``): the first trial
  after which the recommendation is truly feasible with normalised regret ≤ x, whether or not
  it stays there; ``None`` if never.
- **Sensitivity (secondary, added after the first benchmark results):** both 5 % measures
  again, where a recommendation also counts as feasible if it misses a constraint by less than
  1 noise SD (the configured noise SD of that constraint's output, δ), with its regret taken at
  face value.
- **Stop signals:** the first trial each signal fired (BO arms), and the regret at that point:
  after that trial, except for ``little_left_to_gain``, which fires at the proposal for trial t,
  so the recommendation in force is the one after trial t − 1. No regret value when that
  recommendation is truly infeasible.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Iterable, Mapping

AT_PROPOSAL = "little_left_to_gain"  # the signal evaluated at a proposal, before its trial is run

# Trials-to measures: (name, normalised-regret threshold, "stay" or "first", feasibility flag).
# "within 5 %" is normalised regret ≤ 0.05; the flag names the curve that marks a
# recommendation infeasible: "infeasible" (strict) or "infeasible_1sd" (the sensitivity check).
STAY_5 = "trials_to_stay_within_5pct"  # the main measure
FIRST_5 = "trials_to_first_within_5pct"
STAY_5_SENSITIVITY = "trials_to_stay_within_5pct_sensitivity_1sd"  # secondary (module docstring)
FIRST_5_SENSITIVITY = "trials_to_first_within_5pct_sensitivity_1sd"
TRIALS_TO_SPECS = (
    (STAY_5, 0.05, "stay", "infeasible"),
    (FIRST_5, 0.05, "first", "infeasible"),
    ("trials_to_first_within_10pct", 0.10, "first", "infeasible"),
    (STAY_5_SENSITIVITY, 0.05, "stay", "infeasible_1sd"),
    (FIRST_5_SENSITIVITY, 0.05, "first", "infeasible_1sd"),
)
TRIALS_TO = tuple(spec[0] for spec in TRIALS_TO_SPECS)  # None = not reached (+∞ in the summary)


def _met(c: Mapping[str, Any], y: float) -> bool:
    return y <= c["limit"] if c["sense"] == "<=" else y >= c["limit"]


def truly_feasible(plant: Mapping[str, Any], values: Mapping[str, float]) -> bool:
    """Every constraint of the plant met by these true values."""
    return all(_met(c, values[c["output"]]) for c in plant["constraints"])


def worst_miss_sd(plant: Mapping[str, Any], values: Mapping[str, float]) -> float:
    """The largest amount by which a constraint is missed, in that constraint's configured noise
    SDs; 0 when every constraint is met."""
    worst = 0.0
    for c in plant["constraints"]:
        y = values[c["output"]]
        miss = y - c["limit"] if c["sense"] == "<=" else c["limit"] - y
        worst = max(worst, miss / c["noise_sd"])
    return worst


def violations(result: Mapping[str, Any]) -> dict[str, int]:
    """Trials whose true values miss a hard (``hard``) or a soft (``soft``) constraint."""
    plant = result["plant"]
    out = {"hard": 0, "soft": 0}
    for t in result["true"]["trials"]:
        for role in out:
            if any(not _met(c, t["values"][c["output"]]) for c in plant["constraints"] if c["role"] == role):
                out[role] += 1
    return out


def regret_curves(result: Mapping[str, Any]) -> dict[str, list]:
    """Per trial (after each trial):

    - ``raw``, ``normalised``: the recommendation's regret, NaN when it truly misses a
      constraint (an infeasible recommendation has no regret value, never a negative one);
    - ``raw_all``, ``normalised_all``: the same at face value, infeasible recommendations
      included (they can be negative); used by ``final_regret_all`` and the sensitivity check;
    - ``infeasible``: the recommendation truly misses a constraint; ``infeasible_1sd``: it
      misses one by 1 noise SD or more (for the sensitivity check);
    - ``fallback_u0``: there was no recommendation, so ``u0`` stands in.
    """
    plant = result["plant"]
    obj = plant["objective"]["output"]
    sign = -1.0 if plant["objective"]["direction"] == "maximise" else 1.0
    f_star = plant["true_best"]["objective"]
    gap_u0 = sign * (plant["u0"]["true_values"][obj] - f_star)
    if not gap_u0 > 0:
        raise ValueError("u0 must be worse than the true best for normalised regret")
    keys = ("raw", "normalised", "raw_all", "normalised_all", "infeasible", "infeasible_1sd", "fallback_u0")
    curves: dict[str, list] = {k: [] for k in keys}
    for rec in result["true"]["recommendations"]:
        raw = sign * (rec["values"][obj] - f_star)
        bad = not truly_feasible(plant, rec["values"])
        curves["raw_all"].append(raw)
        curves["normalised_all"].append(raw / gap_u0)
        curves["raw"].append(math.nan if bad else raw)
        curves["normalised"].append(math.nan if bad else raw / gap_u0)
        curves["infeasible"].append(bad)
        curves["infeasible_1sd"].append(worst_miss_sd(plant, rec["values"]) >= 1.0)
        curves["fallback_u0"].append(bool(rec["fallback_u0"]))
    return curves


def _within(curves: Mapping[str, list], x: float, infeasible: str) -> list[bool]:
    """Per trial: the recommendation is feasible (by the flag ``infeasible`` names) and has
    normalised regret ≤ ``x``. The face-value regret is used, so a recommendation the
    sensitivity check counts as feasible keeps its regret."""
    return [not bad and r <= x for r, bad in zip(curves["normalised_all"], curves[infeasible], strict=True)]


def trials_to_first_within(curves: Mapping[str, list], x: float, *, infeasible: str = "infeasible") -> int | None:
    """First trial after which the recommendation is within ``x`` and feasible, by the flag
    ``infeasible`` names: ``infeasible`` (strict) or ``infeasible_1sd`` (sensitivity). It may
    leave again later. ``None`` if never."""
    return next((i + 1 for i, ok in enumerate(_within(curves, x, infeasible)) if ok), None)


def trials_to_stay_within(curves: Mapping[str, list], x: float, *, infeasible: str = "infeasible", budget: int | None = None) -> int | None:
    """First trial n such that the recommendation after every trial from n to the last trial of
    the budget is within ``x`` and feasible (flag as in :func:`trials_to_first_within`).
    ``None`` (not reached) if the recommendation after the last trial is not, or if the run
    ended before its ``budget`` of trials."""
    ok = _within(curves, x, infeasible)
    if not ok or (budget is not None and len(ok) < budget):
        return None
    n = None
    for i in range(len(ok) - 1, -1, -1):
        if not ok[i]:
            break
        n = i + 1
    return n


def stop_signal_regret(result: Mapping[str, Any], curves: Mapping[str, list]) -> dict[str, dict[str, Any]]:
    """First firing trial of each stop signal in the log, with the regret at that point (``None``
    when the recommendation in force then is truly infeasible)."""
    first = (result.get("log") or {}).get("first_fired") or {}
    out = {}
    for name, trial in first.items():
        entry: dict[str, Any] = {"trial": trial, "raw_regret": None, "normalised_regret": None}
        if trial is not None:
            i = trial - 2 if name == AT_PROPOSAL else trial - 1  # index of the recommendation in force
            if 0 <= i < len(curves["raw"]):
                entry.update(raw_regret=_value(curves["raw"][i]), normalised_regret=_value(curves["normalised"][i]))
        out[name] = entry
    return out


def _value(x: float) -> float | None:
    """A regret for the per-run table: ``None`` for no value (NaN)."""
    return None if math.isnan(x) else x


def run_metrics(result: Mapping[str, Any]) -> dict[str, Any]:
    """Every per-run measure as one flat dict (for the summary CSV)."""
    curves = regret_curves(result)
    v = violations(result)
    budget = (result.get("job") or {}).get("budget")
    row: dict[str, Any] = {
        "hard_violations": v["hard"],
        "soft_violations": v["soft"],
        "final_rec_truly_feasible": not curves["infeasible"][-1],
        "final_regret_feasible": _value(curves["normalised"][-1]),
        "final_raw_regret_feasible": _value(curves["raw"][-1]),
        "final_regret_all": curves["normalised_all"][-1],
        "n_infeasible_recommendation": sum(curves["infeasible"]),
        "n_no_recommendation": sum(curves["fallback_u0"]),
    }
    for name, x, kind, flag in TRIALS_TO_SPECS:
        if kind == "stay":
            row[name] = trials_to_stay_within(curves, x, infeasible=flag, budget=budget)
        else:
            row[name] = trials_to_first_within(curves, x, infeasible=flag)
    for name, s in stop_signal_regret(result, curves).items():
        row[f"{name}_trial"] = s["trial"]
        row[f"{name}_raw_regret"] = s["raw_regret"]
        row[f"{name}_normalised_regret"] = s["normalised_regret"]
    row["wall_time_s"] = result.get("wall_time_s")
    return row


def summarise(values: Iterable[float | None], *, none_as_inf: bool = False) -> dict[str, Any]:
    """Median, min and max over runs, with ``n`` and ``n_none`` (the runs with no value).

    ``none_as_inf``: a ``None`` means "not reached within the budget" and counts as +∞ (so the
    median is ∞ when more than half the runs never got there). Otherwise ``None`` values are
    left out (e.g. a stop signal that never fired). A NaN counts as ``None`` (no value).
    """
    values = [None if isinstance(v, float) and math.isnan(v) else v for v in values]
    n_none = sum(v is None for v in values)
    xs = [math.inf if v is None else float(v) for v in values] if none_as_inf else [float(v) for v in values if v is not None]
    if not xs:
        return {"median": None, "min": None, "max": None, "n": len(values), "n_none": n_none}
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(values), "n_none": n_none}
