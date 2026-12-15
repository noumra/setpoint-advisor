"""Summary tables from run records, shared by the analyses (written as CSV).

- ``summary.csv``: one row per (variant, arm, measure): the number of runs and of failed runs
  (a missing result file counts as a failed run), then the median, min and max, and a total
  for the counts, the run time and ``final_rec_truly_feasible`` (its total is the number of
  runs whose final recommendation is truly feasible). ``n_none``: runs with no value. For the
  trials-to measures that is "not reached within the budget", and a failed or missing run
  counts as not reached too; all of them count as +∞ in the median, min and max. For the
  other measures, failed runs are left out, and so are ``None`` values: a stop signal that
  never fired, or a regret where the recommendation was truly infeasible.
- ``runs.csv``: one row per run: status (``ok``, ``failed`` or ``missing``), run time, the
  error's last line, code version.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .metrics import TRIALS_TO, run_metrics, summarise

CENSORED = TRIALS_TO  # None = not reached: +∞; failed and missing runs count as not reached
TOTALLED = (
    "hard_violations",
    "soft_violations",
    "final_rec_truly_feasible",
    "n_infeasible_recommendation",
    "n_no_recommendation",
    "wall_time_s",
)
MISSING = "missing"  # the status of a run whose result file does not exist

SUMMARY_COLUMNS = ("variant", "arm", "measure", "n_runs", "n_failed", "n_none", "median", "min", "max", "total")
RUN_COLUMNS = ("variant", "arm", "seed", "status", "wall_time_s", "error", "commit", "dirty")

Groups = Mapping[tuple[str, str], Sequence[Mapping[str, Any]]]  # (variant, arm) -> run records


def ok_records(records: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in records if r["status"] == "ok"]


def missing_record(seed: int, path: str | Path) -> dict[str, Any]:
    """A stand-in for a run whose result file does not exist: it counts as a failed run."""
    return {"job": {"seed": seed}, "status": MISSING, "error": f"no result file: {path}", "wall_time_s": None, "code_version": None}


def summary_rows(groups: Groups) -> list[dict[str, Any]]:
    """``groups``: every expected run of each (variant, arm), with a :func:`missing_record`
    for each run whose file does not exist."""
    out = []
    for (variant, arm), records in groups.items():
        rows = [run_metrics(r) for r in ok_records(records)]
        n_failed = len(records) - len(rows)  # failed and missing runs
        measures = list(dict.fromkeys(k for row in rows for k in row))
        for m in measures:
            values = [row.get(m) for row in rows]
            if m in CENSORED:
                values += [None] * n_failed  # a failed or missing run did not get there
            s = summarise(values, none_as_inf=m in CENSORED)
            total = sum(v for v in values if v is not None) if m in TOTALLED else None
            out.append(
                {
                    "variant": variant,
                    "arm": arm,
                    "measure": m,
                    "n_runs": len(records),
                    "n_failed": n_failed,
                    "n_none": s["n_none"],
                    "median": s["median"],
                    "min": s["min"],
                    "max": s["max"],
                    "total": total,
                }
            )
    return out


def run_rows(groups: Groups) -> list[dict[str, Any]]:
    out = []
    for (variant, arm), records in groups.items():
        for r in records:
            err = r.get("error")
            out.append(
                {
                    "variant": variant,
                    "arm": arm,
                    "seed": r["job"]["seed"],
                    "status": r["status"],
                    "wall_time_s": r["wall_time_s"],
                    "error": err.strip().splitlines()[-1] if err else None,
                    "commit": (r.get("code_version") or {}).get("commit"),
                    "dirty": (r.get("code_version") or {}).get("dirty"),
                }
            )
    return out


def fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return "inf" if math.isinf(v) else f"{v:.6g}"
    return str(v)


def write_csv(rows: Iterable[Mapping[str, Any]], columns: Sequence[str], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for row in rows:
            w.writerow([fmt(row.get(c)) for c in columns])
    return path


def lookup(rows: Iterable[Mapping[str, Any]], variant: str, arm: str, measure: str) -> Mapping[str, Any] | None:
    return next((r for r in rows if (r["variant"], r["arm"], r["measure"]) == (variant, arm, measure)), None)
