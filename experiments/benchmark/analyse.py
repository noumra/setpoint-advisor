"""Benchmark analysis, from the run records written by run.py. Run from the repository root:

    python experiments/benchmark/analyse.py

Writes:
- results/summary.csv: median, min and max over the seeds of every measure, per variant and arm
  (see common/summary.py and common/metrics.py), with the number of failed or missing runs. The
  main measures are final_rec_truly_feasible, final_regret_feasible and
  trials_to_stay_within_5pct; final_regret_all and trials_to_first_within_5pct are kept for
  comparison. The two ..._sensitivity_1sd measures are a secondary sensitivity check added
  after the first benchmark results (a miss under 1 noise SD counts as feasible);
- results/runs.csv: every run's status, run time and any error;
- figures/violations.{png,svg}: trials over the load limit (true values) per run, per arm, one
  panel per variant;
- figures/regret.{png,svg}: top, the normalised regret of the recommendation after every trial
  over the runs whose recommendation is truly feasible then (median line, min–max band);
  bottom, the number of runs whose recommendation is truly infeasible then. One line per arm,
  one column per variant.
It also prints a short report: the main measures, the run time and any failed or missing run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from common.metrics import FIRST_5, FIRST_5_SENSITIVITY, STAY_5, STAY_5_SENSITIVITY, regret_curves, violations  # noqa: E402
from common.plants import BENCHMARK_VARIANTS, get_plant  # noqa: E402
from common.plotting import count_figure, regret_figure  # noqa: E402
from common.runner import ARMS, read_record  # noqa: E402
from common.summary import RUN_COLUMNS, SUMMARY_COLUMNS, lookup, missing_record, ok_records, run_rows, summary_rows, write_csv  # noqa: E402
from run import RESULTS, SEEDS, record_path  # noqa: E402  (this folder's run.py)

FIGURES = HERE / "figures"
REGRET_LABEL = "Normalised regret, truly feasible\nrecommendations (0 = true best, 1 = u0)"
VIOLATION_LABEL = "Trials over the load limit per run\n(true values)"


def panel_title(variant: str) -> str:
    """'(a) baseline', '(b) hard boundary', '(c) stress'."""
    return get_plant(variant).description.split(":")[0].replace("_", " ")


def load_groups() -> tuple[dict, list[str]]:
    """Every expected run's record; a missing file gets a stand-in that counts as failed."""
    groups, missing = {}, []
    for v in BENCHMARK_VARIANTS:
        for arm in ARMS:
            records = []
            for s in SEEDS:
                path = record_path(v, arm, s)
                if path.exists():
                    records.append(read_record(path))
                else:
                    records.append(missing_record(s, path))
                    missing.append(f"({v}) {arm} seed {s}")
            groups[(v, arm)] = records
    return groups, missing


def initial_trials(groups) -> int | None:
    for (_, arm), records in groups.items():
        for r in ok_records(records):
            if arm == "safe_bo":
                return sum(t["mode"] == "initial" for t in r["log"]["trials"])
    return None


def figures(groups) -> list[Path]:
    counts, curves = {}, {}
    for v in BENCHMARK_VARIANTS:
        title = panel_title(v)
        counts[title] = {arm: [violations(r)["hard"] for r in ok_records(groups[(v, arm)])] for arm in ARMS}
        curves[title] = {arm: np.array([regret_curves(r)["normalised"] for r in ok_records(groups[(v, arm)])]) for arm in ARMS if ok_records(groups[(v, arm)])}
    paths = count_figure(counts, FIGURES / "violations", ylabel=VIOLATION_LABEL)
    paths += regret_figure(curves, FIGURES / "regret", ylabel=REGRET_LABEL, initial_trials=initial_trials(groups))
    return paths


def _num(x, fmt: str) -> str:
    return "never" if x == float("inf") else fmt.format(x)


def report(rows, runs, missing) -> str:
    def get(v, arm, m):
        return lookup(rows, v, arm, m) or {}

    def median(v, arm, m, fmt="{:g}") -> str:  # a median of counts can end in .5
        r = get(v, arm, m)
        return "–" if r.get("median") is None else _num(r["median"], fmt)

    def with_range(v, arm, m, fmt) -> str:
        r = get(v, arm, m)
        return "–" if r.get("median") is None else f"{_num(r['median'], fmt)} [{_num(r['min'], fmt)}–{_num(r['max'], fmt)}]"

    def reached(v, arm, m) -> str:
        r = get(v, arm, m)
        return "–" if not r else str(r["n_runs"] - r["n_none"])

    lines = []
    for v in BENCHMARK_VARIANTS:
        n = len(SEEDS)
        lines.append(f"\n{panel_title(v)}   median [min–max] over {n} seeds; 'never': more than half the runs did not get there")
        lines.append(
            f"  {'arm':<15}{'load violations (total)':<25}{'quality misses':<16}{f'final rec feasible (of {n})':<28}"
            f"{'final regret, feasible only':<30}{'stay within 5 %':<17}{'trials to stay within 5 %':<27}{'first-hit'}"
        )
        for arm in ARMS:
            hv, fr = get(v, arm, "hard_violations"), get(v, arm, "final_rec_truly_feasible")
            lines.append(
                f"  {arm:<15}{median(v, arm, 'hard_violations') + ' (' + str(hv.get('total', '–')) + ')':<25}"
                f"{median(v, arm, 'soft_violations', '{:g}'):<16}{str(fr.get('total', '–')):<28}"
                f"{with_range(v, arm, 'final_regret_feasible', '{:.4f}'):<30}{reached(v, arm, STAY_5):<17}"
                f"{with_range(v, arm, STAY_5, '{:g}'):<27}{median(v, arm, FIRST_5, '{:g}')}"
            )
        lines.append("  sensitivity (a miss under 1 noise SD counts as feasible): runs within 5 %, strict | 1 SD")
        for arm in ARMS:
            lines.append(
                f"    {arm:<15}stay {reached(v, arm, STAY_5)} | {reached(v, arm, STAY_5_SENSITIVITY)}"
                f"    first hit {reached(v, arm, FIRST_5)} | {reached(v, arm, FIRST_5_SENSITIVITY)}"
            )
    total = sum(r["wall_time_s"] or 0.0 for r in runs)
    by_arm = {arm: sum(r["wall_time_s"] or 0.0 for r in runs if r["arm"] == arm) for arm in ARMS}
    failed = [r for r in runs if r["status"] == "failed"]
    lines.append(f"\nrun time: {total / 60:.1f} min in total (" + ", ".join(f"{a} {t / 60:.1f} min" for a, t in by_arm.items()) + ")")
    lines.append(f"failed runs: {len(failed)}" + "".join(f"\n  ({r['variant']}) {r['arm']} seed {r['seed']}: {r['error']}" for r in failed))
    lines.append(f"missing runs (counted as failed): {len(missing)}" + "".join(f"\n  {m}" for m in missing))
    commits = {(r["commit"], r["dirty"]) for r in runs if r["status"] != "missing"}
    lines.append("code version: " + "; ".join(f"{c} ({'uncommitted changes' if d else 'clean'})" for c, d in sorted(commits, key=str)))
    return "\n".join(lines)


def main() -> int:
    groups, missing = load_groups()
    rows, runs = summary_rows(groups), run_rows(groups)
    write_csv(rows, SUMMARY_COLUMNS, RESULTS / "summary.csv")
    write_csv(runs, RUN_COLUMNS, RESULTS / "runs.csv")
    paths = figures(groups)
    print(report(rows, runs, missing))
    print("\nwrote " + ", ".join(str(p.relative_to(HERE)) for p in [RESULTS / "summary.csv", RESULTS / "runs.csv", *paths]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
