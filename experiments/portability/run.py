"""Portability: safe BO on a second plant with a different structure, 5 seeds × 30 trials,
with no change to the engine (src/). For it, only a new plant (common/plants.py,
PortabilityPlant) and a new configuration (common/configs/portability_safe_bo.yaml) were added.

The plant differs from the benchmark's in every place the engine reads from its configuration:
2 knobs with other names; the objective ``yield`` maximised, with no transform; two soft
constraints (``purity >= 95``; ``residue <= 2``, log-transformed with relative noise); one hard
constraint of the other sense (``strength >= 50``). Run from the repository root:

    python experiments/portability/run.py                  # run the 5 seeds, then analyse
    python experiments/portability/run.py --skip-existing  # analyse, running only missing seeds

Writes results/seed_<n>.json (git-ignored), results/summary.csv, results/runs.csv and
figures/regret.{png,svg}. Prints per run the violations (true values), the regret and when the
stop signals fired, and whether src/ has any change against the commit the runs used.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common.metrics import FIRST_5, STAY_5, STAY_5_SENSITIVITY, regret_curves, run_metrics  # noqa: E402
from common.plants import PORTABILITY, get_plant  # noqa: E402
from common.plotting import regret_figure  # noqa: E402
from common.runner import REPO, Job, read_record, run_jobs  # noqa: E402
from common.summary import RUN_COLUMNS, SUMMARY_COLUMNS, lookup, missing_record, ok_records, run_rows, summary_rows, write_csv  # noqa: E402

SEEDS = tuple(range(5))
BUDGET = 30
CONFIG = "portability_safe_bo.yaml"
RESULTS, FIGURES = HERE / "results", HERE / "figures"
REGRET_LABEL = "Normalised regret, truly feasible\nrecommendations (0 = true best, 1 = u0)"
SIGNALS = ("target_reached", "little_left_to_gain", "stagnation")


def record_path(seed: int) -> Path:
    return RESULTS / f"seed_{seed}.json"


def src_status() -> str:
    """Whether src/ differs from the commit (tracked changes or untracked files)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=REPO, capture_output=True, text=True, check=True).stdout
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"could not check src/ with git ({exc})"
    if out.strip():
        return f"src/ HAS CHANGES against commit {head}:\n" + out
    return f"src/ has no changes against commit {head}: the engine ran as committed"


def misses_per_constraint(record) -> dict[str, int]:
    """Trials whose true value misses each constraint."""
    out = {}
    for c in record["plant"]["constraints"]:
        ok = (lambda y: y <= c["limit"]) if c["sense"] == "<=" else (lambda y: y >= c["limit"])
        out[c["output"]] = sum(not ok(t["values"][c["output"]]) for t in record["true"]["trials"])
    return out


def report(records, rows) -> str:
    plant = get_plant(PORTABILITY)
    roles = {c.output: c.role for c in plant.constraints}
    lines = [f"{plant.description}; true best yield {plant.true_best.objective:.3f}, at u0 {plant.true_values(plant.u0)['yield']:.3f}", ""]
    head = "  seed  " + "".join(f"{c + ' (' + roles[c] + ')':<20}" for c in roles)
    head += f"{'final rec feasible':<20}{'final regret':<14}{'stays ≤5 % from':<17}{'first ≤5 % at':<15}{'sens. stays ≤5 % from':<23}"
    head += "".join(f"{s:<22}" for s in SIGNALS) + "engine warnings"
    lines.append("  trials missing each constraint (true values); stop signals: first trial fired")
    lines.append(head)
    for r in records:
        if r["status"] != "ok":
            lines.append(f"  {r['job']['seed']:>4}  {r['status'].upper()}: {r['error'].strip().splitlines()[-1]}")
            continue
        m, miss = run_metrics(r), misses_per_constraint(r)
        never = (lambda x: "never" if x is None else str(x))
        final = "–" if m["final_regret_feasible"] is None else f"{m['final_regret_feasible']:.3f}"
        lines.append(
            f"  {r['job']['seed']:>4}  " + "".join(f"{miss[c]:<20}" for c in roles)
            + f"{str(m['final_rec_truly_feasible']).lower():<20}{final:<14}{never(m[STAY_5]):<17}{never(m[FIRST_5]):<15}{never(m[STAY_5_SENSITIVITY]):<23}"
            + "".join(f"{never(m[s + '_trial']):<22}" for s in SIGNALS)
            + str(len(r["log"]["warnings"]))
        )
    hv, fr = lookup(rows, "p", "safe_bo", "hard_violations"), lookup(rows, "p", "safe_bo", "final_regret_feasible")
    ff = lookup(rows, "p", "safe_bo", "final_rec_truly_feasible")
    if hv and fr and ff:
        regret = "–" if fr["median"] is None else f"{fr['median']:.3f} [{fr['min']:.3f}–{fr['max']:.3f}]"
        lines.append(
            f"\n  median over the seeds: hard violations {hv['median']:.0f} (total {hv['total']}); final recommendation truly"
            f" feasible in {ff['total']} of {ff['n_runs']} runs; final normalised regret, feasible only, {regret}"
        )
    total = sum(r["wall_time_s"] or 0.0 for r in records)
    failed = [r for r in records if r["status"] != "ok"]
    lines.append(f"\nrun time: {total / 60:.1f} min; failed or missing runs: {len(failed)}")
    commits = {(r["code_version"]["commit"], r["code_version"]["dirty"]) for r in records if r.get("code_version")}
    lines.append("code version: " + "; ".join(f"{c} ({'uncommitted changes' if d else 'clean'})" for c, d in sorted(commits, key=str)))
    lines.append(src_status())
    lines.append("added for this plant: common/plants.py (PortabilityPlant) and common/configs/portability_safe_bo.yaml")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--skip-existing", action="store_true", help="skip runs whose result file exists")
    args = p.parse_args(argv)
    jobs = [Job(plant=PORTABILITY, arm="safe_bo", seed=s, budget=BUDGET, config=CONFIG, out_path=str(record_path(s))) for s in SEEDS]
    if args.skip_existing:
        jobs = [j for j in jobs if not Path(j.out_path).exists()]
    for r in run_jobs(jobs):
        print(f"seed {r['job'].seed}: {r['status']} in {r['wall_time_s']:.1f} s", flush=True)

    records = [read_record(record_path(s)) if record_path(s).exists() else missing_record(s, record_path(s)) for s in SEEDS]
    groups = {("p", "safe_bo"): records}
    rows, runs = summary_rows(groups), run_rows(groups)
    write_csv(rows, SUMMARY_COLUMNS, RESULTS / "summary.csv")
    write_csv(runs, RUN_COLUMNS, RESULTS / "runs.csv")
    ok = ok_records(records)
    first = ok[0] if ok else None
    n_init = None if first is None else sum(t["mode"] == "initial" for t in first["log"]["trials"])
    paths = []
    if ok:
        curves = {"(p) portability: safe BO, 5 seeds": {"safe_bo": np.array([regret_curves(r)["normalised"] for r in ok])}}
        paths = regret_figure(curves, FIGURES / "regret", ylabel=REGRET_LABEL, initial_trials=n_init)
    print("\n" + report(records, rows))
    print("\nwrote " + ", ".join(str(x.relative_to(HERE)) for x in [RESULTS / "summary.csv", RESULTS / "runs.csv", *paths]))
    return 1 if len(ok) < len(records) else 0


if __name__ == "__main__":
    sys.exit(main())
