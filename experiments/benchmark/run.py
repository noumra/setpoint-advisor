"""Benchmark: every arm on every variant of the benchmark plant, 20 seeds × 30 trials.

Arms: safe_bo, constrained_bo (the load constraint soft), one-factor-at-a-time (ofat) and random
search; variants (a), (b), (c) of common/plants.py. For a given seed and variant every arm sees the
same simulator noise sequence. Run from the repository root:

    python experiments/benchmark/run.py                  # all 240 runs, one at a time
    python experiments/benchmark/run.py --workers 4      # the same runs in 4 processes
    python experiments/benchmark/run.py --skip-existing  # resume: skip runs whose file exists

Each run is written to results/<variant>/<arm>/seed_<n>.json (git-ignored; a rerun
rewrites them). A failed run is written too, with its traceback, and the other runs go on.
Then run analyse.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common.plants import BENCHMARK_VARIANTS  # noqa: E402
from common.runner import ARMS, Job, run_jobs  # noqa: E402

SEEDS = tuple(range(20))  # fixed before any run
BUDGET = 30  # trials per run, every arm (fixed before any run)
RESULTS = HERE / "results"


def record_path(variant: str, arm: str, seed: int) -> Path:
    return RESULTS / variant / arm / f"seed_{seed}.json"


def make_jobs(variants=BENCHMARK_VARIANTS, arms=ARMS, seeds=SEEDS) -> list[Job]:
    return [Job(plant=v, arm=a, seed=s, budget=BUDGET, out_path=str(record_path(v, a, s))) for v in variants for a in arms for s in seeds]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--workers", type=int, default=1, help="processes to run in (default 1)")
    p.add_argument("--skip-existing", action="store_true", help="skip runs whose result file exists")
    p.add_argument("--variants", nargs="+", default=list(BENCHMARK_VARIANTS), choices=BENCHMARK_VARIANTS)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = p.parse_args(argv)

    jobs = make_jobs(args.variants, args.arms, args.seeds)
    if args.skip_existing:
        jobs = [j for j in jobs if not Path(j.out_path).exists()]
    n, count = len(jobs), [0]

    def progress(r: dict) -> None:
        count[0] += 1
        j = r["job"]
        print(f"[{count[0]:>3}/{n}] ({j.plant}) {j.arm:<14} seed {j.seed:>2}: {r['status']} in {r['wall_time_s']:.1f} s", flush=True)

    start = time.perf_counter()
    done = run_jobs(jobs, workers=args.workers, progress=progress)
    elapsed = time.perf_counter() - start

    per_arm = defaultdict(float)
    for r in done:
        per_arm[r["job"].arm] += r["wall_time_s"]
    failed = [r for r in done if r["status"] != "ok"]
    print(f"\n{len(done)} runs in {elapsed / 60:.1f} min ({args.workers} worker(s)); run time per arm: "
          + ", ".join(f"{a} {t / 60:.1f} min" for a, t in per_arm.items()))
    print(f"failed: {len(failed)}")
    for r in failed:
        j = r["job"]
        print(f"  ({j.plant}) {j.arm} seed {j.seed}: {r['error'].strip().splitlines()[-1]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
