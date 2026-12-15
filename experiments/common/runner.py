"""Run one arm on one plant with one seed, and write the run record as JSON.

Arms: ``safe_bo`` and ``constrained_bo`` call the engine through ``run_bo`` only, with their
configuration from ``common/configs/`` (plus any ``overrides``, to change single settings);
``ofat`` and ``random`` are the baselines, which read the knobs, ``u0`` and the constraints from
``safe_bo.yaml``. Every arm gets ``plant.simulator(seed)``, so for a given seed and plant all
arms see the same noise sequence (common random numbers, see plants.py).

A run record holds the run's identity, status (``ok`` or ``failed`` with the traceback), wall
time, code version, the plant's description (constraints, ``u0``, true best), the arm's own log
(the engine's ``TrialLog`` or the baseline log) and the true values the analysis needs: at every
trial's setting and at the recommendation after every trial (``u0`` when there is none yet).

Torch runs single-threaded, in serial and parallel runs alike, so a run's result does not depend
on how many runs share the machine.
"""

from __future__ import annotations

import copy
import functools
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import yaml

from . import baselines
from .plants import Plant, get_plant

EXPERIMENTS = Path(__file__).resolve().parents[1]
REPO = EXPERIMENTS.parent
CONFIGS = EXPERIMENTS / "common" / "configs"

BO_ARMS = {"safe_bo": "safe_bo.yaml", "constrained_bo": "constrained_bo.yaml"}
BASELINE_ARMS = ("ofat", "random")
ARMS = (*BO_ARMS, *BASELINE_ARMS)
BASELINE_CONFIG = "safe_bo.yaml"


@dataclass(frozen=True)
class Job:
    """One run. ``plant``: a key of :func:`plants.get_plant`. ``config``: the YAML file in
    ``common/configs/`` (default: the arm's). ``overrides``: top-level settings to replace, and
    under ``constraints`` a mapping from output name to the constraint keys to replace.
    ``label``: the name under which the run is reported (default: the arm)."""

    plant: str
    arm: str
    seed: int
    budget: int
    out_path: str | None = None
    config: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    label: str | None = None


def load_raw_config(name: str) -> dict[str, Any]:
    with open(CONFIGS / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_overrides(raw: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of a raw configuration with ``overrides`` applied (see :class:`Job`)."""
    out = copy.deepcopy(dict(raw))
    for key, value in overrides.items():
        if key == "constraints":
            for output, changes in value.items():
                matches = [c for c in out["constraints"] if c["output"] == output]
                if len(matches) != 1:
                    raise KeyError(f"overrides: no single constraint on output {output!r}")
                matches[0].update(changes)
        else:
            out[key] = value
    return out


# Run outputs: experiments/<experiment>/results/ and experiments/<experiment>/figures/.
# A rerun rewrites them (the CSVs hold run times), so a change there does not make a run dirty.
GENERATED_FOLDERS = ("results", "figures")


def is_generated(path: str) -> bool:
    """Whether ``path`` (relative to the repository root, ``/``-separated) lies under
    ``experiments/<experiment>/results/`` or ``experiments/<experiment>/figures/``."""
    parts = path.split("/")
    return len(parts) > 3 and parts[0] == "experiments" and parts[2] in GENERATED_FOLDERS


def changed_paths(status_z: str) -> list[str]:
    """Every path in ``git status --porcelain -z`` output, both paths of a rename or copy."""
    fields = status_z.split("\0")
    paths: list[str] = []
    i = 0
    while i < len(fields):
        entry = fields[i]
        i += 1
        if not entry:
            continue
        xy, path = entry[:2], entry[3:]
        paths.append(path)
        if "R" in xy or "C" in xy:  # the original path follows as its own field
            paths.append(fields[i])
            i += 1
    return paths


def git_state(repo: str | Path) -> dict[str, Any]:
    """``repo``'s commit and whether its working tree has uncommitted changes (``dirty``),
    run outputs left out (:func:`is_generated`). Untracked files count, each on its own
    (``--untracked-files=all``, so an untracked folder is never reported as one entry). Both are
    ``None`` when git cannot tell."""

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "-z", "--untracked-files=all")
    return {
        "commit": None if commit is None else commit.strip(),
        "dirty": None if status is None else any(not is_generated(p) for p in changed_paths(status)),
    }


@functools.lru_cache(maxsize=1)
def code_version() -> dict[str, Any]:
    """This repository's :func:`git_state`, read once per process."""
    return git_state(REPO)


def single_thread() -> None:
    import torch

    torch.set_num_threads(1)


def _true_section(plant: Plant, log: Mapping[str, Any]) -> dict[str, Any]:
    trials = [{"trial": t["trial"], "values": plant.true_values(t["setting"])} for t in log["trials"]]
    recs = []
    for entry in log["after_trial"]:
        rec = entry["recommendation"]
        setting = rec.get("setting")
        fallback = setting is None
        setting = dict(plant.u0) if fallback else setting
        recs.append(
            {
                "trial": entry["trial"],
                "rec_trial": rec.get("trial"),
                "fallback_u0": fallback,
                "setting": setting,
                "values": plant.true_values(setting),
            }
        )
    return {"trials": trials, "recommendations": recs}


def _run_arm(job: Job, plant: Plant) -> dict[str, Any]:
    sim = plant.simulator(job.seed)
    if job.arm in BO_ARMS:
        from bo_engine import run_bo

        raw = apply_overrides(load_raw_config(job.config or BO_ARMS[job.arm]), job.overrides)
        return run_bo(raw, sim, seed=job.seed, max_trials=job.budget).to_dict()
    from bo_engine import load_config

    config = load_config(CONFIGS / (job.config or BASELINE_CONFIG))
    if job.arm == "ofat":
        return baselines.one_factor_at_a_time(config, sim, job.budget)
    if job.arm == "random":
        return baselines.random_search(config, sim, job.budget, seed=job.seed)
    raise ValueError(f"unknown arm {job.arm!r}; expected one of {ARMS}")


def run_one(job: Job) -> dict[str, Any]:
    """Run one job and return its record. A failure is recorded, not raised."""
    single_thread()
    plant = get_plant(job.plant)
    record: dict[str, Any] = {
        "label": job.label or job.arm,
        "job": asdict(job),
        "status": "ok",
        "error": None,
        "wall_time_s": None,
        "code_version": code_version(),
        "plant": None,
        "log": None,
        "true": None,
    }
    start = time.perf_counter()
    try:
        record["plant"] = plant.describe()
        log = _run_arm(job, plant)
        record["log"] = log
        record["true"] = _true_section(plant, log)
    except Exception:  # noqa: BLE001 — a failed run is reported, and the other runs go on
        record["status"] = "failed"
        record["error"] = traceback.format_exc()
    record["wall_time_s"] = time.perf_counter() - start
    return record


def write_record(record: Mapping[str, Any], path: str | os.PathLike[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, allow_nan=False), encoding="utf-8")


def read_record(path: str | os.PathLike[str]) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _run_to_file(job: Job) -> dict[str, Any]:
    record = run_one(job)
    if job.out_path is not None:
        write_record(record, job.out_path)
    return {"job": job, "status": record["status"], "wall_time_s": record["wall_time_s"], "error": record["error"]}


def _init_worker(path: str) -> None:
    if path not in sys.path:
        sys.path.insert(0, path)
    single_thread()


def run_jobs(jobs: Iterable[Job], *, workers: int = 1, progress: Callable[[dict[str, Any]], None] | None = None) -> list[dict[str, Any]]:
    """Run jobs (serially, or in ``workers`` processes) and write each record to its
    ``out_path``. Returns one summary per job: the job, status, wall time and any error."""
    jobs = list(jobs)
    results: list[dict[str, Any]] = []
    if workers <= 1:
        for job in jobs:
            results.append(_run_to_file(job))
            if progress:
                progress(results[-1])
        return results
    ctx = get_context("spawn")
    results = [{}] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=(str(EXPERIMENTS),)) as pool:
        futures = {pool.submit(_run_to_file, job): i for i, job in enumerate(jobs)}
        for fut in as_completed(futures):
            results[futures[fut]] = fut.result()
            if progress:
                progress(results[futures[fut]])
    return results
