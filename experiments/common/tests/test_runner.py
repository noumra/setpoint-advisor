"""The runner: common random numbers across arms, run records, overrides and failures, and the
code version's rule that run outputs do not make a run dirty.

The BO arms run with a budget of 8 (7 initial trials and one BO trial): an interface check,
not a performance test.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor

import pytest

from common.plants import get_plant
from common.runner import (
    ARMS,
    Job,
    apply_overrides,
    changed_paths,
    git_state,
    is_generated,
    load_raw_config,
    read_record,
    run_jobs,
    run_one,
)

BUDGET = 8


@pytest.fixture(scope="module")
def records():
    return {arm: run_one(Job(plant="c", arm=arm, seed=3, budget=BUDGET)) for arm in ARMS}


def noise_draws(record):
    """Standardised noise of every trial, from the measured and the true values."""
    plant = get_plant(record["job"]["plant"])
    out = []
    for t, tv in zip(record["log"]["trials"], record["true"]["trials"], strict=True):
        row = []
        for o in plant.outputs:
            y, true, sd = t["outputs"][o.name], tv["values"][o.name], o.noise * plant.noise_factor
            row.append((y - true) / sd if o.noise_type == "absolute" else (y / true - 1.0) / sd)
        out.extend(row)
    return out


def test_every_arm_runs_and_records_what_the_analysis_needs(records):
    for arm, r in records.items():
        assert r["status"] == "ok", r["error"]
        assert r["label"] == arm and r["job"]["arm"] == arm
        assert len(r["log"]["trials"]) == len(r["true"]["trials"]) == len(r["true"]["recommendations"]) == BUDGET
        assert r["plant"]["variant"] == "c" and r["plant"]["true_best"]["objective"] > 0
        assert {c["output"]: c["noise_sd"] for c in r["plant"]["constraints"]} == {"quality": 0.5, "load": 1.0}  # configured, not ×2
        assert set(r["code_version"]) == {"commit", "dirty"}
        assert r["wall_time_s"] > 0
        json.dumps(r, allow_nan=False)  # writable as strict JSON
    assert records["safe_bo"]["log"]["first_fired"] is not None  # the engine's own log
    assert records["safe_bo"]["log"]["config"]["constraints"][1]["kind"] == "hard"
    assert records["constrained_bo"]["log"]["config"]["constraints"][1]["kind"] == "soft"


def test_all_arms_see_the_same_noise_sequence(records):
    reference = noise_draws(records["random"])
    for arm in ARMS:
        assert noise_draws(records[arm]) == pytest.approx(reference, abs=1e-8), arm


def test_recommendation_true_values_fall_back_to_u0():
    r = run_one(Job(plant="a", arm="random", seed=0, budget=3))
    plant = get_plant("a")
    for rec, entry in zip(r["true"]["recommendations"], r["log"]["after_trial"], strict=True):
        if entry["recommendation"]["trial"] is None:
            assert rec["fallback_u0"] and rec["setting"] == plant.u0
        else:
            assert rec["setting"] == entry["recommendation"]["setting"]
        assert rec["values"] == plant.true_values(rec["setting"])


def test_overrides():
    raw = load_raw_config("safe_bo.yaml")
    out = apply_overrides(raw, {"tau": 1.0, "epsilon": 0.0, "constraints": {"load": {"freeze_after_initial": False}}})
    assert out["tau"] == 1.0 and out["epsilon"] == 0.0
    assert next(c for c in out["constraints"] if c["output"] == "load")["freeze_after_initial"] is False
    assert "tau" not in raw and "freeze_after_initial" not in raw["constraints"][1]  # the original is untouched
    with pytest.raises(KeyError):
        apply_overrides(raw, {"constraints": {"nothing": {"kind": "soft"}}})


def test_an_override_reaches_the_engine():
    r = run_one(Job(plant="a", arm="safe_bo", seed=0, budget=BUDGET, overrides={"tau": 1.0, "constraints": {"load": {"freeze_after_initial": False}}}))
    assert r["status"] == "ok", r["error"]
    assert r["log"]["config"]["tau"] == 1.0
    assert r["log"]["config"]["constraints"][1]["freeze_after_initial"] is False


def test_a_failed_run_is_recorded_not_raised():
    r = run_one(Job(plant="a", arm="no_such_arm", seed=0, budget=3))
    assert r["status"] == "failed" and "unknown arm" in r["error"] and r["log"] is None


def process_pool_available() -> bool:
    """Some restricted environments forbid the semaphores a process pool needs."""
    try:
        ProcessPoolExecutor(max_workers=1).shutdown()
    except (NotImplementedError, OSError):
        return False
    return True


def baseline_jobs(tmp_path):
    return [Job(plant="b", arm=arm, seed=s, budget=6, out_path=str(tmp_path / f"{arm}_{s}.json")) for arm in ("ofat", "random") for s in (0, 1)]


def test_run_jobs_writes_one_record_per_job_in_order(tmp_path):
    jobs = baseline_jobs(tmp_path)
    done = run_jobs(jobs)
    assert [r["job"] for r in done] == jobs and all(r["status"] == "ok" for r in done)
    assert [read_record(j.out_path)["job"]["seed"] for j in jobs] == [0, 1, 0, 1]


@pytest.mark.skipif(not process_pool_available(), reason="this platform forbids process pools (e.g. a sandbox)")
def test_parallel_runs_equal_serial_runs(tmp_path):
    jobs = baseline_jobs(tmp_path)
    run_jobs(jobs)
    logs = {j.out_path: read_record(j.out_path)["log"] for j in jobs}
    done = run_jobs(jobs, workers=2)
    assert [r["job"] for r in done] == jobs and all(r["status"] == "ok" for r in done)
    assert {j.out_path: read_record(j.out_path)["log"] for j in jobs} == logs


# --- code version: run outputs do not make a run dirty ---

GIT = shutil.which("git")


@pytest.mark.parametrize(
    ("path", "generated"),
    [
        ("experiments/benchmark/results/summary.csv", True),
        ("experiments/benchmark/results/a/safe_bo/seed_0.json", True),
        ("experiments/example_run/figures/example_run.png", True),
        ("experiments/benchmark/run.py", False),
        ("experiments/benchmark/results.py", False),
        ("experiments/common/runner.py", False),
        ("experiments/common/tests/results/x.csv", False),  # deeper than an experiment folder
        ("experiments/results/summary.csv", False),  # not inside an experiment folder
        ("experiments/README.md", False),
        ("results/summary.csv", False),
        ("src/bo_engine/loop.py", False),
    ],
)
def test_only_an_experiments_results_and_figures_are_generated(path, generated):
    assert is_generated(path) is generated


def test_changed_paths_reads_both_paths_of_a_rename():
    status = " M experiments/b/results/s.csv\0R  experiments/b/figures/new.svg\0src/old name.py\0?? a b.txt\0"
    assert changed_paths(status) == ["experiments/b/results/s.csv", "experiments/b/figures/new.svg", "src/old name.py", "a b.txt"]


@pytest.mark.skipif(GIT is None, reason="git is not installed")
def test_generated_outputs_do_not_make_the_working_tree_dirty(tmp_path):
    def git(*args: str) -> None:
        settings = ("user.name=test", "user.email=test@example.invalid", "commit.gpgsign=false", "core.hooksPath=/dev/null")
        subprocess.run([GIT, *[a for s in settings for a in ("-c", s)], *args], cwd=tmp_path, check=True, capture_output=True)

    def write(path: str, text: str = "x") -> None:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)

    def dirty() -> bool | None:
        return git_state(tmp_path)["dirty"]

    git("init", "-q")
    write("experiments/benchmark/run.py")
    write("experiments/benchmark/results/summary.csv")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    assert git_state(tmp_path)["commit"] and dirty() is False

    # Outputs rewritten or added, tracked or not, including in an untracked experiment folder
    # and with a space in the name: still clean.
    write("experiments/benchmark/results/summary.csv", "rerun")
    write("experiments/benchmark/results/a/safe_bo/seed 0.json")
    write("experiments/benchmark/figures/regret.svg")
    write("experiments/new_experiment/results/summary.csv")
    assert dirty() is False

    write("experiments/benchmark/run.py", "changed")  # a tracked file changed
    assert dirty() is True
    git("checkout", "--", "experiments/benchmark/run.py")
    assert dirty() is False

    write("experiments/common/new.py")  # an untracked file, in an untracked folder
    assert dirty() is True
    (tmp_path / "experiments/common/new.py").unlink()
    assert dirty() is False

    git("mv", "experiments/benchmark/run.py", "experiments/benchmark/results/run.py")  # renamed into the outputs
    assert dirty() is True
