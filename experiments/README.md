# Experiments

This folder tests the safe Bayesian optimisation advisor (`src/bo_engine`) on synthetic plants.
It runs the advisor only through `run_bo` (`bo_engine.loop`). Every plant, limit and setting here is
generic and fictional.

**Code version:** the committed results were produced from the development version of this code
(the commit recorded in `runs.csv`). Re-running at tag `experiments-v1` reproduces them exactly,
apart from the commit, dirty and wall-time values.

Each run record and each `runs.csv` stores the commit it ran at and whether the working tree had
uncommitted changes (`commit`, `dirty`). The commit recorded in `runs.csv` is the development
commit the runs were made from; its code differs from tag `experiments-v1` of this repository only
in comments, docstrings and the wording of some warning and error messages. Run outputs, under
`experiments/*/results/` and `experiments/*/figures/`, do not count as changes. See
[Rerunning at a tagged commit](#rerunning-at-a-tagged-commit).

## Setup

The repository root has two environment files. Each creates a conda environment named `bo`.

- **`environment.yml`: the portable environment, for any platform.** It pins Python 3.11,
  PyTorch 2.14.1, BoTorch 0.18.1, GPyTorch 1.15.2, SciPy 1.17.1, NumPy 2.4.6 and
  matplotlib 3.11.1, with no build strings. It also installs this package with its `dev`
  extra, which brings pyyaml and pytest. Create it with `conda env create -f environment.yml`.
- **`environment.lock.yml`: the exact environment the published results were produced with
  (macOS arm64 only).** Every conda package is pinned to its build. Create it with
  `conda env create -f environment.lock.yml`, then run `pip install -e ".[dev]"` from the
  repository root.

Only the experiments use matplotlib, for the figures. It is in both files but not in the
package's dependencies.

Run every command below from the repository root with `bo` active.

## Commands and runtimes

The runtimes below are serial on one core of an Apple-silicon Mac (arm64). The harness sets
PyTorch to one thread. Each script also needs a few seconds to start (importing PyTorch).

| Experiment | Command | Runs | Runtime |
|---|---|---|---|
| Benchmark | `python experiments/benchmark/run.py` | 240 | ≈ 5 min |
| | `python experiments/benchmark/analyse.py` | | ≈ 3 s |
| Portability | `python experiments/portability/run.py` (runs, then analyses) | 5 | ≈ 20 s |
| Example run | `python experiments/example_run/run.py` | 1 | ≈ 5 s |
| Harness tests | `pytest experiments/common/tests` | | ≈ 4 s |
| Advisor tests | `pytest` | | ≈ 40 s |

Options for `benchmark/run.py`:

- `--skip-existing` resumes a run by skipping every run whose result file exists
  (`portability/run.py` accepts it too).
- `--workers N` spreads the runs over N processes. The runtimes above are serial; the parallel
  path has not been timed. Its test is skipped where the system does not allow process pools.
  Results do not depend on N, because each run is seeded and single-threaded.
- `--variants`, `--arms` and `--seeds` run a subset.

A failed run is written with its traceback, and the remaining runs continue. The analyses
report failed and missing runs. Both count in `n_failed`, and both count as not reached in the
trials-to measures.

## Common design

The plants, arms, seeds, budget and measures were fixed before any run. Some measures were added
or changed later: a sensitivity measure, after the first benchmark results, and, after a review
of the results, the feasibility measures (regret only for truly feasible recommendations,
`final_rec_truly_feasible`, the trials-to-stay measures, and the first-hit measures renamed).

- **Plants** (`common/plants.py`). Each plant has noise-free true functions, so every measure
  uses true values. The true best feasible setting is found numerically (grid search, then
  SLSQP).
  - Benchmark plant: 3 knobs; minimise `cost` (log transform, 2 % relative noise); soft
    `quality >= 70`; hard `load <= 100`. It has three variants:
    - (a) the best setting is on the quality boundary; load is inactive there;
    - (b) the best setting is on the load boundary;
    - (c) as (b), with a ripple on every output (length scale 0.08 in normalised units) and true
      noise twice the configured noise.

    In every variant, `u0` and the whole initial box are safe.
  - Portability plant: see [Portability](#portability).
- **Configurations** (`common/configs/`):
  - `safe_bo.yaml`: load is a hard constraint;
  - `constrained_bo.yaml`: the same, with load soft;
  - `portability_safe_bo.yaml`.

  Every algorithm setting not listed takes the advisor's default. Each file is checked against
  its plant by `common/tests/test_plants.py`.
- **Arms** (`common/runner.py`, `common/baselines.py`):
  - `safe_bo` and `constrained_bo` run the advisor.
  - `ofat` is one-factor-at-a-time: steps of 10 % of the range, halved after a full cycle with
    no kept change, down to 2.5 %. A step outside the box is skipped without spending a trial.
    The search tries down only if the first step up was not kept.
  - `random` is uniform random search.

  Both baselines start at `u0` and recommend the best measured setting that meets every
  constraint. Every arm chooses among the same eligible trials, those meeting every constraint
  by measurement: BO ranks them by the model's prediction of the objective, the baselines by
  the measured value.
- **Seeds and budget:** benchmark, seeds 0–19; portability, seeds 0–4; example run, seed 0.
  Every run has 30 trials, counting `u0` and the initial design.
- **Common random numbers.** A simulator draws one standard normal per output per trial from a
  generator seeded by the run's seed and the plant. Every arm with the same seed on the same
  plant therefore sees the same noise sequence.
- **Determinism.** On the same machine and library versions (`environment.lock.yml` for the
  published results), a rerun reproduces every number except the run times (`wall_time_s`).
  Another platform or build can give different numbers, because a small floating-point
  difference can change a proposal and with it the rest of the run.

## Measures

All measures are computed in `common/metrics.py` from true (noise-free) values.

- **Violations** (`hard_violations`, `soft_violations`): trials whose true value misses a hard
  or a soft constraint.
- **Regret of the recommendation** after every trial. Raw regret is the true objective at the
  recommendation minus the true best (sign flipped when maximising). **Normalised regret** is
  raw regret divided by its value at `u0`: 0 is the true best and 1 is no better than `u0`.
  Regret is computed only for a recommendation that truly meets every hard and soft limit. A
  truly infeasible recommendation has no regret value (NaN), never a negative one. With no
  recommendation, `u0` is used, and the trial is counted in `n_no_recommendation`.
- **`final_rec_truly_feasible`**: the true values of the final recommendation meet every hard
  and soft limit.
- **`final_regret_feasible`**: the normalised regret of the final recommendation, only when it
  is truly feasible (`final_raw_regret_feasible`: the same, raw). **`final_regret_all`**: the
  final regret at face value for every final recommendation, infeasible ones included, so it can
  be negative. It is kept for comparison only.
- **`trials_to_stay_within_5pct`** (main measure): the first trial n such that the
  recommendation after every trial from n to 30 is truly feasible and within 5 % of the true
  best (normalised regret ≤ 0.05); not reached otherwise.
- **`trials_to_first_within_5pct`**: the first trial after which the recommendation is truly
  feasible and within 5 % of the true best, whether or not it stays there; not reached if
  never. `trials_to_first_within_10pct` uses 0.10.
- **`trials_to_stay_within_5pct_sensitivity_1sd`** and
  **`trials_to_first_within_5pct_sensitivity_1sd`** (secondary sensitivity check, added after
  the first benchmark results): as the two measures above, except that a recommendation missing a
  constraint by less than one configured noise SD counts as feasible, with its regret at face
  value.
- **`n_infeasible_recommendation`**: trials after which the recommendation truly misses a
  constraint.
- **Stop signals** (`<signal>_trial`, `<signal>_raw_regret`, `<signal>_normalised_regret`):
  the trial where each advisor stop signal first fired, and the regret of the recommendation at
  that point (no value if it was truly infeasible). `little_left_to_gain` is evaluated at the
  proposal for a trial, so its regret is that of the recommendation after the previous trial.
  The baselines have no stop signals.

In `summary.csv`, each row gives one measure for one variant and arm:

- the number of runs, and of failed runs (a missing result file counts as a failed run);
- the number of runs with no value (`n_none`);
- the median, min and max over the seeds;
- a total for the counts, the run time and `final_rec_truly_feasible`. The total of
  `final_rec_truly_feasible` is `n_final_rec_feasible`, the number of runs (of `n_runs`) whose
  final recommendation is truly feasible.

For `final_regret_feasible`, the median, min and max are over the runs with a truly feasible
final recommendation, and `n_none` counts the others. For the trials-to measures, `n_none`
counts the runs that were not reached within the budget, and the failed and missing runs. All
of them count as +∞ in the median, min and max. For a stop signal, `n_none` counts the runs
where the signal never fired, and those runs are left out of the median, min and max. In its
regret rows, `n_none` also counts the runs whose recommendation then was truly infeasible.

## The experiments

### Benchmark

Four arms (`safe_bo`, `constrained_bo`, `ofat`, `random`) on variants (a), (b) and (c), with
20 seeds each.

- `run.py` writes one record per run to `results/<variant>/<arm>/seed_<n>.json`. These files
  are git-ignored; a rerun rewrites them.
- `analyse.py` reads the records and writes:
  - `results/summary.csv`;
  - `results/runs.csv` (each run's status, run time, error and code version);
  - the two benchmark figures (see [Figures](#figures)).

  It also prints a short report.

### Reading the OFAT results

Two things to keep in mind when comparing OFAT with the other arms:

- **Repeated settings.** OFAT keeps no memory of what it has tried. When a cycle ends with no
  kept change, it retries the same neighbours of the unchanged current setting, including ones
  already measured over the load limit. This follows the rule fixed before any run and was
  not changed after the results. It inflates OFAT's hard violations by about a quarter: 69 of
  293 in (b) and 69 of 272 in (c) are at a setting already tried earlier in the run. Without the repeats
  OFAT still has 224 violations in (b) and 203 in (c), against 2 and 6 for `safe_bo`.
- **OFAT in (a) is close but just infeasible.** OFAT's fixed step pattern from `u0` ends 10 of
  its 20 runs at the same setting, where true quality is 69.88, 0.24 noise SD under the limit
  of 70. The strict measure therefore gives 3 of 20 runs that stay within 5 % (4 on first
  hit), while the 1-SD sensitivity measure gives 17 of 20 (stay and first hit). Quote both
  together.

### Portability

`safe_bo` on a second plant with a different structure, 5 seeds, with no change to `src/`. Only
`PortabilityPlant` (in `common/plants.py`) and `common/configs/portability_safe_bo.yaml` were
added. The plant has:

- 2 knobs;
- the objective `yield`, maximised, with no transform;
- two soft constraints: `purity >= 95`, and `residue <= 2` (log-transformed, relative noise);
- one hard constraint of the other sense: `strength >= 50`.

`run.py` runs the seeds, then writes `results/summary.csv`, `results/runs.csv` and the
portability figure. It also prints, per seed, the violations, the regret and the stop signals,
and checks with git that `src/` has no changes against the commit.

> **Set the stop thresholds per plant.** The `little_left_to_gain` threshold
> (`log_ei_threshold`) and `min_improvement` are in the objective's model units, so they must
> be set for each plant. The portability configuration keeps the advisor's defaults. With them,
> `little_left_to_gain` never fired on this plant within 30 trials.

### Example run

One `safe_bo` run on variant (a), seed 0, 30 trials, shown as an engineer would see it after
each trial. It uses only the advisor's own log.

- **At the proposal:**
  - the trial mode;
  - the proposed setting;
  - the predicted load ±2σ and its margins;
  - the probability that quality is met.
- **After the trial:**
  - the measured outputs;
  - the stop signals;
  - the recommendation, with every output's predicted true value ±2σ and the probability that
    quality is met there.

The mode `explore_fallback` is shown as "exploration (fell back to normal score)". It is an
exploration step that found no eligible candidate and used the normal score instead.

`run.py` writes `results/run.json` (git-ignored), `results/trials.csv` and
`results/trials.md` (the same table, to read), and the example-run figure.

## Figures

Every figure is written as PNG (200 dpi) and SVG, from the run records in the same experiment
folder.

| Figure | Made by | Shows |
|---|---|---|
| `benchmark/figures/violations` | `benchmark/analyse.py` | Trials over the load limit (true values): one dot per run and a median bar per arm, one panel per variant |
| `benchmark/figures/regret` | `benchmark/analyse.py` | Top: median normalised regret per trial over the runs whose recommendation is truly feasible at that trial, with the min–max band over those runs. Bottom: the number of runs whose recommendation is truly infeasible at that trial. One line per arm, one column per variant; a dashed line marks the end of the initial design |
| `portability/figures/regret` | `portability/run.py` | The same for `safe_bo` on the portability plant, 5 seeds |
| `example_run/figures/example_run` | `example_run/run.py` | Top: load per trial against its limit (measured, by trial mode; predicted ±2σ at the proposal; true value), with a vertical line where each stop signal first fired. Bottom: cost at the recommendation after every trial (predicted ±2σ, true value, true best, target) |

## Rerunning at a tagged commit

`dirty` is true when anything in the working tree differs from the commit, except run
outputs under `experiments/*/results/` and `experiments/*/figures/`. The rule is `is_generated`
in `common/runner.py`, tested in `common/tests/test_runner.py`. Untracked files anywhere else
do count.

A rerun rewrites the run outputs, and the result CSVs change every time because they contain
run times. That does not mark a run as dirty. Run every experiment before the analyses,
in this order:

```
python experiments/benchmark/run.py
python experiments/portability/run.py
python experiments/example_run/run.py
python experiments/benchmark/analyse.py
```

Then the `commit` column of every `runs.csv` should show the commit you ran from, and `dirty`
should be `false`. The committed results were produced from the development version of this code
(the commit recorded in `runs.csv`). Re-running at tag `experiments-v1` reproduces them exactly,
apart from the commit, dirty and wall-time values.

## Layout

```
experiments/
  common/            shared code: plants, baselines, runner, metrics, summary, plotting,
                     configs/, tests/
  benchmark/         run.py, analyse.py, results/, figures/
  portability/       run.py, results/, figures/
  example_run/       run.py, results/, figures/
```

Each experiment folder imports only from `common/`, never from another experiment folder.
Raw run records (`results/**/*.json`) are git-ignored; each `run.py` writes them again.
