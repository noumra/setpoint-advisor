"""Baselines for the benchmark: one-factor-at-a-time and random search.

Both take the arm's engine configuration (for the knobs and their search box, ``u0``, the
objective and the constraints) and the same simulator interface as ``run_bo``:
``simulator(setting) -> outputs``. Both run the full trial budget, start with ``u0`` as trial 1,
and recommend, after every trial, the best measured setting meeting every configured constraint
by measurement (a missing reading is not met). Ties go to the earliest trial.

Each returns a log shaped like the engine's where the analysis reads it: ``trials`` (trial,
setting, outputs, mode, plus method details) and ``after_trial`` (trial, recommendation).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np
from bo_engine import EngineConfig

Simulator = Callable[[dict[str, float]], Mapping[str, Any]]

RANDOM_STREAM = 104_729  # second seed word of random search's own generator (the plants use 1, 2, …)
_EDGE_TOL = 1e-9  # in normalised units: a step ending this close outside the box is clipped onto the edge


def constraints_met(config: EngineConfig, outputs: Mapping[str, Any]) -> bool:
    """Every configured constraint met by measurement, whatever its kind."""
    for c in config.constraints:
        y = outputs.get(c.output)
        if y is None or not (y <= c.limit if c.sense == "<=" else y >= c.limit):
            return False
    return True


def improves(config: EngineConfig, y_new: float | None, y_ref: float | None) -> bool:
    """Whether a measured objective value is better than the reference (strictly)."""
    if y_new is None:
        return False
    if y_ref is None:
        return True
    return y_new > y_ref if config.objective.maximize else y_new < y_ref


def recommend(config: EngineConfig, trials: list[dict[str, Any]]) -> dict[str, Any]:
    """The best measured trial meeting every constraint by measurement, or no recommendation."""
    obj = config.objective.output
    best = None
    for t in trials:
        y = t["outputs"].get(obj)
        if y is None or not constraints_met(config, t["outputs"]):
            continue
        if best is None or improves(config, y, best["outputs"][obj]):
            best = t
    if best is None:
        return {"trial": None, "flag": "no_feasible_trial"}
    return {"trial": best["trial"], "setting": dict(best["setting"]), "measured": dict(best["outputs"])}


class _Run:
    """Calls the simulator, records the trial and the recommendation after it."""

    def __init__(self, config: EngineConfig, simulator: Simulator, budget: int, method: str, settings: dict[str, Any]) -> None:
        if budget < 1:
            raise ValueError(f"budget must be ≥ 1, got {budget}")
        self.config, self.simulator, self.budget = config, simulator, budget
        self.log: dict[str, Any] = {"method": method, "budget": budget, "settings": settings, "trials": [], "after_trial": []}

    @property
    def n(self) -> int:
        return len(self.log["trials"])

    def trial(self, setting: Mapping[str, float], mode: str, **details: Any) -> dict[str, Any]:
        setting = {k: float(setting[k]) for k in self.config.knob_names}
        raw = self.simulator(dict(setting))
        outputs = {name: (None if raw.get(name) is None else float(raw[name])) for name in self.config.output_names}
        record = {"trial": self.n + 1, "setting": setting, "outputs": outputs, "mode": mode, **details}
        self.log["trials"].append(record)
        self.log["after_trial"].append({"trial": record["trial"], "recommendation": recommend(self.config, self.log["trials"])})
        return record


def one_factor_at_a_time(
    config: EngineConfig, simulator: Simulator, budget: int, *, step: float = 0.10, min_step: float = 0.025
) -> dict[str, Any]:
    """One-factor-at-a-time from ``u0``.

    Visit the knobs in turn. At each visit, step the knob up by ``step`` × its range; while a
    step is kept, keep stepping the same way. If the first step up is not kept, try down the
    same way. (Down is not tried after a kept step up: it would lead back towards the setting
    just left.) A step is kept if the measured objective improves on the current setting's
    measured value and every constraint is met by measurement. A step that would leave the
    search box is skipped without spending a trial. After a full cycle over all knobs with no
    kept step, the step is halved, down to ``min_step`` × the range. Runs the full budget.
    """
    run = _Run(config, simulator, budget, "ofat", {"step": step, "min_step": min_step})
    obj = config.objective.output
    lows = np.array([i.low for i in config.inputs])
    spans = np.array([i.high - i.low for i in config.inputs])
    current = (np.array([config.u0[k] for k in config.knob_names]) - lows) / spans  # normalised
    y_current = run.trial(config.u0, "u0")["outputs"][obj]
    h, k, kept_in_cycle = step, 0, False

    while run.n < budget:
        kept_here = False
        for direction in (+1, -1):
            if kept_here:
                break
            while run.n < budget:
                cand = current.copy()
                cand[k] += direction * h
                if cand[k] < -_EDGE_TOL or cand[k] > 1.0 + _EDGE_TOL:
                    break  # outside the box: skipped, no trial
                cand[k] = min(max(cand[k], 0.0), 1.0)
                setting = dict(zip(config.knob_names, (lows + cand * spans).tolist(), strict=True))
                rec = run.trial(setting, "step", knob=config.knob_names[k], direction=direction, step=h)
                keep = improves(config, rec["outputs"][obj], y_current) and constraints_met(config, rec["outputs"])
                rec["kept"] = keep
                if not keep:
                    break
                current, y_current, kept_here = cand, rec["outputs"][obj], True
        kept_in_cycle = kept_in_cycle or kept_here
        k = (k + 1) % config.d
        if k == 0:  # a full cycle over all knobs is complete
            if not kept_in_cycle:
                h = max(h / 2.0, min_step)
            kept_in_cycle = False
    return run.log


def random_search(config: EngineConfig, simulator: Simulator, budget: int, *, seed: int) -> dict[str, Any]:
    """Trial 1 is ``u0``; then settings drawn uniformly in the search box from the method's own
    generator, seeded by ``(seed, RANDOM_STREAM)``. Runs the full budget."""
    run = _Run(config, simulator, budget, "random", {"seed": int(seed), "stream": RANDOM_STREAM})
    rng = np.random.default_rng([int(seed), RANDOM_STREAM])
    lows = np.array([i.low for i in config.inputs])
    spans = np.array([i.high - i.low for i in config.inputs])
    run.trial(config.u0, "u0")
    while run.n < budget:
        x = lows + rng.random(config.d) * spans
        run.trial(dict(zip(config.knob_names, x.tolist(), strict=True)), "random")
    return run.log
