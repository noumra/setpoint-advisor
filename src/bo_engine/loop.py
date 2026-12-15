"""The simulation loop ``run_bo``, built on :class:`Run`.

:class:`Run` holds one run's state and does the two halves of every trial:

- :meth:`Run.next_setting`: the setting to run next, either the initial design point or a BO
  proposal, including the ``little_left_to_gain`` check at proposals;
- :meth:`Run.record_trial`: record the outputs and update the models, the recommendation and
  the stop signals.

``run_bo`` is the loop around them: next setting → simulator → record the trial → stop checks.

1. Validate the configuration; every tensor is float64.
2. Initial phase: ``u0``, then the Latin hypercube points, through the simulator.
3. After the last initial trial: one-off fit of every hard-constraint GP. If BO cannot
   start, stop and record the reason in the log.
4. BO phase, until ``max_trials``: propose, run the simulator, then update.
5. Return the ``TrialLog``; with ``log_path``, also write it as one JSON file.

Messages are warnings in the log; nothing waits for acknowledgement. Stop signals are computed
and logged after every trial, with the first trial each one fired at.
The run ends at ``max_trials``, when BO cannot start, or when a signal listed in ``stop_on``
fires. ``little_left_to_gain`` is evaluated at BO proposals only: when it fires and is
listed, the run ends before that proposal is simulated, and the proposal is logged but is not
a trial. If a listed signal fires after the last trial allowed by ``max_trials``, the signal
is the stop reason.
"""

from __future__ import annotations

import functools
import operator
import os
from dataclasses import replace
from typing import Any, Callable, Iterable, Mapping

from .config import EngineConfig, load_config, part_a_warnings
from .dataset import training_set
from .initial_design import draw_block, initial_point
from .models import ModelSet, StandardParams, gp_diagnostics, update_after_bo_trial
from .models.fitting import fit_hard_gp, fit_standard_gp
from .proposal import propose
from .recommendation import recommend
from .reports import overrun_risk, u0_check
from .space import float64_default
from .stopping import (
    LITTLE_LEFT,
    SIGNALS,
    STAGNATION,
    TARGET_REACHED,
    Stagnation,
    fired,
    stop_signals,
    update_stagnation,
)
from .trials import INITIAL, SAFE_SET_EMPTY, TrialLog, TrialRecord, make_record

Simulator = Callable[[dict[str, float]], Mapping[str, Any]]

MAX_TRIALS, BO_CANNOT_START = "max_trials", "bo_cannot_start"  # why the loop ended, besides a signal
STOP_ON = (TARGET_REACHED, LITTLE_LEFT, STAGNATION)  # the signals ``stop_on`` may list


def _in_float64(method):
    """Run a :class:`Run` method with float64 as torch's default dtype, restoring the caller's
    default afterwards (see :func:`~bo_engine.space.float64_default`)."""

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with float64_default():
            return method(*args, **kwargs)

    return wrapper


def signal_3(proposal_log: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Signal 3, ``little_left_to_gain``, of a proposal, or ``None`` when it is not computed.

    Not computed at initial trials and when the safe set is empty. That includes a proposal that
    became ``safe_set_empty`` because every fallback candidate failed the final check: its log
    keeps the value for information, but the signal does not fire, does not count in
    ``first_fired`` and can't stop the run.
    """
    if proposal_log is None or proposal_log["mode"] == SAFE_SET_EMPTY:
        return None
    return proposal_log["little_left_to_gain"]


def signals_at_proposal(proposal_log: Mapping[str, Any] | None) -> list[str]:
    """The stop signals active at a proposal: signal 3, ``little_left_to_gain``, is evaluated at
    BO proposals only. Empty for initial trials, and when the safe set is empty."""
    return fired({LITTLE_LEFT: signal_3(proposal_log)})


class Run:
    """One run's state, kept in memory: the configuration, the models and their hyperparameters
    (``gp_params``), the trial records and log, and the stagnation state.

    ``config`` is the effective configuration (the ``run_bo`` arguments already applied).
    ``cannot_start`` lists why BO cannot start, once the initial phase is complete; empty
    otherwise.
    """

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.models = ModelSet(config)
        self.std_params: dict[str, StandardParams] = {}
        self.std_status: dict[str, str] = {}
        self.log = TrialLog(
            seed=config.seed,
            max_trials=config.settings.max_trials,
            mode=config.mode,
            config=config.to_dict(),  # a copy of the validated configuration
            first_fired=dict.fromkeys(SIGNALS),
        )
        self.records: list[TrialRecord] = self.log.trials  # filled as the run goes
        self.stagnation = Stagnation()
        self.last_initial = config.n_initial_trials
        self.blocks = [draw_block(config, 2, config.n_initial)]  # the LHS draw
        self.cannot_start: list[str] = []

    # ------------------------------------------------------------------ the two halves of a trial

    @_in_float64
    def next_setting(self, trial: int) -> tuple[dict[str, float], str, dict[str, Any] | None]:
        """The setting for ``trial``: ``(setting, mode, proposal_log)``.

        Initial phase: the design point (``u0``, then the LHS points), mode ``initial``, no
        proposal log. BO phase: a proposal with its mode and log (``proposal.py``); its warnings
        are logged, and a ``little_left_to_gain`` firing is recorded.
        """
        self._check_next(trial)
        if trial <= self.last_initial:
            setting, _ = initial_point(self.config, self.blocks, trial)
            return setting, INITIAL, None
        if self.cannot_start:
            raise RuntimeError("BO cannot start: " + " ".join(self.cannot_start))
        p = propose(self.config, self.models, self.records, trial=trial)
        for text in p.warnings:
            self.log.warn(trial, text)
        self._mark_fired(trial, signals_at_proposal(p.log))
        return p.setting, p.mode, p.log

    @_in_float64
    def record_trial(
        self,
        trial: int,
        setting: Mapping[str, float],
        raw_outputs: Mapping[str, Any],
        mode: str,
        proposal_log: dict[str, Any] | None = None,
    ) -> list[str]:
        """Record trial ``trial`` and update everything; return the stop signals active after it.

        In order: the record with its flags and any rejected values; the u0 check, after trial 1
        and after ``safe_set_empty`` trials; in the BO phase, the update of the hard GPs
        (``_update_hard``); the refit of the other GPs; after the last initial trial, the check that
        BO can start and the one-off hard fit; the recommendation, the stagnation streak and the
        log entry for the trial.
        """
        self._check_next(trial)
        config, log, records = self.config, self.log, self.records
        record, warnings = make_record(config, trial, dict(setting), raw_outputs, mode, proposal_log)
        for text in warnings:
            log.warn(trial, text)
        records.append(record)
        u0 = self._check_u0(trial, record) if trial == 1 or mode == SAFE_SET_EMPTY else None
        bo_phase = trial > self.last_initial
        refit_log = self._update_hard(trial) if bo_phase else []
        self._refit_standard(trial)
        if trial == self.last_initial:
            self.cannot_start = _bo_cannot_start(config, records) or self._one_off_hard_fit(trial)
        rec = recommend(config, self.models, records)
        if bo_phase:
            self.stagnation = update_stagnation(config, self.stagnation, mode, rec.get("incumbent_value"))
        active = self._report(trial, rec, little_left=signal_3(proposal_log), refit_log=refit_log, u0=u0)
        if trial == self.last_initial:
            if self.cannot_start:
                log.warn(trial, "BO cannot start: " + " ".join(self.cannot_start))
            else:
                self.stagnation = Stagnation(0, rec.get("incumbent_value"))  # reference at the end of the initial phase
        return active

    def finish(self, stop_reason: str) -> TrialLog:
        """End the run: record what ended it and the overrun-risk report."""
        self.log.stop_reason = stop_reason
        self.log.overrun_risk = overrun_risk(self.config, self.records)
        return self.log

    # ------------------------------------------------------------------ steps of record_trial

    def _check_next(self, trial: int) -> None:
        if trial != len(self.records) + 1:
            raise ValueError(f"trial {trial}: the next trial is {len(self.records) + 1}")

    def _check_u0(self, trial: int, record: TrialRecord) -> dict[str, Any]:
        """Check the outputs measured at ``u0`` against the hard limits; a violation is logged as a warning."""
        result = u0_check(self.config, record.outputs)
        if result["warning"]:
            self.log.warn(trial, result["warning"])
        return result

    def _refit_standard(self, trial: int) -> None:
        """Refit every objective, soft-constraint and role-less GP on all its data,
        from the first trial with a measured value. A failed fit falls back to the previous
        hyperparameters and is logged as a warning."""
        for spec in self.config.outputs:
            if self.config.role(spec.name) == "hard":
                continue
            ts = training_set(self.config, self.records, spec.name)
            if ts.n == 0:
                continue
            fit = fit_standard_gp(self.config, ts, previous=self.std_params.get(spec.name))
            self.models.standard[spec.name] = fit.model
            self.std_params[spec.name] = fit.params
            self.std_status[spec.name] = fit.status
            if fit.warning:
                self.log.warn(trial, fit.warning)

    def _one_off_hard_fit(self, trial: int) -> list[str]:
        """One-off fit of every hard-constraint GP after the last initial trial.
        Returns the reasons it failed, if any."""
        reasons = []
        for c in self.config.hard_constraints:
            fit = fit_hard_gp(self.config, c, training_set(self.config, self.records, c.output), trial=trial)
            if fit.success:
                self.models.hard[c.output] = (fit.model, fit.params)
            else:
                reasons.append(fit.reason)
        return reasons

    def _update_hard(self, trial: int) -> list[dict[str, Any]]:
        """BO phase: clear-miss check and event-triggered refit, then rebuild every hard GP
        with its frozen values. Returns the refit log."""
        refit_log = []
        latest = self.records[-1].outputs
        for c in self.config.hard_constraints:
            _, current = self.models.hard[c.output]
            ts = training_set(self.config, self.records, c.output)
            upd = update_after_bo_trial(self.config, c, ts, current, trial=trial, measured=latest.get(c.output))
            self.models.hard[c.output] = (upd.model, upd.params)
            if upd.log is not None:
                refit_log.append(upd.log)
            if upd.event == "failed":  # keep the frozen (or previous) values and warn
                reason = "; ".join(upd.log.get("reasons", [])) if upd.log else ""
                kept = "the frozen model" if c.freeze_after_initial else "the previous values"
                self.log.warn(trial, f"Refit of {c.output} failed ({reason}); keeping {kept}.")
        return refit_log

    def _report(self, trial: int, rec: dict[str, Any], *, little_left, refit_log, u0) -> list[str]:
        """Log the recommendation, stop signals, diagnostics, hyperparameters and overrun risk.
        Records first firings and returns the signals active after this trial."""
        signals = stop_signals(self.config, self.records, self.stagnation, little_left=little_left)  # time_budget is ignored
        self.log.after_trial.append(
            {
                "trial": trial,
                "recommendation": rec,
                "stop_signals": signals,
                "diagnostics": self._diagnostics(),
                "gp_params": self._gp_params(),
                "overrun_risk": overrun_risk(self.config, self.records),
                "refit_log": refit_log,
                "u0_check": u0,
            }
        )
        active = fired(signals)
        self._mark_fired(trial, active)
        return active

    def _mark_fired(self, trial: int, names: list[str]) -> None:
        for name in names:
            if self.log.first_fired[name] is None:
                self.log.first_fired[name] = trial

    def _gp_params(self) -> dict[str, dict[str, Any]]:
        """Hyperparameters of every GP."""
        out = {k: {**p.to_dict(), "status": self.std_status[k]} for k, p in self.std_params.items()}
        out.update({k: params.to_dict() for k, (_, params) in self.models.hard.items()})
        return out

    def _diagnostics(self) -> dict[str, dict[str, Any]]:
        """Fit diagnostics of every GP that exists."""
        out = {k: gp_diagnostics(self.config, k, m) for k, m in self.models.standard.items()}
        out.update({k: gp_diagnostics(self.config, k, m, params) for k, (m, params) in self.models.hard.items()})
        return out


def _bo_cannot_start(config: EngineConfig, records: list[TrialRecord]) -> list[str]:
    """Outputs with fewer than 2 measured values at the end of the initial phase."""
    reasons = []
    for name in config.output_names:
        n = sum(1 for r in records if r.outputs.get(name) is not None)
        if n < 2:
            reasons.append(f"{name}: only {n} measured value(s); BO needs at least 2.")
    return reasons


def _check_stop_on(stop_on: Iterable[str]) -> tuple[str, ...]:
    if isinstance(stop_on, str):
        raise TypeError(f"stop_on takes a sequence of signal names, e.g. ({stop_on!r},), not a string")
    names = tuple(stop_on)
    unknown = [n for n in names if n not in STOP_ON]
    if unknown:
        raise ValueError(f"stop_on: unknown signal(s) {unknown}; allowed: {list(STOP_ON)}")
    return names


def _check_max_trials(max_trials: Any) -> int:
    """The same rule as the configuration's ``max_trials``: an integer ≥ 1."""
    try:
        n = operator.index(max_trials)
    except TypeError:
        raise TypeError(f"max_trials: must be an integer, got {max_trials!r}") from None
    if n < 1:
        raise ValueError(f"max_trials: must be ≥ 1, got {n}")
    return n


def run_bo(
    config: EngineConfig | Mapping[str, Any] | str | os.PathLike[str],
    simulator: Simulator,
    seed: int,
    max_trials: int | None = None,
    log_path: str | os.PathLike[str] | None = None,
    stop_on: Iterable[str] = (),
) -> TrialLog:
    """Run safe BO on a simulator and return the trial log.

    ``simulator`` takes a setting (dict, real units) and returns the outputs (dict, real units,
    ``None`` for a missing reading); it adds its own measurement noise. ``seed`` is the run
    seed of every draw and overrides the configuration's. ``max_trials`` overrides the
    configuration's and is the budget everywhere in the run, ``budget_used`` included; the
    log records the effective seed and budget. ``stop_on``: any of ``target_reached``,
    ``little_left_to_gain`` and ``stagnation``; the run ends when one of them fires. Default:
    none, so the run uses the full budget.
    """
    stop_on = _check_stop_on(stop_on)
    config = load_config(config)
    n_max = config.settings.max_trials if max_trials is None else _check_max_trials(max_trials)
    config = replace(config, seed=int(seed), settings=replace(config.settings, max_trials=n_max))  # the values the run uses
    run = Run(config)
    for text in part_a_warnings(config):  # settings a simulation run doesn't use, e.g. time_budget
        run.log.warn(None, text)

    def listed(names: list[str]) -> str | None:
        """The first fired signal that ends the run, in the order of ``SIGNALS``."""
        return next((n for n in names if n in stop_on), None)

    reason = MAX_TRIALS
    while len(run.records) < n_max:
        trial = len(run.records) + 1
        setting, mode, proposal_log = run.next_setting(trial)
        if hit := listed(signals_at_proposal(proposal_log)):  # before simulating: logged, not a trial
            run.log.stopped_proposal = {"trial": trial, "setting": dict(setting), "mode": mode, "proposal": proposal_log}
            reason = hit
            break
        active = run.record_trial(trial, setting, simulator(dict(setting)), mode, proposal_log)
        if run.cannot_start:
            reason = BO_CANNOT_START
            break
        if hit := listed(active):  # e.g. the target reached by an initial trial
            reason = hit
            break
    log = run.finish(reason)
    if log_path is not None:
        log.write_json(log_path)
    return log
