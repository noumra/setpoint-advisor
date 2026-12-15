"""Trial record and trial log.

A trial record holds the trial number, the setting (real units), one value per output (null if
missing), the trial mode, the flags ``violated_hard``, ``violated_soft`` and ``not_measured``,
the measured margin per hard constraint, and, for BO trials, the proposal's log.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .config import EngineConfig
from .outputs import classify, measured_margins, value_problem

INITIAL, EXPLOIT, EXPLORE, EXPLORE_FALLBACK, SAFE_SET_EMPTY = (
    "initial",
    "exploit",
    "explore",
    "explore_fallback",
    "safe_set_empty",
)  # trial modes
BO_MODES = (EXPLOIT, EXPLORE, EXPLORE_FALLBACK, SAFE_SET_EMPTY)


@dataclass(frozen=True)
class TrialRecord:
    """One trial of this run. ``proposal`` is the log of a BO proposal (``proposal.py``), else ``None``."""

    trial: int
    setting: dict[str, float]
    outputs: dict[str, float | None]
    mode: str
    flags: dict[str, list[str]]
    measured_margin: dict[str, float | None]
    proposal: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial": self.trial,
            "setting": dict(self.setting),
            "outputs": dict(self.outputs),
            "mode": self.mode,
            "flags": {k: list(v) for k, v in self.flags.items()},
            "measured_margin": dict(self.measured_margin),
            "proposal": self.proposal,
        }


def clean_outputs(config: EngineConfig, trial: int, raw: Mapping[str, Any]) -> tuple[dict[str, float | None], list[str]]:
    """Validate one trial's outputs; returns ``(outputs, warnings)``.

    Each configured output gets a value or ``None`` (missing). An invalid value (not a finite
    number, or ≤ 0 for a log-transformed output) is rejected: it is not used, the output is
    recorded as missing, and a warning says so. A key the configuration doesn't know is
    ignored with a warning.
    """
    out: dict[str, float | None] = {}
    warnings: list[str] = []
    for spec in config.outputs:
        v = raw.get(spec.name)
        problem = value_problem(spec, v)
        if problem is not None:
            warnings.append(f"Trial {trial}: {spec.name} value {v!r} rejected ({problem}); recorded as missing.")
            v = None
        out[spec.name] = None if v is None else float(v)
    unknown = sorted(set(raw) - set(config.output_names))
    if unknown:
        warnings.append(f"Trial {trial}: unknown output(s) ignored: {', '.join(unknown)}.")
    return out, warnings


def make_record(
    config: EngineConfig,
    trial: int,
    setting: Mapping[str, float],
    raw_outputs: Mapping[str, Any],
    mode: str,
    proposal: dict[str, Any] | None = None,
) -> tuple[TrialRecord, list[str]]:
    """Build a trial record from a setting and the simulator's outputs.

    Returns the record and any warnings about rejected values. Flags: constraints missed by
    measurement (``violated_hard``, ``violated_soft``) and constraint readings missing
    (``not_measured``), kept apart.
    """
    outputs, warnings = clean_outputs(config, trial, raw_outputs)
    record = TrialRecord(
        trial=trial,
        setting={k: float(setting[k]) for k in config.knob_names},
        outputs=outputs,
        mode=mode,
        flags=classify(config, outputs),
        measured_margin=measured_margins(config, outputs),
        proposal=proposal,
    )
    return record, warnings


@dataclass
class TrialLog:
    """What a simulation run returns.

    ``seed`` and ``max_trials``: the run's effective seed and budget, after the ``run_bo``
    arguments override the configuration. ``mode``: the configuration's ``mode``.
    ``config``: a copy of the validated configuration the run used (``EngineConfig.to_dict()``,
    with the ``run_bo`` overrides applied).
    ``trials``: the trial records, with their proposal logs. ``after_trial``: one entry
    per trial with the recommendation, the stop signals, the fit diagnostics,
    the hyperparameters of every GP (``gp_params``) and any refit log.
    ``warnings``: the u0 check, an empty safe set, BO unable to start,
    rejected values and other warnings, each with its trial number. ``overrun_risk``:
    the report of ``reports.overrun_risk``. ``stop_reason``: what ended the run.
    ``first_fired``: per stop signal, the first trial at which it fired, or
    ``None`` (for ``little_left_to_gain``, the trial of the proposal it fired at). ``stopped_proposal``: a proposal logged but not
    run, because ``little_left_to_gain`` fired at it and is in ``stop_on``; not a trial.
    """

    seed: int | None = None
    max_trials: int | None = None
    mode: str | None = None
    config: dict[str, Any] | None = None
    trials: list[TrialRecord] = field(default_factory=list)
    after_trial: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    overrun_risk: dict[str, Any] | None = None
    stop_reason: str | None = None
    first_fired: dict[str, int | None] = field(default_factory=dict)
    stopped_proposal: dict[str, Any] | None = None

    def warn(self, trial: int | None, text: str) -> None:
        self.warnings.append({"trial": trial, "text": text})

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "max_trials": self.max_trials,
            "mode": self.mode,
            "config": self.config,
            "trials": [t.to_dict() for t in self.trials],
            "after_trial": self.after_trial,
            "warnings": self.warnings,
            "overrun_risk": self.overrun_risk,
            "stop_reason": self.stop_reason,
            "first_fired": dict(self.first_fired),
            "stopped_proposal": self.stopped_proposal,
        }

    def write_json(self, path: str | Path) -> None:
        """Write the log as one JSON file. Non-finite numbers are refused, not written."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False), encoding="utf-8")

