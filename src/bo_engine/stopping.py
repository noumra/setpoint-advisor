"""Stop signals.

Four signals, computed and reported; they never stop the run themselves. The caller decides:
``run_bo`` ends the run on the signals listed in ``stop_on``.
``log_ei_threshold`` and ``min_improvement`` are in the objective GP's model units.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .config import EngineConfig
from .outputs import all_constraints_met
from .trials import EXPLOIT, EXPLORE_FALLBACK, TrialRecord

TARGET_REACHED, BUDGET_USED, LITTLE_LEFT, STAGNATION = "target_reached", "budget_used", "little_left_to_gain", "stagnation"
SIGNALS = (TARGET_REACHED, BUDGET_USED, LITTLE_LEFT, STAGNATION)  # signals 1–4, in this order


def target_reached(config: EngineConfig, records: Sequence[TrialRecord]) -> bool:
    """Signal 1: a trial of this run has measured objective ≤ ``target`` (≥ for ``maximise``),
    with every soft and hard constraint met by measurement (a missing reading is not met)."""
    obj = config.objective
    for r in records:
        y = r.outputs.get(obj.output)
        if y is None:
            continue
        hit = y >= obj.target if obj.maximize else y <= obj.target
        if hit and all_constraints_met(config, r.outputs):
            return True
    return False


def budget_used(config: EngineConfig, n_trials: int, elapsed_hours: float | None = None) -> bool:
    """Signal 2: number of trials ≥ ``max_trials``, or, if ``time_budget`` is set, the hours
    since the run started ≥ ``time_budget``."""
    s = config.settings
    if n_trials >= s.max_trials:
        return True
    return s.time_budget is not None and elapsed_hours is not None and elapsed_hours >= s.time_budget


def little_left_to_gain(config: EngineConfig, max_log_cei: float | None) -> dict[str, Any] | None:
    """Signal 3, at every BO proposal: the highest log CEI (log EI without soft constraints)
    over the safe candidates is below ``log_ei_threshold``. Not the exploit score, whose
    barrier depends on units. ``None`` when the safe set is empty (not computed)."""
    if max_log_cei is None:
        return None
    thr = config.settings.log_ei_threshold
    return {"active": max_log_cei < thr, "max_log_ei": max_log_cei, "threshold": thr}


@dataclass(frozen=True)
class Stagnation:
    """Signal 4's state: the streak and its reference value (model units)."""

    streak: int = 0
    reference: float | None = None

    def signal(self, config: EngineConfig) -> dict[str, Any]:
        return {"active": self.streak >= config.settings.k_stagnation, "streak": self.streak}


def update_stagnation(config: EngineConfig, state: Stagnation, mode: str, value: float | None) -> Stagnation:
    """Update the streak after a trial.

    Only ``exploit`` and ``explore_fallback`` trials update it; every other mode leaves it
    unchanged. ``value`` is the incumbent value of the recommendation (its posterior mean, model
    units). If it beats the reference by more than ``min_improvement``, the streak resets to 0
    and it becomes the new reference; otherwise the streak grows by 1. With no recommendation
    (``value`` is None) nothing improved, so the streak grows; with no reference yet, the first
    value becomes the reference.
    """
    if mode not in (EXPLOIT, EXPLORE_FALLBACK):
        return state
    if value is None:
        return Stagnation(state.streak + 1, state.reference)
    if state.reference is None:
        return Stagnation(0, value)
    gain = value - state.reference if config.objective.maximize else state.reference - value
    if gain > config.settings.min_improvement:
        return Stagnation(0, value)
    return Stagnation(state.streak + 1, state.reference)


def stop_signals(
    config: EngineConfig,
    records: Sequence[TrialRecord],
    stagnation: Stagnation,
    *,
    little_left: dict[str, Any] | None = None,
    elapsed_hours: float | None = None,
) -> dict[str, Any]:
    """The four signals as one dict. ``little_left`` is signal 3 from the last proposal."""
    return {
        TARGET_REACHED: target_reached(config, records),
        BUDGET_USED: budget_used(config, len(records), elapsed_hours),
        LITTLE_LEFT: little_left,
        STAGNATION: stagnation.signal(config),
    }


def fired(signals: Mapping[str, Any]) -> list[str]:
    """The names of the signals that are active in a :func:`stop_signals` dict (or a subset
    of one), in the order of ``SIGNALS``. Signal 3 is ``None`` when not computed: not active."""
    out = []
    for name in SIGNALS:
        v = signals.get(name)
        if v is not None and (v["active"] if isinstance(v, dict) else v):
            out.append(name)
    return out
