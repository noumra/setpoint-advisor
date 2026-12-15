"""Hard-constraint (safety) GPs after the one-off fit: freeze, rebuild, event-triggered refit.

- **Frozen:** after every trial the GP is rebuilt on all its data with the stored length
  scales, output scale, ``y_mean0`` and ``y_std0``, and every parameter is frozen. It is never
  passed to ``fit_gpytorch_mll`` again, except for an event-triggered refit.
- **Event-triggered refit (one-way), BO phase only:** after a *clear miss* (a measured value
  beyond the limit by more than ``refit_noise_multiple`` × δ_c) the GP is refitted once like
  the one-off fit, and the refit is accepted only if it is at least as cautious as the frozen
  model.
- **Comparison switch:** with ``freeze_after_initial: false`` the GP is refitted after every BO
  trial like the one-off fit, and the event-triggered refit is skipped.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Any

from botorch.models import SingleTaskGP

from ..config import ConstraintSpec, EngineConfig
from ..dataset import TrainingSet
from . import fitting
from .gp import HardParams, build_hard_gp

logger = logging.getLogger(__name__)


def is_clear_miss(config: EngineConfig, c: ConstraintSpec, y: float | None) -> bool:
    """A measured value beyond the limit by more than ``refit_noise_multiple`` × δ_c."""
    if y is None:
        return False
    excess = float(y) - c.limit if c.sense == "<=" else c.limit - float(y)
    return excess > config.settings.refit_noise_multiple * config.delta(c)


def caution_check(old: HardParams, new: HardParams) -> list[str]:
    """One-way guard: why ``new`` is less cautious than ``old`` (empty if it is not).

    At least as cautious means no length scale longer than before, and a real-unit prior
    standard deviation ``sqrt(outputscale) × y_std0`` not smaller than before.
    """
    reasons = []
    for j, (o, n) in enumerate(zip(old.lengthscale, new.lengthscale, strict=True)):
        if n > o:
            reasons.append(f"length scale {j} would lengthen from {o:.6g} to {n:.6g}")
    if new.prior_sd_real < old.prior_sd_real:
        reasons.append(f"prior SD (real units) would shrink from {old.prior_sd_real:.6g} to {new.prior_sd_real:.6g}")
    return reasons


@dataclass
class HardUpdate:
    """Outcome of updating one hard-constraint GP after a trial."""

    params: HardParams  # the parameters in use from now on
    model: SingleTaskGP  # rebuilt on all the data with ``params``, frozen
    event: str  # "rebuilt" | "accepted" | "rejected" | "failed" | "refitted"
    log: dict[str, Any] | None = None  # refit log entry (clear miss, outcome, old and new values)
    fit: fitting.HardFit | None = field(default=None, repr=False)


def refit_with_guard(
    config: EngineConfig,
    c: ConstraintSpec,
    ts: TrainingSet,
    frozen: HardParams,
    *,
    trial: int,
    measured: float | None = None,
) -> HardUpdate:
    """Event-triggered refit after a clear miss, with the one-way guard.

    The refit is a multi-start fit on all the data with the scaling constants and mean
    constant recomputed. Accepted: the new values are frozen with ``set_at_trial = trial``.
    Rejected, or the fit fails: the frozen model is kept (a failure logs a warning).
    """
    fit = fitting.fit_hard_gp(config, c, ts, trial=trial, purpose="hard_refit")
    entry: dict[str, Any] = {
        "constraint": c.output,
        "trial": trial,
        "measured": measured,
        "limit": c.limit,
        "old": frozen.to_dict(),
        "new": None if fit.params is None else fit.params.to_dict(),
    }
    if not fit.success:
        entry.update(outcome="failed", reasons=[fit.reason])
        logger.warning("%s: event-triggered refit failed (%s); keeping the frozen model", c.output, fit.reason)
        return HardUpdate(frozen, build_hard_gp(config, c, ts, frozen), "failed", entry, fit)
    assert fit.params is not None
    reasons = caution_check(frozen, fit.params)
    if reasons:
        entry.update(outcome="rejected", reasons=reasons)
        return HardUpdate(frozen, build_hard_gp(config, c, ts, frozen), "rejected", entry, fit)
    new = replace(fit.params, set_at_trial=trial)
    entry.update(outcome="accepted", reasons=[], new=new.to_dict())
    return HardUpdate(new, build_hard_gp(config, c, ts, new), "accepted", entry, fit)


def update_after_bo_trial(
    config: EngineConfig,
    c: ConstraintSpec,
    ts: TrainingSet,
    current: HardParams,
    *,
    trial: int,
    measured: float | None,
) -> HardUpdate:
    """Update one hard-constraint GP after a BO-phase trial.

    ``measured`` is this trial's reading of the constraint (``None`` if missing).
    """
    if not c.freeze_after_initial:  # comparison runs: refit every BO trial, no guard
        fit = fitting.fit_hard_gp(config, c, ts, trial=trial)
        if fit.success:
            assert fit.params is not None and fit.model is not None
            return HardUpdate(fit.params, fit.model, "refitted", None, fit)
        logger.warning("%s: refit failed (%s); keeping the previous values", c.output, fit.reason)
        entry = {"constraint": c.output, "trial": trial, "outcome": "failed", "reasons": [fit.reason]}
        return HardUpdate(current, build_hard_gp(config, c, ts, current), "failed", entry, fit)
    if is_clear_miss(config, c, measured):
        return refit_with_guard(config, c, ts, current, trial=trial, measured=measured)
    return HardUpdate(current, build_hard_gp(config, c, ts, current), "rebuilt")
