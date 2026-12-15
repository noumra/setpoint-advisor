"""Recommendation: the best tried setting.

Among this run's trials that met every constraint by measurement, the one with the best
**posterior mean** of the objective; if none did, among those that met the hard constraints
(flagged ``soft_constraint_missed``). Only trials with a measured objective can be recommended.
The report does not change which setting is recommended.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import torch

from .acquisition import ALL_MET, HARD_MET, best_trial, objective_means
from .config import EngineConfig
from .models import ModelSet
from .models.gp import MIN_VAR
from .outputs import is_met, model_value
from .safety import latent_real
from .space import DTYPE, to_unit
from .trials import TrialRecord

SOFT_CONSTRAINT_MISSED, NO_SAFE_TRIAL, NOT_YET = "soft_constraint_missed", "no_safe_trial", "no_recommendation_yet"
PREDICTED_LABEL = "Predicted true value ±2σ, excluding measurement noise."  # latent posterior


def predict_outputs(config: EngineConfig, models: ModelSet, x_unit: torch.Tensor) -> dict[str, dict[str, float] | None]:
    """Predicted true value ± 2σ of every output at one point, in real units.

    Latent posterior: the band describes the true value, without measurement noise, so a
    measured value just outside it is not a model error. Log-transformed outputs: median
    ``exp(μ)`` and band ``exp(μ ± 2σ)`` (asymmetric). Others: mean and ``μ ± 2σ``.
    Hard-constraint GPs: frozen scaling undone.
    ``None`` for an output that has no GP yet.
    """
    x = torch.as_tensor(x_unit, dtype=DTYPE).reshape(1, -1)
    out: dict[str, dict[str, float] | None] = {}
    with torch.no_grad():
        for spec in config.outputs:
            if spec.name in models.hard:
                mu, sd = (float(t) for t in latent_real(*models.hard[spec.name], x))
            elif spec.name in models.standard:
                post = models.standard[spec.name].posterior(x.unsqueeze(-2))
                mu, sd = float(post.mean), float(post.variance.clamp_min(MIN_VAR).sqrt())
            else:
                out[spec.name] = None
                continue
            if spec.is_log:
                out[spec.name] = {"median": math.exp(mu), "lower": math.exp(mu - 2 * sd), "upper": math.exp(mu + 2 * sd)}
            else:
                out[spec.name] = {"mean": mu, "lower": mu - 2 * sd, "upper": mu + 2 * sd}
    return out


def probability_of_feasibility(config: EngineConfig, models: ModelSet, x_unit: torch.Tensor) -> dict[str, float | None]:
    """Probability that each soft constraint is met at one point, from the latent posterior in
    model units, as in the base acquisition."""
    x = torch.as_tensor(x_unit, dtype=DTYPE).reshape(1, 1, -1)
    out: dict[str, float | None] = {}
    with torch.no_grad():
        for c in config.soft_constraints:
            gp = models.standard.get(c.output)
            if gp is None:
                out[c.output] = None
                continue
            post = gp.posterior(x)
            mu, sd = post.mean.reshape(()), post.variance.clamp_min(MIN_VAR).sqrt().reshape(())
            lim = model_value(config.output(c.output), c.limit)
            z = (mu - lim) / sd if c.sense == ">=" else (lim - mu) / sd
            out[c.output] = float(torch.special.ndtr(z))
    return out


def _best_where(
    config: EngineConfig, means: torch.Tensor, records: Sequence[TrialRecord], keep: Callable[[Mapping[str, Any]], bool]
) -> int | None:
    sign = -1.0 if config.objective.maximize else 1.0
    obj = config.objective.output
    idx = [i for i, r in enumerate(records) if r.outputs.get(obj) is not None and keep(r.outputs)]
    return min(idx, key=lambda i: (sign * float(means[i]), i)) if idx else None


def recommend(config: EngineConfig, models: ModelSet, records: Sequence[TrialRecord]) -> dict[str, Any]:
    """The recommendation after a trial, with its report.

    ``flag``: ``None`` (every measured constraint met), ``soft_constraint_missed`` (only the
    hard constraints met), ``no_safe_trial`` (no trial meets the hard constraints: no
    recommendation) or ``no_recommendation_yet`` (no objective GP yet). ``incumbent_value`` is
    the recommended trial's posterior mean in model units (used by the stagnation signal).
    """
    obj_gp = models.standard.get(config.objective.output)
    if obj_gp is None or not records:
        return {"trial": None, "flag": NOT_YET}
    X = torch.tensor([to_unit(config, r.setting) for r in records], dtype=DTYPE)
    means = objective_means(obj_gp, X)
    found = best_trial(config, means, [r.outputs for r in records], tiers=(ALL_MET, HARD_MET))
    if found is None:
        return {"trial": None, "flag": NO_SAFE_TRIAL}
    i, tier = found
    r = records[i]
    report: dict[str, Any] = {
        "trial": r.trial,
        "flag": None if tier == ALL_MET else SOFT_CONSTRAINT_MISSED,
        "setting": dict(r.setting),
        "incumbent_value": float(means[i]),
        "measured": dict(r.outputs),
        "predicted_true_value": predict_outputs(config, models, X[i]),
        "predicted_label": PREDICTED_LABEL,
        "pof": probability_of_feasibility(config, models, X[i]),
    }
    if tier == HARD_MET:
        # for comparison: the best trial among those that met every soft constraint (it missed a hard one)
        j = _best_where(config, means, records, lambda o: all(is_met(c, o.get(c.output)) for c in config.soft_constraints))
        report["comparison"] = (
            "none"
            if j is None
            else {
                "trial": records[j].trial,
                "setting": dict(records[j].setting),
                "incumbent_value": float(means[j]),
                "measured": dict(records[j].outputs),
            }
        )
    return report
