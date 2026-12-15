"""Base acquisition, incumbent, barrier and the exploit score.

``score(x) = logCEI(x) + tau · Σ_{hard c} ln(m_c^β(x))``, with ``m_c^β`` the cautious margin of
hard constraint c (``safety.py``). Outside the safe set the log is replaced by a finite penalty,
so that no −inf or NaN reaches the optimiser's gradients. Natural logs throughout. Analytic
acquisition only: no Monte Carlo, no ``q > 1``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from botorch.acquisition import AcquisitionFunction
from botorch.acquisition.analytic import LogConstrainedExpectedImprovement, LogExpectedImprovement
from botorch.utils.transforms import t_batch_mode_transform

from .config import ConstraintSpec, EngineConfig
from .models import ModelSet
from .models.gp import MIN_VAR
from .outputs import all_constraints_met, hard_constraints_met, model_value
from .safety import HardModels, hard_margins
from .space import DTYPE

ALL_MET, HARD_MET, ALL_TRIALS = "all_met", "hard_met", "all_trials"  # incumbent tiers


# --------------------------------------------------------------------------- incumbent


@dataclass(frozen=True)
class Incumbent:
    """``best_f`` in the objective GP's model units, the trial it comes from and its tier.

    ``trial_index`` is the position in the trial list passed in; ``basis`` is ``all_met``,
    ``hard_met`` or ``all_trials``.
    """

    best_f: float
    trial_index: int
    basis: str


def objective_means(objective_gp, X: torch.Tensor) -> torch.Tensor:
    """Posterior mean of the objective at ``X`` (``n × d``, unit box), in model units.

    Model units are the log scale for a log-transformed objective: the ``Standardize``
    outcome transform is undone by the posterior, the manual log transform is not.
    """
    with torch.no_grad():
        return objective_gp.posterior(torch.as_tensor(X, dtype=DTYPE).unsqueeze(-2)).mean.reshape(-1)


def best_trial(
    config: EngineConfig,
    means: torch.Tensor,
    outputs: Sequence[Mapping[str, float | None]],
    tiers: Sequence[str] = (ALL_MET, HARD_MET, ALL_TRIALS),
) -> tuple[int, str] | None:
    """The trial with the best posterior mean, from the first tier that has any trial.

    Tiers: ``all_met`` (every measured soft and hard constraint met), ``hard_met`` (every hard
    constraint met), ``all_trials``. A missing reading counts as not met. Only trials with
    a measured objective count, in every tier. Lowest mean for ``minimise``, highest
    for ``maximise``; ties go to the earlier trial.
    """
    checks = {
        ALL_MET: lambda o: all_constraints_met(config, o),
        HARD_MET: lambda o: hard_constraints_met(config, o),
        ALL_TRIALS: lambda o: True,
    }
    sign = -1.0 if config.objective.maximize else 1.0
    measured = [i for i, o in enumerate(outputs) if o.get(config.objective.output) is not None]
    for tier in tiers:
        eligible = [i for i in measured if checks[tier](outputs[i])]
        if eligible:
            best = min(eligible, key=lambda i: (sign * float(means[i]), i))
            return best, tier
    return None


def incumbent(
    config: EngineConfig,
    objective_gp,
    trial_X: torch.Tensor,
    trial_outputs: Sequence[Mapping[str, float | None]],
) -> Incumbent:
    """Incumbent ``best_f`` over this run's trials.

    The best posterior mean of the objective over the trials meeting every measured soft and
    hard constraint; if none, over those meeting the hard constraints; if none either, over
    all this run's trials. Only trials with a measured objective count. The last tier is never
    empty in the BO phase: BO starts only once every output has 2 measured values.
    """
    if trial_X.shape[0] != len(trial_outputs):
        raise ValueError("incumbent: need one output dict per trial setting")
    means = objective_means(objective_gp, trial_X)
    found = best_trial(config, means, trial_outputs)
    if found is None:
        raise ValueError("incumbent: no trial with a measured objective")
    i, basis = found
    return Incumbent(best_f=float(means[i]), trial_index=i, basis=basis)


# --------------------------------------------------------------------------- base acquisition


def soft_bounds(config: EngineConfig, c: ConstraintSpec) -> tuple[float | None, float | None]:
    """A soft constraint's bounds in its GP's model units.

    The output's transform is applied to the limit (``ln(limit)`` for a log output);
    ``>=`` → ``(limit, None)``, ``<=`` → ``(None, limit)``.
    """
    lim = model_value(config.output(c.output), c.limit)
    return (lim, None) if c.sense == ">=" else (None, lim)


def build_base_acquisition(
    config: EngineConfig, models: ModelSet, best_f: float
) -> LogConstrainedExpectedImprovement | LogExpectedImprovement:
    """Analytic log constrained EI, or log EI with no soft constraints.

    ``model`` is the ``ModelListGP`` of the objective and soft-constraint GPs; the objective
    and constraint indices are looked up by output name in that model's order.
    ``maximize`` follows the objective's direction. ``LogConstrainedExpectedImprovement``
    raises with empty constraints, so without soft constraints ``LogExpectedImprovement`` is
    used on the objective GP alone.
    """
    model, index = models.acquisition_model()
    maximize = config.objective.maximize
    if not config.soft_constraints:
        return LogExpectedImprovement(model, best_f=best_f, maximize=maximize)
    constraints = {index[c.output]: soft_bounds(config, c) for c in config.soft_constraints}
    return LogConstrainedExpectedImprovement(
        model,
        best_f=best_f,
        objective_index=index[config.objective.output],
        constraints=constraints,
        maximize=maximize,
    )


# --------------------------------------------------------------------------- barrier


def barrier_terms(config: EngineConfig, hard: HardModels, X: torch.Tensor) -> dict[str, torch.Tensor]:
    """Barrier term per hard constraint at ``X`` (``(..., d)``, unit box).

    With ``m̃ = m_c^β / y_std0`` (the cautious margin in the GP's scaled units):
    ``tau · ln(max(m̃, eps)) + K · min(m̃ − eps, 0)``, the log taken as
    ``torch.log(m̃.clamp_min(eps))`` so neither branch can produce −inf or NaN gradients.
    Inside the safe set (m̃ ≥ eps) it equals ``tau · ln(m_c^β) − tau · ln(y_std0)``.
    """
    s = config.settings
    margins = hard_margins(config, hard, X)
    out: dict[str, torch.Tensor] = {}
    for c in config.hard_constraints:
        _, params = hard[c.output]
        mt = margins[c.output].cautious / params.y_std0
        out[c.output] = s.tau * torch.log(mt.clamp_min(s.barrier_eps)) + s.barrier_K * (mt - s.barrier_eps).clamp_max(0.0)
    return out


# --------------------------------------------------------------------------- exploit score


class ExploitScore(AcquisitionFunction):
    """The exploit score (module docstring) as one ``AcquisitionFunction``.

    ``forward(X)`` takes ``(b, 1, d)`` and returns ``(b,)``: the base acquisition (log
    constrained EI, or log EI) plus the barrier from the hard-constraint GPs'
    latent posteriors with their scaling undone. With no hard constraints the score is
    the base acquisition alone (plain constrained BO). No ``PenalizedAcquisitionFunction``
    and no optimiser-level nonlinear constraints.
    """

    def __init__(self, config: EngineConfig, models: ModelSet, best_f: float) -> None:
        base = build_base_acquisition(config, models, best_f)
        super().__init__(model=base.model)
        self.base = base
        self.best_f = float(best_f)
        self._config = config
        self._models = models
        self._hard: dict = dict(models.hard)

    @t_batch_mode_transform(expected_q=1)
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        score = self.base(X)
        for term in barrier_terms(self._config, self._hard, X.squeeze(-2)).values():
            score = score + term
        return score

    def components(self, x_unit: torch.Tensor) -> dict:
        """Score components at one point, for the per-trial log.

        ``log_ei`` (log EI of the objective GP alone), ``log_pof`` per soft constraint
        (Φ((μ − limit)/σ) for ``>=``, Φ((limit − μ)/σ) for ``<=``, latent posterior in model
        units), ``barrier`` per hard constraint and ``total`` (the score).
        ``log_ei + Σ log_pof`` is the log constrained EI.
        """
        cfg, models = self._config, self._models
        x = torch.as_tensor(x_unit, dtype=DTYPE).reshape(1, 1, -1)
        with torch.no_grad():
            obj = models.standard[cfg.objective.output]
            log_ei = LogExpectedImprovement(obj, best_f=self.best_f, maximize=cfg.objective.maximize)(x)
            log_pof: dict[str, float] = {}
            for c in cfg.soft_constraints:
                post = models.standard[c.output].posterior(x)
                mu = post.mean.reshape(-1)
                sigma = post.variance.clamp_min(MIN_VAR).sqrt().reshape(-1)
                lim = model_value(cfg.output(c.output), c.limit)
                z = (mu - lim) / sigma if c.sense == ">=" else (lim - mu) / sigma
                log_pof[c.output] = float(torch.special.log_ndtr(z))
            barrier = {k: float(v) for k, v in barrier_terms(cfg, self._hard, x.squeeze(-2)).items()}
            total = float(self(x))
        return {"log_ei": float(log_ei), "log_pof": log_pof, "barrier": barrier, "total": total}
