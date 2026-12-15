"""Safety: margins, the safe set, the final check and the empty-safe-set fallback.

Each hard constraint c is written as a margin m_c ≥ 0, computed from its hard-constraint GP's
**latent** posterior in real units. A setting is safe if the cautious margin
``m_c^β ≥ 0`` for every hard constraint; with no hard constraints every setting is safe.
Soft constraints and the objective never enter the safe set.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

import torch
from botorch.models import SingleTaskGP

from .config import ConstraintSpec, EngineConfig
from .models.gp import HardParams, hard_posterior
from .space import DTYPE, from_unit, in_box, to_unit

HardModels = Mapping[str, tuple[SingleTaskGP, HardParams]]  # hard-constraint output → (GP, frozen values)

SAFE_SET_EMPTY = "safe_set_empty"  # no safe candidate: u0 is proposed
FINAL_CHECK_FALLBACK = "final_check_fallback"  # the selected point failed the final check


# --------------------------------------------------------------------------- margins


@dataclass(frozen=True)
class Margins:
    """One hard constraint's margins at a set of points, in the output's real units.

    ``cautious`` is m^β, ``mean`` is m^0 (the predicted margin); both ≥ 0 when met.
    """

    cautious: torch.Tensor
    mean: torch.Tensor


def latent_real(model: SingleTaskGP, params: HardParams, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """μ_y and σ_y of the latent function, in real units, at points ``X`` of shape ``(..., d)``.

    Each point is evaluated on its own (shape ``(..., 1, d)``), so only marginal variances
    are computed. ``posterior(X, observation_noise=False)``, frozen scaling undone.
    Returns tensors of shape ``X.shape[:-1]``.
    """
    mu, sigma = hard_posterior(model, params, X.unsqueeze(-2))
    return mu.squeeze(-1), sigma.squeeze(-1)


def constraint_margins(c: ConstraintSpec, mu: torch.Tensor, sigma: torch.Tensor, sqrt_beta: float) -> Margins:
    """Margins of one hard constraint from μ_y and σ_y.

    ``<=``: m^β = limit − (μ + sqrt_beta σ), m^0 = limit − μ.
    ``>=``: m^β = (μ − sqrt_beta σ) − limit, m^0 = μ − limit.
    """
    mean = c.limit - mu if c.sense == "<=" else mu - c.limit
    return Margins(cautious=mean - sqrt_beta * sigma, mean=mean)


def hard_margins(config: EngineConfig, hard: HardModels, X: torch.Tensor) -> dict[str, Margins]:
    """Margins of every hard constraint at ``X`` (``(..., d)``, unit box), keyed by output.

    Uses ``sqrt_beta`` from the configuration, the same value as the barrier and the
    exploration step. Differentiable: no ``no_grad`` here, so the barrier can
    use it; callers that only filter wrap it in ``torch.no_grad()``.
    """
    beta = config.settings.sqrt_beta
    out: dict[str, Margins] = {}
    for c in config.hard_constraints:
        model, params = hard[c.output]
        mu, sigma = latent_real(model, params, X)
        out[c.output] = constraint_margins(c, mu, sigma, beta)
    return out


def safe_mask(margins: Mapping[str, Margins], shape: torch.Size | tuple[int, ...]) -> torch.Tensor:
    """Safety filter: ``m_c^β ≥ 0`` for **every** hard constraint.

    Computed directly from the margins, never inferred from a score. A non-finite margin
    counts as unsafe. With no hard constraints every point passes.
    """
    mask = torch.ones(shape, dtype=torch.bool)
    for m in margins.values():
        mask &= m.cautious >= 0  # NaN compares False: unsafe
    return mask


# --------------------------------------------------------------------------- final check


@dataclass(frozen=True)
class FinalCheck:
    """The final safety check on one proposed point.

    ``x_unit`` are the normalised coordinates of ``setting`` (the point actually proposed);
    margins are computed there. ``problems`` is empty when the check passed.
    """

    passed: bool
    x_unit: torch.Tensor | None
    setting: dict[str, float] | None
    cautious: dict[str, float]
    mean: dict[str, float]
    problems: tuple[str, ...]


def _margin_values(margins: Mapping[str, Margins]) -> tuple[dict[str, float], dict[str, float]]:
    return (
        {k: float(m.cautious.reshape(-1)[0]) for k, m in margins.items()},
        {k: float(m.mean.reshape(-1)[0]) for k, m in margins.items()},
    )


def final_check(config: EngineConfig, hard: HardModels, x_unit: torch.Tensor) -> FinalCheck:
    """Re-check a proposed point independently of the optimiser.

    The point must be finite and lie in the unit box (equivalently, the search box);
    it is then converted to real units, and every hard constraint's cautious margin
    ``m_c^β ≥ 0`` is checked at the normalised coordinates of that real setting.
    """
    d = config.d
    x = torch.as_tensor(x_unit, dtype=DTYPE).detach().reshape(-1)
    if x.numel() != d or not bool(torch.isfinite(x).all()):
        return FinalCheck(False, None, None, {}, {}, (f"not a finite point with {d} coordinates",))
    outside = [k for k, u in zip(config.knob_names, x.tolist()) if not 0.0 <= u <= 1.0]
    if outside:
        return FinalCheck(False, None, None, {}, {}, (f"outside the search box: {', '.join(outside)}",))

    setting = from_unit(config, x.tolist())  # clipping only removes round-off
    problems: list[str] = []
    if not in_box(setting, config.search_box):  # cannot happen after the unit-box check; kept explicit
        problems.append("outside the search box")
    xc = torch.tensor(to_unit(config, setting), dtype=DTYPE).unsqueeze(0)
    with torch.no_grad():
        margins = hard_margins(config, hard, xc)
    cautious, mean = _margin_values(margins)
    for name, m in cautious.items():
        if not m >= 0:  # NaN fails
            problems.append(f"{name}: cautious margin {m:.6g} < 0")
    return FinalCheck(not problems, xc.squeeze(0), setting, cautious, mean, tuple(problems))


# --------------------------------------------------------------------------- the proposal's final point


@dataclass(frozen=True)
class FinalChoice:
    """The point a BO proposal returns, after the final check.

    ``flags`` holds ``final_check_fallback`` or ``safe_set_empty``. ``cautious`` and
    ``mean`` are the margins per hard constraint at proposal time. ``rejected`` is the
    check of the point that failed (the optimiser's output), if any.
    """

    setting: dict[str, float]
    x_unit: torch.Tensor
    flags: tuple[str, ...]
    cautious: dict[str, float]
    mean: dict[str, float]
    rejected: FinalCheck | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)


def safe_set_empty_choice(config: EngineConfig, hard: HardModels) -> FinalChoice:
    """No candidate passed the safety filter: propose ``u0``, flagged ``safe_set_empty``.

    The only proposal exempt from the final check. ``run_bo`` records the message as a
    warning in the trial log. Margins at ``u0`` are still reported.
    """
    xu = torch.tensor(to_unit(config, config.u0), dtype=DTYPE)
    with torch.no_grad():
        cautious, mean = _margin_values(hard_margins(config, hard, xu.unsqueeze(0)))
    warning = "Empty safe set: no candidate passed the safety filter; proposing u0."
    return FinalChoice(dict(config.u0), xu, (SAFE_SET_EMPTY,), cautious, mean, None, (warning,))


def choose_final(
    config: EngineConfig,
    hard: HardModels,
    x: torch.Tensor | None,
    safe_X: torch.Tensor,
    safe_scores: torch.Tensor,
) -> FinalChoice:
    """Final check on the selected point, with a fallback to the best safe candidate.

    ``x`` is the optimiser's result (or an exploration pick); ``None`` means
    ``optimize_acqf`` raised. If ``x`` fails the check, the safe candidate with the
    highest score (``safe_scores``, aligned with ``safe_X``) is used instead, flagged
    ``final_check_fallback``. That candidate is itself re-checked; if it fails (round-off at
    a margin of 0), the next best is taken. If no safe candidate passes, the safe set is
    treated as empty: the choice is ``u0`` flagged ``safe_set_empty``, and the caller
    gives the proposal mode ``safe_set_empty``. ``safe_scores`` are the exploit scores,
    also for an exploration pick.
    """
    rejected: FinalCheck | None = None
    if x is not None:
        chk = final_check(config, hard, x)
        if chk.passed:
            return FinalChoice(chk.setting, chk.x_unit, (), chk.cautious, chk.mean)
        rejected = chk
    reason = "the optimiser raised" if x is None else "; ".join(rejected.problems)
    warning = f"Final safety check: {reason}; using the best safe candidate instead."

    scores = torch.as_tensor(safe_scores, dtype=DTYPE).detach().reshape(-1)
    if scores.numel() != safe_X.shape[0]:
        raise ValueError("safe_scores must have one score per safe candidate")
    scores = torch.where(torch.isnan(scores), torch.full_like(scores, -math.inf), scores)
    order = torch.sort(scores, descending=True, stable=True).indices
    for i in order.tolist():
        chk = final_check(config, hard, safe_X[i])
        if chk.passed:
            return FinalChoice(chk.setting, chk.x_unit, (FINAL_CHECK_FALLBACK,), chk.cautious, chk.mean, rejected, (warning,))
    empty = safe_set_empty_choice(config, hard)
    return FinalChoice(empty.setting, empty.x_unit, empty.flags, empty.cautious, empty.mean, rejected, (warning, *empty.warnings))
