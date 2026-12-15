"""Fitting rules and fit failures.

- Each GP is fitted on its own, with its own ``ExactMarginalLogLikelihood``; never a
  ``ModelListGP`` or ``SumMarginalLogLikelihood``.
- ``fit_gpytorch_mll`` is called with ``max_attempts=1`` (checked in BoTorch 0.18.1: it is
  passed to ``_fit_fallback``, whose retries re-sample hyperparameters from their priors),
  so each fit runs only from its own starting point.
- A failure is a ``ModelFittingError``, a ``NotPSDError`` or non-finite fitted values.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace

import torch
from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.mlls import ExactMarginalLogLikelihood
from linear_operator.utils.errors import NotPSDError

from ..config import ConstraintSpec, EngineConfig
from ..dataset import TrainingSet
from ..rng import torch_generator
from ..space import DTYPE
from .gp import (
    HardParams,
    StandardParams,
    build_hard_gp,
    build_standard_gp,
    clip_start,
    default_standard_params,
    extract_hard_params,
    extract_standard_params,
    start_lengthscale,
)

logger = logging.getLogger(__name__)


class NonFiniteFit(Exception):
    """Fitted values (or the fitting objective) are not finite."""


FIT_FAILURES = (ModelFittingError, NotPSDError, NonFiniteFit)


def _fit_once(model: SingleTaskGP) -> ExactMarginalLogLikelihood:
    """One fit from the model's current values, with no retries."""
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll, max_attempts=1)
    return mll


def mll_value(mll: ExactMarginalLogLikelihood) -> float:
    """Value of the ``ExactMarginalLogLikelihood`` at the current parameters.

    It includes the log prior of the length scales (GPyTorch adds every registered prior)
    and is divided by the number of data points, which is the same for every start.
    """
    model = mll.model
    mll.train()
    try:
        with torch.no_grad():
            value = mll(model(*model.train_inputs), model.train_targets)
        return float(value.item())
    finally:
        mll.eval()


# --------------------------------------------------------------------------- objective / soft GPs


@dataclass
class StandardFit:
    """Result of an objective / soft-constraint refit."""

    model: SingleTaskGP
    params: StandardParams
    status: str  # "fitted" | "fallback"
    warning: str | None = None


def fit_standard_gp(config: EngineConfig, ts: TrainingSet, previous: StandardParams | None) -> StandardFit:
    """Refit an objective / soft-constraint GP on all its data from a single start.

    The start puts every length scale at the prior's peak and the constant mean at 0. If the
    fit fails, the GP is rebuilt on the new data with ``previous`` (the previous trial's
    hyperparameters), or, at the first fit, with the starting values, and a warning is
    logged. The returned model is always rebuilt from the returned parameters.
    """
    d = ts.X.shape[-1]
    start = default_standard_params(config, d)
    try:
        model = build_standard_gp(config, ts, start)
        _fit_once(model)
        params = extract_standard_params(model)
        if not params.is_finite():
            raise NonFiniteFit(f"fitted values are not finite: {params}")
        status, warning = "fitted", None
    except FIT_FAILURES as exc:
        if previous is not None:
            params, used = previous, "the previous trial's hyperparameters"
        else:
            params, used = start, "length scales at the prior's peak and a constant mean of 0"
        status = "fallback"
        warning = f"{ts.output}: refit failed ({type(exc).__name__}: {exc}); rebuilt with {used}."
        logger.warning(warning)
    return StandardFit(build_standard_gp(config, ts, params), params, status, warning)


# --------------------------------------------------------------------------- hard-constraint GPs


@dataclass
class StartResult:
    """One start of a hard-constraint multi-start fit."""

    index: int
    start_lengthscale: tuple[float, ...]
    start_outputscale: float
    status: str  # "ok" | "failed"
    mll: float | None = None
    params: HardParams | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "start_lengthscale": list(self.start_lengthscale),
            "start_outputscale": self.start_outputscale,
            "status": self.status,
            "mll": self.mll,
            "params": None if self.params is None else self.params.to_dict(),
            "error": self.error,
        }


@dataclass
class HardFit:
    """Result of a hard-constraint fit (one-off or event-triggered refit)."""

    success: bool
    params: HardParams | None = None
    model: SingleTaskGP | None = None
    starts: list[StartResult] = field(default_factory=list)
    best_start: int | None = None
    reason: str | None = None  # why the fit failed


def scaling_constants(config: EngineConfig, c: ConstraintSpec, y_raw: torch.Tensor) -> tuple[float, float]:
    """``y_mean0`` and ``y_std0`` (sample SD, ddof = 1) of the readings; ``y_std0 = δ_c`` if it is
    not finite or ≤ 0, e.g. all readings equal."""
    y = y_raw.reshape(-1).to(DTYPE)
    mean = float(y.mean().item())
    std = float(y.std(correction=1).item()) if y.numel() >= 2 else float("nan")
    if not math.isfinite(std) or std <= 0:
        std = config.delta(c)
    return mean, std


def start_lengthscales(config: EngineConfig, d: int, n: int, generator: torch.Generator) -> list[tuple[float, ...]]:
    """Multi-start length scales: the first start at the prior's peak, the others
    drawn from the length-scale prior with the seeded ``generator``, each clipped to
    ≥ 1.05 × ``ls_lower_bound``.

    The draws use ``exp(ln c + s · N(0, 1))`` directly: ``LogNormalPrior.sample`` would use
    torch's global random state.
    """
    s = config.settings
    starts = [(start_lengthscale(config),) * d]
    if n > 1:
        eps = torch.randn(n - 1, d, generator=generator, dtype=DTYPE)
        draws = torch.exp(math.log(s.ls_prior_center) + s.ls_prior_scale * eps)
        starts += [tuple(clip_start(config, v) for v in row) for row in draws.tolist()]
    return starts


def fit_hard_gp(
    config: EngineConfig,
    c: ConstraintSpec,
    ts: TrainingSet,
    *,
    trial: int,
    purpose: str = "hard_fit",
) -> HardFit:
    """Multi-start fit of a hard-constraint GP: the one-off fit, and also each refit.

    ``y_mean0``, ``y_std0`` and the mean constant ``k`` are computed from all the data in
    ``ts``. ``n_fit_starts`` starts, each with the output scale at ``max(1, k²)``; each is
    fitted from its own point only. The start with the highest MLL (log prior included)
    is kept, ties going to the earlier start. Failed starts are skipped; if all fail, or there
    are fewer than 2 readings, the fit fails. Draws are seeded by
    ``(seed, trial, "<purpose>:<output>")``. On success, the parameters carry
    ``set_at_trial = trial`` and ``model`` is the frozen GP rebuilt from them.
    """
    if ts.n < 2:
        return HardFit(
            success=False,
            reason=f"{c.output}: only {ts.n} reading(s); the hard-constraint fit needs at least 2.",
        )
    y_mean0, y_std0 = scaling_constants(config, c, ts.y_raw)
    k = (c.limit - y_mean0) / y_std0
    os0 = max(1.0, k * k)
    d = ts.X.shape[-1]
    gen = torch_generator(config.seed, trial, f"{purpose}:{c.output}")
    results: list[StartResult] = []
    best: int | None = None
    for i, ls in enumerate(start_lengthscales(config, d, config.settings.n_fit_starts, gen)):
        start = HardParams(lengthscale=ls, outputscale=os0, y_mean0=y_mean0, y_std0=y_std0)
        try:
            model = build_hard_gp(config, c, ts, start, frozen=False)
            mll = _fit_once(model)
            params = extract_hard_params(model, y_mean0, y_std0)
            value = mll_value(mll)
            if not (params.is_finite() and math.isfinite(value)):
                raise NonFiniteFit(f"fitted values are not finite: {params}, MLL {value}")
        except FIT_FAILURES as exc:
            results.append(StartResult(i, ls, os0, "failed", error=f"{type(exc).__name__}: {exc}"))
            continue
        results.append(StartResult(i, ls, os0, "ok", mll=value, params=params))
        if best is None or value > results[best].mll:  # type: ignore[operator]
            best = i
    if best is None:
        return HardFit(
            success=False,
            starts=results,
            reason=f"{c.output}: all {len(results)} fit start(s) failed.",
        )
    chosen = replace(results[best].params, set_at_trial=trial)  # type: ignore[arg-type]
    return HardFit(
        success=True,
        params=chosen,
        model=build_hard_gp(config, c, ts, chosen, frozen=True),
        starts=results,
        best_start=best,
    )
