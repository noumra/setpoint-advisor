"""Optimiser and the exploit step.

The exploit score is maximised over the unit box with ``optimize_acqf``, started only from
the top safe candidates. The result goes through the final safety check; if it
fails, or ``optimize_acqf`` raises, the best safe candidate is used instead.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from botorch.optim import optimize_acqf

from .acquisition import ExploitScore
from .candidates import CandidateSet, start_points
from .config import EngineConfig
from .safety import FinalChoice, HardModels, choose_final
from .space import DTYPE, unit_bounds

logger = logging.getLogger(__name__)


def run_optimizer(acq: ExploitScore, starts: torch.Tensor) -> tuple[torch.Tensor | None, str | None]:
    """Maximise ``acq`` with ``optimize_acqf`` from the given start points.

    Returns ``(x, None)``, or ``(None, error)`` if it raised.

    ``bounds`` = unit box, ``q = 1``, ``batch_initial_conditions`` = the start points
    (``n × 1 × d``), ``num_restarts = n``, ``raw_samples = None``: BoTorch then uses exactly
    these start points and adds no random ones, which could lie outside the safe set. The
    best result over the restarts is returned. If ``optimize_acqf`` raises, the error is
    logged and returned instead.
    """
    n, _, d = starts.shape
    try:
        x, _ = optimize_acqf(
            acq,
            bounds=unit_bounds(d),
            q=1,
            batch_initial_conditions=starts,
            num_restarts=n,
            raw_samples=None,
        )
    except Exception as exc:  # any failure of optimize_acqf falls back to the best safe candidate
        msg = f"{type(exc).__name__}: {exc}"
        logger.warning("optimize_acqf raised (%s); using the best safe candidate", msg)
        return None, msg
    return x.detach().to(DTYPE).reshape(-1), None


@dataclass(frozen=True)
class ExploitResult:
    """One exploit step: the final choice, its score components and what led to it.

    ``scores`` are the exploit scores of the safe candidates (aligned with ``cands.safe_X``),
    ``optimizer_x`` the optimiser's result before the final check (``None`` if it raised),
    ``optimizer_error`` the error text if it raised.
    """

    choice: FinalChoice
    components: dict
    scores: torch.Tensor
    start_points: torch.Tensor
    optimizer_x: torch.Tensor | None
    optimizer_error: str | None


def exploit_step(
    config: EngineConfig,
    acq: ExploitScore,
    cands: CandidateSet,
    hard: HardModels,
    scores: torch.Tensor | None = None,
) -> ExploitResult:
    """Maximise the exploit score and return the final, checked point.

    Scores every safe candidate (unless ``scores``, aligned with ``cands.safe_X``, are given),
    starts the optimiser from the top ``num_restarts`` of them, then applies the final check,
    falling back to the safe candidate with the highest score. Needs a non-empty safe set: the
    caller handles an empty one.
    """
    if cands.empty:
        raise ValueError("exploit_step needs at least one safe candidate (an empty safe set is handled by 8.4)")
    safe_X = cands.safe_X
    if scores is None:
        with torch.no_grad():
            scores = acq(safe_X.unsqueeze(1))
    starts = start_points(safe_X, scores, config.settings.num_restarts)
    x, error = run_optimizer(acq, starts)
    choice = choose_final(config, hard, x, safe_X, scores)
    return ExploitResult(
        choice=choice,
        components=acq.components(choice.x_unit),
        scores=scores,
        start_points=starts,
        optimizer_x=x,
        optimizer_error=error,
    )
