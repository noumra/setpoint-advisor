"""Candidate set, safety filter and exploit start points.

Built in every BO proposal, in the unit box. Exploit takes its start points from it, the
exploration step picks from it, and its safety filter decides whether the safe set is
empty. Every draw is seeded from (run seed, trial number, purpose); ``trial`` is
the number of the trial being proposed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from scipy.stats import qmc

from .config import EngineConfig
from .rng import numpy_generator, torch_generator
from .safety import HardModels, Margins, hard_margins, safe_mask
from .space import DTYPE

SOBOL, TRIAL, PERTURB_SMALL, PERTURB_LARGE = "sobol", "trial", "perturb_small", "perturb_large"


@dataclass(frozen=True)
class CandidateSet:
    """Candidates (``m × d``, unit box), where each came from, their margins and the filter.

    ``margins`` holds m^β and m^0 per hard constraint at every candidate, so the
    exploration step reuses them. ``safe`` is the safety filter's result.
    """

    X: torch.Tensor
    source: tuple[str, ...]
    margins: dict[str, Margins]
    safe: torch.Tensor

    @property
    def safe_index(self) -> torch.Tensor:
        return torch.nonzero(self.safe).reshape(-1)

    @property
    def safe_X(self) -> torch.Tensor:
        return self.X[self.safe]

    @property
    def n_safe(self) -> int:
        return int(self.safe.sum())

    @property
    def empty(self) -> bool:
        """No candidate passed the safety filter, so ``u0`` will be proposed."""
        return self.n_safe == 0


def sobol_points(config: EngineConfig, trial: int) -> torch.Tensor:
    """``raw_samples`` scrambled Sobol points in the unit box, seeded."""
    n = config.settings.raw_samples
    engine = qmc.Sobol(config.d, scramble=True, rng=numpy_generator(config.seed, trial, "sobol"))
    return torch.as_tensor(engine.random(n), dtype=DTYPE).reshape(n, config.d)


def perturbations(config: EngineConfig, trial: int, base: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian perturbations around each row of ``base``, clipped to the unit box.

    Returns ``(small, large)`` of shapes ``n × n_perturb_small × d`` and
    ``n × n_perturb_large × d``, with standard deviations ``perturb_small`` and
    ``perturb_large`` in normalised units. Drawn for every base point, so a point's
    perturbations don't depend on which other points pass the filter.
    """
    s = config.settings
    n, d = base.shape
    out = []
    for purpose, k, sd in (("perturb_small", s.n_perturb_small, s.perturb_small), ("perturb_large", s.n_perturb_large, s.perturb_large)):
        g = torch_generator(config.seed, trial, purpose)
        noise = torch.randn(n, k, d, generator=g, dtype=DTYPE)
        out.append((base.unsqueeze(1) + sd * noise).clamp(0.0, 1.0))
    return out[0], out[1]


def build_candidate_set(config: EngineConfig, hard: HardModels, trial_X: torch.Tensor, *, trial: int) -> CandidateSet:
    """The candidate set of one BO proposal, with its safety filter.

    Candidates: the Sobol points; the settings of all this run's trials (``trial_X``,
    ``n × d`` in the unit box); and, around each trial setting that is itself safe, the small
    and large perturbations. The safety filter keeps the candidates whose cautious margin is
    ≥ 0 for every hard constraint, computed directly; with 0 hard constraints all pass.
    """
    d = config.d
    T = torch.as_tensor(trial_X, dtype=DTYPE).reshape(-1, d)
    with torch.no_grad():
        m_T = hard_margins(config, hard, T)
        safe_T = safe_mask(m_T, (T.shape[0],))
        small, large = perturbations(config, trial, T)
        small, large = small[safe_T].reshape(-1, d), large[safe_T].reshape(-1, d)
        sobol = sobol_points(config, trial)
        rest = torch.cat([sobol, small, large])
        m_rest = hard_margins(config, hard, rest)

    X = torch.cat([sobol, T, small, large])
    source = (SOBOL,) * sobol.shape[0] + (TRIAL,) * T.shape[0] + (PERTURB_SMALL,) * small.shape[0] + (PERTURB_LARGE,) * large.shape[0]
    n_s = sobol.shape[0]
    margins = {
        k: Margins(
            cautious=torch.cat([m_rest[k].cautious[:n_s], m_T[k].cautious, m_rest[k].cautious[n_s:]]),
            mean=torch.cat([m_rest[k].mean[:n_s], m_T[k].mean, m_rest[k].mean[n_s:]]),
        )
        for k in m_T
    }
    return CandidateSet(X=X, source=source, margins=margins, safe=safe_mask(margins, (X.shape[0],)))


def start_points(safe_X: torch.Tensor, safe_scores: torch.Tensor, num_restarts: int) -> torch.Tensor:
    """Exploit start points: the top ``num_restarts`` safe candidates by exploit score.

    Fewer if fewer are safe. Returned with shape ``n × 1 × d``, as ``optimize_acqf`` takes
    them. Ties keep candidate order.
    """
    scores = torch.as_tensor(safe_scores, dtype=DTYPE).detach().reshape(-1)
    if scores.numel() != safe_X.shape[0]:
        raise ValueError("safe_scores must have one score per safe candidate")
    scores = torch.where(torch.isnan(scores), torch.full_like(scores, -float("inf")), scores)
    k = min(num_restarts, safe_X.shape[0])
    top = torch.sort(scores, descending=True, stable=True).indices[:k]
    return safe_X[top].unsqueeze(1)
