"""Exploration step: picking a setting that grows the safe set.

A plain scoring function over the safe candidates: no gradient optimisation, no
acquisition class, no barrier numerics. Margins come from the candidate set, computed
with the same ``sqrt_beta`` as the safe set and the barrier.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .candidates import CandidateSet
from .config import EngineConfig
from .rng import torch_generator
from .space import DTYPE


def draw_eta(config: EngineConfig, trial: int) -> float:
    """η ~ U(0, 1), seeded from (run seed, trial, ``"eta"``)."""
    return float(torch.rand(1, generator=torch_generator(config.seed, trial, "eta"), dtype=DTYPE))


def wants_explore(config: EngineConfig, eta: float) -> bool:
    """Explore if η < ``epsilon`` and there is at least one hard constraint."""
    return eta < config.settings.epsilon and len(config.hard_constraints) > 0


@dataclass(frozen=True)
class ExplorePick:
    """The chosen exploration candidate: its position among the safe candidates and its score."""

    safe_position: int
    x_unit: torch.Tensor
    score: float
    n_eligible: int


def explore_scores(config: EngineConfig, cands: CandidateSet) -> tuple[torch.Tensor, torch.Tensor]:
    """Eligibility and score of every safe candidate; both aligned with ``cands.safe_X``.

    Eligible: ``m_c^β ≥ δ_c`` for **every** hard constraint. Score:
    ``Σ_{hard c} (ln m_c^β − ln m_c^0)²``; on eligible candidates both margins are ≥ δ_c > 0,
    so it is finite there. Ineligible candidates get a score of −inf.
    """
    idx = cands.safe_index
    eligible = torch.ones(idx.numel(), dtype=torch.bool)
    score = torch.zeros(idx.numel(), dtype=DTYPE)
    for c in config.hard_constraints:
        m = cands.margins[c.output]
        mb, m0 = m.cautious[idx], m.mean[idx]
        ok = mb >= config.delta(c)
        eligible &= ok
        # logs only where the margins are known positive; elsewhere a placeholder that is masked out
        safe_b = torch.where(ok, mb, torch.ones_like(mb))
        safe_0 = torch.where(ok, m0, torch.ones_like(m0))
        score = score + (torch.log(safe_b) - torch.log(safe_0)) ** 2
    score = torch.where(eligible, score, torch.full_like(score, -float("inf")))
    return eligible, score


def explore_pick(config: EngineConfig, cands: CandidateSet) -> ExplorePick | None:
    """The eligible candidate with the highest exploration score, or ``None`` if none qualifies.

    Ties go to the earlier candidate.
    """
    eligible, score = explore_scores(config, cands)
    n = int(eligible.sum())
    if n == 0:
        return None
    pos = int(torch.sort(score, descending=True, stable=True).indices[0])
    return ExplorePick(safe_position=pos, x_unit=cands.safe_X[pos], score=float(score[pos]), n_eligible=n)
