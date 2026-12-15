"""One BO proposal: the next setting, its trial mode and its log.

1. Build the candidate set and apply the safety filter. If no candidate is safe, the proposal is
   ``u0`` with mode ``safe_set_empty``, and steps 2 to 4 are skipped.
2. Compute stop signal 3 (``little_left_to_gain``) on the safe candidates.
3. Draw η and either explore or exploit.
4. Final safety check. If the selected point fails it, the best safe candidate that passes is
   used; if none passes, the proposal is ``u0`` with mode ``safe_set_empty``, whichever branch
   led there.

The setting is returned in real units, with its mode, flags and logged components.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from .acquisition import ExploitScore, incumbent
from .candidates import build_candidate_set
from .config import EngineConfig
from .exploration import draw_eta, explore_pick, wants_explore
from .models import ModelSet
from .optimizer import exploit_step
from .safety import choose_final, safe_set_empty_choice
from .space import DTYPE, to_unit
from .stopping import little_left_to_gain
from .trials import EXPLOIT, EXPLORE, EXPLORE_FALLBACK, SAFE_SET_EMPTY, TrialRecord


@dataclass(frozen=True)
class Proposal:
    """A BO proposal: setting (real units), its normalised coordinates, mode, flags, the
    proposal's log (``log``) and any warnings (``run_bo`` records them in the trial log)."""

    trial: int
    setting: dict[str, float]
    x_unit: torch.Tensor
    mode: str
    flags: tuple[str, ...]
    log: dict[str, Any]
    warnings: tuple[str, ...]


def propose(config: EngineConfig, models: ModelSet, records: Sequence[TrialRecord], *, trial: int) -> Proposal:
    """The next BO proposal. ``trial`` is the number of the trial being proposed.

    Every draw (Sobol points, perturbations, η) is seeded from (run seed, ``trial``,
    purpose), so the same data gives the same proposal.
    """
    hard = models.hard
    trial_X = torch.tensor([to_unit(config, r.setting) for r in records], dtype=DTYPE).reshape(-1, config.d)
    inc = incumbent(config, models.standard[config.objective.output], trial_X, [r.outputs for r in records])
    acq = ExploitScore(config, models, inc.best_f)

    # step 1: candidates and safety filter
    cands = build_candidate_set(config, hard, trial_X, trial=trial)
    eta = signal3 = explore_log = optimizer_error = None
    if cands.empty:
        choice = safe_set_empty_choice(config, hard)
        mode = SAFE_SET_EMPTY
    else:
        safe_X = cands.safe_X.unsqueeze(1)
        with torch.no_grad():
            log_cei = acq.base(safe_X)  # log CEI, or log EI without soft constraints
            scores = acq(safe_X)
        # step 2: stop signal 3 on the safe candidates
        signal3 = little_left_to_gain(config, float(log_cei.max()))
        # step 3: explore or exploit
        eta = draw_eta(config, trial)
        pick = explore_pick(config, cands) if wants_explore(config, eta) else None
        if pick is not None:
            choice = choose_final(config, hard, pick.x_unit, cands.safe_X, scores)  # step 4
            mode = EXPLORE
            explore_log = {"n_eligible": pick.n_eligible, "score": pick.score}
        else:
            mode = EXPLORE_FALLBACK if wants_explore(config, eta) else EXPLOIT
            res = exploit_step(config, acq, cands, hard, scores=scores)  # includes step 4
            choice, optimizer_error = res.choice, res.optimizer_error
        # If no fallback candidate passes the re-check, the safe set is treated as empty and the
        # u0 proposal takes mode safe_set_empty, whatever branch produced it, so the u0 check, the
        # stagnation streak and the overrun-risk count treat it as such. η and signal 3 stay in the log.
        if SAFE_SET_EMPTY in choice.flags:
            mode = SAFE_SET_EMPTY

    log = {
        "trial": trial,
        "mode": mode,
        "flags": list(choice.flags),
        "cautious_margin": dict(choice.cautious),
        "predicted_margin": dict(choice.mean),
        "score": acq.components(choice.x_unit),
        "little_left_to_gain": signal3,
        "eta": eta,
        "incumbent": {"best_f": inc.best_f, "trial": records[inc.trial_index].trial, "basis": inc.basis},
        "n_candidates": int(cands.X.shape[0]),
        "n_safe": cands.n_safe,
        "explore": explore_log,
        "optimizer_error": optimizer_error,  # error type and message, if optimize_acqf raised
        "final_check_rejected": None if choice.rejected is None else list(choice.rejected.problems),
    }
    return Proposal(trial, dict(choice.setting), choice.x_unit, mode, choice.flags, log, choice.warnings)
