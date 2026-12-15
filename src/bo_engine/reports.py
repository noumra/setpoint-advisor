"""Reports: the u0 check and the overrun-risk report.

Reports return plain data; they never change what the method does.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .config import EngineConfig
from .outputs import is_met
from .trials import EXPLOIT, EXPLORE, EXPLORE_FALLBACK, TrialRecord


def u0_check(config: EngineConfig, outputs: Mapping[str, float | None]) -> dict[str, Any]:
    """Compare a measured ``u0`` trial with every hard constraint.

    Run whenever ``u0`` is measured (trial 1, or a ``safe_set_empty`` trial). A measured
    violation gives one warning listing every violated constraint; a missing
    reading is reported as not measured, without a warning. The algorithm continues unchanged.
    """
    violated, not_measured = [], []
    for c in config.hard_constraints:
        y = outputs.get(c.output)
        if y is None:
            not_measured.append(c.output)
        elif not is_met(c, y):
            violated.append({"constraint": c.output, "measured": float(y), "limit": c.limit})
    warning = None
    if violated:
        parts = "; ".join(f"{v['constraint']}: measured {v['measured']:g}, limit {v['limit']:g}" for v in violated)
        warning = f"The known safe start did not measure as safe ({parts}). Check before continuing."
    return {"violated": violated, "not_measured": not_measured, "warning": warning}


def overrun_risk(config: EngineConfig, records: Sequence[TrialRecord]) -> dict[str, Any] | None:
    """Overrun-risk report, or ``None`` with ``report_overrun_risk`` off or 0 hard constraints.

    N counts the completed BO trials (``exploit``, ``explore``, ``explore_fallback``; not
    ``safe_set_empty``) whose proposal had a cautious margin below δ_c for any hard
    constraint. The chance of at least one overrun is ``1 − (1 − p)^N`` with
    ``p = 1 − Φ(sqrt_beta)``, assuming the model is right.
    """
    if not config.settings.report_overrun_risk or not config.hard_constraints:
        return None
    at_edge = []
    for r in records:
        if r.mode not in (EXPLOIT, EXPLORE, EXPLORE_FALLBACK) or r.proposal is None:
            continue
        margins = r.proposal["cautious_margin"]
        if any(margins[c.output] < config.delta(c) for c in config.hard_constraints):
            at_edge.append(r.trial)
    p = 0.5 * math.erfc(config.settings.sqrt_beta / math.sqrt(2.0))  # 1 − Φ(sqrt_beta)
    n = len(at_edge)
    return {
        "n_at_edge": n,
        "trials_at_edge": at_edge,
        "p_per_trial": p,
        "chance_of_overrun": 1.0 - (1.0 - p) ** n,
        "note": "Assumes the model is right.",
    }
