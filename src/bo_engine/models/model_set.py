"""All GPs of a run, and the combined model for the base acquisition.

One independent ``SingleTaskGP`` per output; no multi-output or multi-task GP. The
objective and soft-constraint GPs are grouped in a ``ModelListGP`` where a combined model
is needed, and output indices are looked up by name in that model's own order, never from
the configuration list.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from botorch.models import ModelListGP, SingleTaskGP

from ..config import EngineConfig
from .gp import HardParams


@dataclass
class ModelSet:
    """The run's GPs: ``standard`` (objective, soft, role-less outputs) and ``hard``."""

    config: EngineConfig
    standard: dict[str, SingleTaskGP] = field(default_factory=dict)
    hard: dict[str, tuple[SingleTaskGP, HardParams]] = field(default_factory=dict)

    def acquisition_model(self) -> tuple[ModelListGP | SingleTaskGP, dict[str, int]]:
        """Combined model of the objective and the soft-constraint GPs, with its index map.

        With no soft constraints this is the objective GP alone (a single-output model for
        ``LogExpectedImprovement``). The index map gives each output's position in the
        returned model's order.
        """
        cfg = self.config
        names = [cfg.objective.output] + [c.output for c in cfg.soft_constraints]
        missing = [n for n in names if n not in self.standard]
        if missing:
            raise KeyError(f"no GP yet for output(s) {missing}")
        if len(names) == 1:
            return self.standard[names[0]], {names[0]: 0}
        model = ModelListGP(*(self.standard[n] for n in names))
        return model, {n: i for i, n in enumerate(names)}
