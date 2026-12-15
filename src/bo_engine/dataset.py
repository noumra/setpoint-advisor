"""Training data per output.

Each GP is trained only on the records where its own output was measured. Inputs are
converted to normalised coordinates here; outputs are put on the model scale (ln for
a log-transformed output) with their fixed per-record noise variance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .config import EngineConfig
from .outputs import model_value, yvar
from .space import DTYPE, to_unit
from .trials import TrialRecord


@dataclass(frozen=True)
class TrainingSet:
    """One output's training data. ``ids`` are the trial numbers of the rows."""

    output: str
    X: torch.Tensor  # n × d, normalised inputs
    y: torch.Tensor  # n × 1, model scale
    yvar: torch.Tensor  # n × 1, model scale
    y_raw: torch.Tensor  # n × 1, measured values in real units
    ids: tuple[int, ...]

    @property
    def n(self) -> int:
        return int(self.X.shape[0])


def training_set_from_values(
    config: EngineConfig,
    output: str,
    X_unit: torch.Tensor,
    y_raw: torch.Tensor,
    ids: tuple[int, ...] | None = None,
) -> TrainingSet:
    """Training data from normalised inputs and measured values (real units).

    Applies the output's transform and its fixed per-record noise.
    """
    spec = config.output(output)
    X = torch.as_tensor(X_unit, dtype=DTYPE).reshape(-1, X_unit.shape[-1])
    yr = torch.as_tensor(y_raw, dtype=DTYPE).reshape(-1, 1)
    vals = [float(v) for v in yr.squeeze(-1).tolist()]
    y = torch.tensor([[model_value(spec, v)] for v in vals], dtype=DTYPE).reshape(-1, 1)
    v = torch.tensor([[yvar(spec, v)] for v in vals], dtype=DTYPE).reshape(-1, 1)
    return TrainingSet(output, X, y, v, yr, ids if ids is not None else tuple(range(1, len(vals) + 1)))



def training_set(config: EngineConfig, records: Sequence[TrialRecord], output: str) -> TrainingSet:
    """One output's training data from this run's trials.

    Only the trials where this output was measured, in trial order; a missing value is
    skipped by this output's GP only. Settings are converted to normalised units.
    """
    rows = [(r.trial, to_unit(config, r.setting), r.outputs[output]) for r in records if r.outputs.get(output) is not None]
    if not rows:
        empty = torch.empty(0, 1, dtype=DTYPE)
        return TrainingSet(output, torch.empty(0, config.d, dtype=DTYPE), empty, empty.clone(), empty.clone(), ())
    X = torch.tensor([r[1] for r in rows], dtype=DTYPE)
    y = torch.tensor([r[2] for r in rows], dtype=DTYPE)
    return training_set_from_values(config, output, X, y, ids=tuple(r[0] for r in rows))
