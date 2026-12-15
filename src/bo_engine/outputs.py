"""Output values: validation, transforms, noise and measured constraint checks."""

from __future__ import annotations

import math
import numbers
from typing import Any, Mapping

from .config import ConstraintSpec, EngineConfig, OutputSpec


def is_finite_number(value: Any) -> bool:
    """A real, finite number (booleans excluded)."""
    return (
        not isinstance(value, bool)
        and isinstance(value, numbers.Real)
        and math.isfinite(float(value))
    )


def value_problem(spec: OutputSpec, value: Any) -> str | None:
    """Why a measured value is invalid, or ``None`` if it is valid.

    ``None`` itself means "missing" and is valid. Otherwise the value must be a finite
    number, and > 0 if the output is log-transformed.
    """
    if value is None:
        return None
    if not is_finite_number(value):
        return "must be a finite number, or None to mark it missing"
    if spec.is_log and not float(value) > 0:
        return "must be > 0 because the output is log-transformed; re-enter it or use None to mark it missing"
    return None


def model_value(spec: OutputSpec, y: float) -> float:
    """The value on the model scale: ln(y) for a log-transformed output."""
    return math.log(y) if spec.is_log else float(y)


def yvar(spec: OutputSpec, y: float) -> float:
    """Per-trial noise variance on the model scale, passed as ``train_Yvar``."""
    sigma, kind = spec.noise.value, spec.noise.type
    if spec.is_log:
        return (sigma / y) ** 2 if kind == "absolute" else sigma**2
    return sigma**2 if kind == "absolute" else (sigma * y) ** 2


def measured_margin(c: ConstraintSpec, y: float | None) -> float | None:
    """Measured margin, ≥ 0 when met: ``limit − y`` for ``<=``, ``y − limit`` for ``>=``."""
    if y is None:
        return None
    return c.limit - float(y) if c.sense == "<=" else float(y) - c.limit


def is_met(c: ConstraintSpec, y: float | None) -> bool:
    """Whether a measured value meets the constraint; a missing reading is not met."""
    m = measured_margin(c, y)
    return m is not None and m >= 0


def classify(config: EngineConfig, outputs: Mapping[str, float | None]) -> dict[str, list[str]]:
    """Constraint flags of a record.

    Returns ``violated_hard``, ``violated_soft`` (missed by measurement) and ``not_measured``
    (reading missing, kept apart from the violations), each a list of constraint outputs.
    """
    flags: dict[str, list[str]] = {"violated_hard": [], "violated_soft": [], "not_measured": []}
    for c in config.constraints:
        y = outputs.get(c.output)
        if y is None:
            flags["not_measured"].append(c.output)
        elif not is_met(c, y):
            flags["violated_hard" if c.is_hard else "violated_soft"].append(c.output)
    return flags


def measured_margins(config: EngineConfig, outputs: Mapping[str, float | None]) -> dict[str, float | None]:
    """Measured margin per hard constraint."""
    return {c.output: measured_margin(c, outputs.get(c.output)) for c in config.hard_constraints}


def all_constraints_met(config: EngineConfig, outputs: Mapping[str, float | None]) -> bool:
    """Every hard and soft constraint met by measurement; missing counts as not met."""
    return all(is_met(c, outputs.get(c.output)) for c in config.constraints)


def hard_constraints_met(config: EngineConfig, outputs: Mapping[str, float | None]) -> bool:
    """Every hard constraint met by measurement; missing counts as not met."""
    return all(is_met(c, outputs.get(c.output)) for c in config.hard_constraints)
