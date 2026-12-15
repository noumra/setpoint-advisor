"""Synthetic training data and models for the tests."""

from __future__ import annotations

import torch

from bo_engine.config import EngineConfig
from bo_engine.dataset import TrainingSet, training_set_from_values
from bo_engine.models import HardParams, ModelSet, build_hard_gp, fit_hard_gp, fit_standard_gp
from bo_engine.space import DTYPE


def unit_points(n: int, d: int, *, seed: int = 0, center: float = 0.5, spread: float = 0.1) -> torch.Tensor:
    """``n`` points in a small cube around ``center`` (normalised units)."""
    g = torch.Generator().manual_seed(seed)
    return (center + spread * (2 * torch.rand(n, d, generator=g, dtype=DTYPE) - 1)).clamp(0, 1)


def load_values(X: torch.Tensor, *, level: float = 70.0, slope: float = 40.0) -> torch.Tensor:
    """A smooth fictional 'load': rises with every knob."""
    return level + slope * (X - 0.5).sum(-1) + 5.0 * ((X - 0.5) ** 2).sum(-1)


def cost_values(X: torch.Tensor) -> torch.Tensor:
    """A smooth, positive fictional objective."""
    return 1.5 + 4.0 * ((X - 0.7) ** 2).sum(-1)


def ts_for(config: EngineConfig, output: str, X: torch.Tensor, y: torch.Tensor) -> TrainingSet:
    return training_set_from_values(config, output, X, y)


def hard_gp(config: EngineConfig, output: str, X: torch.Tensor, y, *, ls: float, os: float, y_mean0: float, y_std0: float):
    """A frozen hard-constraint GP with chosen values (no fit): ``(model, params)`` for ``ModelSet.hard``."""
    X = torch.as_tensor(X, dtype=DTYPE).reshape(-1, config.d)
    params = HardParams(lengthscale=(ls,) * config.d, outputscale=os, y_mean0=y_mean0, y_std0=y_std0, set_at_trial=0)
    ts = ts_for(config, output, X, torch.as_tensor(y, dtype=DTYPE).reshape(-1))
    return build_hard_gp(config, config.constraint(output), ts, params), params


def quality_values(X: torch.Tensor) -> torch.Tensor:
    """A fictional output that is high near the centre and tilts with the first knob.

    For the example configuration (soft limit 40, δ = 0.2): 10 δ above the limit at the centre,
    a curvature of 60 δ and a tilt of 40 δ.
    """
    return 42.0 - 12.0 * ((X - 0.5) ** 2).sum(-1) + 8.0 * (X[..., 0] - 0.5)


def fitted_models(config: EngineConfig, X: torch.Tensor, values: dict[str, torch.Tensor]) -> ModelSet:
    """Fit one GP per output as the method does after the initial phase."""
    standard, hard = {}, {}
    for name, y in values.items():
        ts = ts_for(config, name, X, y)
        if config.role(name) == "hard":
            fit = fit_hard_gp(config, config.constraint(name), ts, trial=X.shape[0])
            assert fit.success
            hard[name] = (fit.model, fit.params)
        else:
            standard[name] = fit_standard_gp(config, ts, previous=None).model
    return ModelSet(config, standard=standard, hard=hard)


def outputs_list(values: dict[str, torch.Tensor]) -> list[dict[str, float | None]]:
    """Per-trial output dicts from per-output value tensors."""
    n = len(next(iter(values.values())))
    return [{k: float(v[i]) for k, v in values.items()} for i in range(n)]


def records_for(config: EngineConfig, X: torch.Tensor, outputs: list[dict], *, mode: str = "initial", first: int = 1):
    """Trial records for settings ``X`` (unit box) with the given per-trial outputs."""
    from bo_engine.space import from_unit
    from bo_engine.trials import make_record

    recs = []
    for i, (x, out) in enumerate(zip(X, outputs)):
        rec, _ = make_record(config, first + i, from_unit(config, x.tolist()), out, mode)
        recs.append(rec)
    return recs


def models_from_records(config: EngineConfig, records) -> ModelSet:
    """Fit every GP from trial records, as after the initial phase."""
    from bo_engine.dataset import training_set

    standard, hard = {}, {}
    for spec in config.outputs:
        ts = training_set(config, records, spec.name)
        if ts.n == 0:
            continue
        if config.role(spec.name) == "hard":
            fit = fit_hard_gp(config, config.constraint(spec.name), ts, trial=len(records))
            assert fit.success
            hard[spec.name] = (fit.model, fit.params)
        else:
            standard[spec.name] = fit_standard_gp(config, ts, previous=None).model
    return ModelSet(config, standard=standard, hard=hard)


def toy_outputs(X: torch.Tensor) -> list[dict]:
    """Per-trial outputs of the example configuration's fictional problem."""
    return outputs_list({"cost": cost_values(X), "quality": quality_values(X), "load": load_values(X)})
