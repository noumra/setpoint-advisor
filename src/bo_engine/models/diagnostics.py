"""Fit diagnostics, reported only.

- Leave-one-out coverage: the share of records whose measured value lies within ±2σ of its
  prediction from all the others, with the current hyperparameters (the frozen ones for a
  hard-constraint GP). σ is the predictive SD including that record's noise, because it is
  compared with a measurement. Computed in closed form in the GP's training
  space (standardised, or the frozen scaling); coverage doesn't depend on that linear
  scaling, and for a log-transformed output it is the coverage on the log scale.
- Length scales per knob, normalised and in the knob's original units.
- Hard-constraint GPs: the output scale, labelled as scaled units, and the prior SD in real units.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from botorch.models import SingleTaskGP
from gpytorch.kernels import ScaleKernel

from ..config import EngineConfig
from .gp import HardParams, get_lengthscale


def loo_residuals(model: SingleTaskGP) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form LOO (Rasmussen & Williams eq. 5.12): ``(y_i − μ_{−i}, σ_{−i})`` per record.

    With ``K = k(X, X) + diag(noise)``, ``α = K⁻¹ (y − m)``: ``y_i − μ_{−i} = α_i / [K⁻¹]_ii`` and
    ``σ²_{−i} = 1 / [K⁻¹]_ii`` (noise of record i included).
    """
    X = model.train_inputs[0]
    y = model.train_targets.reshape(-1)
    with torch.no_grad():
        K = model.covar_module(X).to_dense() + torch.diag_embed(model.likelihood.noise.reshape(-1))
        r = y - model.mean_module(X).reshape(-1)
        L, info = torch.linalg.cholesky_ex(K)
        jitter = 1e-10 * K.diagonal().mean()
        while int(info) != 0:
            L, info = torch.linalg.cholesky_ex(K + jitter * torch.eye(K.shape[0], dtype=K.dtype))
            jitter *= 10
        Kinv = torch.cholesky_inverse(L)
        dinv = Kinv.diagonal()
        resid = (Kinv @ r) / dinv
        sd = dinv.rsqrt()
    return resid, sd


def loo_coverage(model: SingleTaskGP) -> dict[str, Any]:
    """Share of records inside ±2σ of their leave-one-out prediction."""
    resid, sd = loo_residuals(model)
    inside = int((resid.abs() <= 2.0 * sd).sum().item())
    n = int(resid.numel())
    return {"n": n, "inside": inside, "coverage": inside / n if n else None}


def lengthscale_report(config: EngineConfig, model: SingleTaskGP) -> dict[str, dict[str, float]]:
    """Length scale per knob, normalised and in the knob's units (ℓ × (high − low))."""
    ls = get_lengthscale(model)
    return {
        i.name: {"normalised": v, "original": v * (i.high - i.low)}
        for i, v in zip(config.inputs, ls)  # extra (context) columns, if ever added, are skipped
    }


def gp_diagnostics(
    config: EngineConfig, output: str, model: SingleTaskGP, hard_params: HardParams | None = None
) -> dict[str, Any]:
    """Diagnostics of one GP. No automatic action is taken on them.

    A hard-constraint GP needs its ``hard_params`` (the frozen scaling): its output scale is
    reported as ``outputscale_scaled`` (in the GP's scaled units, ``z = (y − y_mean0) / y_std0``)
    with the prior SD in real units, ``prior_sd_real = sqrt(outputscale) × y_std0``.
    """
    hard = isinstance(model.covar_module, ScaleKernel)
    if hard and hard_params is None:
        raise ValueError(f"{output}: a hard-constraint GP's diagnostics need its HardParams (pass hard_params)")
    out: dict[str, Any] = {
        "output": output,
        "kind": "hard" if hard else "standard",
        "loo": loo_coverage(model),
        "lengthscale": lengthscale_report(config, model),
    }
    if hard:
        outputscale = float(model.covar_module.outputscale.item())
        out["outputscale_scaled"] = outputscale
        out["prior_sd_real"] = math.sqrt(outputscale) * hard_params.y_std0
    else:
        out["mean_constant"] = float(model.mean_module.constant.item())
    return out
