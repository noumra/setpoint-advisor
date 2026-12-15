"""GP construction: kernels, length-scale prior, hyperparameters and builders.

Every GP is built from its stored hyperparameters by one code path; fitting (``fitting.py``)
only produces the parameters. The model in use can therefore be rebuilt exactly from the
hyperparameters and data in the trial log.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import Kernel, MaternKernel, RBFKernel, ScaleKernel
from gpytorch.means import ConstantMean
from gpytorch.priors import LogNormalPrior

from ..config import ConstraintSpec, EngineConfig
from ..dataset import TrainingSet
from ..space import DTYPE

MIN_VAR = 1e-12  # variance floor for every posterior σ, as in BoTorch's analytic acquisitions

# --------------------------------------------------------------------------- parameters


@dataclass(frozen=True)
class StandardParams:
    """Objective / soft-constraint GP hyperparameters.

    ``mean_constant`` is in standardised units (the ``Standardize`` outcome transform).
    """

    lengthscale: tuple[float, ...]
    mean_constant: float

    def is_finite(self) -> bool:
        return all(math.isfinite(v) for v in (*self.lengthscale, self.mean_constant))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "standard", "lengthscale": list(self.lengthscale), "mean_constant": self.mean_constant}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StandardParams:
        return cls(lengthscale=tuple(float(v) for v in d["lengthscale"]), mean_constant=float(d["mean_constant"]))


@dataclass(frozen=True)
class HardParams:
    """Hard-constraint GP: frozen length scales, output scale and scaling constants."""

    lengthscale: tuple[float, ...]
    outputscale: float
    y_mean0: float
    y_std0: float
    set_at_trial: int | None = None

    def mean_constant(self, limit: float) -> float:
        """Prior mean at the limit, in scaled units: ``k = (limit − y_mean0) / y_std0``."""
        return (limit - self.y_mean0) / self.y_std0

    @property
    def prior_sd_real(self) -> float:
        """Prior standard deviation in real units, ``sqrt(outputscale) × y_std0``."""
        return math.sqrt(self.outputscale) * self.y_std0

    def is_finite(self) -> bool:
        vals = (*self.lengthscale, self.outputscale, self.y_mean0, self.y_std0)
        return all(math.isfinite(v) for v in vals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "hard",
            "lengthscale": list(self.lengthscale),
            "outputscale": self.outputscale,
            "y_mean0": self.y_mean0,
            "y_std0": self.y_std0,
            "set_at_trial": self.set_at_trial,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> HardParams:
        return cls(
            lengthscale=tuple(float(v) for v in d["lengthscale"]),
            outputscale=float(d["outputscale"]),
            y_mean0=float(d["y_mean0"]),
            y_std0=float(d["y_std0"]),
            set_at_trial=None if d.get("set_at_trial") is None else int(d["set_at_trial"]),
        )


# --------------------------------------------------------------------------- kernel and prior


def lengthscale_prior(config: EngineConfig) -> LogNormalPrior:
    """``LogNormalPrior(loc = ln c, scale = s)`` on the normalised range."""
    s = config.settings
    return LogNormalPrior(loc=math.log(s.ls_prior_center), scale=s.ls_prior_scale)


def clip_start(config: EngineConfig, value: float) -> float:
    """Clip a starting length scale to ≥ 1.05 × ``ls_lower_bound``: GPyTorch can't set a
    value exactly on a ``GreaterThan`` bound."""
    return max(float(value), 1.05 * config.settings.ls_lower_bound)


def start_lengthscale(config: EngineConfig) -> float:
    """Starting length scale: the prior's peak ``exp(loc − s²)``, clipped."""
    return clip_start(config, config.ls_prior_peak)


def make_kernel(config: EngineConfig, output: str, d: int) -> Kernel:
    """The output's kernel with ARD length scales, prior and lower bound.

    ``matern52`` → ``MaternKernel(nu=2.5)``, ``matern32`` → ``nu=1.5``, ``rbf`` → ``RBFKernel``,
    always passed explicitly (BoTorch's default kernel is RBF).
    """
    kw = dict(
        ard_num_dims=d,
        lengthscale_prior=lengthscale_prior(config),
        lengthscale_constraint=GreaterThan(config.settings.ls_lower_bound),
    )
    kind = config.output(output).kernel
    if kind == "matern52":
        return MaternKernel(nu=2.5, **kw)
    if kind == "matern32":
        return MaternKernel(nu=1.5, **kw)
    return RBFKernel(**kw)


def base_kernel(model: SingleTaskGP) -> Kernel:
    """The kernel holding the length scales (inside the ``ScaleKernel`` for hard GPs)."""
    k = model.covar_module
    return k.base_kernel if isinstance(k, ScaleKernel) else k


def _set_lengthscale(kernel: Kernel, values: Sequence[float]) -> None:
    kernel.lengthscale = torch.tensor([list(values)], dtype=DTYPE)


def get_lengthscale(model: SingleTaskGP) -> tuple[float, ...]:
    return tuple(float(v) for v in base_kernel(model).lengthscale.detach().reshape(-1).tolist())


# --------------------------------------------------------------------------- objective / soft GPs


def default_standard_params(config: EngineConfig, d: int) -> StandardParams:
    """Single-start values: length scales at the prior's peak, constant mean 0."""
    return StandardParams(lengthscale=(start_lengthscale(config),) * d, mean_constant=0.0)


def build_standard_gp(config: EngineConfig, ts: TrainingSet, params: StandardParams | None = None) -> SingleTaskGP:
    """Objective / soft-constraint GP.

    ``SingleTaskGP(train_X, train_Y, train_Yvar, covar_module=<kernel, no ScaleKernel>,
    mean_module=ConstantMean(), outcome_transform=Standardize(m=1))``; the output scale stays
    1, the noise is fixed, inputs are already normalised (no input transform).
    """
    if ts.n < 1:
        raise ValueError(f"{ts.output}: a GP needs at least one measured value")
    d = ts.X.shape[-1]
    p = params if params is not None else default_standard_params(config, d)
    model = SingleTaskGP(
        ts.X,
        ts.y,
        ts.yvar,
        covar_module=make_kernel(config, ts.output, d),
        mean_module=ConstantMean(),
        outcome_transform=Standardize(m=1),
    )
    _set_lengthscale(model.covar_module, p.lengthscale)
    model.mean_module.constant = p.mean_constant
    model.eval()
    return model


def extract_standard_params(model: SingleTaskGP) -> StandardParams:
    return StandardParams(lengthscale=get_lengthscale(model), mean_constant=float(model.mean_module.constant.item()))


# --------------------------------------------------------------------------- hard-constraint GPs


def build_hard_gp(
    config: EngineConfig,
    c: ConstraintSpec,
    ts: TrainingSet,
    params: HardParams,
    *,
    frozen: bool = True,
) -> SingleTaskGP:
    """Hard-constraint (safety) GP with manual, frozen output scaling.

    ``z = (y − y_mean0) / y_std0``, ``Yvar_z = Yvar / y_std0²``; kernel wrapped in a
    ``ScaleKernel`` with no prior on the output scale; ``ConstantMean`` fixed at
    ``k = (limit − y_mean0) / y_std0``; ``outcome_transform=None`` (SingleTaskGP would otherwise
    add ``Standardize``). With ``frozen`` every parameter gets ``requires_grad = False``.
    """
    if config.output(c.output).is_log:
        raise ValueError(f"{c.output}: a hard-constraint output can't be log-transformed")
    if ts.n < 1:
        raise ValueError(f"{c.output}: a GP needs at least one measured value")
    d = ts.X.shape[-1]
    z = (ts.y_raw - params.y_mean0) / params.y_std0
    yvar_z = ts.yvar / params.y_std0**2
    covar = ScaleKernel(make_kernel(config, c.output, d))  # no outputscale prior
    mean = ConstantMean()
    mean.constant = params.mean_constant(c.limit)
    model = SingleTaskGP(ts.X, z, yvar_z, covar_module=covar, mean_module=mean, outcome_transform=None)
    _set_lengthscale(covar.base_kernel, params.lengthscale)
    covar.outputscale = params.outputscale
    model.mean_module.raw_constant.requires_grad_(False)  # prior mean fixed at the limit
    if frozen:
        for p in model.parameters():
            p.requires_grad_(False)
    model.eval()
    return model


def extract_hard_params(model: SingleTaskGP, y_mean0: float, y_std0: float) -> HardParams:
    return HardParams(
        lengthscale=get_lengthscale(model),
        outputscale=float(model.covar_module.outputscale.item()),
        y_mean0=y_mean0,
        y_std0=y_std0,
    )


def hard_posterior(model: SingleTaskGP, params: HardParams, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Latent posterior of a hard-constraint GP in real units.

    ``posterior(X, observation_noise=False)``, converted back with ``μ = y_mean0 + y_std0 μ_z``
    and ``σ = y_std0 σ_z``. Returns tensors of shape ``X.shape[:-1]``.
    """
    post = model.posterior(X, observation_noise=False)
    mu = params.y_mean0 + params.y_std0 * post.mean.squeeze(-1)
    # Variance floored at MIN_VAR (as in BoTorch's analytic acquisitions): a round-off value
    # ≤ 0 would give sqrt an infinite gradient, and NaN after the clamp. The floor
    # only ever raises σ, so the margins can only become more cautious.
    sigma = params.y_std0 * post.variance.clamp_min(MIN_VAR).sqrt().squeeze(-1)
    return mu, sigma
