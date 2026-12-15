"""Objective / soft-constraint GPs, kernels, fitting and fallbacks."""

from __future__ import annotations

import json
import math

import pytest
import torch
from botorch.exceptions.errors import ModelFittingError
from botorch.models.transforms.outcome import Standardize
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
from gpytorch.likelihoods import FixedNoiseGaussianLikelihood
from gpytorch.priors import LogNormalPrior
from linear_operator.utils.errors import NotPSDError

from bo_engine.config import load_config
from bo_engine.models import ModelSet, StandardParams, build_standard_gp, fit_standard_gp, make_kernel
from bo_engine.models import fitting
from bo_engine.models.gp import get_lengthscale, start_lengthscale
from bo_engine.space import DTYPE

from model_helpers import cost_values, ts_for, unit_points


@pytest.fixture
def cfg(example_config_path):
    return load_config(example_config_path)


@pytest.fixture
def cost_ts(cfg):
    X = unit_points(7, cfg.d, seed=1, spread=0.3)
    return ts_for(cfg, "cost", X, cost_values(X))


# ----------------------------------------------------------------- kernel and prior


def test_default_kernel_is_matern52_with_prior_and_bound(cfg):
    k = make_kernel(cfg, "cost", cfg.d)
    assert isinstance(k, MaternKernel) and k.nu == 2.5 and k.ard_num_dims == cfg.d
    prior = k.lengthscale_prior
    assert isinstance(prior, LogNormalPrior)
    assert prior.loc.item() == pytest.approx(math.log(1 / 3)) and prior.scale.item() == pytest.approx(0.5)
    c = k.raw_lengthscale_constraint
    assert isinstance(c, GreaterThan) and c.lower_bound.item() == pytest.approx(0.025)
    assert math.isinf(c.upper_bound.item())  # no upper bound


@pytest.mark.parametrize("kind, cls, nu", [("matern32", MaternKernel, 1.5), ("rbf", RBFKernel, None)])
def test_other_kernels_from_config(make_config, kind, cls, nu):
    def edit(c):
        c["outputs"][0]["kernel"] = kind

    cfg = load_config(make_config(edit=edit))
    k = make_kernel(cfg, "f", cfg.d)
    assert type(k) is cls and k.ard_num_dims == cfg.d
    assert isinstance(k.lengthscale_prior, LogNormalPrior)
    if nu is not None:
        assert k.nu == nu


def test_start_lengthscale_is_prior_peak_clipped(cfg, make_config):
    assert start_lengthscale(cfg) == pytest.approx((1 / 3) * math.exp(-0.25))
    close = load_config(make_config(ls_lower_bound=0.25))  # peak ≈ 0.2596 < 1.05 × 0.25
    assert start_lengthscale(close) == pytest.approx(1.05 * 0.25)


# ----------------------------------------------------------------- GP set-up


def test_standard_gp_structure(cfg, cost_ts):
    m = build_standard_gp(cfg, cost_ts)
    assert not isinstance(m.covar_module, ScaleKernel)  # output scale stays 1
    assert isinstance(m.outcome_transform, Standardize)
    assert not hasattr(m, "input_transform")  # inputs already normalised
    assert isinstance(m.likelihood, FixedNoiseGaussianLikelihood)  # fixed noise
    assert not [n for n, _ in m.likelihood.named_parameters()]  # no noise hyperparameter
    assert torch.equal(m.train_inputs[0], cost_ts.X)
    assert get_lengthscale(m) == pytest.approx((start_lengthscale(cfg),) * cfg.d)
    assert m.mean_module.constant.item() == 0.0
    assert all(t.dtype == DTYPE for t in (cost_ts.X, cost_ts.y, cost_ts.yvar))


def test_log_output_modelled_on_log_scale(cfg, make_config):
    X = unit_points(4, cfg.d)
    y = cost_values(X)
    ts = ts_for(cfg, "cost", X, y)  # cost: log, absolute σ = 0.02
    assert torch.allclose(ts.y.squeeze(-1), y.log())
    assert torch.allclose(ts.yvar.squeeze(-1), (0.02 / y) ** 2)  # (σ / y_i)²

    def rel(c):
        c["outputs"][0]["noise"] = {"value": 0.02, "type": "relative"}

    rcfg = load_config(make_config(edit=rel))
    rts = ts_for(rcfg, "f", unit_points(3, 2), torch.tensor([1.0, 2.0, 3.0]))
    assert torch.allclose(rts.yvar, torch.full((3, 1), 0.02**2, dtype=DTYPE))  # σ_rel²


def test_raw_output_noise(cfg):
    X = unit_points(3, cfg.d)
    ts = ts_for(cfg, "quality", X, torch.tensor([39.0, 40.5, 42.5]))
    assert torch.equal(ts.y, ts.y_raw)
    assert torch.allclose(ts.yvar, torch.full((3, 1), 0.2**2, dtype=DTYPE))  # σ²


def test_gp_needs_a_measured_value(cfg):
    empty = ts_for(cfg, "cost", torch.empty(0, cfg.d, dtype=DTYPE), torch.empty(0, dtype=DTYPE))
    with pytest.raises(ValueError, match="at least one"):
        build_standard_gp(cfg, empty)


def test_single_point_gp_builds_and_fits(cfg):
    X = unit_points(1, cfg.d)
    fit = fit_standard_gp(cfg, ts_for(cfg, "cost", X, cost_values(X)), previous=None)
    assert fit.params.is_finite()
    assert torch.isfinite(fit.model.posterior(X).mean).all()


# ----------------------------------------------------------------- fitting


def test_fit_from_single_start_without_retries(cfg, cost_ts, monkeypatch):
    calls = []
    real = fitting.fit_gpytorch_mll

    def spy(mll, **kwargs):
        calls.append((type(mll).__name__, kwargs, get_lengthscale(mll.model), mll.model.mean_module.constant.item()))
        return real(mll, **kwargs)

    monkeypatch.setattr(fitting, "fit_gpytorch_mll", spy)
    fit = fit_standard_gp(cfg, cost_ts, previous=None)
    assert len(calls) == 1
    mll_type, kwargs, start_ls, start_mean = calls[0]
    assert mll_type == "ExactMarginalLogLikelihood" and kwargs == {"max_attempts": 1}
    assert start_ls == pytest.approx((start_lengthscale(cfg),) * cfg.d) and start_mean == 0.0
    assert fit.status == "fitted" and fit.warning is None
    # the model in use is rebuilt from the returned parameters
    assert get_lengthscale(fit.model) == pytest.approx(fit.params.lengthscale, rel=1e-12)
    assert all(v >= 0.025 for v in fit.params.lengthscale)


def test_j_refit_failure_reuses_previous_hyperparameters(cfg, cost_ts, monkeypatch, caplog):
    previous = StandardParams(lengthscale=(0.4, 0.5, 0.6), mean_constant=0.1)

    def fail(mll, **kwargs):
        raise ModelFittingError("forced")

    monkeypatch.setattr(fitting, "fit_gpytorch_mll", fail)
    with caplog.at_level("WARNING"):
        fit = fit_standard_gp(cfg, cost_ts, previous=previous)
    assert fit.status == "fallback" and fit.params == previous
    assert "previous trial's hyperparameters" in fit.warning and "forced" in caplog.text
    assert get_lengthscale(fit.model) == pytest.approx(previous.lengthscale, rel=1e-12)
    # the run continues: the model predicts on the new data
    post = fit.model.posterior(cost_ts.X)
    assert torch.isfinite(post.mean).all() and torch.isfinite(post.variance).all()


def test_j_first_fit_failure_uses_prior_peak_and_zero_mean(cfg, cost_ts, monkeypatch):
    def fail(mll, **kwargs):
        raise NotPSDError("forced")

    monkeypatch.setattr(fitting, "fit_gpytorch_mll", fail)
    fit = fit_standard_gp(cfg, cost_ts, previous=None)
    assert fit.status == "fallback"
    assert fit.params == StandardParams((start_lengthscale(cfg),) * cfg.d, 0.0)


def test_j_non_finite_fit_counts_as_failure(cfg, cost_ts, monkeypatch):
    def nan_fit(mll, **kwargs):
        with torch.no_grad():
            mll.model.mean_module.raw_constant.fill_(float("nan"))
        return mll

    monkeypatch.setattr(fitting, "fit_gpytorch_mll", nan_fit)
    previous = StandardParams((0.3, 0.3, 0.3), 0.0)
    fit = fit_standard_gp(cfg, cost_ts, previous=previous)
    assert fit.status == "fallback" and fit.params == previous and "NonFiniteFit" in fit.warning


# ----------------------------------------------------------------- stored parameters


def test_y_rebuild_from_stored_params_matches_and_does_not_refit(cfg, cost_ts, monkeypatch):
    fit = fit_standard_gp(cfg, cost_ts, previous=None)
    stored = json.loads(json.dumps(fit.params.to_dict()))  # what a JSON file would hold

    def no_fit(mll, **kwargs):
        raise AssertionError("rebuilding must not refit")

    monkeypatch.setattr(fitting, "fit_gpytorch_mll", no_fit)
    rebuilt = build_standard_gp(cfg, cost_ts, StandardParams.from_dict(stored))
    Xt = unit_points(20, cfg.d, seed=5, spread=0.5)
    a, b = fit.model.posterior(Xt), rebuilt.posterior(Xt)
    assert torch.equal(a.mean, b.mean) and torch.equal(a.variance, b.variance)


# ----------------------------------------------------------------- model set


def test_acquisition_model_indices_follow_model_order_not_config_order(make_config):
    def reorder(c):
        c["outputs"] = [c["outputs"][2], c["outputs"][1], c["outputs"][0]]  # h, s, f
        c["constraints"].append({"output": "g", "sense": "<=", "limit": 3.0, "kind": "soft"})
        c["outputs"].insert(0, {"name": "g", "unit": "u", "transform": "none", "noise": {"value": 0.1, "type": "absolute"}})

    cfg = load_config(make_config(edit=reorder))
    X = unit_points(4, cfg.d)
    models = {
        name: build_standard_gp(cfg, ts_for(cfg, name, X, torch.tensor([1.0, 2.0, 3.0, 4.0]) + i))
        for i, name in enumerate(["g", "s", "f"])
    }
    combined, index = ModelSet(cfg, standard=models).acquisition_model()
    assert set(index) == {"f", "s", "g"}
    for name, i in index.items():
        assert combined.models[i] is models[name]


def test_acquisition_model_without_soft_constraints_is_objective_gp(make_config):
    cfg = load_config(make_config(edit=lambda c: c["constraints"].pop(0)))
    X = unit_points(3, cfg.d)
    m = build_standard_gp(cfg, ts_for(cfg, "f", X, torch.tensor([1.0, 2.0, 3.0])))
    combined, index = ModelSet(cfg, standard={"f": m}).acquisition_model()
    assert combined is m and index == {"f": 0}
