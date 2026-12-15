"""Fit diagnostics: leave-one-out coverage, length scales and the hard GP's output scale."""

from __future__ import annotations

import math

import pytest
import torch

from bo_engine.config import load_config
from bo_engine.models import build_standard_gp, fit_hard_gp, fit_standard_gp, gp_diagnostics, loo_coverage
from bo_engine.models.diagnostics import lengthscale_report, loo_residuals
from bo_engine.space import DTYPE

from model_helpers import cost_values, load_values, ts_for, unit_points


@pytest.fixture
def cfg(example_config_path):
    return load_config(example_config_path)


def brute_force_loo(model):
    """Predict each training point from the others with the same hyperparameters (training space)."""
    X, y = model.train_inputs[0], model.train_targets
    noise = model.likelihood.noise
    resid, sd = [], []
    with torch.no_grad():
        for i in range(X.shape[0]):
            keep = torch.arange(X.shape[0]) != i
            Xo, yo = X[keep], y[keep]
            K = model.covar_module(Xo).to_dense() + torch.diag(noise[keep])
            ks = model.covar_module(X[i : i + 1], Xo).to_dense()
            m_o = model.mean_module(Xo)
            m_i = model.mean_module(X[i : i + 1])
            sol = torch.linalg.solve(K, (yo - m_o).unsqueeze(-1))
            mu = m_i + (ks @ sol).squeeze(-1)
            kss = model.covar_module(X[i : i + 1]).to_dense()
            var = kss - ks @ torch.linalg.solve(K, ks.T) + noise[i]
            resid.append((y[i] - mu).item())
            sd.append(var.sqrt().item())
    return torch.tensor(resid, dtype=DTYPE), torch.tensor(sd, dtype=DTYPE)


def test_closed_form_loo_matches_brute_force_standard_and_hard(cfg):
    X = unit_points(8, cfg.d, seed=2, spread=0.3)
    std = fit_standard_gp(cfg, ts_for(cfg, "cost", X, cost_values(X)), previous=None).model
    hard = fit_hard_gp(cfg, cfg.constraint("load"), ts_for(cfg, "load", X, load_values(X)), trial=8).model
    for model in (std, hard):
        r, s = loo_residuals(model)
        rb, sb = brute_force_loo(model)
        assert torch.allclose(r, rb, rtol=1e-6, atol=1e-8)
        assert torch.allclose(s, sb, rtol=1e-6, atol=1e-8)


def test_coverage_counts_points_inside_two_sigma(cfg):
    X = unit_points(10, cfg.d, seed=6, spread=0.3)
    y = cost_values(X)
    model = fit_standard_gp(cfg, ts_for(cfg, "cost", X, y), previous=None).model
    cov = loo_coverage(model)
    r, s = loo_residuals(model)
    assert cov["n"] == 10 and cov["inside"] == int((r.abs() <= 2 * s).sum())
    assert cov["coverage"] == cov["inside"] / 10
    # a gross outlier, with the hyperparameters held fixed, falls outside ±2σ
    y_bad = y.clone()
    y_bad[3] = y_bad[3] * 5
    fitted = fit_standard_gp(cfg, ts_for(cfg, "cost", X, y), previous=None).params
    bad = build_standard_gp(cfg, ts_for(cfg, "cost", X, y_bad), fitted)
    rb, sb = loo_residuals(bad)
    assert rb[3].abs() > 2 * sb[3]


def test_lengthscale_report_in_normalised_and_original_units(make_config):
    cfg = load_config(make_config())  # knob a: range 10, knob b: range 2
    X = unit_points(5, cfg.d)
    model = build_standard_gp(cfg, ts_for(cfg, "f", X, torch.tensor([1.0, 2.0, 3.0, 2.5, 1.5])))
    rep = lengthscale_report(cfg, model)
    ls = 0.2596  # starting value: the prior's peak
    assert rep["a"]["normalised"] == pytest.approx(ls, abs=1e-4)
    assert rep["a"]["original"] == pytest.approx(10 * rep["a"]["normalised"])
    assert rep["b"]["original"] == pytest.approx(2 * rep["b"]["normalised"])


def test_gp_diagnostics_kinds(cfg):
    X = unit_points(6, cfg.d, seed=1, spread=0.2)
    std = build_standard_gp(cfg, ts_for(cfg, "cost", X, cost_values(X)))
    fit = fit_hard_gp(cfg, cfg.constraint("load"), ts_for(cfg, "load", X, load_values(X)), trial=6)
    d_std, d_hard = gp_diagnostics(cfg, "cost", std), gp_diagnostics(cfg, "load", fit.model, fit.params)
    assert d_std["kind"] == "standard" and "mean_constant" in d_std
    assert set(d_std["lengthscale"]) == set(cfg.knob_names)
    assert d_hard["kind"] == "hard" and 0 <= d_hard["loo"]["coverage"] <= 1
    # hard GP: the output scale in scaled units, and the prior SD in real units
    assert "outputscale" not in d_hard
    assert d_hard["outputscale_scaled"] == pytest.approx(fit.params.outputscale, rel=1e-12)
    assert d_hard["prior_sd_real"] == pytest.approx(math.sqrt(fit.params.outputscale) * fit.params.y_std0, rel=1e-12)
    assert d_hard["prior_sd_real"] == pytest.approx(fit.params.prior_sd_real, rel=1e-12)
    with pytest.raises(ValueError, match="HardParams"):
        gp_diagnostics(cfg, "load", fit.model)  # the real-unit SD needs the frozen scaling
