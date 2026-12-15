"""Safety: margins, safe set, final check, empty safe set."""

from __future__ import annotations

import math

import pytest
import torch

from bo_engine.candidates import build_candidate_set
from bo_engine.config import load_config
from bo_engine.models import fit_hard_gp, hard_posterior
from bo_engine.safety import (
    FINAL_CHECK_FALLBACK,
    SAFE_SET_EMPTY,
    Margins,
    choose_final,
    final_check,
    hard_margins,
    latent_real,
    safe_mask,
    safe_set_empty_choice,
)
from bo_engine.space import DTYPE, from_unit, in_box, to_unit

from model_helpers import hard_gp, load_values, ts_for, unit_points


@pytest.fixture
def cfg(example_config_path):
    return load_config(example_config_path)  # hard: load <= 100 (δ = 0.5); soft: quality >= 40


@pytest.fixture
def hard(cfg):
    """The load GP after a 7-trial initial phase around u0, all readings well below the limit."""
    X = unit_points(7, cfg.d, seed=3, spread=0.1)
    fit = fit_hard_gp(cfg, cfg.constraint("load"), ts_for(cfg, "load", X, load_values(X)), trial=7)
    return {"load": (fit.model, fit.params)}


@pytest.fixture
def trial_X(cfg):
    return unit_points(7, cfg.d, seed=3, spread=0.1)


def two_hard(c):
    """Base synthetic config with ``s >= 10`` switched to a hard constraint (h <= 50 stays hard)."""
    c["constraints"][0]["kind"] = "hard"


def independent_cautious(cfg, hard, X):
    """m^β for 'load <= 100' recomputed from the hard GP's latent posterior."""
    model, params = hard["load"]
    with torch.no_grad():
        mu, sigma = hard_posterior(model, params, X.unsqueeze(-2))
    return 100.0 - (mu.squeeze(-1) + 2.0 * sigma.squeeze(-1))


# ----------------------------------------------------------------- margins


def test_margins_for_both_senses(make_config):
    cfg = load_config(make_config(edit=two_hard))
    X = unit_points(5, cfg.d, seed=1, spread=0.2)
    hard = {
        "h": hard_gp(cfg, "h", X, [40.0, 42.0, 41.0, 39.0, 43.0], ls=0.3, os=4.0, y_mean0=41.0, y_std0=1.5),
        "s": hard_gp(cfg, "s", X, [12.0, 12.5, 11.5, 12.8, 12.2], ls=0.3, os=4.0, y_mean0=12.0, y_std0=0.6),
    }
    Xt = unit_points(30, cfg.d, seed=2, spread=0.5)
    with torch.no_grad():
        m = hard_margins(cfg, hard, Xt)
        mu_h, sd_h = hard_posterior(*hard["h"], Xt.unsqueeze(-2))
        mu_s, sd_s = hard_posterior(*hard["s"], Xt.unsqueeze(-2))
    mu_h, sd_h, mu_s, sd_s = (t.squeeze(-1) for t in (mu_h, sd_h, mu_s, sd_s))
    # '<=': m^β = limit − (μ + sqrt_beta σ), m^0 = limit − μ
    assert torch.allclose(m["h"].cautious, 50.0 - (mu_h + 2.0 * sd_h))
    assert torch.allclose(m["h"].mean, 50.0 - mu_h)
    # '>=': m^β = (μ − sqrt_beta σ) − limit, m^0 = μ − limit
    assert torch.allclose(m["s"].cautious, (mu_s - 2.0 * sd_s) - 10.0)
    assert torch.allclose(m["s"].mean, mu_s - 10.0)
    assert m["h"].cautious.shape == (30,) and m["h"].cautious.dtype == DTYPE


def test_margins_use_latent_posterior_in_real_units(cfg, hard, trial_X):
    model, params = hard["load"]
    with torch.no_grad():
        mu, sigma = latent_real(model, params, trial_X)
        latent = model.posterior(trial_X.unsqueeze(-2), observation_noise=False)
        noisy = model.posterior(trial_X.unsqueeze(-2), observation_noise=True)
    # scaling undone: μ = y_mean0 + y_std0 μ_z, σ = y_std0 σ_z
    assert torch.allclose(mu, params.y_mean0 + params.y_std0 * latent.mean.reshape(-1))
    assert torch.allclose(sigma, params.y_std0 * latent.variance.sqrt().reshape(-1))
    # the measurement noise is not part of the safety margin
    assert (sigma < params.y_std0 * noisy.variance.sqrt().reshape(-1)).all()


def test_sqrt_beta_comes_from_the_configuration(example_config_path, trial_X):
    for beta in (2.0, 3.0):
        cfg = load_config(load_config(example_config_path).to_dict() | {"sqrt_beta": beta})
        fit = fit_hard_gp(cfg, cfg.constraint("load"), ts_for(cfg, "load", trial_X, load_values(trial_X)), trial=7)
        with torch.no_grad():
            m = hard_margins(cfg, {"load": (fit.model, fit.params)}, trial_X)["load"]
            _, sigma = latent_real(fit.model, fit.params, trial_X)
        assert torch.allclose(m.cautious, m.mean - beta * sigma)


def test_safe_only_if_every_hard_constraint_passes():
    a = Margins(cautious=torch.tensor([1.0, -1.0, 1.0, math.nan, 0.0]), mean=torch.zeros(5))
    b = Margins(cautious=torch.tensor([1.0, 1.0, -0.1, 1.0, 0.0]), mean=torch.zeros(5))
    assert safe_mask({"a": a, "b": b}, (5,)).tolist() == [True, False, False, False, True]  # ≥ 0; NaN unsafe
    assert safe_mask({}, (3,)).tolist() == [True, True, True]  # 0 hard constraints


def test_no_hard_constraints_every_point_safe(make_config):
    cfg = load_config(make_config(edit=lambda c: c["constraints"].pop(1)))  # drop the hard constraint
    assert cfg.hard_constraints == ()
    assert hard_margins(cfg, {}, unit_points(4, cfg.d)) == {}
    chk = final_check(cfg, {}, torch.tensor([0.0, 1.0], dtype=DTYPE))
    assert chk.passed and chk.cautious == {} and chk.setting == {"a": 0.0, "b": 1.0}


# ----------------------------------------------------------------- final check


def test_b_final_check_rejects_unsafe_optimiser_output(cfg, hard, trial_X):
    cands = build_candidate_set(cfg, hard, trial_X, trial=8)
    scores = -((cands.safe_X - 0.75) ** 2).sum(-1)  # any exploit-like ranking
    unsafe = torch.tensor([1.0, 1.0, 1.0], dtype=DTYPE)  # far from all trials
    assert independent_cautious(cfg, hard, unsafe.unsqueeze(0)).item() < 0

    chk = final_check(cfg, hard, unsafe)
    assert not chk.passed and chk.cautious["load"] < 0 and "load" in chk.problems[0]

    choice = choose_final(cfg, hard, unsafe, cands.safe_X, scores)
    best = cands.safe_X[int(torch.argmax(scores))]
    assert choice.flags == (FINAL_CHECK_FALLBACK,)
    assert choice.rejected.problems == chk.problems and not choice.rejected.passed
    assert choice.setting == pytest.approx(from_unit(cfg, best.tolist()), abs=1e-12)
    assert choice.cautious["load"] >= 0 and choice.warnings
    # independently of the engine's own check, the proposed setting is safe
    x = torch.tensor([to_unit(cfg, choice.setting)], dtype=DTYPE)
    assert independent_cautious(cfg, hard, x).item() >= 0


def test_safe_optimiser_output_is_kept(cfg, hard, trial_X):
    cands = build_candidate_set(cfg, hard, trial_X, trial=8)
    x = trial_X[0]
    choice = choose_final(cfg, hard, x, cands.safe_X, torch.zeros(cands.n_safe))
    assert choice.flags == () and choice.rejected is None and choice.warnings == ()
    assert choice.setting == pytest.approx(from_unit(cfg, x.tolist()), abs=1e-15)
    assert choice.mean["load"] > choice.cautious["load"] >= 0  # both margins logged


@pytest.mark.parametrize(
    "x, problem",
    [
        ([0.5, 1.0 + 1e-9, 0.5], "outside the search box: x2"),
        ([-1e-12, 0.5, 0.5], "outside the search box: x1"),
        ([0.5, math.nan, 0.5], "not a finite point"),
        ([0.5, 0.5], "not a finite point with 3 coordinates"),
    ],
)
def test_b_final_check_rejects_points_outside_the_box(cfg, hard, trial_X, x, problem):
    cands = build_candidate_set(cfg, hard, trial_X, trial=8)
    choice = choose_final(cfg, hard, torch.tensor(x, dtype=DTYPE), cands.safe_X, torch.zeros(cands.n_safe))
    assert choice.flags == (FINAL_CHECK_FALLBACK,)
    assert choice.rejected.problems[0].startswith(problem)
    assert in_box(choice.setting, cfg.search_box)


def test_optimiser_raised_uses_best_safe_candidate(cfg, hard, trial_X):
    cands = build_candidate_set(cfg, hard, trial_X, trial=8)
    scores = torch.arange(cands.n_safe, dtype=DTYPE)  # the last safe candidate scores highest
    choice = choose_final(cfg, hard, None, cands.safe_X, scores)  # optimize_acqf raised
    assert choice.flags == (FINAL_CHECK_FALLBACK,) and choice.rejected is None
    assert choice.setting == pytest.approx(from_unit(cfg, cands.safe_X[-1].tolist()), abs=1e-12)
    assert choice.warnings == ("Final safety check: the optimiser raised; using the best safe candidate instead.",)


def test_fallback_candidate_is_rechecked(cfg, hard, trial_X):
    unsafe = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], dtype=DTYPE)
    pool = torch.cat([unsafe, trial_X[:1]])  # as if round-off had let two unsafe points through
    choice = choose_final(cfg, hard, None, pool, torch.tensor([3.0, 2.0, 1.0], dtype=DTYPE))
    assert choice.flags == (FINAL_CHECK_FALLBACK,)
    assert choice.setting == pytest.approx(from_unit(cfg, trial_X[0].tolist()), abs=1e-12)
    # no candidate passes the re-check: the safe set is treated as empty
    none = choose_final(cfg, hard, None, unsafe, torch.zeros(2, dtype=DTYPE))
    assert none.flags == (SAFE_SET_EMPTY,) and none.setting == cfg.u0


# ----------------------------------------------------------------- empty safe set


def test_empty_safe_set_proposes_u0(cfg):
    X = unit_points(7, cfg.d, seed=3, spread=0.1)
    over = load_values(X, level=106.0, slope=5.0)  # every reading violates load <= 100
    fit = fit_hard_gp(cfg, cfg.constraint("load"), ts_for(cfg, "load", X, over), trial=7)
    hard = {"load": (fit.model, fit.params)}
    cands = build_candidate_set(cfg, hard, X, trial=8)
    assert cands.empty and cands.n_safe == 0
    assert cands.X.shape[0] == cfg.settings.raw_samples + 7  # no trial is safe: no perturbations

    choice = safe_set_empty_choice(cfg, hard)
    assert choice.setting == cfg.u0 and choice.flags == (SAFE_SET_EMPTY,)
    assert choice.x_unit.tolist() == pytest.approx(to_unit(cfg, cfg.u0))
    assert choice.cautious["load"] < 0  # u0 is exempt from the final check but its margins are logged
    assert choice.warnings == ("Empty safe set: no candidate passed the safety filter; proposing u0.",)


# ----------------------------------------------------------------- every proposal in the search box


def test_g_every_proposal_lies_inside_the_search_box(make_config):
    cfg = load_config(make_config())  # a ∈ [0, 10], b ∈ [−1, 1]; hard h <= 50
    X = unit_points(5, cfg.d, seed=1, spread=0.15)
    hard = {"h": hard_gp(cfg, "h", X, [30.0, 31.0, 29.0, 32.0, 30.5], ls=0.3, os=9.0, y_mean0=30.5, y_std0=2.0)}
    cands = build_candidate_set(cfg, hard, X, trial=6)
    assert ((cands.X >= 0) & (cands.X <= 1)).all()  # every candidate in the unit box
    scores = torch.randn(cands.n_safe, generator=torch.Generator().manual_seed(0), dtype=DTYPE)

    g = torch.Generator().manual_seed(1)
    raw = -0.5 + 2.0 * torch.rand(300, cfg.d, generator=g, dtype=DTYPE)  # many outside the unit box
    raw = torch.cat([raw, cands.X[:50], torch.tensor([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0]], dtype=DTYPE)])
    flags = []
    for x in raw:
        choice = choose_final(cfg, hard, x, cands.safe_X, scores)
        flags.append(choice.flags)
        assert in_box(choice.setting, cfg.search_box)
        assert all(0.0 <= u <= 1.0 for u in choice.x_unit.tolist())
        if choice.flags != (SAFE_SET_EMPTY,):
            # every BO proposal has m^β ≥ 0
            assert choice.cautious["h"] >= 0
        if choice.flags == ():
            assert choice.setting == pytest.approx(from_unit(cfg, x.tolist()), abs=1e-12)
    assert set(flags) == {(), (FINAL_CHECK_FALLBACK,)}  # both paths exercised
    assert in_box(safe_set_empty_choice(cfg, hard).setting, cfg.search_box)  # the u0 fallback too
