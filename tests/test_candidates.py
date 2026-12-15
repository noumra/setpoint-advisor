"""Candidate set, safety filter and start points."""

from __future__ import annotations

import math

import pytest
import torch
from scipy.stats import qmc

from bo_engine.candidates import (
    PERTURB_LARGE,
    PERTURB_SMALL,
    SOBOL,
    TRIAL,
    build_candidate_set,
    perturbations,
    sobol_points,
    start_points,
)
from bo_engine.config import load_config
from bo_engine.models import fit_hard_gp, hard_posterior
from bo_engine.rng import numpy_generator
from bo_engine.safety import FINAL_CHECK_FALLBACK, choose_final, hard_margins, safe_mask
from bo_engine.space import DTYPE, to_unit

from model_helpers import hard_gp, load_values, ts_for, unit_points


@pytest.fixture
def cfg(example_config_path):
    return load_config(example_config_path)  # 3 knobs; hard: load <= 100


@pytest.fixture
def trial_X(cfg):
    return unit_points(7, cfg.d, seed=3, spread=0.1)


@pytest.fixture
def hard(cfg, trial_X):
    fit = fit_hard_gp(cfg, cfg.constraint("load"), ts_for(cfg, "load", trial_X, load_values(trial_X)), trial=7)
    return {"load": (fit.model, fit.params)}


def count(cands, source, *, safe_only=False):
    return sum(1 for s, ok in zip(cands.source, cands.safe.tolist()) if s == source and (ok or not safe_only))


# ----------------------------------------------------------------- composition


def test_candidate_set_composition(cfg, hard, trial_X):
    cands = build_candidate_set(cfg, hard, trial_X, trial=8)
    s = cfg.settings
    with torch.no_grad():
        n_safe_trials = int(safe_mask(hard_margins(cfg, hard, trial_X), (7,)).sum())
    assert n_safe_trials == 7
    assert count(cands, SOBOL) == s.raw_samples == 512
    assert count(cands, TRIAL) == 7
    assert count(cands, PERTURB_SMALL) == n_safe_trials * s.n_perturb_small
    assert count(cands, PERTURB_LARGE) == n_safe_trials * s.n_perturb_large
    assert cands.X.shape == (512 + 7 + 7 * 16, cfg.d) and cands.X.dtype == DTYPE
    assert torch.equal(cands.X[512:519], trial_X)  # this run's trial settings, as they are
    assert ((cands.X >= 0) & (cands.X <= 1)).all()


def test_sobol_points_are_scrambled_and_seeded(cfg, make_config):
    a, b = sobol_points(cfg, 8), sobol_points(cfg, 8)
    assert torch.equal(a, b) and a.shape == (512, cfg.d) and a.dtype == DTYPE
    assert not torch.equal(a, sobol_points(cfg, 9))  # a new draw for every trial
    ref = qmc.Sobol(cfg.d, scramble=True, rng=numpy_generator(cfg.seed, 8, "sobol")).random(512)
    assert torch.equal(a, torch.as_tensor(ref, dtype=DTYPE))
    assert ((a >= 0) & (a < 1)).all()
    other = load_config(make_config(raw_samples=64, seed=1))
    assert sobol_points(other, 8).shape == (64, 2)


def test_perturbations_have_configured_spread_and_stay_in_the_unit_box(make_config):
    cfg = load_config(make_config(n_perturb_small=4000, n_perturb_large=4000))
    base = torch.tensor([[0.5, 0.5], [0.0, 1.0]], dtype=DTYPE)
    small, large = perturbations(cfg, 6, base)
    assert small.shape == (2, 4000, 2) and large.shape == (2, 4000, 2)
    # standard deviations perturb_small = 0.02 and perturb_large = 0.08, in normalised units
    assert (small[0] - 0.5).std().item() == pytest.approx(0.02, rel=0.05)
    assert (large[0] - 0.5).std().item() == pytest.approx(0.08, rel=0.05)
    # clipped to the unit box around a corner trial
    for p in (small[1], large[1]):
        assert ((p >= 0) & (p <= 1)).all()
        assert (p[:, 0] == 0).any() and (p[:, 1] == 1).any()
    s2, l2 = perturbations(cfg, 6, base)
    assert torch.equal(small, s2) and torch.equal(large, l2)  # seeded


def test_only_trials_passing_the_filter_get_perturbations(cfg):
    X = torch.cat([unit_points(4, cfg.d, seed=3, spread=0.1), torch.tensor([[0.95, 0.05, 0.95]], dtype=DTYPE)])
    y = torch.cat([load_values(X[:4]), torch.tensor([104.0], dtype=DTYPE)])  # the last trial violated the limit
    fit = fit_hard_gp(cfg, cfg.constraint("load"), ts_for(cfg, "load", X, y), trial=5)
    cands = build_candidate_set(cfg, {"load": (fit.model, fit.params)}, X, trial=6)
    assert count(cands, TRIAL) == 5  # every trial is a candidate
    assert cands.safe[512:517].tolist() == [True, True, True, True, False]
    assert count(cands, PERTURB_SMALL) == 4 * 8 and count(cands, PERTURB_LARGE) == 4 * 8
    nearest_trial = (cands.X[517:].unsqueeze(1) - X).norm(dim=-1).argmin(-1)
    assert (nearest_trial < 4).all()  # none around the violating trial


def test_filter_is_computed_directly_from_the_margins(cfg, hard, trial_X):
    cands = build_candidate_set(cfg, hard, trial_X, trial=8)
    model, params = hard["load"]
    with torch.no_grad():
        mu, sd = hard_posterior(model, params, cands.X.unsqueeze(-2))
    cautious = 100.0 - (mu.squeeze(-1) + 2.0 * sd.squeeze(-1))  # the cautious margin, recomputed
    assert torch.allclose(cands.margins["load"].cautious, cautious, rtol=1e-9, atol=1e-9)
    assert torch.equal(cands.safe, cands.margins["load"].cautious >= 0)
    assert 0 < cands.n_safe < cands.X.shape[0] and not cands.empty
    assert torch.equal(cands.safe_X, cands.X[cands.safe_index])


def test_no_hard_constraints_every_candidate_passes(make_config):
    cfg = load_config(make_config(edit=lambda c: c["constraints"].pop(1)))
    T = unit_points(3, cfg.d)
    cands = build_candidate_set(cfg, {}, T, trial=4)
    assert cands.safe.all() and cands.margins == {}
    assert cands.X.shape[0] == 512 + 3 + 3 * 16  # every trial counts as safe: perturbations around all


def test_candidate_set_is_reproducible(cfg, hard, trial_X):
    a = build_candidate_set(cfg, hard, trial_X, trial=8)
    torch.rand(100)  # unrelated draws from the global generator change nothing
    b = build_candidate_set(cfg, hard, trial_X, trial=8)
    assert torch.equal(a.X, b.X) and torch.equal(a.safe, b.safe) and a.source == b.source
    c = build_candidate_set(cfg, hard, trial_X, trial=9)
    assert not torch.equal(a.X, c.X)


# ----------------------------------------------------------------- tiny safe set


def test_d_tiny_safe_set_is_found_through_the_trial_candidates(cfg):
    # one safe trial with a short length scale; the other trial violated the limit
    X = torch.tensor([[0.3, 0.6, 0.45], [0.8, 0.2, 0.7]], dtype=DTYPE)
    hard = {"load": hard_gp(cfg, "load", X, [60.0, 104.0], ls=0.08, os=16.0, y_mean0=60.0, y_std0=10.0)}
    cands = build_candidate_set(cfg, hard, X, trial=8)
    assert count(cands, SOBOL, safe_only=True) == 0  # no safe Sobol point ...
    assert not cands.empty  # ... yet the safe set is not empty
    assert count(cands, TRIAL, safe_only=True) == 1
    assert count(cands, PERTURB_SMALL, safe_only=True) >= 1
    assert (cands.safe_X - X[0]).norm(dim=-1).max() < 0.05  # all of them in the small region around the trial

    # an optimiser result outside it still ends in a safe proposal
    scores = -((cands.safe_X - 0.5) ** 2).sum(-1)
    choice = choose_final(cfg, hard, torch.tensor([0.5, 0.5, 0.5], dtype=DTYPE), cands.safe_X, scores)
    assert choice.flags == (FINAL_CHECK_FALLBACK,) and choice.cautious["load"] >= 0
    x = torch.tensor([to_unit(cfg, choice.setting)], dtype=DTYPE)
    with torch.no_grad():
        mu, sd = hard_posterior(*hard["load"], x.unsqueeze(-2))
    assert 100.0 - (mu + 2.0 * sd).item() >= 0


# ----------------------------------------------------------------- start points


def test_start_points_are_the_top_safe_candidates_by_score():
    X = torch.tensor([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3], [0.4, 0.4], [0.5, 0.5]], dtype=DTYPE)
    scores = torch.tensor([1.0, 5.0, math.nan, 3.0, 5.0], dtype=DTYPE)
    sp = start_points(X, scores, 3)
    assert sp.shape == (3, 1, 2)
    assert sp[:, 0].tolist() == [[0.2, 0.2], [0.5, 0.5], [0.4, 0.4]]  # ties keep order; NaN never first
    assert start_points(X[:2], scores[:2], 10).shape == (2, 1, 2)  # fewer if fewer are safe
    with pytest.raises(ValueError):
        start_points(X, scores[:3], 2)
