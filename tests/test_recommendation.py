"""Recommendation and incumbent."""

from __future__ import annotations

import math

import pytest
import torch
from scipy.stats import norm

from bo_engine.acquisition import ALL_MET, ExploitScore, incumbent, objective_means
from bo_engine.config import load_config
from bo_engine.models import ModelSet
from bo_engine.proposal import propose
from bo_engine.recommendation import (
    NO_SAFE_TRIAL,
    NOT_YET,
    SOFT_CONSTRAINT_MISSED,
    predict_outputs,
    probability_of_feasibility,
    recommend,
)
from bo_engine.safety import latent_real
from bo_engine.space import DTYPE, to_unit
from bo_engine.trials import SAFE_SET_EMPTY

from model_helpers import models_from_records, records_for, toy_outputs, unit_points


@pytest.fixture
def cfg(example_config_path):
    return load_config(example_config_path)  # cost (log) minimise; quality >= 40 soft; load <= 100 hard


@pytest.fixture
def X(cfg):
    return unit_points(7, cfg.d, seed=3, spread=0.1)


def unit(cfg, records):
    return torch.tensor([to_unit(cfg, r.setting) for r in records], dtype=DTYPE)


# ----------------------------------------------------------------- tiers and flags


def test_recommendation_is_the_best_posterior_mean_among_trials_meeting_everything(cfg, X):
    records = records_for(cfg, X, toy_outputs(X))
    models = models_from_records(cfg, records)
    rec = recommend(cfg, models, records)
    means = objective_means(models.standard["cost"], unit(cfg, records))
    best = int(torch.argmin(means))
    assert rec["flag"] is None and rec["trial"] == records[best].trial
    assert rec["incumbent_value"] == pytest.approx(float(means[best]))
    assert rec["setting"] == records[best].setting and rec["measured"] == records[best].outputs
    assert "comparison" not in rec


def test_soft_constraint_missed_with_comparison_trial(cfg, X):
    q_lim = cfg.constraint("quality").limit
    outs = toy_outputs(X)
    for i, o in enumerate(outs):
        o["quality"] = q_lim - 1.0  # every trial misses the soft constraint ...
    outs[5]["quality"], outs[5]["load"] = q_lim + 1.0, 101.0  # ... except trial 6, which misses the hard one
    records = records_for(cfg, X, outs)
    rec = recommend(cfg, models_from_records(cfg, records), records)
    assert rec["flag"] == SOFT_CONSTRAINT_MISSED and rec["trial"] != 6
    assert rec["comparison"]["trial"] == 6 and rec["comparison"]["measured"]["load"] == 101.0
    # no trial met every soft constraint: the comparison is "none"
    outs[5]["quality"] = q_lim - 1.0
    records = records_for(cfg, X, outs)
    assert recommend(cfg, models_from_records(cfg, records), records)["comparison"] == "none"


def test_t_no_trial_meets_the_hard_constraints_and_the_run_continues(cfg, X):
    outs = toy_outputs(X)
    for i, o in enumerate(outs):
        o["load"] = 100.4 + 0.1 * i if i % 3 else None  # violated or not measured on every trial
    records = records_for(cfg, X, outs)
    models = models_from_records(cfg, records)
    assert recommend(cfg, models, records) == {"trial": None, "flag": NO_SAFE_TRIAL}
    # the incumbent falls back to all trials, and the next proposal is still made
    inc = incumbent(cfg, models.standard["cost"], unit(cfg, records), [r.outputs for r in records])
    assert inc.basis == "all_trials"
    p = propose(cfg, models, records, trial=8)
    assert p.mode == SAFE_SET_EMPTY and p.setting == cfg.u0


def test_no_recommendation_before_the_objective_gp_exists(cfg, X):
    records = records_for(cfg, X[:2], [{"cost": None, "quality": 42.0, "load": 70.0}] * 2)
    assert recommend(cfg, ModelSet(cfg), records) == {"trial": None, "flag": NOT_YET}


# ----------------------------------------------------------------- missing objective


def test_trial_without_objective_reading_is_never_incumbent_or_recommendation(cfg, X):
    outs = toy_outputs(X)
    records = records_for(cfg, X, outs)
    models = models_from_records(cfg, records)
    # a further trial where the objective GP predicts better than at any trial, but cost wasn't read
    grid = unit_points(400, cfg.d, seed=11, spread=0.25, center=0.6)
    gm = objective_means(models.standard["cost"], grid)
    x_best = grid[int(torch.argmin(gm))]
    extra = records_for(cfg, x_best.unsqueeze(0), [{"cost": None, "quality": 42.0, "load": 75.0}], first=8)
    records = records + extra
    models = models_from_records(cfg, records)  # cost GP still trained on trials 1–7 only
    means = objective_means(models.standard["cost"], unit(cfg, records))
    assert int(torch.argmin(means)) == 7  # trial 8 has the best predicted mean ...

    inc = incumbent(cfg, models.standard["cost"], unit(cfg, records), [r.outputs for r in records])
    rec = recommend(cfg, models, records)
    assert inc.trial_index != 7 and inc.basis == ALL_MET  # ... yet it is never the incumbent
    assert rec["trial"] != 8 and rec["flag"] is None  # ... nor the recommendation
    assert rec["trial"] == records[int(torch.argmin(means[:7]))].trial


# ----------------------------------------------------------------- report contents


def test_predictions_in_real_units_with_two_sigma_bands(cfg, X):
    records = records_for(cfg, X, toy_outputs(X))
    models = models_from_records(cfg, records)
    x = unit(cfg, records)[0]
    pred = predict_outputs(cfg, models, x)
    rec = recommend(cfg, models, records)
    assert rec["predicted_label"] == "Predicted true value ±2σ, excluding measurement noise."
    assert set(rec["predicted_true_value"]) == set(cfg.output_names)
    with torch.no_grad():
        post = models.standard["cost"].posterior(x.reshape(1, 1, -1))
        mu, sd = float(post.mean), float(post.variance.sqrt())
        mu_l, sd_l = (float(t) for t in latent_real(*models.hard["load"], x.unsqueeze(0)))
    # log-transformed objective: median exp(μ), asymmetric band exp(μ ± 2σ)
    assert pred["cost"] == pytest.approx({"median": math.exp(mu), "lower": math.exp(mu - 2 * sd), "upper": math.exp(mu + 2 * sd)})
    assert pred["cost"]["upper"] - pred["cost"]["median"] > pred["cost"]["median"] - pred["cost"]["lower"]
    # raw scale: mean ± 2σ; the hard GP with its frozen scaling undone
    assert pred["load"] == pytest.approx({"mean": mu_l, "lower": mu_l - 2 * sd_l, "upper": mu_l + 2 * sd_l})
    assert set(pred["quality"]) == {"mean", "lower", "upper"}


def test_pof_matches_the_acquisition(cfg, X):
    outs = toy_outputs(X)
    for o in outs:
        o["quality"] -= 9 * cfg.delta("quality")  # readings around the soft limit, so PoF is neither 0 nor 1
    records = records_for(cfg, X, outs)
    models = models_from_records(cfg, records)
    x = torch.tensor([0.0, 1.0, 0.0], dtype=DTYPE)  # far from the trials: the GP is uncertain there
    pof = probability_of_feasibility(cfg, models, x)
    assert 0.01 < pof["quality"] < 0.99
    with torch.no_grad():
        post = models.standard["quality"].posterior(x.reshape(1, 1, -1))
    assert pof["quality"] == pytest.approx(norm.cdf((float(post.mean) - cfg.constraint("quality").limit) / float(post.variance.sqrt())))
    comp = ExploitScore(cfg, models, best_f=0.5).components(x)  # the PoF of the base acquisition
    assert math.log(pof["quality"]) == pytest.approx(comp["log_pof"]["quality"], abs=1e-9)
