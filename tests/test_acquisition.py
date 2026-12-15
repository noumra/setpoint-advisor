"""Incumbent, base acquisition, barrier and exploit score."""

from __future__ import annotations

import math

import pytest
import torch
from botorch.acquisition.analytic import LogConstrainedExpectedImprovement, LogExpectedImprovement

from bo_engine.acquisition import (
    ALL_MET,
    ALL_TRIALS,
    HARD_MET,
    ExploitScore,
    barrier_terms,
    best_trial,
    build_base_acquisition,
    incumbent,
    objective_means,
    soft_bounds,
)
from bo_engine.candidates import build_candidate_set
from bo_engine.config import load_config
from bo_engine.models import ModelSet
from bo_engine.safety import hard_margins, latent_real
from bo_engine.space import DTYPE

from model_helpers import cost_values, fitted_models, load_values, outputs_list, quality_values, unit_points


# ----------------------------------------------------------------- synthetic problems


def soft_values(X):
    return 12.0 - 8.0 * ((X - 0.5) ** 2).sum(-1)


def hard_values(X):
    return 40.0 + 15.0 * (X[..., 0] - 0.5) + 5.0 * (X[..., 1] - 0.5)


def g_values(X):
    return 2.0 + 2.0 * (X[..., 1] - 0.5)


@pytest.fixture
def cfg(example_config_path):
    return load_config(example_config_path)  # cost (log objective), quality soft >= 40, load hard <= 100


@pytest.fixture
def X(cfg):
    return unit_points(7, cfg.d, seed=3, spread=0.1)


@pytest.fixture
def values(X):
    return {"cost": cost_values(X), "quality": quality_values(X), "load": load_values(X)}


@pytest.fixture
def models(cfg, X, values):
    return fitted_models(cfg, X, values)


@pytest.fixture
def acq(cfg, X, values, models):
    inc = incumbent(cfg, models.standard["cost"], X, outputs_list(values))
    return ExploitScore(cfg, models, inc.best_f)


def probe_points(d, n=25, seed=9):
    return unit_points(n, d, seed=seed, spread=0.5).unsqueeze(1)  # (b, 1, d)


# ----------------------------------------------------------------- incumbent


def test_incumbent_tiers_follow_the_measured_constraints(cfg, X, values, models):
    obj = models.standard["cost"]
    means = objective_means(obj, X)
    outs = outputs_list(values)
    q_lim, l_lim = cfg.constraint("quality").limit, cfg.constraint("load").limit
    assert all(o["quality"] >= q_lim and o["load"] <= l_lim for o in outs)

    inc = incumbent(cfg, obj, X, outs)
    best = int(torch.argmin(means))  # minimise: lowest posterior mean
    assert (inc.basis, inc.trial_index, inc.best_f) == (ALL_MET, best, float(means[best]))

    # a missing reading counts as not met
    outs_missing = [dict(o) for o in outs]
    outs_missing[best]["quality"] = None
    inc2 = incumbent(cfg, obj, X, outs_missing)
    others = [i for i in range(7) if i != best]
    assert inc2.basis == ALL_MET and inc2.trial_index == min(others, key=lambda i: float(means[i]))

    # no trial meets the soft constraint: the trials meeting the hard constraints
    soft_missed = [dict(o, quality=q_lim - 1.0) for o in outs]
    assert incumbent(cfg, obj, X, soft_missed).basis == HARD_MET
    # none meets the hard constraint either (violated or not measured): all this run's trials
    hard_missed = [dict(o, load=101.0 if i % 2 else None) for i, o in enumerate(outs)]
    inc3 = incumbent(cfg, obj, X, hard_missed)
    assert (inc3.basis, inc3.trial_index) == (ALL_TRIALS, best)


def test_incumbent_is_a_posterior_mean_in_model_units(cfg, X, values, models):
    inc = incumbent(cfg, models.standard["cost"], X, outputs_list(values))
    measured = math.log(float(values["cost"][inc.trial_index]))  # log-transformed objective
    assert inc.best_f != measured and abs(inc.best_f - measured) < 0.05


def test_best_trial_follows_the_direction(make_config):
    outs = [{"f": 1.0, "s": 11.0, "h": 40.0}] * 3
    means = torch.tensor([1.0, 3.0, 2.0], dtype=DTYPE)
    lo = load_config(make_config())
    hi = load_config(make_config(edit=lambda c: c["objective"].update(direction="maximise")))
    assert best_trial(lo, means, outs) == (0, ALL_MET)
    assert best_trial(hi, means, outs) == (1, ALL_MET)
    assert best_trial(lo, torch.tensor([2.0, 1.0, 1.0]), outs) == (1, ALL_MET)  # ties: earlier trial


# ----------------------------------------------------------------- base acquisition


def test_base_acquisition_is_log_cei_with_indices_by_name(cfg, models, acq):
    base = acq.base
    _, index = models.acquisition_model()
    assert isinstance(base, LogConstrainedExpectedImprovement)
    assert base.objective_index == index["cost"]
    assert base.constraints == {index["quality"]: (cfg.constraint("quality").limit, None)}  # soft only; '>=' → (limit, None)
    assert base.maximize is False  # minimise


def test_soft_bounds_in_model_units(make_config):
    def edit(c):
        c["outputs"][1]["transform"] = "log"  # s: log-transformed soft constraint, s >= 10
        c["constraints"][0]["sense"] = "<="

    cfg = load_config(make_config(edit=edit))
    assert soft_bounds(cfg, cfg.constraint("s")) == (None, pytest.approx(math.log(10.0)))  # ln(limit)


def test_c_prime_no_soft_constraints_uses_log_ei_on_the_objective_gp(make_config):
    cfg = load_config(make_config(edit=lambda c: c["constraints"].pop(0)))  # hard h only
    X = unit_points(6, cfg.d, seed=1, spread=0.15)
    models = fitted_models(cfg, X, {"f": cost_values(X), "h": hard_values(X)})
    base = build_base_acquisition(cfg, models, best_f=0.5)
    assert type(base) is LogExpectedImprovement and base.model is models.standard["f"]
    acq = ExploitScore(cfg, models, 0.5)
    x = probe_points(cfg.d, n=1)
    comp = acq.components(x[0])
    assert comp["log_pof"] == {} and set(comp["barrier"]) == {"h"}
    with torch.no_grad():
        assert comp["log_ei"] == pytest.approx(float(base(x)), abs=1e-12)


def test_c_prime_no_soft_and_no_hard_constraints(make_config):
    cfg = load_config(make_config(edit=lambda c: c.update(constraints=[])))
    X = unit_points(6, cfg.d, seed=1, spread=0.15)
    models = fitted_models(cfg, X, {"f": cost_values(X)})
    acq = ExploitScore(cfg, models, 0.5)
    Xt = probe_points(cfg.d)
    with torch.no_grad():
        assert torch.equal(acq(Xt), LogExpectedImprovement(models.standard["f"], 0.5, maximize=False)(Xt))
    comp = acq.components(Xt[0])
    assert comp["log_pof"] == {} and comp["barrier"] == {} and comp["total"] == pytest.approx(comp["log_ei"])


def test_k_pof_uses_the_soft_constraint_gp_whatever_the_configured_order(make_config):
    def edit_a(c):
        c["outputs"].insert(2, {"name": "g", "unit": "u", "transform": "none", "noise": {"value": 0.1, "type": "absolute"}})
        c["constraints"].insert(1, {"output": "g", "sense": "<=", "limit": 3.0, "kind": "soft"})

    def edit_b(c):
        edit_a(c)
        c["outputs"].reverse()  # h, g, s, f
        c["constraints"].reverse()  # h, g, s

    cfg_a, cfg_b = load_config(make_config(edit=edit_a)), load_config(make_config(edit=edit_b))
    X = unit_points(8, 2, seed=2, spread=0.2)
    vals = {"f": cost_values(X), "s": soft_values(X), "g": g_values(X), "h": hard_values(X)}
    models_a = fitted_models(cfg_a, X, vals)
    models_b = ModelSet(cfg_b, standard=models_a.standard, hard=models_a.hard)  # the same GPs
    (_, idx_a), (_, idx_b) = models_a.acquisition_model(), models_b.acquisition_model()
    assert idx_a["s"] != idx_b["s"] and idx_a["g"] != idx_b["g"]  # the model order differs

    best_f = 0.6
    acq_a, acq_b = ExploitScore(cfg_a, models_a, best_f), ExploitScore(cfg_b, models_b, best_f)
    Xt = probe_points(2)
    with torch.no_grad():
        va, vb = acq_a.base(Xt), acq_b.base(Xt)
        # explicit: log EI on f plus log PoF on s ('>=' 10) and on g ('<=' 3), each from its own GP
        log_ei = LogExpectedImprovement(models_a.standard["f"], best_f, maximize=False)(Xt)
        ps, pg = models_a.standard["s"].posterior(Xt), models_a.standard["g"].posterior(Xt)
        lp_s = torch.special.log_ndtr((ps.mean.reshape(-1) - 10.0) / ps.variance.sqrt().reshape(-1))
        lp_g = torch.special.log_ndtr((3.0 - pg.mean.reshape(-1)) / pg.variance.sqrt().reshape(-1))
        # what a lookup by configured position would compute: each PoF on the other soft GP
        model_b, _ = models_b.acquisition_model()
        swapped = LogConstrainedExpectedImprovement(
            model_b, best_f, idx_b["f"], {idx_b["g"]: soft_bounds(cfg_b, cfg_b.constraint("s")), idx_b["s"]: soft_bounds(cfg_b, cfg_b.constraint("g"))}, maximize=False
        )(Xt)
    assert torch.allclose(va, vb, atol=1e-10)
    assert torch.allclose(vb, log_ei + lp_s + lp_g, atol=1e-8)
    assert not torch.allclose(vb, swapped, atol=1e-3)
    assert acq_a.components(Xt[0])["log_pof"] == pytest.approx(acq_b.components(Xt[0])["log_pof"], abs=1e-10)


# ----------------------------------------------------------------- barrier and score


def test_score_is_log_cei_plus_log_barrier_inside_the_safe_set(cfg, X, models, acq):
    s = cfg.settings
    hard = models.hard
    _, params = hard["load"]
    cands = build_candidate_set(cfg, hard, X, trial=8)
    Xs = cands.safe_X
    with torch.no_grad():
        m = hard_margins(cfg, hard, Xs)["load"].cautious
        inside = m / params.y_std0 > s.barrier_eps
        assert inside.sum() > 100
        barrier = barrier_terms(cfg, hard, Xs)["load"]
        score = acq(Xs.unsqueeze(1))
        spec_form = acq.base(Xs.unsqueeze(1)) + s.tau * torch.log(m)  # unscaled margin
    assert torch.allclose(barrier[inside], s.tau * torch.log(m[inside]) - s.tau * math.log(params.y_std0))
    # the scaled margin only shifts the score by a constant
    assert torch.allclose((score - spec_form)[inside], torch.full_like(score[inside], -s.tau * math.log(params.y_std0)))


def test_barrier_outside_the_safe_set_is_finite_and_linear(cfg, X, models):
    s = cfg.settings
    hard = models.hard
    _, params = hard["load"]
    cands = build_candidate_set(cfg, hard, X, trial=8)
    Xu = cands.X[~cands.safe]
    with torch.no_grad():
        mt = hard_margins(cfg, hard, Xu)["load"].cautious / params.y_std0
        b = barrier_terms(cfg, hard, Xu)["load"]
    assert (mt < 0).all() and torch.isfinite(b).all()
    assert torch.allclose(b, s.tau * math.log(s.barrier_eps) + s.barrier_K * (mt - s.barrier_eps))


def test_barrier_uses_the_same_sqrt_beta_as_the_safe_set(example_config_path, X, values):
    cfg = load_config(load_config(example_config_path).to_dict() | {"sqrt_beta": 3.0, "tau": 0.5})
    models = fitted_models(cfg, X, values)
    model, params = models.hard["load"]
    with torch.no_grad():
        mu, sigma = latent_real(model, params, X)
        b = barrier_terms(cfg, models.hard, X)["load"]
    m_beta = (100.0 - mu) - 3.0 * sigma  # the cautious margin with sqrt_beta = 3
    assert torch.allclose(b, 0.5 * torch.log(m_beta / params.y_std0))


def test_m_gradient_is_finite_outside_the_safe_set(cfg, X, models, acq):
    hard = models.hard
    _, params = hard["load"]
    far = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.95, 0.05, 0.5], [1.0, 0.0, 1.0]], dtype=DTYPE)
    # a point on the safe set's edge: bisect between a trial (safe) and a far corner (unsafe)
    lo, hi = X[0].clone(), torch.ones(cfg.d, dtype=DTYPE)
    with torch.no_grad():
        for _ in range(60):
            mid = (lo + hi) / 2
            if hard_margins(cfg, hard, mid.unsqueeze(0))["load"].cautious.item() >= 0:
                lo = mid
            else:
                hi = mid
    pts = torch.cat([far, lo.unsqueeze(0), X[:1]])  # far outside, on the edge, at a trial
    with torch.no_grad():
        m = hard_margins(cfg, hard, pts)["load"].cautious
    assert (m[:4] < 0).all() and abs(m[4].item()) < 1e-8

    Xg = pts.clone().unsqueeze(1).requires_grad_(True)
    score = acq(Xg)
    (grad,) = torch.autograd.grad(score.sum(), Xg)
    assert torch.isfinite(score).all() and torch.isfinite(grad).all()  # even far outside the safe set

    # outside the safe set the gradient points back into it
    Xm = far.clone().requires_grad_(True)
    (grad_m,) = torch.autograd.grad((hard_margins(cfg, hard, Xm)["load"].cautious / params.y_std0).sum(), Xm)
    assert ((grad.squeeze(1)[:4] * grad_m).sum(-1) > 0).all()


def test_barrier_gradient_finite_below_eps(cfg, X, models):
    """Directly at and below eps, where the clamped log is flat: no NaN from the unused branch."""
    hard = models.hard
    Xg = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=DTYPE, requires_grad=True)
    b = barrier_terms(cfg, hard, Xg)["load"]
    (grad,) = torch.autograd.grad(b.sum(), Xg)
    assert torch.isfinite(grad).all() and (grad.abs() > 0).any()


def test_c_no_hard_constraints_score_is_the_base_acquisition(make_config):
    cfg = load_config(make_config(edit=lambda c: c["constraints"].pop(1)))  # soft s only
    X = unit_points(6, cfg.d, seed=1, spread=0.15)
    models = fitted_models(cfg, X, {"f": cost_values(X), "s": soft_values(X)})
    acq = ExploitScore(cfg, models, 0.5)
    Xt = probe_points(cfg.d)
    with torch.no_grad():
        out = acq(Xt)
        assert out.shape == (Xt.shape[0],)
        assert torch.equal(out, acq.base(Xt))  # no barrier: plain constrained BO
    assert isinstance(acq.base, LogConstrainedExpectedImprovement)
    assert acq.components(Xt[0])["barrier"] == {}


# ----------------------------------------------------------------- score components


def test_components_add_up_to_the_score_and_to_log_cei(cfg, acq):
    for x in probe_points(cfg.d, n=5)[:, 0]:
        comp = acq.components(x)
        assert set(comp["log_pof"]) == {"quality"} and set(comp["barrier"]) == {"load"}
        with torch.no_grad():
            log_cei = float(acq.base(x.reshape(1, 1, -1)))
        assert comp["log_ei"] + comp["log_pof"]["quality"] == pytest.approx(log_cei, abs=1e-10)
        parts = comp["log_ei"] + comp["log_pof"]["quality"] + comp["barrier"]["load"]
        assert comp["total"] == pytest.approx(parts, abs=1e-10)


def test_forward_shape(cfg, acq):
    with torch.no_grad():
        assert acq(probe_points(cfg.d, n=7)).shape == (7,)
        assert acq(probe_points(cfg.d, n=1)).shape == (1,)
