"""Hard-constraint (safety) GPs: set-up, multi-start fit, freezing and event-triggered refit."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch
from botorch.exceptions.errors import ModelFittingError
from gpytorch.kernels import ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood

from bo_engine.config import load_config
from bo_engine.models import (
    HardParams,
    build_hard_gp,
    caution_check,
    fit_hard_gp,
    hard_posterior,
    is_clear_miss,
    refit_with_guard,
    update_after_bo_trial,
)
from bo_engine.models import fitting
from bo_engine.models.fitting import HardFit, scaling_constants, start_lengthscales
from bo_engine.models.gp import get_lengthscale, start_lengthscale
from bo_engine.rng import torch_generator
from bo_engine.safety import hard_margins, safe_mask
from bo_engine.space import DTYPE

from model_helpers import load_values, ts_for, unit_points


@pytest.fixture
def cfg(example_config_path):
    return load_config(example_config_path)  # hard constraint: load <= 100, δ = 0.5


@pytest.fixture
def con(cfg):
    return cfg.constraint("load")


@pytest.fixture
def initial(cfg):
    """Seven readings around u0, all well below the limit (like an initial phase)."""
    X = unit_points(7, cfg.d, seed=3, spread=0.1)
    return ts_for(cfg, "load", X, load_values(X))


def no_fit(mll, **kwargs):
    raise AssertionError("fit_gpytorch_mll must not be called here")


# ----------------------------------------------------------------- set-up


def test_structure_and_fixed_mean_at_limit(cfg, con, initial):
    fit = fit_hard_gp(cfg, con, initial, trial=7)
    assert fit.success
    m, p = fit.model, fit.params
    assert isinstance(m.covar_module, ScaleKernel)
    priors = [name for name, *_ in m.covar_module.named_priors()]
    assert priors == ["base_kernel.lengthscale_prior"]  # no prior on the output scale
    assert not hasattr(m, "outcome_transform")  # outcome_transform=None
    assert not hasattr(m, "input_transform")
    k = (con.limit - p.y_mean0) / p.y_std0
    assert m.mean_module.constant.item() == pytest.approx(k)
    assert all(not q.requires_grad for q in m.parameters())  # frozen
    # manual scaling of the training data
    assert torch.allclose(m.train_targets, ((initial.y_raw - p.y_mean0) / p.y_std0).squeeze(-1))
    assert torch.allclose(m.likelihood.noise, (initial.yvar / p.y_std0**2).squeeze(-1))
    assert p.set_at_trial == 7


def test_scaling_constants_use_sample_sd(cfg, con, initial):
    mean, std = scaling_constants(cfg, con, initial.y_raw)
    assert mean == pytest.approx(initial.y_raw.mean().item())
    assert std == pytest.approx(initial.y_raw.std(correction=1).item())


def test_mean_stays_fixed_during_fit(cfg, con, initial, monkeypatch):
    seen = []
    real = fitting.fit_gpytorch_mll

    def spy(mll, **kwargs):
        before = mll.model.mean_module.constant.item()
        assert not mll.model.mean_module.raw_constant.requires_grad
        out = real(mll, **kwargs)
        seen.append((before, mll.model.mean_module.constant.item(), kwargs))
        return out

    monkeypatch.setattr(fitting, "fit_gpytorch_mll", spy)
    fit_hard_gp(cfg, con, initial, trial=7)
    assert len(seen) == cfg.settings.n_fit_starts
    assert all(b == a and kw == {"max_attempts": 1} for b, a, kw in seen)


def test_posterior_in_real_units(cfg, con):
    # Short length scales and data in one corner: far away, μ → limit and σ → prior SD.
    X = unit_points(4, cfg.d, center=0.9, spread=0.02)
    ts = ts_for(cfg, "load", X, torch.tensor([60.0, 61.0, 59.5, 60.5]))
    p = HardParams(lengthscale=(0.05,) * cfg.d, outputscale=9.0, y_mean0=60.0, y_std0=4.0)
    m = build_hard_gp(cfg, con, ts, p)
    mu, sigma = hard_posterior(m, p, torch.zeros(1, cfg.d, dtype=DTYPE))
    assert mu.item() == pytest.approx(con.limit, abs=1e-6)
    assert sigma.item() == pytest.approx(p.prior_sd_real, rel=1e-6)  # sqrt(os) × y_std0 = 12
    mu_d, sigma_d = hard_posterior(m, p, X)
    assert (mu_d < 65).all() and (sigma_d < 1.0).all()


# ----------------------------------------------------------------- far from the data and far from the limit


def test_a_far_point_is_outside_safe_set(cfg, con):
    X = torch.tensor([[0.5, 0.5, 0.5], [0.55, 0.45, 0.5], [0.45, 0.52, 0.55]], dtype=DTYPE)
    ts = ts_for(cfg, "load", X, torch.tensor([70.0, 71.0, 69.5]))
    fit = fit_hard_gp(cfg, con, ts, trial=3)
    assert fit.success
    hard = {"load": (fit.model, fit.params)}
    far = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]], dtype=DTYPE)
    with torch.no_grad():
        m_far, m_X = hard_margins(cfg, hard, far), hard_margins(cfg, hard, X)
    assert (m_far["load"].cautious < 0).all() and not safe_mask(m_far, (3,)).any()  # outside the safe set
    assert safe_mask(m_X, (3,)).all()  # the trials themselves are safe


PLAUSIBLE_SDS = 3.0  # every reading should lie within this many prior SDs of the limit


def test_f_output_scale_covers_distance_to_limit(cfg, con):
    X = unit_points(7, cfg.d, seed=4, spread=0.15)
    y = load_values(X, level=45.0, slope=10.0)  # data far below the limit of 100
    fit = fit_hard_gp(cfg, con, ts_for(cfg, "load", X, y), trial=7)
    p = fit.params
    # |reading − limit| ≤ 3 · sqrt(outputscale) · y_std0 for every reading
    assert ((y - con.limit).abs() <= PLAUSIBLE_SDS * p.prior_sd_real).all()
    # far from the readings' own spread: the fitted output scale is much larger than 1
    # (it would collapse towards the data's variance with an output-scale prior)
    assert p.prior_sd_real > 10 * p.y_std0


# ----------------------------------------------------------------- multi-start fit


def independent_mll(cfg, con, ts, params) -> tuple[float, float, float]:
    """A start's MLL recomputed from its fitted values, apart from the engine's own code:
    ``ExactMarginalLogLikelihood`` in train mode (log prior included), and its two parts
    by hand: the data term and the length-scale log prior, each per data point."""
    model = build_hard_gp(cfg, con, ts, params)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    mll.train()
    X, y = model.train_inputs[0], model.train_targets
    n = y.shape[0]
    with torch.no_grad():
        value = mll(model(X), y).item()
        data = model.likelihood(model(X)).log_prob(y).item() / n
        k = model.covar_module.base_kernel
        prior = k.lengthscale_prior.log_prob(k.lengthscale).sum().item() / n
    return value, data, prior


def check_kept_start(cfg, con, ts, fit) -> dict[int, float]:
    """Every successful start's MLL, recomputed independently, is the one recorded, and
    the kept start has the highest. Returns the recomputed MLLs by start index."""
    ok = [s for s in fit.starts if s.status == "ok"]
    recomputed = {}
    for s in ok:
        value, data, prior = independent_mll(cfg, con, ts, s.params)
        assert value == pytest.approx(data + prior, rel=1e-9)  # the prior is in the MLL ...
        assert value != pytest.approx(data, rel=1e-6)  # ... and it matters
        assert s.mll == pytest.approx(value, rel=1e-8)  # the recorded value is that MLL
        recomputed[s.index] = value
    assert recomputed[fit.best_start] >= max(recomputed.values()) - 1e-9  # the kept start has the highest MLL
    best = next(s for s in ok if s.index == fit.best_start)
    assert replace(fit.params, set_at_trial=None) == best.params  # and its values are the ones kept
    return recomputed


def test_q_keeps_best_start_and_is_reproducible(cfg, con, initial):
    a = fit_hard_gp(cfg, con, initial, trial=7)
    assert len(a.starts) == cfg.settings.n_fit_starts
    assert len(check_kept_start(cfg, con, initial, a)) >= 2
    # first start at the prior's peak, all starts at outputscale max(1, k²)
    assert a.starts[0].start_lengthscale == (start_lengthscale(cfg),) * cfg.d
    k = (con.limit - a.params.y_mean0) / a.params.y_std0
    assert all(s.start_outputscale == max(1.0, k * k) for s in a.starts)
    # same seed → same fit
    b = fit_hard_gp(cfg, con, initial, trial=7)
    assert b.params == a.params and [s.mll for s in b.starts] == [s.mll for s in a.starts]


def test_q_start_draws_seeded_and_clipped(cfg, make_config):
    s1 = start_lengthscales(cfg, cfg.d, 5, torch_generator(cfg.seed, 7, "hard_fit:load"))
    s2 = start_lengthscales(cfg, cfg.d, 5, torch_generator(cfg.seed, 7, "hard_fit:load"))
    s3 = start_lengthscales(cfg, cfg.d, 5, torch_generator(cfg.seed, 8, "hard_fit:load"))
    assert s1 == s2 and s1 != s3 and len(s1) == 5
    near = load_config(make_config(ls_lower_bound=0.2))
    draws = start_lengthscales(near, 2, 50, torch_generator(0, 1, "x"))
    assert min(min(s) for s in draws) >= 1.05 * 0.2


def test_q_best_start_wins_over_first(cfg, con, initial, monkeypatch):
    # Make start 0 fail: the best of the remaining starts is used.
    real = fitting.fit_gpytorch_mll
    calls = {"n": 0}

    def flaky(mll, **kwargs):
        calls["n"] += 1
        if calls["n"] in (1, 3):
            raise ModelFittingError("forced")
        return real(mll, **kwargs)

    monkeypatch.setattr(fitting, "fit_gpytorch_mll", flaky)
    fit = fit_hard_gp(cfg, con, initial, trial=7)
    assert fit.success
    assert [s.status for s in fit.starts][:3] == ["failed", "ok", "failed"]
    assert fit.best_start not in (0, 2)
    check_kept_start(cfg, con, initial, fit)


def test_q_kept_start_has_the_highest_independent_mll_when_starts_differ(cfg, con, initial, monkeypatch):
    # Only the fourth start is optimised; the others keep their start values, so every start
    # ends at a different MLL and the kept one is neither the first nor a tie.
    real = fitting.fit_gpytorch_mll
    calls = {"n": 0}

    def only_fourth(mll, **kwargs):
        calls["n"] += 1
        return real(mll, **kwargs) if calls["n"] == 4 else mll

    monkeypatch.setattr(fitting, "fit_gpytorch_mll", only_fourth)
    fit = fit_hard_gp(cfg, con, initial, trial=7)
    recomputed = check_kept_start(cfg, con, initial, fit)
    assert len(recomputed) == cfg.settings.n_fit_starts >= 4
    assert len({round(v, 6) for v in recomputed.values()}) == len(recomputed)  # all different
    assert fit.best_start == 3 == max(recomputed, key=recomputed.get)


# ----------------------------------------------------------------- degenerate readings and failed fits


def test_r_equal_readings_use_delta_as_unit(cfg, con):
    X = unit_points(5, cfg.d, seed=2)
    fit = fit_hard_gp(cfg, con, ts_for(cfg, "load", X, torch.full((5,), 80.0)), trial=5)
    assert fit.success and fit.params.y_std0 == cfg.delta(con) == 0.5
    assert fit.params.y_mean0 == 80.0


def test_r_fewer_than_two_readings_fail(cfg, con):
    X = unit_points(1, cfg.d)
    fit = fit_hard_gp(cfg, con, ts_for(cfg, "load", X, torch.tensor([80.0])), trial=1)
    assert not fit.success and fit.model is None and "at least 2" in fit.reason


def test_j_one_off_fit_failure_is_reported(cfg, con, initial, monkeypatch):
    def fail(mll, **kwargs):
        raise ModelFittingError("forced")

    monkeypatch.setattr(fitting, "fit_gpytorch_mll", fail)
    fit = fit_hard_gp(cfg, con, initial, trial=7)
    assert not fit.success and fit.params is None
    assert all(s.status == "failed" for s in fit.starts) and "all 5 fit start(s) failed" in fit.reason


# ----------------------------------------------------------------- frozen values


def test_e_frozen_values_unchanged_after_later_trials(cfg, con, initial, monkeypatch):
    fit = fit_hard_gp(cfg, con, initial, trial=7)
    p = fit.params
    X_more = torch.cat([initial.X, unit_points(4, cfg.d, seed=9, spread=0.2)])
    ts_more = ts_for(cfg, "load", X_more, load_values(X_more))
    monkeypatch.setattr(fitting, "fit_gpytorch_mll", no_fit)  # never refitted
    for trial, ts in ((8, ts_for(cfg, "load", X_more[:8], load_values(X_more[:8]))), (11, ts_more)):
        y_new = float(ts.y_raw[-1])
        upd = update_after_bo_trial(cfg, con, ts, p, trial=trial, measured=y_new)
        assert upd.event == "rebuilt" and upd.params == p
        m = upd.model
        assert get_lengthscale(m) == pytest.approx(p.lengthscale, rel=1e-12)
        os_real = m.covar_module.outputscale.item() * p.y_std0**2
        assert os_real == pytest.approx(p.outputscale * p.y_std0**2, rel=1e-12)
        assert m.mean_module.constant.item() == pytest.approx(p.mean_constant(con.limit))
        assert all(not q.requires_grad for q in m.parameters())
        assert m.train_inputs[0].shape[0] == ts.n  # rebuilt on all its data


def test_y_hard_rebuild_from_stored_values(cfg, con, initial, monkeypatch):
    fit = fit_hard_gp(cfg, con, initial, trial=7)
    stored = json.loads(json.dumps(fit.params.to_dict()))
    monkeypatch.setattr(fitting, "fit_gpytorch_mll", no_fit)
    p = HardParams.from_dict(stored)
    assert p == fit.params
    m = build_hard_gp(cfg, con, initial, p)
    Xt = unit_points(10, cfg.d, seed=11, spread=0.5)
    a, b = hard_posterior(fit.model, fit.params, Xt), hard_posterior(m, p, Xt)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ----------------------------------------------------------------- event-triggered refit


def test_n_clear_miss_threshold(cfg, con, make_config):
    delta, mult = cfg.delta(con), cfg.settings.refit_noise_multiple  # 0.5, 2
    assert not is_clear_miss(cfg, con, con.limit + 0.9 * mult * delta)  # just over: no refit
    assert not is_clear_miss(cfg, con, con.limit + mult * delta)  # exactly 2δ: not "more than"
    assert is_clear_miss(cfg, con, con.limit + 1.1 * mult * delta)
    assert not is_clear_miss(cfg, con, None) and not is_clear_miss(cfg, con, con.limit - 50)
    ge = load_config(make_config(edit=lambda c: c["constraints"][1].update(sense=">=")))
    h = ge.constraint("h")
    assert is_clear_miss(ge, h, h.limit - 1.1 * 2 * 0.5) and not is_clear_miss(ge, h, h.limit - 0.9)


def test_n_reading_just_over_limit_triggers_no_refit(cfg, con, initial, monkeypatch):
    p = fit_hard_gp(cfg, con, initial, trial=7).params
    monkeypatch.setattr(fitting, "fit_gpytorch_mll", no_fit)
    upd = update_after_bo_trial(cfg, con, initial, p, trial=8, measured=con.limit + 0.5)
    assert upd.event == "rebuilt" and upd.params == p and upd.log is None


OLD = HardParams(lengthscale=(0.3, 0.3, 0.3), outputscale=4.0, y_mean0=70.0, y_std0=5.0, set_at_trial=7)


def fake_fit(new: HardParams):
    def _fit(config, c, ts, *, trial, purpose="hard_fit"):
        assert purpose == "hard_refit"
        return HardFit(success=True, params=replace(new, set_at_trial=trial), starts=[], best_start=0)

    return _fit


@pytest.mark.parametrize(
    "new, outcome",
    [
        (replace(OLD, lengthscale=(0.3, 0.31, 0.3)), "rejected"),  # one length scale longer
        (replace(OLD, outputscale=1.0, y_std0=8.0), "rejected"),  # prior SD 10 → 8
        (replace(OLD, lengthscale=(0.2, 0.3, 0.25), outputscale=9.0, y_std0=4.0), "accepted"),  # SD 10 → 12
        (OLD, "accepted"),  # equally cautious
    ],
)
def test_n_one_way_guard(cfg, con, initial, monkeypatch, new, outcome):
    monkeypatch.setattr(fitting, "fit_hard_gp", fake_fit(new))
    upd = update_after_bo_trial(cfg, con, initial, OLD, trial=12, measured=con.limit + 5.0)
    assert upd.event == outcome and upd.log["outcome"] == outcome
    assert upd.log["old"] == OLD.to_dict() and upd.log["measured"] == con.limit + 5.0
    if outcome == "accepted":
        assert upd.params == replace(new, set_at_trial=12)  # stored and frozen with the trial number
        assert not caution_check(OLD, upd.params)
    else:
        assert upd.params == OLD and upd.log["reasons"]
    assert all(not q.requires_grad for q in upd.model.parameters())
    assert get_lengthscale(upd.model) == pytest.approx(upd.params.lengthscale, rel=1e-12)


def test_n_failed_refit_keeps_frozen_model(cfg, con, initial, monkeypatch, caplog):
    monkeypatch.setattr(fitting, "fit_gpytorch_mll", lambda mll, **kw: (_ for _ in ()).throw(ModelFittingError("x")))
    with caplog.at_level("WARNING"):
        upd = refit_with_guard(cfg, con, initial, OLD, trial=12, measured=110.0)
    assert upd.event == "failed" and upd.params == OLD and "refit failed" in caplog.text


def test_n_real_refit_after_clear_miss_runs_multistart(cfg, con, initial):
    p = fit_hard_gp(cfg, con, initial, trial=7).params
    X = torch.cat([initial.X, torch.tensor([[0.8, 0.8, 0.8]], dtype=DTYPE)])
    y = torch.cat([initial.y_raw.squeeze(-1), torch.tensor([112.0])])
    upd = update_after_bo_trial(cfg, con, ts_for(cfg, "load", X, y), p, trial=8, measured=112.0)
    assert upd.event in ("accepted", "rejected") and upd.fit is not None
    assert len(upd.fit.starts) == cfg.settings.n_fit_starts
    assert upd.log["new"] is not None
    # scaling recomputed from all the data
    assert upd.fit.params.y_mean0 == pytest.approx(float(y.mean()))


def test_comparison_switch_refits_every_trial(cfg, make_config, initial, monkeypatch):
    raw = cfg.to_dict()
    raw["constraints"][1]["freeze_after_initial"] = False
    cmp_cfg = load_config(raw)
    c = cmp_cfg.constraint("load")
    p = fit_hard_gp(cmp_cfg, c, initial, trial=7).params
    upd = update_after_bo_trial(cmp_cfg, c, initial, p, trial=8, measured=150.0)
    assert upd.event == "refitted" and upd.log is None  # no guard, no clear-miss logic
    assert upd.params.set_at_trial == 8
