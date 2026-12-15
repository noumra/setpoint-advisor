"""Optimiser and exploit step."""

from __future__ import annotations

import botorch.optim.optimize as botorch_optimize
import pytest
import torch

from bo_engine import optimizer
from bo_engine.acquisition import ExploitScore, incumbent
from bo_engine.candidates import build_candidate_set
from bo_engine.config import load_config
from bo_engine.models import ModelSet, fit_standard_gp
from bo_engine.optimizer import exploit_step
from bo_engine.safety import FINAL_CHECK_FALLBACK, hard_margins
from bo_engine.space import DTYPE, from_unit, in_box

from model_helpers import cost_values, fitted_models, hard_gp, load_values, outputs_list, quality_values, ts_for, unit_points


def soft_values(X):
    return 12.0 - 8.0 * ((X - 0.5) ** 2).sum(-1)


def hard_values(X):
    return 40.0 + 15.0 * (X[..., 0] - 0.5) + 5.0 * (X[..., 1] - 0.5)


def setup(cfg, X, values):
    """Models, exploit score, candidate set: one BO proposal's ingredients after the initial phase."""
    models = fitted_models(cfg, X, values)
    inc = incumbent(cfg, models.standard[cfg.objective.output], X, outputs_list(values))
    acq = ExploitScore(cfg, models, inc.best_f)
    cands = build_candidate_set(cfg, models.hard, X, trial=X.shape[0] + 1)
    return models, acq, cands


@pytest.fixture
def cfg(example_config_path):
    return load_config(example_config_path)


@pytest.fixture
def world(cfg):
    X = unit_points(7, cfg.d, seed=3, spread=0.1)
    return setup(cfg, X, {"cost": cost_values(X), "quality": quality_values(X), "load": load_values(X)})


# ----------------------------------------------------------------- optimiser call


def test_optimize_acqf_is_called_in_the_spec_form_with_exactly_the_start_points(cfg, world, monkeypatch):
    models, acq, cands = world
    calls, ics = [], []
    real_opt, real_gen = optimizer.optimize_acqf, botorch_optimize.gen_candidates_scipy

    def spy_opt(acq_function, **kwargs):
        calls.append(kwargs)
        return real_opt(acq_function, **kwargs)

    def spy_gen(initial_conditions, *args, **kwargs):
        ics.append(initial_conditions.detach().clone())
        return real_gen(initial_conditions, *args, **kwargs)

    monkeypatch.setattr(optimizer, "optimize_acqf", spy_opt)
    monkeypatch.setattr(botorch_optimize, "gen_candidates_scipy", spy_gen)
    res = exploit_step(cfg, acq, cands, models.hard)

    assert len(calls) == 1
    kw = calls[0]
    n = res.start_points.shape[0]
    assert n == cfg.settings.num_restarts == 10
    assert torch.equal(kw["bounds"], torch.tensor([[0.0] * 3, [1.0] * 3], dtype=DTYPE))  # unit box
    assert kw["q"] == 1 and kw["num_restarts"] == n and kw["raw_samples"] is None
    assert torch.equal(kw["batch_initial_conditions"], res.start_points) and res.start_points.shape == (n, 1, 3)
    # BoTorch optimises from these start points only: no random ones are added
    assert ics and all(torch.equal(ic, res.start_points) for ic in ics)


def test_start_points_are_the_top_safe_candidates(cfg, world):
    models, acq, cands = world
    res = exploit_step(cfg, acq, cands, models.hard)
    top = torch.sort(res.scores, descending=True, stable=True).indices[:10]
    assert torch.equal(res.start_points[:, 0], cands.safe_X[top])
    assert res.scores.shape == (cands.n_safe,)


def test_fewer_start_points_when_few_candidates_are_safe(cfg, monkeypatch):
    # tiny safe set around one trial: fewer safe candidates than num_restarts
    X = torch.tensor([[0.3, 0.6, 0.45], [0.8, 0.2, 0.7]], dtype=DTYPE)
    std = {
        "cost": fit_standard_gp(cfg, ts_for(cfg, "cost", X, cost_values(X)), None).model,
        "quality": fit_standard_gp(cfg, ts_for(cfg, "quality", X, quality_values(X)), None).model,
    }
    hard = {"load": hard_gp(cfg, "load", X, [60.0, 104.0], ls=0.08, os=16.0, y_mean0=60.0, y_std0=10.0)}
    models = ModelSet(cfg, standard=std, hard=hard)
    acq = ExploitScore(cfg, models, best_f=0.5)
    cands = build_candidate_set(cfg, hard, X, trial=3)
    assert 0 < cands.n_safe < cfg.settings.num_restarts
    seen = []
    real = optimizer.optimize_acqf
    monkeypatch.setattr(optimizer, "optimize_acqf", lambda a, **kw: seen.append(kw["num_restarts"]) or real(a, **kw))
    res = exploit_step(cfg, acq, cands, hard)
    assert seen == [cands.n_safe] and res.start_points.shape[0] == cands.n_safe
    assert res.choice.cautious["load"] >= 0


# ----------------------------------------------------------------- exploit result


def test_exploit_result_is_safe_inside_the_box_and_improves_on_the_starts(cfg, world):
    models, acq, cands = world
    res = exploit_step(cfg, acq, cands, models.hard)
    assert res.choice.flags == () and res.optimizer_error is None
    assert in_box(res.choice.setting, cfg.search_box)
    assert res.choice.cautious["load"] >= 0
    with torch.no_grad():
        final = float(acq(res.choice.x_unit.reshape(1, 1, -1)))
    assert final >= float(res.scores.max()) - 1e-9  # the optimiser keeps the best of its restarts
    assert res.components["total"] == pytest.approx(final, abs=1e-10)
    again = exploit_step(cfg, acq, cands, models.hard)
    assert again.choice.setting == res.choice.setting  # deterministic


def test_b_unsafe_optimiser_result_is_replaced_by_the_best_safe_candidate(cfg, world, monkeypatch):
    models, acq, cands = world
    unsafe = torch.tensor([[1.0, 1.0, 1.0]], dtype=DTYPE)
    monkeypatch.setattr(optimizer, "optimize_acqf", lambda a, **kw: (unsafe, torch.tensor(0.0)))
    res = exploit_step(cfg, acq, cands, models.hard)
    assert torch.equal(res.optimizer_x, unsafe.reshape(-1))
    assert res.choice.flags == (FINAL_CHECK_FALLBACK,)
    assert not res.choice.rejected.passed and res.choice.rejected.cautious["load"] < 0
    best = cands.safe_X[int(torch.argmax(res.scores))]
    assert res.choice.setting == pytest.approx(from_unit(cfg, best.tolist()), abs=1e-12)
    with torch.no_grad():
        x = res.choice.x_unit.reshape(1, -1)
        assert hard_margins(cfg, models.hard, x)["load"].cautious.item() >= 0
        assert res.components["total"] == pytest.approx(float(acq(x.unsqueeze(1))), abs=1e-10)


def test_optimize_acqf_raising_falls_back_to_the_best_safe_candidate(cfg, world, monkeypatch, caplog):
    models, acq, cands = world

    def boom(a, **kw):
        raise RuntimeError("forced failure")

    monkeypatch.setattr(optimizer, "optimize_acqf", boom)
    with caplog.at_level("WARNING"):
        res = exploit_step(cfg, acq, cands, models.hard)
    assert res.optimizer_x is None and res.optimizer_error == "RuntimeError: forced failure"
    assert res.choice.flags == (FINAL_CHECK_FALLBACK,) and res.choice.rejected is None
    assert "optimiser raised" in res.choice.warnings[0] and "forced failure" in caplog.text
    best = cands.safe_X[int(torch.argmax(res.scores))]
    assert res.choice.setting == pytest.approx(from_unit(cfg, best.tolist()), abs=1e-12)


def test_exploit_step_needs_a_safe_candidate(cfg):
    X = unit_points(7, cfg.d, seed=3, spread=0.1)
    over = load_values(X, level=106.0, slope=5.0)  # every reading over the limit: empty safe set
    models, acq, cands = setup(cfg, X, {"cost": cost_values(X), "quality": quality_values(X), "load": over})
    assert cands.empty
    with pytest.raises(ValueError, match="safe candidate"):
        exploit_step(cfg, acq, cands, models.hard)


# ----------------------------------------------------------------- any number of constraints


@pytest.mark.parametrize(
    "case, edit, outputs",
    [
        ("(c) 0 hard", lambda c: c["constraints"].pop(1), ("f", "s")),
        ("(c′) 0 soft", lambda c: c["constraints"].pop(0), ("f", "h")),
        ("(c′) 0 soft, 0 hard", lambda c: c.update(constraints=[]), ("f",)),
    ],
)
def test_c_exploit_step_runs_with_any_number_of_constraints(make_config, case, edit, outputs):
    cfg = load_config(make_config(edit=edit))
    X = unit_points(6, cfg.d, seed=1, spread=0.15)
    fns = {"f": cost_values, "s": soft_values, "h": hard_values}
    models, acq, cands = setup(cfg, X, {k: fns[k](X) for k in outputs})
    if not cfg.hard_constraints:
        assert cands.safe.all() and cands.margins == {}  # every candidate counts as safe
    res = exploit_step(cfg, acq, cands, models.hard)
    assert res.choice.flags == () and in_box(res.choice.setting, cfg.search_box)
    assert set(res.components["log_pof"]) == {c.output for c in cfg.soft_constraints}
    assert set(res.components["barrier"]) == {c.output for c in cfg.hard_constraints}
    assert set(res.choice.cautious) == {c.output for c in cfg.hard_constraints}
    assert all(v >= 0 for v in res.choice.cautious.values())
