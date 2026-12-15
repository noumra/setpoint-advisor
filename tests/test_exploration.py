"""Exploration step and trial modes."""

from __future__ import annotations

import math

import pytest
import torch

from bo_engine.candidates import CandidateSet, build_candidate_set
from bo_engine.config import EngineConfig, load_config
from bo_engine.exploration import draw_eta, explore_pick, explore_scores, wants_explore
from bo_engine.proposal import propose
from bo_engine.safety import Margins, hard_margins
from bo_engine.space import DTYPE, to_unit
from bo_engine.trials import EXPLOIT, EXPLORE, EXPLORE_FALLBACK

from model_helpers import cost_values, hard_gp, models_from_records, records_for, toy_outputs, unit_points


def toy_config(example_config_path, **settings) -> EngineConfig:
    return load_config(load_config(example_config_path).to_dict() | settings)


def toy_world(cfg):
    X = unit_points(7, cfg.d, seed=3, spread=0.1)
    records = records_for(cfg, X, toy_outputs(X))
    return records, models_from_records(cfg, records)


# ----------------------------------------------------------------- η and when to explore


def test_eta_is_seeded_per_trial(example_config_path):
    cfg = toy_config(example_config_path)
    a, b = draw_eta(cfg, 8), draw_eta(cfg, 8)
    torch.rand(10)  # unrelated draws change nothing
    assert a == b == draw_eta(cfg, 8) and 0.0 <= a < 1.0
    assert draw_eta(cfg, 9) != a
    assert draw_eta(toy_config(example_config_path, seed=1), 8) != a


def test_explore_only_below_epsilon_and_with_a_hard_constraint(example_config_path, make_config):
    cfg = toy_config(example_config_path, epsilon=0.1)
    assert wants_explore(cfg, 0.05) and not wants_explore(cfg, 0.1) and not wants_explore(cfg, 0.5)
    assert not wants_explore(toy_config(example_config_path, epsilon=0.0), 0.0)
    no_hard = load_config(make_config(edit=lambda c: c["constraints"].pop(1), epsilon=1.0))
    assert not wants_explore(no_hard, 0.0)


# ----------------------------------------------------------------- eligibility, score, pick


def two_hard(c):
    c["constraints"][0]["kind"] = "hard"  # s >= 10 hard (δ = 0.1); h <= 50 hard (δ = 0.5)


def test_o_scores_and_eligibility_with_two_hard_constraints(make_config):
    cfg = load_config(make_config(edit=two_hard))
    X = unit_points(6, cfg.d, seed=1, spread=0.15)
    hard = {
        "h": hard_gp(cfg, "h", X, [40.0, 41.0, 39.0, 42.0, 40.5, 41.5], ls=0.3, os=9.0, y_mean0=40.7, y_std0=1.0),
        "s": hard_gp(cfg, "s", X, [12.0, 12.5, 11.8, 12.2, 12.6, 11.9], ls=0.3, os=9.0, y_mean0=12.2, y_std0=0.3),
    }
    cands = build_candidate_set(cfg, hard, X, trial=7)
    eligible, score = explore_scores(cfg, cands)
    m = {k: (v.cautious[cands.safe], v.mean[cands.safe]) for k, v in cands.margins.items()}
    expected_eligible = (m["h"][0] >= 0.5) & (m["s"][0] >= 0.1)  # m^β ≥ δ_c for every hard constraint
    assert torch.equal(eligible, expected_eligible) and 0 < int(eligible.sum()) < cands.n_safe
    expected = sum((torch.log(m[k][0]) - torch.log(m[k][1])) ** 2 for k in ("h", "s"))
    assert torch.allclose(score[eligible], expected[eligible])
    assert torch.isinf(score[~eligible]).all()

    pick = explore_pick(cfg, cands)
    assert pick.n_eligible == int(eligible.sum())
    assert pick.score == pytest.approx(float(expected[eligible].max()))
    with torch.no_grad():
        at_pick = hard_margins(cfg, hard, pick.x_unit.unsqueeze(0))
    assert at_pick["h"].cautious.item() >= 0.5 and at_pick["s"].cautious.item() >= 0.1


def test_o_no_eligible_candidate_gives_no_pick(example_config_path):
    cfg = toy_config(example_config_path)  # δ_load = 0.5
    X = torch.rand(4, cfg.d, generator=torch.Generator().manual_seed(0), dtype=DTYPE)
    cautious = torch.tensor([0.0, 0.2, 0.49, -1.0], dtype=DTYPE)  # safe, but all below δ
    cands = CandidateSet(
        X=X,
        source=("sobol",) * 4,
        margins={"load": Margins(cautious=cautious, mean=cautious + 3.0)},
        safe=cautious >= 0,
    )
    eligible, score = explore_scores(cfg, cands)
    assert not eligible.any() and torch.isinf(score).all() and not torch.isnan(score).any()
    assert explore_pick(cfg, cands) is None


# ----------------------------------------------------------------- trial modes in the proposal step


def test_o_exploration_pick_in_a_proposal(example_config_path):
    cfg = toy_config(example_config_path, epsilon=1.0)  # always explore
    records, models = toy_world(cfg)
    p = propose(cfg, models, records, trial=8)
    assert p.mode == EXPLORE and p.flags == ()  # it passes the final check
    assert p.log["cautious_margin"]["load"] >= cfg.delta("load")
    assert p.log["explore"]["n_eligible"] > 0 and math.isfinite(p.log["explore"]["score"])
    assert p.log["optimizer_error"] is None and p.log["eta"] < 1.0
    with torch.no_grad():
        m = hard_margins(cfg, models.hard, torch.tensor([to_unit(cfg, p.setting)], dtype=DTYPE))
    assert m["load"].cautious.item() >= cfg.delta("load")


def test_o_no_eligible_candidate_falls_back_to_exploit(example_config_path, monkeypatch):
    cfg = toy_config(example_config_path, epsilon=1.0)
    records, models = toy_world(cfg)
    monkeypatch.setattr(EngineConfig, "delta", lambda self, c: 1e6)  # no candidate has m^β ≥ δ
    p = propose(cfg, models, records, trial=8)
    assert p.mode == EXPLORE_FALLBACK and p.log["explore"] is None
    assert p.log["cautious_margin"]["load"] >= 0 and p.log["score"]["total"] is not None


def test_o_with_no_hard_constraint_exploration_is_skipped(make_config):
    cfg = load_config(make_config(edit=lambda c: c["constraints"].pop(1), epsilon=1.0))
    X = unit_points(6, cfg.d, seed=1, spread=0.15)
    outs = [{"f": float(f), "s": 11.0, "h": None} for f in cost_values(X)]
    records = records_for(cfg, X, outs)
    p = propose(cfg, models_from_records(cfg, records), records, trial=7)
    assert p.mode == EXPLOIT and p.log["eta"] is not None  # η drawn, exploration skipped


def test_epsilon_zero_always_exploits(example_config_path):
    cfg = toy_config(example_config_path, epsilon=0.0)
    records, models = toy_world(cfg)
    assert all(propose(cfg, models, records, trial=t).mode == EXPLOIT for t in (8, 9, 10))
