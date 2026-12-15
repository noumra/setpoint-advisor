"""One BO proposal: the setting, its trial mode and its log."""

from __future__ import annotations

import json

import pytest
import torch

from bo_engine import optimizer
from bo_engine.acquisition import build_base_acquisition, incumbent
from bo_engine.candidates import build_candidate_set
from bo_engine.config import load_config
from bo_engine.proposal import propose
from bo_engine.safety import FINAL_CHECK_FALLBACK, SAFE_SET_EMPTY, hard_margins
from bo_engine.space import DTYPE, in_box, to_unit
from bo_engine.trials import EXPLOIT

from model_helpers import load_values, models_from_records, records_for, toy_outputs, unit_points

LOG_KEYS = {
    "trial",
    "mode",
    "flags",
    "cautious_margin",
    "predicted_margin",
    "score",
    "little_left_to_gain",
    "eta",
    "incumbent",
    "n_candidates",
    "n_safe",
    "explore",
    "optimizer_error",
    "final_check_rejected",
}


@pytest.fixture
def cfg(example_config_path):
    return load_config(example_config_path)


@pytest.fixture
def world(cfg):
    X = unit_points(7, cfg.d, seed=3, spread=0.1)
    records = records_for(cfg, X, toy_outputs(X))
    return records, models_from_records(cfg, records)


def test_exploit_proposal_and_its_log(cfg, world):
    records, models = world
    p = propose(cfg, models, records, trial=8)
    assert p.trial == 8 and p.mode == EXPLOIT and p.flags == () and p.warnings == ()
    assert in_box(p.setting, cfg.search_box)
    assert torch.allclose(p.x_unit, torch.tensor(to_unit(cfg, p.setting), dtype=DTYPE))
    log = p.log
    assert set(log) == LOG_KEYS and log["mode"] == EXPLOIT and log["flags"] == []
    # per hard constraint: cautious and predicted margin at proposal time
    with torch.no_grad():
        m = hard_margins(cfg, models.hard, p.x_unit.unsqueeze(0))["load"]
    assert log["cautious_margin"]["load"] == pytest.approx(m.cautious.item(), abs=1e-9) and m.cautious.item() >= 0
    assert log["predicted_margin"]["load"] == pytest.approx(m.mean.item(), abs=1e-9)
    # score components, signal 3, η and the incumbent
    assert set(log["score"]) == {"log_ei", "log_pof", "barrier", "total"}
    assert log["little_left_to_gain"]["threshold"] == -4.6 and 0 <= log["eta"] < 1
    assert log["incumbent"]["basis"] == "all_met" and log["incumbent"]["trial"] in range(1, 8)
    assert 0 < log["n_safe"] <= log["n_candidates"] and log["optimizer_error"] is None
    json.dumps(log, allow_nan=False)  # the log is plain JSON data


def test_same_data_same_seed_same_proposal(cfg, world):
    records, models = world
    a, b = propose(cfg, models, records, trial=8), propose(cfg, models, records, trial=8)
    assert a.setting == b.setting and a.log == b.log


def test_signal_3_is_the_best_log_cei_over_the_safe_candidates(cfg, world):
    records, models = world
    p = propose(cfg, models, records, trial=8)
    # recompute independently: log CEI (not the exploit score) at every safe candidate
    X = torch.tensor([to_unit(cfg, r.setting) for r in records], dtype=DTYPE)
    inc = incumbent(cfg, models.standard["cost"], X, [r.outputs for r in records])
    cands = build_candidate_set(cfg, models.hard, X, trial=8)
    with torch.no_grad():
        best = float(build_base_acquisition(cfg, models, inc.best_f)(cands.safe_X.unsqueeze(1)).max())
    s3 = p.log["little_left_to_gain"]
    assert s3["max_log_ei"] == pytest.approx(best, abs=1e-12)
    assert s3["active"] == (best < cfg.settings.log_ei_threshold)


def test_empty_safe_set_proposes_u0_with_a_warning(cfg):
    X = unit_points(7, cfg.d, seed=3, spread=0.1)
    outs = toy_outputs(X)
    for o, v in zip(outs, load_values(X, level=106.0, slope=5.0)):
        o["load"] = float(v)  # every reading over the limit
    records = records_for(cfg, X, outs)
    p = propose(cfg, models_from_records(cfg, records), records, trial=8)
    assert p.mode == SAFE_SET_EMPTY and p.flags == (SAFE_SET_EMPTY,) and p.setting == cfg.u0
    assert p.warnings == ("Empty safe set: no candidate passed the safety filter; proposing u0.",)
    assert p.log["n_safe"] == 0 and p.log["little_left_to_gain"] is None and p.log["eta"] is None
    assert p.log["cautious_margin"]["load"] < 0  # u0's margins are still logged


def test_optimiser_error_is_logged_with_the_trial(cfg, world, monkeypatch):
    records, models = world

    def boom(a, **kw):
        raise RuntimeError("forced failure")

    monkeypatch.setattr(optimizer, "optimize_acqf", boom)
    p = propose(cfg, models, records, trial=8)
    assert p.mode == EXPLOIT and p.flags == (FINAL_CHECK_FALLBACK,)
    assert p.log["optimizer_error"] == "RuntimeError: forced failure"  # error type and message
    assert p.log["flags"] == [FINAL_CHECK_FALLBACK] and p.log["cautious_margin"]["load"] >= 0


def test_final_check_rejection_is_logged(cfg, world, monkeypatch):
    records, models = world
    unsafe = torch.tensor([[1.0, 1.0, 1.0]], dtype=DTYPE)
    monkeypatch.setattr(optimizer, "optimize_acqf", lambda a, **kw: (unsafe, torch.tensor(0.0)))
    p = propose(cfg, models, records, trial=8)
    assert p.flags == (FINAL_CHECK_FALLBACK,)
    assert p.log["final_check_rejected"][0].startswith("load: cautious margin")
    assert p.warnings[0].startswith("Final safety check: load: cautious margin")
