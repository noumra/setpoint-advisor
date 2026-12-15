"""u0 check and overrun-risk report."""

from __future__ import annotations

import pytest
from scipy.stats import norm

from bo_engine.config import load_config
from bo_engine.reports import overrun_risk, u0_check
from bo_engine.trials import EXPLOIT, EXPLORE, EXPLORE_FALLBACK, INITIAL, SAFE_SET_EMPTY, TrialRecord


def two_hard(c):
    c["constraints"][0]["kind"] = "hard"  # s >= 10 (δ = 0.1) and h <= 50 (δ = 0.5), both hard


# ----------------------------------------------------------------- u0 check


def test_u0_check(make_config):
    cfg = load_config(make_config(edit=two_hard))
    ok = u0_check(cfg, {"f": 2.0, "s": 11.0, "h": 40.0})
    assert ok == {"violated": [], "not_measured": [], "warning": None}

    one = u0_check(cfg, {"f": 2.0, "s": 11.0, "h": 50.5})
    assert one["violated"] == [{"constraint": "h", "measured": 50.5, "limit": 50.0}]
    assert one["warning"] == "The known safe start did not measure as safe (h: measured 50.5, limit 50). Check before continuing."

    both = u0_check(cfg, {"f": 2.0, "s": 9.5, "h": 50.5})  # one warning listing every violation
    assert both["warning"] == (
        "The known safe start did not measure as safe (s: measured 9.5, limit 10; h: measured 50.5, limit 50). "
        "Check before continuing."
    )

    missing = u0_check(cfg, {"f": 2.0, "s": None, "h": 40.0})  # reported as not measured, no warning
    assert missing == {"violated": [], "not_measured": ["s"], "warning": None}


def test_u0_check_ignores_soft_constraints(make_config):
    cfg = load_config(make_config())  # s soft, h hard
    assert u0_check(cfg, {"f": 2.0, "s": 1.0, "h": 40.0})["warning"] is None


# ----------------------------------------------------------------- overrun risk


def trial(n, mode, margins):
    proposal = None if mode == INITIAL else {"cautious_margin": margins}
    return TrialRecord(n, {"a": 5.0, "b": 0.0}, {}, mode, {}, {}, proposal)


@pytest.fixture
def records():
    return [
        trial(1, INITIAL, None),
        trial(2, EXPLOIT, {"s": 5.0, "h": 0.2}),  # h below δ_h = 0.5: at the edge
        trial(3, EXPLOIT, {"s": 5.0, "h": 3.0}),
        trial(4, EXPLORE, {"s": 0.05, "h": 3.0}),  # s below δ_s = 0.1: at the edge
        trial(5, EXPLORE_FALLBACK, {"s": 0.1, "h": 0.5}),  # exactly δ: not below
        trial(6, SAFE_SET_EMPTY, {"s": -2.0, "h": -1.0}),  # u0 fallback: not counted
        trial(7, EXPLORE_FALLBACK, {"s": 2.0, "h": 0.0}),  # at the edge
    ]


def test_p_counts_only_bo_trials_at_the_edge(make_config, records):
    cfg = load_config(make_config(edit=two_hard))
    rep = overrun_risk(cfg, records)
    assert rep["n_at_edge"] == 3 and rep["trials_at_edge"] == [2, 4, 7]
    p = 1 - norm.cdf(2.0)
    assert rep["p_per_trial"] == pytest.approx(p) and rep["p_per_trial"] == pytest.approx(0.02275, abs=1e-5)
    assert rep["chance_of_overrun"] == pytest.approx(1 - (1 - p) ** 3)
    assert rep["note"] == "Assumes the model is right."


def test_p_uses_the_configured_sqrt_beta(make_config, records):
    cfg = load_config(make_config(edit=two_hard, sqrt_beta=3.0))
    rep = overrun_risk(cfg, records)
    assert rep["p_per_trial"] == pytest.approx(1 - norm.cdf(3.0))


def test_p_nothing_reported_with_the_flag_off_or_without_hard_constraints(make_config, records):
    assert overrun_risk(load_config(make_config(edit=two_hard, report_overrun_risk=False)), records) is None
    no_hard = load_config(make_config(edit=lambda c: c["constraints"].pop(1)))
    assert overrun_risk(no_hard, [trial(1, EXPLOIT, {})]) is None


def test_p_no_trial_at_the_edge(make_config):
    cfg = load_config(make_config(edit=two_hard))
    rep = overrun_risk(cfg, [trial(1, INITIAL, None), trial(2, EXPLOIT, {"s": 1.0, "h": 1.0})])
    assert rep["n_at_edge"] == 0 and rep["chance_of_overrun"] == 0.0
