"""The simulation loop, end to end on toy simulators: safety of every proposal, trial modes, warnings,
fit failures, reproducibility and optional stopping."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest
import torch
from botorch.exceptions.errors import ModelFittingError
from gpytorch.kernels import ScaleKernel

from bo_engine import loop, run_bo, safety
from bo_engine.config import load_config
from bo_engine.dataset import training_set
from bo_engine.models import HardParams, build_hard_gp, fitting
from bo_engine.models.gp import get_lengthscale
from bo_engine.loop import STOP_ON, Run
from bo_engine.safety import hard_margins, latent_real
from bo_engine.space import DTYPE, in_box, to_unit
from bo_engine.stopping import SIGNALS, fired
from bo_engine.trials import BO_MODES, EXPLOIT, EXPLORE, EXPLORE_FALLBACK, INITIAL, SAFE_SET_EMPTY

from conftest import EXAMPLE_CONFIG
from toy_problems import ToySimulator

N = 22  # 7 initial trials + 15 BO trials on the example configuration


@pytest.fixture(scope="module")
def example():
    """One toy run on the example configuration, shared by the tests that only read it."""
    cfg = load_config(EXAMPLE_CONFIG)
    sim = ToySimulator(cfg, noise_seed=1)
    return cfg, sim, run_bo(cfg, sim, seed=0, max_trials=N)


def run(cfg, *, seed=0, noise_seed=1, max_trials=N, **sim_kw):
    return run_bo(cfg, ToySimulator(cfg, noise_seed=noise_seed, **sim_kw), seed=seed, max_trials=max_trials)


# ----------------------------------------------------------------- a full run


def test_run_structure(example):
    cfg, _, log = example
    assert log.stop_reason == "max_trials" and len(log.trials) == N and len(log.after_trial) == N
    assert [t.trial for t in log.trials] == list(range(1, N + 1))
    assert all(t.mode == INITIAL and t.proposal is None for t in log.trials[:7])
    assert all(t.mode in BO_MODES and t.proposal is not None for t in log.trials[7:])
    assert "explore" in [t.mode for t in log.trials[7:]]  # the exploration step runs end to end
    assert log.trials[0].setting == cfg.u0
    assert log.warnings == []
    # after every trial: recommendation, stop signals, fit diagnostics, gp_params
    for entry, t in zip(log.after_trial, log.trials):
        assert entry["trial"] == t.trial
        assert set(entry) >= {"recommendation", "stop_signals", "diagnostics", "gp_params", "overrun_risk", "refit_log"}
    assert set(log.after_trial[6]["gp_params"]) == {"cost", "quality", "load"}  # one-off fit after trial 7
    assert "load" not in log.after_trial[5]["gp_params"]  # no hard GP during the initial phase
    assert log.overrun_risk is not None and log.overrun_risk["n_at_edge"] >= 0
    assert log.stopped_proposal is None and log.first_fired == {n: first_active(log, n) for n in SIGNALS}


@pytest.fixture(scope="module")
def unsafe_start():
    """A toy run whose initial readings all violate the hard limit: the safe set starts empty."""
    cfg = load_config(EXAMPLE_CONFIG)
    over = {k: {"load": cfg.constraint("load").limit + 0.6 + 0.1 * k} for k in range(1, 8)}
    return cfg, run(cfg, max_trials=12, overrides=over)


def check_invariant_3(cfg, log) -> tuple[int, int]:
    """Every BO proposal has m^β ≥ 0, recomputed without trusting the logged margins.

    At every BO trial, each hard GP is rebuilt from the ``gp_params`` logged after the previous
    trial, on the data of the trials before it (the model the proposal used), and m^β is computed
    at the trial's setting. Only a trial flagged ``safe_set_empty`` may have m^β < 0, and it must
    be ``u0``. Returns the numbers of trials checked and exempted.
    """
    checked = exempt = 0
    for i, t in enumerate(log.trials):
        assert in_box(t.setting, cfg.search_box)
        if t.mode == INITIAL:
            assert in_box(t.setting, cfg.initial_box)
            continue
        hard = {}
        for c in cfg.hard_constraints:
            params = HardParams.from_dict(log.after_trial[i - 1]["gp_params"][c.output])
            hard[c.output] = (build_hard_gp(cfg, c, training_set(cfg, log.trials[:i], c.output), params), params)
        with torch.no_grad():
            margins = hard_margins(cfg, hard, torch.tensor([to_unit(cfg, t.setting)], dtype=DTYPE))
        flagged = SAFE_SET_EMPTY in t.proposal["flags"]
        for c in cfg.hard_constraints:
            m_beta = margins[c.output].cautious.item()
            assert m_beta == pytest.approx(t.proposal["cautious_margin"][c.output], abs=1e-9)  # the log is right too
            if not flagged:
                assert m_beta >= 0
        if flagged:
            assert t.setting == cfg.u0  # the only exemption: the u0 fallback
        checked, exempt = checked + 1, exempt + flagged
    return checked, exempt


def test_every_bo_proposal_is_safe_under_the_gp_it_was_proposed_with(example, unsafe_start):
    cfg, _, log = example
    assert check_invariant_3(cfg, log) == (N - 7, 0)
    cfg, log = unsafe_start
    checked, exempt = check_invariant_3(cfg, log)
    assert checked == 12 - 7 and exempt >= 1  # the exemption is exercised, by flag


def test_the_optimiser_never_raised_in_a_normal_run(example):
    _, _, log = example
    assert all(t.proposal["optimizer_error"] is None for t in log.trials[7:])
    assert all(t.proposal["flags"] == [] for t in log.trials[7:])


def test_run_stays_safe_and_ends_near_the_safety_boundary(example):
    cfg, sim, log = example
    limit = cfg.constraint("load").limit
    true_load = [sim.true_values(t.setting)["load"] for t in log.trials]
    assert max(true_load) <= limit  # this toy run never overruns the true limit
    rec = log.after_trial[-1]["recommendation"]
    assert rec["flag"] is None
    assert limit - sim.true_values(rec["setting"])["load"] < 5 * cfg.delta("load")  # close to the boundary
    assert rec["measured"]["load"] <= limit and rec["measured"]["quality"] >= cfg.constraint("quality").limit


FAR = 1e3  # normalised units: far beyond any length scale, so the latent σ there is the prior SD


def test_e_the_hard_gp_in_use_changes_only_at_an_accepted_refit(example_config_path):
    """Checked on the GP the margins actually use, not on the stored gp_params."""
    cfg = load_config(example_config_path)
    c = cfg.constraint("load")
    limit, delta = c.limit, cfg.delta(c)
    clear_misses = {10: {"load": limit + 6 * delta}, 14: {"load": limit + 8 * delta}}
    sim = ToySimulator(cfg, noise_seed=1, overrides=clear_misses)
    r = Run(replace(cfg, settings=replace(cfg.settings, max_trials=18)))
    far = torch.full((1, cfg.d), FAR, dtype=DTYPE)
    seen = []  # after the one-off fit and every later trial: (trial, refit outcomes, far σ in real units, length scales)
    for trial in range(1, 19):
        setting, mode, proposal_log = r.next_setting(trial)
        r.record_trial(trial, setting, sim(setting), mode, proposal_log)
        if trial < r.last_initial:
            continue
        model, params = r.models.hard["load"]  # the GP the safe set, barrier and final check use
        with torch.no_grad():
            mu, sigma = latent_real(model, params, far)
        # far from all data: the prediction is the prior, at the limit with the real-unit prior SD
        assert mu.item() == pytest.approx(limit, abs=1e-9)
        assert sigma.item() == pytest.approx(math.sqrt(model.covar_module.outputscale.item()) * params.y_std0, rel=1e-9)
        outcomes = [e["outcome"] for e in r.log.after_trial[-1]["refit_log"]]
        seen.append((trial, outcomes, sigma.item(), get_lengthscale(model)))

    assert [(t, o) for t, o, *_ in seen if o] == [(10, ["accepted"]), (14, ["rejected"])]  # both outcomes exercised
    for (_, _, sd_before, ls_before), (trial, outcomes, sd_after, ls_after) in zip(seen, seen[1:]):
        if outcomes == ["accepted"]:
            assert sd_after != pytest.approx(sd_before, rel=1e-6) or ls_after != pytest.approx(ls_before, rel=1e-6)
        else:  # no clear miss, or a rejected refit: unchanged (a rejected refit keeps the frozen model)
            assert sd_after == pytest.approx(sd_before, rel=1e-12), trial
            assert ls_after == pytest.approx(ls_before, rel=1e-12), trial


FORCED = 8  # the first BO trial, at which every re-check of the fallback fails


def failing_final_check(monkeypatch) -> None:
    """Make every final re-check fail at the proposal for trial ``FORCED`` only, as if round-off at a
    margin of 0 failed each fallback candidate; the other proposals are untouched."""
    real_check, real_propose = safety.final_check, loop.propose

    def fails(config, hard, x):
        return replace(real_check(config, hard, x), passed=False, problems=("forced failure",))

    def propose(config, models, records, *, trial):
        if trial != FORCED:
            return real_propose(config, models, records, trial=trial)
        with monkeypatch.context() as m:
            m.setattr(safety, "final_check", fails)
            return real_propose(config, models, records, trial=trial)

    monkeypatch.setattr(loop, "propose", propose)


def test_a_fallback_that_runs_out_is_a_safe_set_empty_trial(example_config_path, monkeypatch):
    """If no fallback candidate passes the re-check, the trial is u0 with mode safe_set_empty,
    whatever branch led there: the u0 check runs, the streak is unchanged, N doesn't count it,
    and its signal 3 is not computed: it stays in the proposal log only."""
    # signal 3 is active at every proposal (log CEI below the threshold); it changes nothing else
    cfg = load_config(load_config(example_config_path).to_dict() | {"log_ei_threshold": 50.0})
    limit, delta = cfg.constraint("load").limit, cfg.delta("load")
    # u0 first reads close to the limit, so its cautious margin is below δ: N would count it as a BO trial
    overrides = {1: {"load": limit - 2 * delta}, FORCED: {"load": limit + 3 * delta}}
    failing_final_check(monkeypatch)

    sim = ToySimulator(cfg, noise_seed=1, overrides=overrides)
    r = Run(replace(cfg, settings=replace(cfg.settings, max_trials=FORCED)))
    for trial in range(1, FORCED):
        setting, mode, proposal_log = r.next_setting(trial)
        r.record_trial(trial, setting, sim(setting), mode, proposal_log)
    stagnation_before = r.stagnation
    setting, mode, proposal_log = r.next_setting(FORCED)
    assert mode == SAFE_SET_EMPTY and proposal_log["mode"] == SAFE_SET_EMPTY and setting == cfg.u0
    assert proposal_log["flags"] == [SAFE_SET_EMPTY] and proposal_log["n_safe"] > 0  # the safe set was not empty
    assert proposal_log["cautious_margin"]["load"] < delta
    # η and signal 3 stay in the log for information; signal 3 is below the threshold ...
    assert proposal_log["eta"] is not None and proposal_log["little_left_to_gain"]["active"] is True
    # ... but is not computed: it doesn't fire at the proposal
    assert loop.signals_at_proposal(proposal_log) == [] and r.log.first_fired["little_left_to_gain"] is None

    active = r.record_trial(FORCED, setting, sim(setting), mode, proposal_log)
    log = r.finish("max_trials")
    assert log.trials[FORCED - 1].mode == SAFE_SET_EMPTY
    # nor after the trial: not in the stop signals, not in first_fired
    assert "little_left_to_gain" not in active
    assert log.after_trial[FORCED - 1]["stop_signals"]["little_left_to_gain"] is None
    assert log.first_fired["little_left_to_gain"] is None
    # the u0 check runs and warns
    assert log.after_trial[FORCED - 1]["u0_check"]["violated"][0]["constraint"] == "load"
    assert any(w["trial"] == FORCED and w["text"].startswith("The known safe start did not measure as safe") for w in log.warnings)
    # the stagnation streak and its reference are unchanged
    assert r.stagnation == stagnation_before
    # not counted in the overrun-risk N
    assert FORCED not in log.overrun_risk["trials_at_edge"] and log.after_trial[FORCED - 1]["overrun_risk"] == log.overrun_risk

    # with stop_on, the run doesn't stop there: the trial is run, and the next proposal,
    # whose signal 3 is computed, ends the run before it is simulated
    stopped = run_bo(cfg, ToySimulator(cfg, noise_seed=1, overrides=overrides), seed=0, stop_on=("little_left_to_gain",))
    assert stopped.to_dict()["trials"] == log.to_dict()["trials"]  # the same run up to the forced trial
    assert stopped.trials[FORCED - 1].mode == SAFE_SET_EMPTY and len(stopped.trials) == FORCED
    assert stopped.stop_reason == "little_left_to_gain" and stopped.stopped_proposal["trial"] == FORCED + 1
    assert stopped.first_fired["little_left_to_gain"] == FORCED + 1


@pytest.fixture(scope="module")
def explore_often():
    """A toy run with epsilon raised, so explore trials come while the stagnation streak is above 0."""
    cfg = load_config(load_config(EXAMPLE_CONFIG).to_dict() | {"epsilon": 0.3})
    return cfg, run(cfg, max_trials=24)


def check_streak_and_n(cfg, log) -> dict[str, int]:
    """Through the loop: the stagnation streak moves only after exploit and
    explore_fallback trials; N grows only after a completed exploit, explore or explore_fallback
    trial whose proposal had m^β < δ_c for some hard constraint. Returns counts of what
    was exercised."""
    streak = n = 0
    seen = {"held_while_positive": 0, "safe_set_empty": 0, "n_up": 0, "bo_not_at_edge": 0}
    for entry, t in zip(log.after_trial, log.trials):
        new_streak = entry["stop_signals"]["stagnation"]["streak"]
        new_n = entry["overrun_risk"]["n_at_edge"]
        if t.mode not in (EXPLOIT, EXPLORE_FALLBACK):
            assert new_streak == streak, t.trial  # explore, safe_set_empty, initial: unchanged
            seen["held_while_positive"] += t.mode != INITIAL and streak > 0
        told_bo = t.mode in (EXPLOIT, EXPLORE, EXPLORE_FALLBACK)
        at_edge = told_bo and any(t.proposal["cautious_margin"][c.output] < cfg.delta(c) for c in cfg.hard_constraints)
        assert new_n == n + at_edge, t.trial
        seen["safe_set_empty"] += t.mode == SAFE_SET_EMPTY
        seen["n_up"] += at_edge
        seen["bo_not_at_edge"] += told_bo and not at_edge
        streak, n = new_streak, new_n
    assert log.overrun_risk["n_at_edge"] == n
    return seen


def test_s_and_p_streak_and_n_move_only_on_the_allowed_modes(explore_often, unsafe_start):
    a = check_streak_and_n(*explore_often)
    b = check_streak_and_n(*unsafe_start)
    assert a["held_while_positive"] >= 2  # explore trials left a running streak unchanged
    assert b["safe_set_empty"] >= 1  # a safe_set_empty trial (its u0 margin is below δ) left N unchanged
    assert a["n_up"] >= 1 and a["bo_not_at_edge"] >= 1


def test_stop_signals_are_logged(example):
    _, _, log = example
    for entry in log.after_trial[:7]:
        sig = entry["stop_signals"]
        assert sig["little_left_to_gain"] is None and sig["stagnation"] == {"active": False, "streak": 0}
    for entry, t in zip(log.after_trial[7:], log.trials[7:]):
        assert entry["stop_signals"]["little_left_to_gain"] == t.proposal["little_left_to_gain"]


def test_a_budget_cut_by_the_argument_is_the_budget_everywhere_in_the_run(example):
    cfg, _, log = example
    assert cfg.settings.max_trials > N  # the configuration's own budget is larger
    assert log.max_trials == N and log.seed == 0 and log.stop_reason == "max_trials"  # effective values
    assert [e["stop_signals"]["budget_used"] for e in log.after_trial] == [False] * (N - 1) + [True]
    assert log.first_fired["budget_used"] == N


def test_the_log_holds_the_mode_and_the_configuration_the_run_used(example, make_config):
    cfg, _, log = example
    effective = replace(cfg, seed=0, settings=replace(cfg.settings, max_trials=N))  # with run_bo's arguments
    assert log.mode == cfg.mode == "cold_start"
    assert log.config == effective.to_dict() and load_config(log.config) == effective
    d = log.to_dict()
    assert d["mode"] == log.mode and d["config"] == log.config
    plant = run(load_config(make_config(mode="running_plant")), max_trials=2)
    assert plant.mode == plant.config["mode"] == "running_plant"


def test_log_written_as_one_json_file(example_config_path, tmp_path):
    cfg = load_config(example_config_path)
    path = tmp_path / "run.json"
    log = run_bo(cfg, ToySimulator(cfg, noise_seed=1), seed=0, max_trials=9, log_path=path)
    assert json.loads(path.read_text()) == json.loads(json.dumps(log.to_dict()))


# ----------------------------------------------------------------- reproducibility


def test_same_seed_gives_the_same_run(example_config_path, example):
    cfg, _, log = example
    again = run(load_config(example_config_path))
    assert again.to_dict() == log.to_dict()


def test_a_different_seed_gives_a_different_run(example_config_path, example):
    _, _, log = example
    other = run(load_config(example_config_path), seed=1, max_trials=9)
    assert [t.setting for t in other.trials[1:]] != [t.setting for t in log.trials[1:9]]


def test_the_seed_argument_is_the_run_seed(example_config_path):
    base = load_config(example_config_path)
    assert base.seed != 3  # so equality below means the argument, not the file, set the seed
    a = run(base, seed=3, max_trials=9)
    b = run(load_config(base.to_dict() | {"seed": 3}), seed=3, max_trials=9)
    assert a.to_dict() == b.to_dict() and a.seed == 3 and a.max_trials == 9


# ----------------------------------------------------------------- warnings


def test_historical_settings_are_warned_about_once(example_config_path):
    cfg = load_config(load_config(example_config_path).to_dict() | {"historical_data": "old.csv", "historical_in_safety_fit": True})
    log = run(cfg, max_trials=2)
    assert log.warnings == [
        {"trial": None, "text": "historical_data is set but not used in simulation runs; the run starts cold."},
        {"trial": None, "text": "historical_in_safety_fit is true but not used in simulation runs; the run starts cold."},
    ]


def test_time_budget_is_ignored_in_simulation_runs(example_config_path):
    # on the computer's clock, a budget this small would be used up after the first trial
    cfg = load_config(load_config(example_config_path).to_dict() | {"time_budget": 1e-9})
    log = run(cfg, max_trials=2)
    assert log.warnings == [{"trial": None, "text": "time_budget is not used in simulation runs; it applies at a plant."}]
    assert [e["stop_signals"]["budget_used"] for e in log.after_trial] == [False, True]  # trials only


def test_the_run_does_not_depend_on_the_global_default_dtype(example_config_path):
    cfg = load_config(example_config_path)
    ref = run(cfg, max_trials=9)  # tests run with a float64 default (conftest)
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        log = run(cfg, max_trials=9)
        assert torch.get_default_dtype() == torch.float32  # run_bo leaves the global default alone
    finally:
        torch.set_default_dtype(before)
    assert log.to_dict() == ref.to_dict()  # every tensor is float64 by itself


def test_u0_violation_and_empty_safe_set_are_warnings_and_the_run_continues(example_config_path):
    cfg = load_config(example_config_path)
    over = {k: {"load": 100.6 + 0.1 * k} for k in range(1, 8)}  # every initial reading over the limit
    log = run(cfg, max_trials=9, overrides=over)
    texts = {(w["trial"], w["text"]) for w in log.warnings}
    assert (1, "The known safe start did not measure as safe (load: measured 100.7, limit 100). Check before continuing.") in texts
    assert log.after_trial[0]["u0_check"]["violated"][0]["constraint"] == "load"
    assert log.trials[7].mode == SAFE_SET_EMPTY and log.trials[7].setting == cfg.u0
    assert (8, "Empty safe set: no candidate passed the safety filter; proposing u0.") in texts
    assert log.after_trial[7]["u0_check"] == {"violated": [], "not_measured": [], "warning": None}  # u0 measured again
    assert log.after_trial[6]["recommendation"]["flag"] == "no_safe_trial"  # no recommendation ...
    assert len(log.trials) == 9 and log.stop_reason == "max_trials"  # ... and the run continues


def test_max_trials_inside_the_initial_phase(example_config_path):
    log = run(load_config(example_config_path), max_trials=3)
    assert len(log.trials) == 3 and log.stop_reason == "max_trials" and log.first_fired["budget_used"] == 3
    assert all(t.mode == INITIAL for t in log.trials) and "load" not in log.after_trial[-1]["gp_params"]


# ----------------------------------------------------------------- missing and invalid values


def test_i_missing_and_invalid_values_in_a_run(example_config_path):
    cfg = load_config(example_config_path)
    log = run(cfg, max_trials=12, overrides={3: {"quality": None}, 10: {"cost": -0.5}})
    assert log.trials[2].outputs["quality"] is None and log.trials[2].flags["not_measured"] == ["quality"]
    assert log.trials[9].outputs["cost"] is None
    assert log.warnings == [
        {"trial": 10, "text": "Trial 10: cost value -0.5 rejected (must be > 0 because the output is log-transformed; "
         "re-enter it or use None to mark it missing); recorded as missing."}
    ]
    assert len(log.trials) == 12 and log.stop_reason == "max_trials"  # the run continues


# ----------------------------------------------------------------- failed fits


def test_j_objective_refit_failure_reuses_the_previous_hyperparameters(example_config_path, monkeypatch):
    cfg = load_config(example_config_path)
    failing = {"now": False}
    real_mll_fit, real_std = fitting.fit_gpytorch_mll, loop.fit_standard_gp

    def flaky(mll, **kw):
        if failing["now"]:
            raise ModelFittingError("forced failure")
        return real_mll_fit(mll, **kw)

    def std(config, ts, previous):  # fail only the objective refit after trial 10
        failing["now"] = ts.output == "cost" and ts.ids[-1] == 10
        try:
            return real_std(config, ts, previous)
        finally:
            failing["now"] = False

    monkeypatch.setattr(fitting, "fit_gpytorch_mll", flaky)
    monkeypatch.setattr(loop, "fit_standard_gp", std)
    log = run(cfg, max_trials=12)
    before, at = log.after_trial[8]["gp_params"]["cost"], log.after_trial[9]["gp_params"]["cost"]
    assert at["status"] == "fallback" and log.after_trial[10]["gp_params"]["cost"]["status"] == "fitted"
    assert at["lengthscale"] == before["lengthscale"] and at["mean_constant"] == before["mean_constant"]
    assert [w["trial"] for w in log.warnings] == [10] and "previous trial's hyperparameters" in log.warnings[0]["text"]
    assert len(log.trials) == 12 and log.stop_reason == "max_trials"  # the run continues


def test_j_one_off_hard_fit_failure_stops_bo_with_the_reason(example_config_path, monkeypatch):
    cfg = load_config(example_config_path)
    real = fitting.fit_gpytorch_mll

    def hard_fails(mll, **kw):
        if isinstance(mll.model.covar_module, ScaleKernel):  # hard-constraint GPs only
            raise ModelFittingError("forced failure")
        return real(mll, **kw)

    monkeypatch.setattr(fitting, "fit_gpytorch_mll", hard_fails)
    log = run(cfg)
    assert log.stop_reason == "bo_cannot_start" and len(log.trials) == 7
    assert log.warnings == [{"trial": 7, "text": "BO cannot start: load: all 5 fit start(s) failed."}]


# ----------------------------------------------------------------- degenerate hard-constraint readings


def test_r_equal_hard_readings_still_fit_with_delta_as_scale(example_config_path):
    cfg = load_config(example_config_path)
    log = run(cfg, max_trials=9, overrides={k: {"load": 75.0} for k in range(1, 8)})
    params = log.after_trial[6]["gp_params"]["load"]
    assert params["y_std0"] == cfg.delta("load") == 0.5 and params["y_mean0"] == 75.0
    assert log.stop_reason == "max_trials" and all(t.mode in BO_MODES for t in log.trials[7:]) and log.warnings == []


def test_r_fewer_than_two_readings_stop_bo_with_the_reason(example_config_path):
    cfg = load_config(example_config_path)
    log = run(cfg, overrides={k: {"load": None} for k in range(2, 8)})
    assert log.stop_reason == "bo_cannot_start" and len(log.trials) == 7
    assert log.warnings == [{"trial": 7, "text": "BO cannot start: load: only 1 measured value(s); BO needs at least 2."}]


# ----------------------------------------------------------------- maximise mirrors minimise


def test_l_maximise_recommends_the_same_setting_as_minimise(make_config):
    def raw_objective(c):
        c["outputs"][0]["transform"] = "none"  # a log transform can't take a flipped sign

    def flipped(c):
        raw_objective(c)
        c["objective"].update(direction="maximise", target=-c["objective"]["target"])

    lo, hi = load_config(make_config(edit=raw_objective)), load_config(make_config(edit=flipped))
    a, b = run(lo, max_trials=14), run(hi, max_trials=14)
    ra, rb = a.after_trial[-1]["recommendation"], b.after_trial[-1]["recommendation"]
    assert ra["trial"] == rb["trial"] is not None
    for k in lo.knob_names:
        assert ra["setting"][k] == pytest.approx(rb["setting"][k], abs=1e-6 * (lo.search_box[k][1] - lo.search_box[k][0]))
    assert [t.mode for t in a.trials] == [t.mode for t in b.trials]


# ----------------------------------------------------------------- any number of constraints


@pytest.mark.parametrize(
    "edit",
    [lambda c: c["constraints"].pop(1), lambda c: c["constraints"].pop(0), lambda c: c.update(constraints=[])],
    ids=["(c) 0 hard", "(c′) 0 soft", "(c′) 0 soft, 0 hard"],
)
def test_c_runs_with_any_number_of_constraints(make_config, edit):
    cfg = load_config(make_config(edit=edit))
    log = run(cfg, max_trials=10)
    assert log.stop_reason == "max_trials" and len(log.trials) == 10
    assert all(in_box(t.setting, cfg.search_box) for t in log.trials)
    assert all(t.proposal["optimizer_error"] is None for t in log.trials[5:])
    assert all(t.mode in BO_MODES for t in log.trials[5:])
    if not cfg.hard_constraints:
        assert log.overrun_risk is None and all(t.mode != "explore" for t in log.trials)


# ----------------------------------------------------------------- optional stopping

TARGET = 1.1  # reached by this toy run in the BO phase; the example's own target, below the bowl's floor, is not


def with_target(cfg, target):
    d = cfg.to_dict()
    d["objective"]["target"] = target  # only signal 1 uses the target: the run itself is unchanged
    return load_config(d)


def first_active(log, name):
    """The first trial whose logged stop signals show ``name`` active."""
    return next((e["trial"] for e in log.after_trial if name in fired(e["stop_signals"])), None)


@pytest.fixture(scope="module")
def full():
    """The default, no ``stop_on``: the run uses the configuration's whole budget."""
    cfg = with_target(load_config(EXAMPLE_CONFIG), TARGET)
    return cfg, run_bo(cfg, ToySimulator(cfg, noise_seed=1), seed=0)


def test_by_default_the_run_uses_the_whole_budget_and_logs_when_each_signal_first_fired(full):
    cfg, log = full
    n = cfg.settings.max_trials
    assert log.stop_reason == "max_trials" and len(log.trials) == log.max_trials == n and log.stopped_proposal is None
    assert log.first_fired == {name: first_active(log, name) for name in SIGNALS}
    assert log.first_fired["budget_used"] == n
    assert all(7 < log.first_fired[name] < n for name in STOP_ON)  # all three fire in the BO phase


@pytest.mark.parametrize("signal", ["target_reached", "stagnation"])
def test_stop_on_ends_the_run_at_the_trial_the_signal_fires(full, signal):
    cfg, whole = full
    k = whole.first_fired[signal]
    log = run_bo(cfg, ToySimulator(cfg, noise_seed=1), seed=0, stop_on=(signal,))
    assert log.stop_reason == signal and len(log.trials) == len(log.after_trial) == k
    assert log.first_fired == {n: t if t is not None and t <= k else None for n, t in whole.first_fired.items()}
    assert log.stopped_proposal is None
    # stopping changes nothing before it: the same trials and reports as the full run's first k
    assert log.to_dict()["trials"] == whole.to_dict()["trials"][:k] and log.after_trial == whole.after_trial[:k]


def test_little_left_to_gain_stops_before_its_proposal_is_simulated(full):
    cfg, whole = full
    k = whole.first_fired["little_left_to_gain"]
    sim = ToySimulator(cfg, noise_seed=1)
    log = run_bo(cfg, sim, seed=0, stop_on=("little_left_to_gain",))
    assert log.stop_reason == "little_left_to_gain" and log.first_fired["little_left_to_gain"] == k
    assert len(log.trials) == len(log.after_trial) == sim.calls == k - 1  # the proposal is not a trial
    ran = whole.trials[k - 1]  # the same proposal, run in the full run
    assert log.stopped_proposal == {"trial": k, "setting": ran.setting, "mode": ran.mode, "proposal": ran.proposal}
    assert log.stopped_proposal["proposal"]["little_left_to_gain"]["active"]
    assert log.to_dict()["trials"] == whole.to_dict()["trials"][: k - 1]
    json.dumps(log.to_dict(), allow_nan=False)


def test_with_several_signals_listed_the_first_to_fire_ends_the_run(full):
    cfg, whole = full
    k = whole.first_fired["target_reached"]
    assert k < min(whole.first_fired["stagnation"], whole.first_fired["little_left_to_gain"] - 1)
    log = run_bo(cfg, ToySimulator(cfg, noise_seed=1), seed=0, stop_on=STOP_ON)
    assert log.stop_reason == "target_reached" and len(log.trials) == k


def test_target_reached_in_the_initial_phase_ends_the_run_there(example_config_path):
    cfg = with_target(load_config(example_config_path), 2.0)  # u0 already beats it, constraints met
    log = run_bo(cfg, ToySimulator(cfg, noise_seed=1), seed=0, stop_on=("target_reached",))
    assert log.stop_reason == "target_reached" and len(log.trials) == 1 and log.first_fired["target_reached"] == 1
    assert "load" not in log.after_trial[-1]["gp_params"]  # no hard-constraint fit was reached


def test_stop_on_takes_only_the_three_signals(example_config_path):
    with pytest.raises(ValueError, match="budget_used"):
        run_bo(example_config_path, lambda s: {}, seed=0, stop_on=("budget_used",))
    with pytest.raises(TypeError):
        run_bo(example_config_path, lambda s: {}, seed=0, stop_on="stagnation")


def test_max_trials_takes_an_integer_of_at_least_one(example_config_path):
    with pytest.raises(ValueError, match="max_trials"):
        run_bo(example_config_path, lambda s: {}, seed=0, max_trials=0)
    with pytest.raises(TypeError, match="max_trials"):
        run_bo(example_config_path, lambda s: {}, seed=0, max_trials=2.5)


# ----------------------------------------------------------------- the two halves of a trial


def test_run_driven_one_trial_at_a_time_gives_the_same_log_as_run_bo(example_config_path):
    # a caller can drive the run itself: next_setting, measure, record_trial
    cfg = load_config(example_config_path)
    ref = run(cfg, max_trials=9)
    r = Run(replace(cfg, settings=replace(cfg.settings, max_trials=9)))
    sim = ToySimulator(cfg, noise_seed=1)
    for trial in range(1, 10):
        setting, mode, proposal_log = r.next_setting(trial)
        r.record_trial(trial, setting, sim(setting), mode, proposal_log)
    assert r.finish("max_trials").to_dict() == ref.to_dict()
    with pytest.raises(ValueError, match="the next trial is 10"):
        r.next_setting(12)
