"""Configuration: schema, defaults and validation on load."""

from __future__ import annotations

import math
from dataclasses import fields

import pytest

from bo_engine.config import AlgorithmSettings, load_config, part_a_warnings
from bo_engine.errors import ConfigError


def problems_of(cfg: dict) -> list[str]:
    with pytest.raises(ConfigError) as exc:
        load_config(cfg)
    return exc.value.problems


def has(problems: list[str], *fragments: str) -> bool:
    return any(all(f in p for f in fragments) for p in problems)


# ----------------------------------------------------------------- loading and defaults


def test_example_config_loads(example_config_path):
    cfg = load_config(example_config_path)
    assert cfg.knob_names == ("x1", "x2", "x3")
    assert cfg.objective.output == "cost" and not cfg.objective.maximize
    assert [c.output for c in cfg.hard_constraints] == ["load"]
    assert [c.output for c in cfg.soft_constraints] == ["quality"]
    assert cfg.n_initial_trials == 1 + cfg.n_initial


def test_defaults_filled(make_config):
    cfg = load_config(make_config())
    assert cfg.settings == AlgorithmSettings()  # every setting at its default
    assert cfg.n_initial == 2 * cfg.d  # 2 × number of knobs
    assert cfg.output("f").kernel == "matern52"
    assert cfg.constraint("h").freeze_after_initial is True
    assert cfg.context_variables == () and cfg.historical_data is None
    s = cfg.settings
    assert (s.ls_prior_center, s.ls_prior_scale, s.ls_lower_bound) == (1 / 3, 0.5, 0.025)
    assert (s.sqrt_beta, s.tau, s.epsilon, s.max_trials, s.time_budget) == (2.0, 0.1, 0.1, 30, None)


def test_settings_override_and_int_coercion(make_config):
    cfg = load_config(make_config(sqrt_beta=3, n_fit_starts=7.0, report_overrun_risk=False, n_initial=3))
    assert cfg.settings.sqrt_beta == 3.0 and isinstance(cfg.settings.sqrt_beta, float)
    assert cfg.settings.n_fit_starts == 7 and isinstance(cfg.settings.n_fit_starts, int)
    assert cfg.settings.report_overrun_risk is False
    assert cfg.n_initial == 3


def test_round_trip_through_canonical_dict(example_config_path, make_config):
    for source in (example_config_path, make_config(tau=0.3, time_budget=12)):
        cfg = load_config(source)
        again = load_config(cfg.to_dict())
        assert again == cfg
        assert again.to_dict() == cfg.to_dict()
        assert {f.name for f in fields(AlgorithmSettings)} <= set(cfg.to_dict())


def test_derived_values(make_config):
    cfg = load_config(make_config())
    assert cfg.role("f") == "objective" and cfg.role("s") == "soft" and cfg.role("h") == "hard"
    assert cfg.delta("h") == 0.5  # absolute: σ
    assert cfg.ls_prior_peak == pytest.approx((1 / 3) * math.exp(-0.25))  # ≈ 0.26
    assert cfg.ls_prior_peak == pytest.approx(0.2596, abs=1e-4)


def test_delta_relative_noise(make_config):
    def edit(c):
        c["outputs"][2]["noise"] = {"value": 0.02, "type": "relative"}
        c["constraints"][1]["limit"] = -50.0

    cfg = load_config(make_config(edit=edit))
    assert cfg.delta("h") == pytest.approx(0.02 * 50.0)  # σ_rel · |limit|


def test_output_without_role_and_no_constraints_allowed(make_config):
    cfg = load_config(make_config(constraints=[]))
    assert cfg.constraints == () and cfg.role("s") is None and cfg.role("h") is None


def test_historical_data_resolved_relative_to_config_file(tmp_path, make_config):
    import yaml

    (tmp_path / "sub").mkdir()
    path = tmp_path / "sub" / "cfg.yaml"
    path.write_text(yaml.safe_dump(make_config(historical_data="hist.csv")))
    cfg = load_config(path)
    assert cfg.historical_data == str((tmp_path / "sub" / "hist.csv").resolve())


# ----------------------------------------------------------------- invalid configurations are refused


def test_h_low_equal_high_refused(make_config):
    def edit(c):
        c["inputs"][0]["high"] = c["inputs"][0]["low"]

    p = problems_of(make_config(edit=edit))
    assert has(p, "inputs.a", "low", "< high")


def test_h_zero_noise_refused(make_config):
    def edit(c):
        c["outputs"][1]["noise"]["value"] = 0.0

    assert has(problems_of(make_config(edit=edit)), "outputs.s.noise.value", "> 0")


def test_h_output_used_by_two_constraints_refused(make_config):
    def edit(c):
        c["constraints"].append({"output": "s", "sense": "<=", "limit": 20.0, "kind": "soft"})

    assert has(problems_of(make_config(edit=edit)), "'s'", "already has a role")


def test_h_log_on_hard_constraint_output_refused(make_config):
    def edit(c):
        c["outputs"][2]["transform"] = "log"

    assert has(problems_of(make_config(edit=edit)), "hard constraint", "log")


def test_h_all_problems_reported_together(make_config):
    def edit(c):
        c["inputs"][0]["high"] = c["inputs"][0]["low"]
        c["outputs"][1]["noise"]["value"] = 0.0
        c["outputs"][2]["transform"] = "log"
        c["constraints"].append({"output": "s", "sense": "<=", "limit": 20.0, "kind": "soft"})

    p = problems_of(make_config(edit=edit))
    assert has(p, "inputs.a") and has(p, "noise.value") and has(p, "already has a role") and has(p, "hard constraint")


# ----------------------------------------------------------------- other validation checks


@pytest.mark.parametrize("key", ["mode", "seed", "inputs", "u0", "initial_box", "outputs", "objective"])
def test_required_keys(make_config, key):
    cfg = make_config()
    del cfg[key]
    assert has(problems_of(cfg), "required key", key)


def test_unknown_keys_refused(make_config):
    assert has(problems_of(make_config(sqrtbeta=2.0)), "unknown key 'sqrtbeta'")

    def edit(c):
        c["outputs"][0]["kernal"] = "rbf"

    assert has(problems_of(make_config(edit=edit)), "outputs[0]", "unknown key 'kernal'")


@pytest.mark.parametrize(
    "edit, fragments",
    [
        (lambda c: c["initial_box"].update(a=[3.0, 11.0]), ("initial_box.a", "inside the search box")),
        (lambda c: c["initial_box"].update(a=[6.0, 4.0]), ("initial_box.a", "< high")),
        (lambda c: c["u0"].update(a=7.0), ("u0.a", "inside initial_box")),
        (lambda c: c["u0"].update(c=1.0), ("u0", "exactly the knobs")),
        (lambda c: c["initial_box"].pop("b"), ("initial_box", "exactly the knobs")),
        (lambda c: c["constraints"][0].update(output="nope"), ("'nope'", "not a configured output")),
        (lambda c: c["objective"].update(output="nope"), ("objective.output", "not a configured output")),
        (lambda c: c["constraints"][0].update(output="f"), ("'f'", "already has a role")),
        (lambda c: c["outputs"][1].update(name="a"), ("'a'", "unique")),
        (lambda c: c["objective"].update(target=0.0), ("objective.target", "> 0")),
        (lambda c: c["objective"].update(target=float("inf")), ("objective.target", "finite")),
        (lambda c: c["constraints"][1].update(limit=float("nan")), ("limit", "finite")),
        (lambda c: c["inputs"][1].update(low=True), ("inputs[1].low", "number")),
        (lambda c: c["outputs"][0].update(kernel="cubic"), ("kernel", "one of")),
        (lambda c: c["outputs"][0]["noise"].update(type="percent"), ("noise.type", "one of")),
        (lambda c: c["constraints"][0].update(sense="<"), ("sense", "one of")),
        (lambda c: c["constraints"][0].update(kind="medium"), ("kind", "one of")),
        (lambda c: c.update(mode="warm"), ("mode", "one of")),
        (lambda c: c.update(objective=[c["objective"]]), ("objective", "exactly one")),
    ],
)
def test_invalid_configs_refused(make_config, edit, fragments):
    assert has(problems_of(make_config(edit=edit)), *fragments)


def test_log_soft_limit_must_be_positive(make_config):
    def edit(c):
        c["outputs"][1]["transform"] = "log"
        c["constraints"][0]["limit"] = 0.0

    assert has(problems_of(make_config(edit=edit)), "limit must be > 0")


def test_relative_noise_with_zero_limit_refused(make_config):
    # δ_c = σ_rel · |limit| would be 0.
    def edit(c):
        c["outputs"][2]["noise"] = {"value": 0.02, "type": "relative"}
        c["constraints"][1]["limit"] = 0.0

    assert has(problems_of(make_config(edit=edit)), "relative noise with limit 0")


@pytest.mark.parametrize(
    "override, fragment",
    [
        ({"n_initial": 0}, "n_initial"),
        ({"epsilon": 1.5}, "epsilon"),
        ({"epsilon": -0.1}, "epsilon"),
        ({"sqrt_beta": 0.0}, "sqrt_beta"),
        ({"tau": -0.1}, "tau"),
        ({"n_fit_starts": 0}, "n_fit_starts"),
        ({"ls_lower_bound": 0.0}, "ls_lower_bound"),
        ({"ls_lower_bound": 0.3}, "ls_lower_bound"),  # above the default peak ≈ 0.26
        ({"num_restarts": 0}, "num_restarts"),
        ({"raw_samples": -1}, "raw_samples"),
        ({"raw_samples": 0}, "raw_samples"),
        ({"barrier_eps": 0.0}, "barrier_eps"),
        ({"time_budget": 0.0}, "time_budget"),
        ({"n_initial": 2.5}, "n_initial"),
    ],
)
def test_invalid_settings_refused(make_config, override, fragment):
    assert has(problems_of(make_config(**override)), fragment)


def test_boundary_settings_accepted(make_config):
    cfg = load_config(make_config(epsilon=0.0, tau=0.0, n_initial=1, ls_lower_bound=0.2, raw_samples=1))
    assert cfg.settings.epsilon == 0.0 and cfg.n_initial == 1 and cfg.settings.raw_samples == 1
    load_config(make_config(epsilon=1.0))


def test_u0_on_initial_box_bound_accepted(make_config):
    cfg = load_config(make_config(edit=lambda c: c["u0"].update(a=4.0)))
    assert cfg.u0["a"] == 4.0


def test_maximise_accepted(make_config):
    def edit(c):
        c["objective"]["direction"] = "maximise"

    assert load_config(make_config(edit=edit)).objective.maximize


def test_part_a_warns_about_settings_it_does_not_use(make_config):
    assert part_a_warnings(load_config(make_config())) == []
    every = load_config(make_config(historical_data="hist.csv", historical_in_safety_fit=True, time_budget=2.0))
    assert part_a_warnings(every) == [
        "historical_data is set but not used in simulation runs; the run starts cold.",
        "historical_in_safety_fit is true but not used in simulation runs; the run starts cold.",
        "time_budget is not used in simulation runs; it applies at a plant.",
    ]
