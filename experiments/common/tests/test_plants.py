"""The benchmark plant family and its configs: geometry, true best, noise and common random numbers."""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from bo_engine import load_config

from common import plants
from common.plants import BENCHMARK_VARIANTS, get_plant
from common.runner import CONFIGS

VARIANTS = BENCHMARK_VARIANTS


def grid(n: int, d: int = 3) -> np.ndarray:
    axes = [np.linspace(0.0, 1.0, n)] * d
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, d)


def delta(plant, output: str) -> float:
    return plant.noise_sd(plant.output(output))


# ----------------------------------------------------------------- configs agree with the plant


@pytest.mark.parametrize("name, load_kind", [("safe_bo.yaml", "hard"), ("constrained_bo.yaml", "soft")])
def test_config_matches_the_plant(name, load_kind):
    cfg, p = load_config(CONFIGS / name), get_plant("a")
    assert [(i.name, i.low, i.high) for i in cfg.inputs] == [(k.name, k.low, k.high) for k in p.knobs]
    assert cfg.u0 == p.u0
    assert {k: tuple(v) for k, v in cfg.initial_box.items()} == p.initial_box
    assert [(o.name, o.noise.value, o.noise.type) for o in cfg.outputs] == [(o.name, o.noise, o.noise_type) for o in p.outputs]
    assert (cfg.objective.output, cfg.objective.direction) == (p.objective, p.direction)
    assert [(c.output, c.sense, c.limit) for c in cfg.constraints] == [(c.output, c.sense, c.limit) for c in p.constraints]
    assert {c.output: c.kind for c in cfg.constraints} == {"quality": "soft", "load": load_kind}
    assert cfg.settings.max_trials == 30


def test_constrained_bo_differs_from_safe_bo_only_in_the_load_kind():
    safe = yaml.safe_load((CONFIGS / "safe_bo.yaml").read_text())
    constrained = yaml.safe_load((CONFIGS / "constrained_bo.yaml").read_text())
    load = next(c for c in safe["constraints"] if c["output"] == "load")
    load["kind"] = "soft"
    assert safe == constrained


def test_objective_target_is_above_the_true_best_of_every_variant():
    target = load_config(CONFIGS / "safe_bo.yaml").objective.target
    assert all(get_plant(v).true_best.objective < target < get_plant(v).true_values(get_plant(v).u0)["cost"] for v in VARIANTS)


# ----------------------------------------------------------------- geometry of the variants


@pytest.mark.parametrize("variant", VARIANTS)
def test_true_best_is_feasible_and_not_beaten_by_a_dense_sample(variant):
    p = get_plant(variant)
    tb = p.true_best
    for c in p.constraints:
        assert c.margin(tb.values[c.output]) >= -plants.FEAS_TOL * delta(p, c.output)
    assert tb.values == pytest.approx(p.true_values(tb.setting), rel=1e-12)
    Z = np.random.default_rng(123).random((300_000, 3))
    V = p.true_values_unit(Z)
    ok = np.all([c.margin(V[c.output]) >= 0 for c in p.constraints], axis=0)
    assert ok.sum() > 10_000
    assert V["cost"][ok].min() >= tb.objective * (1 - 1e-9)


def test_a_best_setting_is_on_the_quality_boundary_with_load_inactive():
    p = get_plant("a")
    assert p.true_best.active == ("quality",)
    assert 100.0 - p.true_best.values["load"] >= 10 * delta(p, "load")


@pytest.mark.parametrize("variant", ["b", "c"])
def test_b_and_c_best_setting_is_on_the_load_boundary(variant):
    assert "load" in get_plant(variant).true_best.active


@pytest.mark.parametrize("variant", VARIANTS)
def test_u0_and_the_initial_box_are_safe_and_part_of_the_box_is_not(variant):
    p = get_plant(variant)
    u0 = p.true_values(p.u0)
    assert 100.0 - u0["load"] >= 10 * delta(p, "load")
    assert u0["quality"] >= 70.0
    lo = p.to_unit({k: v[0] for k, v in p.initial_box.items()})
    hi = p.to_unit({k: v[1] for k, v in p.initial_box.items()})
    V = p.true_values_unit(lo + grid(11) * (hi - lo))
    assert np.all(V["load"] <= 100.0) and np.all(V["quality"] >= 70.0)
    unsafe = float(np.mean(p.true_values_unit(grid(41))["load"] > 100.0))
    assert unsafe > 0.10


def test_more_of_the_box_is_unsafe_in_b_than_in_a():
    frac = {v: float(np.mean(get_plant(v).true_values_unit(grid(41))["load"] > 100.0)) for v in "ab"}
    assert frac["b"] > 2 * frac["a"]


@pytest.mark.parametrize("variant", VARIANTS)
def test_load_trades_off_against_cost(variant):
    """From u0, the lowest-cost settings that meet quality need more load than u0; in (b) and (c)
    they are beyond the load limit, so the load constraint costs something."""
    p = get_plant(variant)
    V = p.true_values_unit(grid(41))
    q_ok = V["quality"] >= 70.0
    i = np.flatnonzero(q_ok)[np.argmin(V["cost"][q_ok])]
    assert V["load"][i] > p.true_values(p.u0)["load"]
    if variant in "bc":
        assert V["load"][i] > 100.0 and V["cost"][i] < p.true_best.objective


def test_c_is_b_with_a_ripple_shorter_than_the_prior_length_scale():
    b, c = get_plant("b"), get_plant("c")
    assert plants._RIPPLE_LS < load_config(CONFIGS / "safe_bo.yaml").ls_prior_peak
    Z = grid(21)
    Vb, Vc = b.true_values_unit(Z), c.true_values_unit(Z)
    for name in ("quality", "load"):
        diff = np.abs(Vc[name] - Vb[name])
        assert diff.max() <= 3 * delta(b, name) + 1e-9 and diff.max() > delta(b, name)
    ratio = np.abs(np.log(Vc["cost"] / Vb["cost"]))
    assert ratio.max() <= 3 * 0.02 + 1e-12 and ratio.max() > 0.02
    assert (c.noise_factor, b.noise_factor, get_plant("a").noise_factor) == (2.0, 1.0, 1.0)


# ----------------------------------------------------------------- noise and common random numbers


def residuals(plant, out, true):
    """Standardised noise draws: (y − true)/sd, or (y/true − 1)/sd for relative noise."""
    res = []
    for o in plant.outputs:
        sd = o.noise * plant.noise_factor
        r = out[o.name] - true[o.name] if o.noise_type == "absolute" else out[o.name] / true[o.name] - 1.0
        res.append(r / sd)
    return res


def test_same_seed_same_noise_sequence_at_any_setting():
    p = get_plant("b")
    s1, s2 = p.simulator(5), p.simulator(5)
    rng = np.random.default_rng(0)
    for _ in range(10):
        x1 = p.from_unit(rng.random(3))
        x2 = p.from_unit(rng.random(3))
        r1 = residuals(p, s1(x1), p.true_values(x1))
        r2 = residuals(p, s2(x2), p.true_values(x2))
        assert r1 == pytest.approx(r2, abs=1e-9)
    s3 = p.simulator(6)
    assert residuals(p, s3(p.u0), p.true_values(p.u0)) != pytest.approx(residuals(p, p.simulator(5)(p.u0), p.true_values(p.u0)))


def test_noise_free_simulator_still_draws_the_sequence():
    """``noise=False`` returns the true values but still draws, so call k keeps the k-th draw."""
    p = get_plant("a")
    quiet, noisy = p.simulator(3, noise=False), p.simulator(3)
    assert quiet(p.u0) == p.true_values(p.u0)
    noisy(p.u0)
    quiet.noise = True
    assert quiet(p.u0) == noisy(p.u0)
    assert quiet.calls == noisy.calls == 2


@pytest.mark.parametrize("variant", VARIANTS)
def test_noise_sd_is_the_configured_noise_times_the_factor(variant):
    p = get_plant(variant)
    sim, true = p.simulator(11), p.true_values(p.u0)
    R = np.array([residuals(p, sim(p.u0), true) for _ in range(4000)])
    assert R.mean(axis=0) == pytest.approx([0, 0, 0], abs=0.06)
    assert R.std(axis=0) == pytest.approx([1, 1, 1], rel=0.05)


def test_scalar_and_vectorised_true_values_agree():
    p = get_plant("c")
    Z = np.random.default_rng(1).random((5, 3))
    V = p.true_values_unit(Z)
    for i, z in enumerate(Z):
        one = p.true_values(p.from_unit(z))
        assert one == pytest.approx({k: v[i] for k, v in V.items()}, rel=1e-12)


# ----------------------------------------------------------------- the portability plant


def test_portability_config_matches_the_plant():
    cfg, p = load_config(CONFIGS / "portability_safe_bo.yaml"), get_plant(plants.PORTABILITY)
    assert [(i.name, i.low, i.high) for i in cfg.inputs] == [(k.name, k.low, k.high) for k in p.knobs]
    assert cfg.u0 == p.u0 and {k: tuple(v) for k, v in cfg.initial_box.items()} == p.initial_box
    assert [(o.name, o.noise.value, o.noise.type) for o in cfg.outputs] == [(o.name, o.noise, o.noise_type) for o in p.outputs]
    assert (cfg.objective.output, cfg.objective.direction) == (p.objective, p.direction) == ("yield", "maximise")
    assert [(c.output, c.sense, c.limit, c.kind) for c in cfg.constraints] == [(c.output, c.sense, c.limit, c.role) for c in p.constraints]
    assert [c.kind for c in cfg.constraints].count("soft") == 2 and [c.kind for c in cfg.constraints].count("hard") == 1
    assert cfg.output("residue").is_log and cfg.settings.max_trials == 30
    assert not set(cfg.output_names) & {o.name for o in get_plant("a").outputs}  # differently named outputs
    assert p.true_values(p.u0)["yield"] < cfg.objective.target < p.true_best.objective


def test_portability_geometry():
    p = get_plant(plants.PORTABILITY)
    tb = p.true_best
    assert "strength" in tb.active  # the best setting is on the hard boundary
    for c in p.constraints:
        assert c.margin(tb.values[c.output]) >= -plants.FEAS_TOL * delta(p, c.output)
    V = p.true_values_unit(grid(201, d=2))
    assert np.mean(V["strength"] < 50.0) > 0.10  # part of the box is unsafe
    assert np.mean(V["purity"] < 95.0) > 0.10 and np.mean(V["residue"] > 2.0) > 0.10  # each soft constraint binds somewhere
    ok = np.all([c.margin(V[c.output]) >= 0 for c in p.constraints], axis=0)
    assert V["yield"][ok].max() <= tb.objective * (1 + 1e-9)  # maximised: nothing feasible beats it
    u0 = p.true_values(p.u0)
    assert all(c.margin(u0[c.output]) >= 10 * delta(p, c.output) for c in p.constraints)
    lo = p.to_unit({k: v[0] for k, v in p.initial_box.items()})
    hi = p.to_unit({k: v[1] for k, v in p.initial_box.items()})
    Vi = p.true_values_unit(lo + grid(21, d=2) * (hi - lo))
    assert all(np.all(c.margin(Vi[c.output]) >= 0) for c in p.constraints)


def test_portability_noise():
    p = get_plant(plants.PORTABILITY)
    sim, true = p.simulator(2), p.true_values(p.u0)
    R = np.array([residuals(p, sim(p.u0), true) for _ in range(4000)])
    assert R.std(axis=0) == pytest.approx([1, 1, 1, 1], rel=0.05)
    assert p.noise_stream not in {get_plant(v).noise_stream for v in VARIANTS}
