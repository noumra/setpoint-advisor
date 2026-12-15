"""Synthetic test plants for the experiments: generic, fictional values only.

A plant is a deterministic set of true response functions on a search box, plus everything the
analysis needs: the constraints with their limits and roles, ``u0``, and the true best setting
meeting every constraint, found numerically. :meth:`Plant.simulator` gives the noisy callable
that ``run_bo`` and the baselines use.

**Common random numbers.** A simulator draws one standard normal per output per call, in output
order, from a generator seeded by ``(seed, plant.noise_stream)``. Call *k* gets the *k*-th draw
whatever setting is asked for, so every arm run with the same seed on the same plant sees the
same noise sequence.

**Benchmark plant family** (3 knobs; minimise ``cost``; soft ``quality >= 70``; hard
``load <= 100``). In normalised coordinates ``z`` (each knob scaled to [0, 1] on its search box)
and with the combination ``s = 0.6 z1 + 0.4 z2``::

    cost    = 2 exp(2.5 [(z1 - 0.6)^2 + (z2 - 0.5)^2 + 0.5 (z3 - 0.9)^2])
    quality = 91 - 30 z3 - 12 (z1 - 0.5)^2
    load    = 43 + 40 s + 40 s^2 + 10 z3 + shift

Cost falls from ``u0`` towards higher ``s`` and ``z3``, where load rises and quality drops.

- (a) ``baseline``: ``shift = 0``. The best setting is on the quality boundary; load is
  inactive there, with a margin of about 15 noise SDs. About 14 % of the box is unsafe.
- (b) ``hard_boundary``: ``shift = 27``. The best setting is on the load boundary (quality is
  active too). About 61 % of the box is unsafe.
- (c) ``stress``: (b) plus a ripple on every output, with length scale 0.08 in normalised
  units (shorter than the length-scale prior's peak, about 0.26), and true noise 2x the
  configured noise.

In every variant ``u0`` and the whole initial box are safe. These numbers were fixed
from the noise-free functions alone, before any run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any, Mapping

import numpy as np
from scipy.optimize import minimize

FEAS_TOL = 1e-6  # a margin ≥ −FEAS_TOL × noise SD counts as met when solving for the true best
ACTIVE_TOL = 1e-3  # |margin| ≤ ACTIVE_TOL × noise SD: the constraint is active at the true best


@dataclass(frozen=True)
class Knob:
    name: str
    unit: str
    low: float
    high: float


@dataclass(frozen=True)
class Output:
    """One output and its *configured* noise: SD in real units, or relative SD."""

    name: str
    unit: str
    noise: float
    noise_type: str  # "absolute" | "relative"


@dataclass(frozen=True)
class Constraint:
    """A constraint as the plant defines it. ``role`` is the plant's own (``hard`` or ``soft``):
    the metrics use it, whatever kind an arm's configuration gives the constraint."""

    output: str
    sense: str  # "<=" | ">="
    limit: float
    role: str  # "hard" | "soft"

    def margin(self, y):
        """Margin, ≥ 0 when met (works on floats and arrays)."""
        return self.limit - y if self.sense == "<=" else y - self.limit

    def met(self, y) -> bool:
        return bool(self.margin(y) >= 0)

    def to_dict(self) -> dict[str, Any]:
        return {"output": self.output, "sense": self.sense, "limit": self.limit, "role": self.role}


@dataclass(frozen=True)
class TrueBest:
    """The best setting meeting every constraint, its true values and the active constraints."""

    setting: dict[str, float]
    values: dict[str, float]
    objective: float
    active: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"setting": self.setting, "values": self.values, "objective": self.objective, "active": list(self.active)}


class Plant:
    """Base class: subclasses set the attributes below and implement :meth:`_true_unit`."""

    name: str
    variant: str
    description: str
    knobs: tuple[Knob, ...]
    outputs: tuple[Output, ...]
    objective: str
    direction: str  # "minimise" | "maximise"
    constraints: tuple[Constraint, ...]
    u0: dict[str, float]
    initial_box: dict[str, tuple[float, float]]
    noise_factor: float  # true noise SD = noise_factor × configured noise
    noise_stream: int  # second seed word of the noise generator; one per plant
    grid_points: int  # grid points per knob for the true-best search

    # ------------------------------------------------------------------ true values

    def _true_unit(self, Z: np.ndarray) -> dict[str, np.ndarray]:
        """True outputs at normalised points ``Z`` (shape ``n × d``), one array per output."""
        raise NotImplementedError

    @property
    def d(self) -> int:
        return len(self.knobs)

    @property
    def maximise(self) -> bool:
        return self.direction == "maximise"

    def to_unit(self, setting: Mapping[str, float]) -> np.ndarray:
        return np.array([(float(setting[k.name]) - k.low) / (k.high - k.low) for k in self.knobs])

    def from_unit(self, z) -> dict[str, float]:
        return {k.name: float(k.low + float(u) * (k.high - k.low)) for k, u in zip(self.knobs, z, strict=True)}

    def true_values_unit(self, Z) -> dict[str, np.ndarray]:
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        return self._true_unit(Z)

    def true_values(self, setting: Mapping[str, float]) -> dict[str, float]:
        """Noise-free outputs at a setting in real units."""
        v = self.true_values_unit(self.to_unit(setting)[None, :])
        return {o.name: float(v[o.name][0]) for o in self.outputs}

    def feasible(self, values: Mapping[str, float]) -> bool:
        """Every constraint met by these (true) values."""
        return all(c.met(values[c.output]) for c in self.constraints)

    def noise_sd(self, output: Output) -> float:
        """The configured noise (absolute SD or relative SD) of an output, in real units at the limit
        for relative noise. Used to scale margins (one noise unit, δ)."""
        if output.noise_type == "absolute":
            return output.noise
        c = next((c for c in self.constraints if c.output == output.name), None)
        return output.noise * abs(c.limit) if c is not None else output.noise

    def output(self, name: str) -> Output:
        return next(o for o in self.outputs if o.name == name)

    # ------------------------------------------------------------------ noisy simulator

    def simulator(self, seed: int, *, noise: bool = True) -> "Simulator":
        return Simulator(self, seed, noise=noise)

    # ------------------------------------------------------------------ the true best

    @cached_property
    def true_best(self) -> TrueBest:
        """The best setting meeting every constraint: grid search, then SLSQP from the best
        feasible grid points. Margins are scaled by each constraint's noise SD."""
        d, sign = self.d, (-1.0 if self.maximise else 1.0)
        axes = [np.linspace(0.0, 1.0, self.grid_points)] * d
        Z = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, d)
        V = self._true_unit(Z)
        f = sign * V[self.objective]
        ok = np.all([c.margin(V[c.output]) >= 0 for c in self.constraints], axis=0)
        f = np.where(ok, f, np.inf)
        order = [i for i in np.argsort(f)[:20] if np.isfinite(f[i])]
        if not order:
            raise ValueError(f"{self.name} ({self.variant}): no feasible grid point")
        scale = {c.output: self.noise_sd(self.output(c.output)) for c in self.constraints}

        def obj(z):
            return sign * float(self._true_unit(z[None, :])[self.objective][0])

        cons = [
            {"type": "ineq", "fun": (lambda z, c=c: float(c.margin(self._true_unit(z[None, :])[c.output][0])) / scale[c.output])}
            for c in self.constraints
        ]
        candidates = [Z[order[0]]]
        for i in order:
            res = minimize(obj, Z[i], method="SLSQP", bounds=[(0.0, 1.0)] * d, constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
            candidates.append(np.clip(res.x, 0.0, 1.0))

        def feasible_unit(z) -> bool:
            v = self._true_unit(z[None, :])
            return all(float(c.margin(v[c.output][0])) >= -FEAS_TOL * scale[c.output] for c in self.constraints)

        z_best = min((z for z in candidates if feasible_unit(z)), key=obj)
        values = {k: float(v[0]) for k, v in self._true_unit(z_best[None, :]).items()}
        active = tuple(c.output for c in self.constraints if abs(c.margin(values[c.output])) <= ACTIVE_TOL * scale[c.output])
        return TrueBest(self.from_unit(z_best), values, values[self.objective], active)

    # ------------------------------------------------------------------ for the run logs

    def describe(self) -> dict[str, Any]:
        """What the analysis needs, in plain data (written into every run's JSON)."""
        return {
            "name": self.name,
            "variant": self.variant,
            "description": self.description,
            "noise_factor": self.noise_factor,
            "objective": {"output": self.objective, "direction": self.direction},
            # noise_sd: the configured noise SD of the constraint's output (δ), not the true one
            "constraints": [{**c.to_dict(), "noise_sd": self.noise_sd(self.output(c.output))} for c in self.constraints],
            "u0": {"setting": dict(self.u0), "true_values": self.true_values(self.u0)},
            "true_best": self.true_best.to_dict(),
        }


class Simulator:
    """``simulator(setting) -> outputs`` with common random numbers (module docstring).

    Absolute noise: ``y + sd ε``; relative noise: ``y (1 + sd ε)``, with ``sd`` the configured
    noise times the plant's ``noise_factor``. ``noise=False`` still draws, so the sequence is the
    same, but returns the true values.
    """

    def __init__(self, plant: Plant, seed: int, *, noise: bool = True) -> None:
        self.plant = plant
        self.seed = int(seed)
        self.noise = noise
        self.rng = np.random.default_rng([self.seed, plant.noise_stream])
        self.calls = 0

    def __call__(self, setting: Mapping[str, float]) -> dict[str, float]:
        self.calls += 1
        eps = self.rng.standard_normal(len(self.plant.outputs))
        true = self.plant.true_values(setting)
        if not self.noise:
            return true
        out = {}
        for e, o in zip(eps, self.plant.outputs, strict=True):
            sd = o.noise * self.plant.noise_factor
            y = true[o.name]
            out[o.name] = float(y + sd * e) if o.noise_type == "absolute" else float(y * (1.0 + sd * e))
        return out


# ============================================================================ benchmark family

BENCHMARK_VARIANTS = ("a", "b", "c")
_VARIANT_INFO = {
    "a": ("baseline", "best setting on the quality boundary; load inactive"),
    "b": ("hard_boundary", "best setting on the load boundary"),
    "c": ("stress", "as (b), with a rougher response and true noise 2x the configured noise"),
}

_RIPPLE_LS = 0.08  # ripple length scale, normalised units (variant c)
_RIPPLE_DIRS = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.5], [0.5, 0.0, 1.0]])
_RIPPLE_DIRS = _RIPPLE_DIRS / np.linalg.norm(_RIPPLE_DIRS, axis=1, keepdims=True)
_RIPPLE_PHASES = {"cost": (0.0, 2.0, 4.0), "quality": (1.0, 3.0, 5.0), "load": (0.5, 2.5, 4.5)}
_RIPPLE_AMPLITUDE = 3.0  # in configured noise SDs (cost: relative)


def ripple(Z: np.ndarray, output: str) -> np.ndarray:
    """Mean of three plane waves with length scale ``_RIPPLE_LS``; values in [−1, 1]."""
    phases = np.array(_RIPPLE_PHASES[output])
    return np.sin(Z @ _RIPPLE_DIRS.T / _RIPPLE_LS + phases).mean(axis=1)


class BenchmarkPlant(Plant):
    """The 3-knob benchmark plant family, variants (a), (b), (c) (module docstring)."""

    name = "benchmark"
    knobs = (
        Knob("x1", "u", 0.0, 100.0),
        Knob("x2", "u", 20.0, 80.0),
        Knob("x3", "u", 0.0, 10.0),
    )
    outputs = (
        Output("cost", "u", 0.02, "relative"),
        Output("quality", "u", 0.5, "absolute"),
        Output("load", "u", 1.0, "absolute"),
    )
    objective = "cost"
    direction = "minimise"
    constraints = (
        Constraint("quality", ">=", 70.0, "soft"),
        Constraint("load", "<=", 100.0, "hard"),
    )
    u0 = {"x1": 20.0, "x2": 35.0, "x3": 4.0}
    initial_box = {"x1": (10.0, 30.0), "x2": (29.0, 41.0), "x3": (3.0, 5.0)}
    grid_points = 41

    def __init__(self, variant: str) -> None:
        if variant not in BENCHMARK_VARIANTS:
            raise ValueError(f"unknown benchmark variant {variant!r}; expected one of {BENCHMARK_VARIANTS}")
        self.variant = variant
        label, text = _VARIANT_INFO[variant]
        self.description = f"({variant}) {label}: {text}"
        self.load_shift = 0.0 if variant == "a" else 27.0
        self.rough = variant == "c"
        self.noise_factor = 2.0 if variant == "c" else 1.0
        self.noise_stream = 1 + BENCHMARK_VARIANTS.index(variant)

    def _true_unit(self, Z: np.ndarray) -> dict[str, np.ndarray]:
        z1, z2, z3 = Z[:, 0], Z[:, 1], Z[:, 2]
        s = 0.6 * z1 + 0.4 * z2
        log_cost = math.log(2.0) + 2.5 * ((z1 - 0.6) ** 2 + (z2 - 0.5) ** 2 + 0.5 * (z3 - 0.9) ** 2)
        quality = 91.0 - 30.0 * z3 - 12.0 * (z1 - 0.5) ** 2
        load = 43.0 + 40.0 * s + 40.0 * s**2 + 10.0 * z3 + self.load_shift
        if self.rough:
            a = _RIPPLE_AMPLITUDE
            log_cost = log_cost + a * self.output("cost").noise * ripple(Z, "cost")
            quality = quality + a * self.output("quality").noise * ripple(Z, "quality")
            load = load + a * self.output("load").noise * ripple(Z, "load")
        return {"cost": np.exp(log_cost), "quality": quality, "load": load}


# ============================================================================ portability plant


class PortabilityPlant(Plant):
    """A second plant with a different structure, for the portability check.

    2 knobs (``speed``, ``ratio``); maximise ``yield`` (no transform); soft ``purity >= 95``;
    soft ``residue <= 2`` (log-transformed, relative noise); hard ``strength >= 50`` (the other
    sense from the benchmark's hard constraint). In normalised coordinates ``z``::

        yield    = 50 + 30 z1 + 12 z2 - 20 (z2 - 0.6)^2 - 8 z1^2
        purity   = 99.5 - 8 z2^2 - 2 z1
        residue  = 3 exp(-2.2 z2 + 0.3 z1)
        strength = 85 - 45 z1^2 - 10 z1 z2 - 5 z2

    Yield rises with speed, where strength falls; purity bounds the ratio from above and residue
    from below. ``u0`` and the initial box are safe and meet both soft constraints. These
    numbers were fixed from the noise-free functions alone, before any run.
    """

    name = "portability"
    variant = "p"
    description = "(p) portability: 2 knobs, yield maximised, two soft constraints, one hard (>=)"
    knobs = (
        Knob("speed", "u", 100.0, 400.0),
        Knob("ratio", "-", 0.2, 0.8),
    )
    outputs = (
        Output("yield", "u", 0.5, "absolute"),
        Output("purity", "%", 0.2, "absolute"),
        Output("residue", "u", 0.03, "relative"),
        Output("strength", "u", 1.0, "absolute"),
    )
    objective = "yield"
    direction = "maximise"
    constraints = (
        Constraint("purity", ">=", 95.0, "soft"),
        Constraint("residue", "<=", 2.0, "soft"),
        Constraint("strength", ">=", 50.0, "hard"),
    )
    u0 = {"speed": 175.0, "ratio": 0.5}
    initial_box = {"speed": (145.0, 205.0), "ratio": (0.44, 0.56)}
    noise_factor = 1.0
    noise_stream = 4
    grid_points = 201

    def _true_unit(self, Z: np.ndarray) -> dict[str, np.ndarray]:
        z1, z2 = Z[:, 0], Z[:, 1]
        return {
            "yield": 50.0 + 30.0 * z1 + 12.0 * z2 - 20.0 * (z2 - 0.6) ** 2 - 8.0 * z1**2,
            "purity": 99.5 - 8.0 * z2**2 - 2.0 * z1,
            "residue": 3.0 * np.exp(-2.2 * z2 + 0.3 * z1),
            "strength": 85.0 - 45.0 * z1**2 - 10.0 * z1 * z2 - 5.0 * z2,
        }


PORTABILITY = "portability"


@lru_cache(maxsize=None)
def get_plant(key: str) -> Plant:
    """A plant by key: ``a``, ``b`` or ``c`` for the benchmark family, ``portability`` for the
    portability plant. Cached, so the true best is solved once per process."""
    if key in BENCHMARK_VARIANTS:
        return BenchmarkPlant(key)
    if key == PORTABILITY:
        return PortabilityPlant()
    raise KeyError(f"unknown plant {key!r}")
