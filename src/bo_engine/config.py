"""Configuration: schema, defaults and validation on load.

A configuration is read from YAML (or a dict) into frozen dataclasses. The algorithm
settings are flat top-level keys. Every problem found is reported together
in one :class:`ConfigError`; the engine refuses to start until all are fixed.
"""

from __future__ import annotations

import math
import numbers
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import yaml

from .errors import ConfigError

MODES = ("cold_start", "running_plant")
TRANSFORMS = ("log", "none")
NOISE_TYPES = ("absolute", "relative")
KERNELS = ("matern52", "matern32", "rbf")
DIRECTIONS = ("minimise", "maximise")
SENSES = ("<=", ">=")
KINDS = ("hard", "soft")


# --------------------------------------------------------------------------- dataclasses


@dataclass(frozen=True)
class InputSpec:
    """One knob; ``low``/``high`` form the search box."""

    name: str
    unit: str
    low: float
    high: float


@dataclass(frozen=True)
class NoiseSpec:
    """Fixed measurement noise of one recorded result."""

    value: float
    type: str  # "absolute" | "relative"


@dataclass(frozen=True)
class OutputSpec:
    """One measured output."""

    name: str
    unit: str
    transform: str  # "log" | "none"
    noise: NoiseSpec
    kernel: str = "matern52"
    source: str | None = None

    @property
    def is_log(self) -> bool:
        return self.transform == "log"


@dataclass(frozen=True)
class ObjectiveSpec:
    """The single objective."""

    output: str
    direction: str  # "minimise" | "maximise"
    target: float

    @property
    def maximize(self) -> bool:
        return self.direction == "maximise"


@dataclass(frozen=True)
class ConstraintSpec:
    """One constraint; identified by its output, which has at most one role."""

    output: str
    sense: str  # "<=" | ">="
    limit: float
    kind: str  # "hard" | "soft"
    freeze_after_initial: bool = True  # used by hard constraints only

    @property
    def is_hard(self) -> bool:
        return self.kind == "hard"


@dataclass(frozen=True)
class ContextVarSpec:
    """A recorded (not modelled) context variable."""

    name: str
    unit: str


@dataclass(frozen=True)
class AlgorithmSettings:
    """Every algorithm setting, with its default."""

    ls_prior_center: float = 1.0 / 3.0  # c of the length-scale prior LogNormal(ln c, s), normalised units
    ls_prior_scale: float = 0.5  # s of that prior
    ls_lower_bound: float = 0.025  # lower bound on every length scale
    n_fit_starts: int = 5  # starts of each hard-constraint GP fit
    refit_noise_multiple: float = 2.0  # a miss beyond this many δ_c triggers a refit of that GP
    historical_in_safety_fit: bool = False  # parsed but not used by run_bo
    sqrt_beta: float = 2.0  # SDs subtracted from the mean margin to get the cautious margin
    tau: float = 0.1  # weight of the log barrier
    epsilon: float = 0.1  # probability of an exploration step
    report_overrun_risk: bool = True
    raw_samples: int = 512  # Sobol points in the candidate set
    n_perturb_small: int = 8  # small perturbations per safe trial
    perturb_small: float = 0.02  # their SD, normalised units
    n_perturb_large: int = 8  # large perturbations per safe trial
    perturb_large: float = 0.08  # their SD, normalised units
    num_restarts: int = 10  # optimiser start points
    barrier_eps: float = 1e-6  # scaled margin below which the barrier turns linear
    barrier_K: float = 100.0  # slope of the linear part
    max_trials: int = 30  # trial budget, initial trials included
    time_budget: float | None = None  # hours since the run was created; ignored by run_bo
    log_ei_threshold: float = -4.6  # little_left_to_gain: highest log EI below this
    k_stagnation: int = 5  # stagnation: trials in a row without improvement
    min_improvement: float = 0.01  # smallest improvement that resets the streak, model units


_SETTING_TYPES: dict[str, str] = {
    "ls_prior_center": "float",
    "ls_prior_scale": "float",
    "ls_lower_bound": "float",
    "n_fit_starts": "int",
    "refit_noise_multiple": "float",
    "historical_in_safety_fit": "bool",
    "sqrt_beta": "float",
    "tau": "float",
    "epsilon": "float",
    "report_overrun_risk": "bool",
    "raw_samples": "int",
    "n_perturb_small": "int",
    "perturb_small": "float",
    "n_perturb_large": "int",
    "perturb_large": "float",
    "num_restarts": "int",
    "barrier_eps": "float",
    "barrier_K": "float",
    "max_trials": "int",
    "time_budget": "optional_float",
    "log_ei_threshold": "float",
    "k_stagnation": "int",
    "min_improvement": "float",
}
assert set(_SETTING_TYPES) == {f.name for f in fields(AlgorithmSettings)}

_PROBLEM_KEYS = (
    "mode",
    "seed",
    "inputs",
    "u0",
    "initial_box",
    "n_initial",
    "outputs",
    "objective",
    "constraints",
    "context_variables",
    "historical_data",
)
_TOP_LEVEL_KEYS = frozenset(_PROBLEM_KEYS) | frozenset(_SETTING_TYPES)


@dataclass(frozen=True)
class EngineConfig:
    """A validated configuration. Build it with :func:`load_config`."""

    mode: str
    seed: int
    inputs: tuple[InputSpec, ...]
    u0: dict[str, float]
    initial_box: dict[str, tuple[float, float]]
    n_initial: int
    outputs: tuple[OutputSpec, ...]
    objective: ObjectiveSpec
    constraints: tuple[ConstraintSpec, ...]
    context_variables: tuple[ContextVarSpec, ...]
    historical_data: str | None
    settings: AlgorithmSettings

    # ----------------------------------------------------------------- derived values

    @property
    def knob_names(self) -> tuple[str, ...]:
        return tuple(i.name for i in self.inputs)

    @property
    def d(self) -> int:
        """Number of knobs."""
        return len(self.inputs)

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(o.name for o in self.outputs)

    @property
    def context_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.context_variables)

    @property
    def hard_constraints(self) -> tuple[ConstraintSpec, ...]:
        return tuple(c for c in self.constraints if c.is_hard)

    @property
    def soft_constraints(self) -> tuple[ConstraintSpec, ...]:
        return tuple(c for c in self.constraints if not c.is_hard)

    @property
    def n_initial_trials(self) -> int:
        """Trials in the initial phase: ``u0`` plus ``n_initial`` LHS points."""
        return 1 + self.n_initial

    @property
    def ls_prior_peak(self) -> float:
        """Mode of the length-scale prior, ``c · exp(−s²)``."""
        s = self.settings
        return s.ls_prior_center * math.exp(-(s.ls_prior_scale**2))

    @property
    def search_box(self) -> dict[str, tuple[float, float]]:
        return {i.name: (i.low, i.high) for i in self.inputs}

    def output(self, name: str) -> OutputSpec:
        for o in self.outputs:
            if o.name == name:
                return o
        raise KeyError(f"unknown output {name!r}")

    def constraint(self, output: str) -> ConstraintSpec | None:
        for c in self.constraints:
            if c.output == output:
                return c
        return None

    def role(self, output: str) -> str | None:
        """``"objective"``, ``"hard"``, ``"soft"`` or ``None`` for an output without a role."""
        if output == self.objective.output:
            return "objective"
        c = self.constraint(output)
        return None if c is None else c.kind

    def delta(self, constraint: ConstraintSpec | str) -> float:
        """δ_c: one noise standard deviation of constraint c in real units."""
        c = self.constraint(constraint) if isinstance(constraint, str) else constraint
        if c is None:
            raise KeyError(f"no constraint on output {constraint!r}")
        noise = self.output(c.output).noise
        return noise.value if noise.type == "absolute" else noise.value * abs(c.limit)

    # ----------------------------------------------------------------- serialisation

    def to_dict(self) -> dict[str, Any]:
        """Canonical form with every default filled in (stored in the trial log)."""
        d: dict[str, Any] = {
            "mode": self.mode,
            "seed": self.seed,
            "inputs": [{"name": i.name, "unit": i.unit, "low": i.low, "high": i.high} for i in self.inputs],
            "u0": {k: self.u0[k] for k in self.knob_names},
            "initial_box": {k: [self.initial_box[k][0], self.initial_box[k][1]] for k in self.knob_names},
            "n_initial": self.n_initial,
            "outputs": [
                {
                    "name": o.name,
                    "unit": o.unit,
                    "transform": o.transform,
                    "noise": {"value": o.noise.value, "type": o.noise.type},
                    "kernel": o.kernel,
                    "source": o.source,
                }
                for o in self.outputs
            ],
            "objective": {
                "output": self.objective.output,
                "direction": self.objective.direction,
                "target": self.objective.target,
            },
            "constraints": [
                {
                    "output": c.output,
                    "sense": c.sense,
                    "limit": c.limit,
                    "kind": c.kind,
                    "freeze_after_initial": c.freeze_after_initial,
                }
                for c in self.constraints
            ],
            "context_variables": [{"name": c.name, "unit": c.unit} for c in self.context_variables],
            "historical_data": self.historical_data,
        }
        for f in fields(AlgorithmSettings):
            d[f.name] = getattr(self.settings, f.name)
        return d


# --------------------------------------------------------------------------- loading


def load_config(
    source: EngineConfig | Mapping[str, Any] | str | os.PathLike[str],
    *,
    base_dir: str | os.PathLike[str] | None = None,
) -> EngineConfig:
    """Load and validate a configuration.

    ``source`` is a YAML file path, a dict, or an :class:`EngineConfig` (returned as is).
    A relative ``historical_data`` path is resolved against the configuration file's
    folder, or against ``base_dir`` (default: the current folder) for a dict.
    Raises :class:`ConfigError` listing every problem found.
    """
    if isinstance(source, EngineConfig):
        return source
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        try:
            with open(path, encoding="utf-8") as f:
                raw = yaml.safe_load(f)
        except OSError as exc:
            raise ConfigError([f"cannot read configuration file {str(path)!r}: {exc}"]) from exc
        except yaml.YAMLError as exc:
            raise ConfigError([f"configuration file {str(path)!r} is not valid YAML: {exc}"]) from exc
        base = path.resolve().parent if base_dir is None else Path(base_dir)
    elif isinstance(source, Mapping):
        raw = source
        base = Path.cwd() if base_dir is None else Path(base_dir)
    else:
        raise ConfigError([f"configuration must be a file path or a mapping, got {type(source).__name__}"])
    if not isinstance(raw, Mapping):
        raise ConfigError(["configuration must be a mapping of keys to values at the top level"])

    parser = _Parser()
    cfg = parser.parse(raw, base)
    if parser.problems:
        raise ConfigError(parser.problems)
    assert cfg is not None
    problems = _validate(cfg)
    if problems:
        raise ConfigError(problems)
    return cfg


def part_a_warnings(config: EngineConfig) -> list[str]:
    """Settings a simulation run parses but doesn't use, one warning each.

    ``part_a`` in the function's name stands for this package: the method and the simulation
    loop ``run_bo``. A simulation run doesn't import historical data, so it always starts cold.
    It ignores ``time_budget``, so a log never depends on the computer's clock. ``run_bo`` logs
    these warnings at the start of a run.
    """
    out: list[str] = []
    if config.historical_data is not None:
        out.append("historical_data is set but not used in simulation runs; the run starts cold.")
    if config.settings.historical_in_safety_fit:
        out.append("historical_in_safety_fit is true but not used in simulation runs; the run starts cold.")
    if config.settings.time_budget is not None:
        out.append("time_budget is not used in simulation runs; it applies at a plant.")
    return out


class _Parser:
    """Structural parsing: required keys, types, enums, unknown keys. Collects problems."""

    def __init__(self) -> None:
        self.problems: list[str] = []

    # ----------------------------------------------------------------- primitives

    def _bad(self, msg: str) -> None:
        self.problems.append(msg)

    def keys(self, m: Mapping[str, Any], allowed: set[str] | frozenset[str], where: str) -> None:
        for k in m:
            if k not in allowed:
                self._bad(f"{where}: unknown key {k!r} (allowed: {', '.join(sorted(allowed))})")

    def mapping(self, v: Any, where: str) -> Mapping[str, Any] | None:
        if not isinstance(v, Mapping):
            self._bad(f"{where}: must be a mapping, got {type(v).__name__}")
            return None
        return v

    def seq(self, v: Any, where: str) -> list[Any] | None:
        if not isinstance(v, (list, tuple)):
            self._bad(f"{where}: must be a list, got {type(v).__name__}")
            return None
        return list(v)

    def req(self, m: Mapping[str, Any], key: str, where: str) -> Any:
        if key not in m or m[key] is None:
            self._bad(f"{where}: required key {key!r} is missing")
            return None
        return m[key]

    def number(self, v: Any, where: str) -> float | None:
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            self._bad(f"{where}: must be a number, got {v!r}")
            return None
        x = float(v)
        if not math.isfinite(x):
            self._bad(f"{where}: must be finite, got {v!r}")
            return None
        return x

    def integer(self, v: Any, where: str) -> int | None:
        if isinstance(v, bool):
            self._bad(f"{where}: must be an integer, got {v!r}")
            return None
        if isinstance(v, numbers.Integral):
            return int(v)
        if isinstance(v, numbers.Real) and math.isfinite(float(v)) and float(v).is_integer():
            return int(v)
        self._bad(f"{where}: must be an integer, got {v!r}")
        return None

    def boolean(self, v: Any, where: str) -> bool | None:
        if not isinstance(v, bool):
            self._bad(f"{where}: must be true or false, got {v!r}")
            return None
        return v

    def string(self, v: Any, where: str) -> str | None:
        if not isinstance(v, str) or not v:
            self._bad(f"{where}: must be a non-empty string, got {v!r}")
            return None
        return v

    def choice(self, v: Any, options: tuple[str, ...], where: str) -> str | None:
        if v not in options:
            self._bad(f"{where}: must be one of {', '.join(options)}, got {v!r}")
            return None
        return v

    # ----------------------------------------------------------------- sections

    def parse(self, raw: Mapping[str, Any], base: Path) -> EngineConfig | None:
        self.keys(raw, _TOP_LEVEL_KEYS, "configuration")

        mode_v = self.req(raw, "mode", "configuration")
        mode = self.choice(mode_v, MODES, "mode") if mode_v is not None else None
        seed_v = self.req(raw, "seed", "configuration")
        seed = self.integer(seed_v, "seed") if seed_v is not None else None

        inputs = self._inputs(self.req(raw, "inputs", "configuration"))
        knobs = [i.name for i in inputs] if inputs is not None else None

        u0 = self._u0(self.req(raw, "u0", "configuration"), knobs)
        initial_box = self._initial_box(self.req(raw, "initial_box", "configuration"), knobs)

        n_initial: int | None
        if raw.get("n_initial") is None:
            n_initial = 2 * len(inputs) if inputs is not None else None  # default 2 × knobs
        else:
            n_initial = self.integer(raw["n_initial"], "n_initial")

        outputs = self._outputs(self.req(raw, "outputs", "configuration"))
        objective = self._objective(self.req(raw, "objective", "configuration"))
        constraints = self._constraints(raw.get("constraints"))
        context = self._context(raw.get("context_variables"))

        historical: str | None = None
        if raw.get("historical_data") is not None:
            h = self.string(raw["historical_data"], "historical_data")
            if h is not None:
                p = Path(h)
                historical = str(p if p.is_absolute() else (base / p).resolve())

        settings = self._settings(raw)

        if self.problems:
            return None
        assert mode is not None and seed is not None and inputs is not None and u0 is not None
        assert initial_box is not None and n_initial is not None and outputs is not None
        assert objective is not None and constraints is not None and context is not None
        assert settings is not None
        return EngineConfig(
            mode=mode,
            seed=seed,
            inputs=tuple(inputs),
            u0=u0,
            initial_box=initial_box,
            n_initial=n_initial,
            outputs=tuple(outputs),
            objective=objective,
            constraints=tuple(constraints),
            context_variables=tuple(context),
            historical_data=historical,
            settings=settings,
        )

    def _inputs(self, v: Any) -> list[InputSpec] | None:
        if v is None:
            return None
        items = self.seq(v, "inputs")
        if items is None:
            return None
        if not items:
            self._bad("inputs: at least one knob is required")
            return None
        out: list[InputSpec] = []
        ok = True
        for n, item in enumerate(items):
            where = f"inputs[{n}]"
            m = self.mapping(item, where)
            if m is None:
                ok = False
                continue
            self.keys(m, {"name", "unit", "low", "high"}, where)
            name = self.req(m, "name", where)
            name = self.string(name, f"{where}.name") if name is not None else None
            unit = self.req(m, "unit", where)
            unit = self.string(unit, f"{where}.unit") if unit is not None else None
            low = self.req(m, "low", where)
            low = self.number(low, f"{where}.low") if low is not None else None
            high = self.req(m, "high", where)
            high = self.number(high, f"{where}.high") if high is not None else None
            if None in (name, unit, low, high):
                ok = False
                continue
            out.append(InputSpec(name=name, unit=unit, low=low, high=high))
        return out if ok else None

    def _u0(self, v: Any, knobs: list[str] | None) -> dict[str, float] | None:
        if v is None:
            return None
        m = self.mapping(v, "u0")
        if m is None or knobs is None:
            return None
        if set(m) != set(knobs):
            self._bad(f"u0: must give a value for exactly the knobs {knobs}, got {list(m)}")
            return None
        vals = {k: self.number(m[k], f"u0.{k}") for k in knobs}
        if any(x is None for x in vals.values()):
            return None
        return {k: float(vals[k]) for k in knobs}  # type: ignore[arg-type]

    def _initial_box(self, v: Any, knobs: list[str] | None) -> dict[str, tuple[float, float]] | None:
        if v is None:
            return None  # required: no default
        m = self.mapping(v, "initial_box")
        if m is None or knobs is None:
            return None
        if set(m) != set(knobs):
            self._bad(f"initial_box: must give [low, high] for exactly the knobs {knobs}, got {list(m)}")
            return None
        box: dict[str, tuple[float, float]] = {}
        ok = True
        for k in knobs:
            pair = m[k]
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                self._bad(f"initial_box.{k}: must be a [low, high] pair, got {pair!r}")
                ok = False
                continue
            lo = self.number(pair[0], f"initial_box.{k}[0]")
            hi = self.number(pair[1], f"initial_box.{k}[1]")
            if lo is None or hi is None:
                ok = False
                continue
            box[k] = (lo, hi)
        return box if ok else None

    def _outputs(self, v: Any) -> list[OutputSpec] | None:
        if v is None:
            return None
        items = self.seq(v, "outputs")
        if items is None:
            return None
        if not items:
            self._bad("outputs: at least one output (the objective) is required")
            return None
        out: list[OutputSpec] = []
        ok = True
        for n, item in enumerate(items):
            where = f"outputs[{n}]"
            m = self.mapping(item, where)
            if m is None:
                ok = False
                continue
            self.keys(m, {"name", "unit", "transform", "noise", "kernel", "source"}, where)
            name = self.req(m, "name", where)
            name = self.string(name, f"{where}.name") if name is not None else None
            unit = self.req(m, "unit", where)
            unit = self.string(unit, f"{where}.unit") if unit is not None else None
            tr = self.req(m, "transform", where)
            tr = self.choice(tr, TRANSFORMS, f"{where}.transform") if tr is not None else None
            kernel = "matern52" if m.get("kernel") is None else self.choice(m["kernel"], KERNELS, f"{where}.kernel")
            source = None if m.get("source") is None else self.string(m["source"], f"{where}.source")
            noise = self._noise(self.req(m, "noise", where), f"{where}.noise")
            if None in (name, unit, tr, kernel, noise) or (m.get("source") is not None and source is None):
                ok = False
                continue
            out.append(OutputSpec(name=name, unit=unit, transform=tr, noise=noise, kernel=kernel, source=source))
        return out if ok else None

    def _noise(self, v: Any, where: str) -> NoiseSpec | None:
        if v is None:
            return None
        m = self.mapping(v, where)
        if m is None:
            return None
        self.keys(m, {"value", "type"}, where)
        val = self.req(m, "value", where)
        val = self.number(val, f"{where}.value") if val is not None else None
        typ = self.req(m, "type", where)
        typ = self.choice(typ, NOISE_TYPES, f"{where}.type") if typ is not None else None
        if val is None or typ is None:
            return None
        return NoiseSpec(value=val, type=typ)

    def _objective(self, v: Any) -> ObjectiveSpec | None:
        if v is None:
            return None
        if isinstance(v, (list, tuple)):
            self._bad("objective: exactly one objective is allowed; give a single mapping, not a list")
            return None
        m = self.mapping(v, "objective")
        if m is None:
            return None
        self.keys(m, {"output", "direction", "target"}, "objective")
        o = self.req(m, "output", "objective")
        o = self.string(o, "objective.output") if o is not None else None
        dr = self.req(m, "direction", "objective")
        dr = self.choice(dr, DIRECTIONS, "objective.direction") if dr is not None else None
        t = self.req(m, "target", "objective")
        t = self.number(t, "objective.target") if t is not None else None
        if None in (o, dr, t):
            return None
        return ObjectiveSpec(output=o, direction=dr, target=t)

    def _constraints(self, v: Any) -> list[ConstraintSpec] | None:
        if v is None:
            return []
        items = self.seq(v, "constraints")
        if items is None:
            return None
        out: list[ConstraintSpec] = []
        ok = True
        for n, item in enumerate(items):
            where = f"constraints[{n}]"
            m = self.mapping(item, where)
            if m is None:
                ok = False
                continue
            self.keys(m, {"output", "sense", "limit", "kind", "freeze_after_initial"}, where)
            o = self.req(m, "output", where)
            o = self.string(o, f"{where}.output") if o is not None else None
            se = self.req(m, "sense", where)
            se = self.choice(se, SENSES, f"{where}.sense") if se is not None else None
            lim = self.req(m, "limit", where)
            lim = self.number(lim, f"{where}.limit") if lim is not None else None
            kind = self.req(m, "kind", where)
            kind = self.choice(kind, KINDS, f"{where}.kind") if kind is not None else None
            fr = True if m.get("freeze_after_initial") is None else self.boolean(
                m["freeze_after_initial"], f"{where}.freeze_after_initial"
            )
            if None in (o, se, lim, kind, fr):
                ok = False
                continue
            out.append(ConstraintSpec(output=o, sense=se, limit=lim, kind=kind, freeze_after_initial=fr))
        return out if ok else None

    def _context(self, v: Any) -> list[ContextVarSpec] | None:
        if v is None:
            return []
        items = self.seq(v, "context_variables")
        if items is None:
            return None
        out: list[ContextVarSpec] = []
        ok = True
        for n, item in enumerate(items):
            where = f"context_variables[{n}]"
            m = self.mapping(item, where)
            if m is None:
                ok = False
                continue
            self.keys(m, {"name", "unit"}, where)
            name = self.req(m, "name", where)
            name = self.string(name, f"{where}.name") if name is not None else None
            unit = self.req(m, "unit", where)
            unit = self.string(unit, f"{where}.unit") if unit is not None else None
            if name is None or unit is None:
                ok = False
                continue
            out.append(ContextVarSpec(name=name, unit=unit))
        return out if ok else None

    def _settings(self, raw: Mapping[str, Any]) -> AlgorithmSettings | None:
        values: dict[str, Any] = {}
        ok = True
        for key, typ in _SETTING_TYPES.items():
            if raw.get(key) is None:
                continue  # default; time_budget's default is None anyway
            v = raw[key]
            if typ == "int":
                x: Any = self.integer(v, key)
            elif typ == "bool":
                x = self.boolean(v, key)
            else:  # float / optional_float
                x = self.number(v, key)
            if x is None:
                ok = False
                continue
            values[key] = x
        return AlgorithmSettings(**values) if ok else None


# --------------------------------------------------------------------------- validation


def _validate(cfg: EngineConfig) -> list[str]:
    """Checks on the parsed values: names, boxes, roles, limits and the range of every setting."""
    p: list[str] = []
    s = cfg.settings

    # Unique names: inputs and outputs share one namespace; context names are unique too.
    seen: set[str] = set()
    for name in [*cfg.knob_names, *cfg.output_names]:
        if name in seen:
            p.append(f"name {name!r} is used more than once; input and output names must be unique")
        seen.add(name)
    if len(set(cfg.context_names)) != len(cfg.context_names):
        p.append("context_variables: names must be unique")

    # Boxes.
    for i in cfg.inputs:
        if not i.low < i.high:
            p.append(
                f"inputs.{i.name}: low ({i.low}) must be < high ({i.high}); "
                "to hold a knob fixed, remove it from the input list instead"
            )
        lo, hi = cfg.initial_box[i.name]
        if not lo < hi:
            p.append(f"initial_box.{i.name}: low ({lo}) must be < high ({hi})")
        if lo < i.low or hi > i.high:
            p.append(
                f"initial_box.{i.name}: [{lo}, {hi}] must lie inside the search box [{i.low}, {i.high}]"
            )
        u = cfg.u0[i.name]
        if not lo <= u <= hi:
            p.append(f"u0.{i.name}: {u} must lie inside initial_box [{lo}, {hi}]")

    # Outputs and noise.
    for o in cfg.outputs:
        if not o.noise.value > 0:
            p.append(f"outputs.{o.name}.noise.value: must be > 0, got {o.noise.value}")

    names = set(cfg.output_names)

    # Exactly one objective, one role per output.
    obj = cfg.objective
    if obj.output not in names:
        p.append(f"objective.output: {obj.output!r} is not a configured output")
    elif cfg.output(obj.output).is_log and not obj.target > 0:
        p.append(f"objective.target: must be > 0 for the log-transformed output {obj.output!r}")

    roles: dict[str, str] = {obj.output: "the objective"}
    for n, c in enumerate(cfg.constraints):
        where = f"constraints[{n}] ({c.output})"
        if c.output not in names:
            p.append(f"{where}: output {c.output!r} is not a configured output")
            continue
        if c.output in roles:
            p.append(f"{where}: output {c.output!r} already has a role ({roles[c.output]}); each output may have at most one")
        else:
            roles[c.output] = f"constraint {n}"
        spec = cfg.output(c.output)
        if c.is_hard and spec.is_log:
            p.append(f"{where}: a hard constraint's output may not have transform: log")
        if spec.is_log and not c.limit > 0:
            p.append(f"{where}: limit must be > 0 for a log-transformed output, got {c.limit}")
        if spec.noise.type == "relative" and c.limit == 0:
            # δ_c = σ_rel · |limit| would be 0.
            p.append(f"{where}: relative noise with limit 0 gives a zero noise unit δ_c; use absolute noise")

    # Algorithm settings.
    if cfg.n_initial < 1:
        p.append(f"n_initial: must be ≥ 1, got {cfg.n_initial}")
    if not 0 <= s.epsilon <= 1:
        p.append(f"epsilon: must satisfy 0 ≤ epsilon ≤ 1, got {s.epsilon}")
    if not s.sqrt_beta > 0:
        p.append(f"sqrt_beta: must be > 0, got {s.sqrt_beta}")
    if not s.tau >= 0:
        p.append(f"tau: must be ≥ 0, got {s.tau}")
    if s.n_fit_starts < 1:
        p.append(f"n_fit_starts: must be ≥ 1, got {s.n_fit_starts}")
    if not s.ls_prior_center > 0:
        p.append(f"ls_prior_center: must be > 0, got {s.ls_prior_center}")
    if not s.ls_prior_scale > 0:
        p.append(f"ls_prior_scale: must be > 0, got {s.ls_prior_scale}")
    if s.ls_prior_center > 0 and s.ls_prior_scale > 0:
        peak = cfg.ls_prior_peak
        if not 0 < s.ls_lower_bound < peak:
            p.append(
                f"ls_lower_bound: must satisfy 0 < ls_lower_bound < the prior's peak ({peak:.4g}), "
                f"got {s.ls_lower_bound}"
            )

    # Domain checks the algorithm needs (counts, positive scales).
    for key in ("num_restarts", "raw_samples", "max_trials", "k_stagnation"):
        if getattr(s, key) < 1:
            p.append(f"{key}: must be ≥ 1, got {getattr(s, key)}")
    for key in ("n_perturb_small", "n_perturb_large"):
        if getattr(s, key) < 0:
            p.append(f"{key}: must be ≥ 0, got {getattr(s, key)}")
    for key in ("perturb_small", "perturb_large", "barrier_eps"):
        if not getattr(s, key) > 0:
            p.append(f"{key}: must be > 0, got {getattr(s, key)}")
    for key in ("barrier_K", "refit_noise_multiple", "min_improvement"):
        if not getattr(s, key) >= 0:
            p.append(f"{key}: must be ≥ 0, got {getattr(s, key)}")
    if s.time_budget is not None and not s.time_budget > 0:
        p.append(f"time_budget: must be > 0 hours when set, got {s.time_budget}")
    return p
