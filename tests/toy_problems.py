"""Fictional toy problems for end-to-end runs.

Built from each output's **role** in the configuration, never from its name, on the unit box:

- every hard constraint is met at ``u0`` with a margin of 40 δ_c, and violated beyond a plane
  a quarter of the way from ``u0`` to the box's far corner (about a quarter of the box);
- every soft constraint is missed where the first knob is low;
- the objective is a bowl whose minimum lies in the unsafe region, so the constrained
  optimum is on the safety boundary. For ``maximise`` the simulator returns the exact
  negation (same noise draws), so a maximised run can be compared with the minimised one.

Measurement noise follows the configuration (absolute σ or relative σ_rel), drawn from the
simulator's own seeded generator, one draw per output per call.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from bo_engine.config import EngineConfig
from bo_engine.space import to_unit


class ToySimulator:
    """``simulator(setting) -> outputs`` for :func:`bo_engine.run_bo`.

    ``overrides`` maps a call number (1 = first call, i.e. trial 1) to output values that
    replace the simulated ones (``None`` for a missing reading, or an invalid value).
    ``noise=False`` returns the true values.
    """

    def __init__(self, config: EngineConfig, *, noise_seed: int = 0, overrides: dict[int, dict[str, Any]] | None = None, noise: bool = True):
        if config.objective.maximize and config.output(config.objective.output).is_log:
            raise ValueError("the toy objective can't be maximised with a log transform (its sign is flipped)")
        self.config = config
        self.rng = np.random.default_rng(noise_seed)
        self.overrides = overrides or {}
        self.noise = noise
        self.calls = 0
        d = config.d
        self.u0 = np.array(to_unit(config, config.u0))
        self.hard_dirs = {}
        for k, c in enumerate(config.hard_constraints):
            v = np.ones(d)
            v[k % d] = 2.0 if k else 1.0
            self.hard_dirs[c.output] = v / np.linalg.norm(v)
        v0 = next(iter(self.hard_dirs.values()), np.ones(d) / math.sqrt(d))
        t_far = float((1.0 - self.u0) @ v0)  # distance from u0 to the far corner along v0
        self.t_edge = 0.25 * t_far
        self.u_star = np.clip(self.u0 + 1.6 * self.t_edge * v0, 0.0, 1.0)

    def true_values(self, setting: dict[str, float]) -> dict[str, float]:
        """Noise-free outputs, in real units (objective in its configured direction)."""
        u = np.array(to_unit(self.config, setting))
        out = {}
        for spec in self.config.outputs:
            out[spec.name] = self._minimise_shape(spec.name, u)
        obj = self.config.objective.output
        if self.config.objective.maximize:
            out[obj] = -out[obj]
        return out

    def _minimise_shape(self, name: str, u: np.ndarray) -> float:
        cfg = self.config
        if name == cfg.objective.output:
            return 1.0 + 4.0 * float(((u - self.u_star) ** 2).sum())
        c = cfg.constraint(name)
        if c is None:
            return 10.0 + 2.0 * float((u - self.u0).sum())
        if c.is_hard:
            v = self.hard_dirs[name]
            t = float((u - self.u0) @ v)
            w = (u - self.u0) - t * v
            g = 40.0 * cfg.delta(c) * (1.0 - t / self.t_edge) - 4.0 * cfg.delta(c) * float(w @ w)
        else:
            j = cfg.soft_constraints.index(c) % cfg.d
            e = 0.6 * max(self.u0[j], 1e-3)
            g = 20.0 * cfg.delta(c) * (1.0 - (self.u0[j] - u[j]) / e)
        return float(c.limit - g if c.sense == "<=" else c.limit + g)  # g is the true margin

    def __call__(self, setting: dict[str, float]) -> dict[str, Any]:
        self.calls += 1
        u = np.array(to_unit(self.config, setting))
        eps = self.rng.standard_normal(len(self.config.outputs))
        out: dict[str, Any] = {}
        for k, spec in enumerate(self.config.outputs):
            y = self._minimise_shape(spec.name, u)
            if self.noise:
                y = y + spec.noise.value * eps[k] if spec.noise.type == "absolute" else y * (1 + spec.noise.value * eps[k])
            if spec.name == self.config.objective.output and self.config.objective.maximize:
                y = -y
            out[spec.name] = float(y)
        out.update(self.overrides.get(self.calls, {}))
        return out
