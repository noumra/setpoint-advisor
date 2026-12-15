"""Initial design: ``u0``, then a seeded Latin hypercube in ``initial_box``.

Trial 1 is ``u0``; trials 2 … ``1 + n_initial`` are Latin hypercube points drawn in the unit
cube and scaled into the normalised ``initial_box``. Each draw is a block seeded from the
run seed, the number of the block's first trial and the purpose ``"lhs"``. Extra
points after raising ``n_initial`` are a new block, so the earlier points stay the same.
"""

from __future__ import annotations

from typing import Any

from scipy.stats import qmc

from .config import EngineConfig
from .rng import numpy_generator
from .space import clip_to_box, from_unit, initial_box_unit, to_unit


def draw_block(config: EngineConfig, first_trial: int, n: int) -> dict[str, Any]:
    """Draw ``n`` Latin hypercube points for trials ``first_trial …``."""
    sampler = qmc.LatinHypercube(d=config.d, rng=numpy_generator(config.seed, first_trial, "lhs"))
    p = sampler.random(n)  # n × d in the unit cube
    lo, hi = initial_box_unit(config)
    points = [[lo[j] + float(p[i, j]) * (hi[j] - lo[j]) for j in range(config.d)] for i in range(n)]
    return {"first_trial": first_trial, "n": n, "points_unit": points}


def initial_point(
    config: EngineConfig, blocks: list[dict[str, Any]], trial: int
) -> tuple[dict[str, float], list[float]]:
    """The setting for initial trial ``trial``: (real settings, normalised coordinates).

    Trial 1 is ``u0``. LHS points are mapped back to real units and clipped into
    ``initial_box``, which only removes floating-point round-off.
    """
    if trial == 1:
        return dict(config.u0), to_unit(config, config.u0)
    for b in blocks:
        if b["first_trial"] <= trial < b["first_trial"] + b["n"]:
            unit = list(b["points_unit"][trial - b["first_trial"]])
            settings = clip_to_box(from_unit(config, unit), config.initial_box)
            return settings, unit
    raise ValueError(f"trial {trial} is not part of the initial design")
