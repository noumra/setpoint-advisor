"""Input normalisation and box checks.

Trials are stored in real units. Models, the candidate set, the optimiser and the Latin
hypercube work in the unit box [0, 1]^d, with ``x_norm = (x − low) / (high − low)`` per knob
using the search-box bounds.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Mapping, Sequence

import torch

from .config import EngineConfig

DTYPE = torch.float64  # float64 for every tensor


@contextmanager
def float64_default() -> Iterator[None]:
    """Make float64 torch's default dtype inside the block, then restore the previous default.

    Every tensor the engine creates is float64 already, but GPyTorch builds priors, constraints
    and parameters in the default dtype before ``SingleTaskGP`` moves the model to the data's
    dtype. Under a float32 default, values such as the length-scale prior's ``ln c`` would be
    rounded to float32 first, and the fits would change by about 1e-8.
    """
    before = torch.get_default_dtype()
    torch.set_default_dtype(DTYPE)
    try:
        yield
    finally:
        torch.set_default_dtype(before)

Box = Mapping[str, tuple[float, float]]


def unit_bounds(d: int) -> torch.Tensor:
    """The unit box [0, 1]^d, shape ``2 × d``."""
    return torch.stack([torch.zeros(d, dtype=DTYPE), torch.ones(d, dtype=DTYPE)])


def to_unit(config: EngineConfig, settings: Mapping[str, float]) -> list[float]:
    """Real settings (dict by knob) → normalised coordinates, in knob order."""
    return [(float(settings[i.name]) - i.low) / (i.high - i.low) for i in config.inputs]


def from_unit(config: EngineConfig, x: Sequence[float]) -> dict[str, float]:
    """Normalised coordinates → real settings, clipped into the search box.

    Clipping only removes floating-point round-off: the engine never proposes a setting
    outside the search box.
    """
    out: dict[str, float] = {}
    for i, u in zip(config.inputs, x, strict=True):
        v = i.low + float(u) * (i.high - i.low)
        out[i.name] = min(max(v, i.low), i.high)
    return out


def in_box(settings: Mapping[str, float], box: Box) -> bool:
    """Whether every knob lies inside ``box`` (bounds inclusive)."""
    return all(lo <= float(settings[k]) <= hi for k, (lo, hi) in box.items())


def clip_to_box(settings: Mapping[str, float], box: Box) -> dict[str, float]:
    """Clip each knob into ``box`` (used to remove round-off only)."""
    return {k: min(max(float(settings[k]), lo), hi) for k, (lo, hi) in box.items()}


def initial_box_unit(config: EngineConfig) -> tuple[list[float], list[float]]:
    """``initial_box`` in normalised coordinates: (lows, highs) in knob order."""
    lo = {k: v[0] for k, v in config.initial_box.items()}
    hi = {k: v[1] for k, v in config.initial_box.items()}
    return to_unit(config, lo), to_unit(config, hi)
