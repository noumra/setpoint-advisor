"""Seeded random generators, one per draw.

Every draw gets its own generator, seeded from the run seed, the trial number and the
purpose (e.g. ``"lhs"``, ``"sobol"``, ``"eta"``), so results don't depend on call order.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch


def seed_for(seed: int, trial: int | None, purpose: str) -> int:
    """A 63-bit seed derived from ``(run seed, trial number, purpose)``."""
    digest = hashlib.sha256(f"{int(seed)}|{trial}|{purpose}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def torch_generator(seed: int, trial: int | None, purpose: str) -> torch.Generator:
    """A CPU ``torch.Generator`` seeded for one draw."""
    g = torch.Generator()
    g.manual_seed(seed_for(seed, trial, purpose))
    return g


def numpy_generator(seed: int, trial: int | None, purpose: str) -> np.random.Generator:
    """A NumPy ``Generator`` seeded for one draw."""
    return np.random.default_rng(seed_for(seed, trial, purpose))
