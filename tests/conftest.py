"""Shared fixtures. Tests use the example configuration or synthetic ones built here."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = REPO / "config" / "example_toy.yaml"

torch.set_default_dtype(torch.float64)


def base_config() -> dict[str, Any]:
    """A small synthetic configuration: 2 knobs, a log objective, one soft and one hard constraint."""
    return {
        "mode": "cold_start",
        "seed": 7,
        "inputs": [
            {"name": "a", "unit": "u", "low": 0.0, "high": 10.0},
            {"name": "b", "unit": "u", "low": -1.0, "high": 1.0},
        ],
        "u0": {"a": 5.0, "b": 0.0},
        "initial_box": {"a": [4.0, 6.0], "b": [-0.2, 0.2]},
        "outputs": [
            {"name": "f", "unit": "u", "transform": "log", "noise": {"value": 0.03, "type": "absolute"}},
            {"name": "s", "unit": "u", "transform": "none", "noise": {"value": 0.1, "type": "absolute"}},
            {"name": "h", "unit": "u", "transform": "none", "noise": {"value": 0.5, "type": "absolute"}},
        ],
        "objective": {"output": "f", "direction": "minimise", "target": 0.5},
        "constraints": [
            {"output": "s", "sense": ">=", "limit": 10.0, "kind": "soft"},
            {"output": "h", "sense": "<=", "limit": 50.0, "kind": "hard"},
        ],
    }


@pytest.fixture
def example_config_path() -> Path:
    return EXAMPLE_CONFIG


@pytest.fixture
def make_config() -> Callable[..., dict[str, Any]]:
    """Build a synthetic config dict: ``make_config(edit=fn, **top_level_overrides)``."""

    def _make(edit: Callable[[dict[str, Any]], None] | None = None, **overrides: Any) -> dict[str, Any]:
        cfg = copy.deepcopy(base_config())
        cfg.update(copy.deepcopy(overrides))
        if edit is not None:
            edit(cfg)
        return cfg

    return _make
