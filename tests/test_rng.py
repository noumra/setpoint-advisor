"""Seeded generators per (seed, trial, purpose)."""

from __future__ import annotations

import torch

from bo_engine.rng import numpy_generator, seed_for, torch_generator


def test_seed_is_deterministic_and_63_bit():
    s = seed_for(0, 3, "sobol")
    assert s == seed_for(0, 3, "sobol")
    assert 0 <= s < 2**63


def test_seed_depends_on_every_part():
    base = seed_for(0, 3, "sobol")
    assert len({base, seed_for(1, 3, "sobol"), seed_for(0, 4, "sobol"), seed_for(0, 3, "eta")}) == 4


def test_draws_repeat_and_differ():
    a = torch.rand(5, generator=torch_generator(1, 2, "eta"))
    b = torch.rand(5, generator=torch_generator(1, 2, "eta"))
    c = torch.rand(5, generator=torch_generator(1, 2, "sobol"))
    assert torch.equal(a, b) and not torch.equal(a, c)
    x = numpy_generator(1, 2, "lhs").random(5)
    y = numpy_generator(1, 2, "lhs").random(5)
    assert (x == y).all()


def test_independent_of_call_order():
    first_eta = torch.rand(3, generator=torch_generator(5, 9, "eta"))
    _ = torch.rand(3, generator=torch_generator(5, 9, "sobol"))
    _ = torch.rand(100)  # the global generator doesn't matter either
    second_sobol = torch.rand(3, generator=torch_generator(5, 9, "sobol"))
    second_eta = torch.rand(3, generator=torch_generator(5, 9, "eta"))
    assert torch.equal(first_eta, second_eta)
    assert torch.equal(second_sobol, torch.rand(3, generator=torch_generator(5, 9, "sobol")))
