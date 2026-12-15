"""The shared figure style: both formats are written, and SVG output is reproducible."""

from __future__ import annotations

import numpy as np
import pytest

from common.plotting import SERIES, _nan_stats, count_figure, regret_figure, series


def curves(seed):
    rng = np.random.default_rng(seed)
    return np.clip(np.cumsum(-rng.random((5, 30)) * 0.08, axis=1) + 1.0, -0.1, None)


def test_figures_are_written_as_png_and_svg_and_svg_is_reproducible(tmp_path):
    panels = {"(a) baseline": {k: curves(i) for i, k in enumerate(["safe_bo", "constrained_bo", "ofat", "random"])}}
    paths = regret_figure(panels, tmp_path / "regret", ylabel="Normalised regret", initial_trials=7)
    assert [p.suffix for p in paths] == [".png", ".svg"] and all(p.stat().st_size > 0 for p in paths)
    first = paths[1].read_bytes()
    regret_figure(panels, tmp_path / "regret", ylabel="Normalised regret", initial_trials=7)
    assert paths[1].read_bytes() == first

    with_infeasible = {k: v.copy() for k, v in panels["(a) baseline"].items()}
    with_infeasible["constrained_bo"][1:3, 10:] = np.nan  # two runs with a truly infeasible recommendation
    with_infeasible["ofat"][:, 29] = np.nan  # every run infeasible at the last trial: a gap, no label there
    paths = regret_figure({"(b) hard boundary": with_infeasible}, tmp_path / "regret_nan", ylabel="Normalised regret")
    first = paths[1].read_bytes()
    regret_figure({"(b) hard boundary": with_infeasible}, tmp_path / "regret_nan", ylabel="Normalised regret")
    assert paths[1].read_bytes() == first

    counts = {"(a)": {"safe_bo": [0, 0, 1], "random": [5, 7, 7]}, "(b)": {"safe_bo": [0, 2, 0], "random": [12, 15, 15]}}
    paths = count_figure(counts, tmp_path / "violations", ylabel="Trials with a hard violation")
    assert all(p.exists() for p in paths)


def test_every_series_has_its_own_colour():
    colours = [v[2] for v in SERIES.values()]
    assert len(set(colours)) == len(colours)
    with pytest.raises(KeyError):
        series("unknown")


def test_regret_statistics_leave_out_infeasible_runs():
    arr = np.array([[1.0, 0.2, np.nan], [1.0, np.nan, np.nan], [1.0, 0.4, np.nan]])
    med, lo, hi = _nan_stats(arr)
    assert med[0] == 1.0 and med[1] == pytest.approx(0.3) and lo[1] == 0.2 and hi[1] == 0.4
    assert np.isnan(med[2]) and np.isnan(lo[2])  # no run feasible at that trial
    assert np.isnan(arr).sum(axis=0).tolist() == [0, 1, 3]  # the bottom row's counts
