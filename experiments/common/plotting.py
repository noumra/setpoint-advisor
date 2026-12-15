"""Shared figure style. Every figure is saved as PNG and SVG; no figure depends on colour alone.

- Each series keeps one colour in every figure (the colour follows the arm, never its rank),
  with a line style as a second cue. Neighbouring colours stay distinguishable with
  colour-vision deficiencies. Three colours have less than 3:1 contrast on white, so every
  figure carries a legend or direct labels, and the summary CSVs give the numbers.
- Thin marks, light grid and axes, text in dark greys, never in series colours.
- SVG output has no date and a fixed hash salt, so re-running an analysis on the same results
  gives the same files.
"""

from __future__ import annotations

import contextlib
import warnings
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

# key: (legend label, short label for category axes, colour, line style)
SERIES: dict[str, tuple[str, str, str, object]] = {
    "safe_bo": ("Safe BO", "Safe BO", "#257de0", "-"),
    "constrained_bo": ("Constrained BO (load soft)", "Constrained BO", "#f47230", "--"),
    "ofat": ("One-factor-at-a-time", "OFAT", "#00b894", "-."),
    "random": ("Random search", "Random", "#f2a600", ":"),
    # safe BO with one setting changed; with the default settings it is "safe_bo"
    "refit_every_trial": ("Load GP refitted every trial", "Refit every trial", "#ee7fac", "--"),
    "no_exploration": ("No exploration step (ε = 0)", "ε = 0", "#008a17", "-."),
    "tau_0.01": ("τ = 0.01", "τ = 0.01", "#6a4ce2", ":"),
    "tau_1": ("τ = 1", "τ = 1", "#ec4647", (0, (6, 1.5, 1, 1.5))),
    # other values of √β: ordered, so they form a light-to-dark ramp of safe BO's own blue
    # (√β = 2 is "safe_bo")
    "sqrt_beta_1.5": ("√β = 1.5 (exploratory)", "√β = 1.5", "#84b9f3", "--"),
    "sqrt_beta_3": ("√β = 3 (exploratory)", "√β = 3", "#0f4a96", "-."),
}

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.labelsize": 9,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "legend.labelcolor": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "svg.fonttype": "none",
    "svg.hashsalt": "bo-engine-experiments",
    "lines.solid_capstyle": "round",
}


@contextlib.contextmanager
def style() -> Iterator[None]:
    with matplotlib.rc_context(RC):
        yield


def series(key: str) -> tuple[str, str, str, object]:
    if key not in SERIES:
        raise KeyError(f"no style for series {key!r}; add it to plotting.SERIES")
    return SERIES[key]


def save(fig, stem: str | Path) -> list[Path]:
    """Save ``stem.png`` (200 dpi) and ``stem.svg``, close the figure, return both paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".png"), stem.with_suffix(".svg")]
    fig.savefig(paths[0], dpi=200, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(paths[1], bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    return paths


def _spread(ys: Sequence[float], gap: float) -> list[float]:
    """Nudge label positions apart so neighbours are at least ``gap`` apart, keeping their order."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order, order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out.tolist()


INFEASIBLE_LABEL = "Truly infeasible\nrecommendations"  # one per run: the count of runs


def _nan_stats(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per trial (column): median, min and max over the runs with a value (not NaN); NaN where
    no run has one."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # an all-NaN trial gives NaN, which is meant
        return np.nanmedian(arr, axis=0), np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)


def regret_figure(
    panels: Mapping[str, Mapping[str, np.ndarray]],
    stem: str | Path,
    *,
    ylabel: str,
    count_ylabel: str = INFEASIBLE_LABEL,
    initial_trials: int | None = None,
    title: str | None = None,
    labels: Mapping[str, str] | None = None,
    short_labels: Mapping[str, str] | None = None,
) -> list[Path]:
    """One column per key of ``panels``; in each, per series an array (runs × trials) of
    normalised regret, NaN where a run's recommendation is truly infeasible (it has no regret).

    Top row: per trial, the median over the runs with a value, with their min–max band (a gap
    where no run has one). Bottom row: per trial, the number of runs with no value, i.e. whose
    recommendation is truly infeasible. Shared y axis per row; legend below; direct labels in
    the last top panel when there are at most 4 series (beyond that they can't be told apart,
    so the legend and line styles carry identity, and the bands are lighter).
    ``initial_trials``: draws a hairline where the BO arms' initial design ends. ``labels`` and
    ``short_labels``: legend and direct labels that replace the series' own, by key."""
    panels = {k: v for k, v in panels.items() if v}  # a panel with no runs yet is left out
    if not panels:
        raise ValueError("regret_figure: no data in any panel")
    with style():
        n = len(panels)
        fig, axes = plt.subplots(
            2, n, figsize=(3.2 * n + 0.9, 4.9), sharex="col", sharey="row", squeeze=False,
            layout="constrained", gridspec_kw={"height_ratios": (2.2, 1.0)},
        )
        handles = {}
        max_count = 1
        for ax, ax_n, (panel, curves) in zip(axes[0], axes[1], panels.items()):
            ends = []
            band_alpha = 0.12 if len(curves) <= 4 else 0.06
            for key, arr in curves.items():
                label, short, color, ls = series(key)
                short = (short_labels or {}).get(key, short)
                arr = np.asarray(arr, dtype=float)
                x = np.arange(1, arr.shape[1] + 1)
                med, lo, hi = _nan_stats(arr)
                ax.fill_between(x, lo, hi, color=color, alpha=band_alpha, linewidth=0)
                (h,) = ax.plot(x, med, color=color, linestyle=ls, linewidth=1.6)
                handles[key] = (h, (labels or {}).get(key, label))
                finite = np.flatnonzero(np.isfinite(med))
                if finite.size:  # label the line where it ends
                    ends.append((med[finite[-1]], short, x[finite[-1]]))
                count = np.isnan(arr).sum(axis=0)
                max_count = max(max_count, int(count.max()))
                ax_n.plot(x, count, color=color, linestyle=ls, linewidth=1.4, drawstyle="steps-mid")
            ax.axhline(0.0, color=INK_2, linewidth=0.7)
            ax_n.axhline(0.0, color=INK_2, linewidth=0.7)
            if initial_trials is not None:
                for a in (ax, ax_n):
                    a.axvline(initial_trials + 0.5, color=AXIS, linewidth=0.8, linestyle="--")
            ax.set_title(panel, loc="left")
            ax_n.set_xlabel("Trial")
            ax_n.set_xlim(1, max(np.asarray(a).shape[1] for a in curves.values()))
        axes[0][0].set_ylabel(ylabel)
        axes[1][0].set_ylabel(count_ylabel)
        axes[1][0].set_ylim(-0.04 * max_count, max_count * 1.08)
        axes[1][0].yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
        last = axes[0][-1]
        if 2 <= len(ends) <= 4:  # one series needs no label: the axis and title name it
            lo, hi = last.get_ylim()
            ys = _spread([e[0] for e in ends], gap=0.055 * (hi - lo))
            for (y_end, short, x_end), y in zip(ends, ys):
                last.annotate(short, xy=(x_end, y_end), xytext=(last.get_xlim()[1] + 0.6, y), textcoords="data", color=INK, fontsize=7.5, va="center", annotation_clip=False)
        if len(handles) > 1:
            fig.legend([h for h, _ in handles.values()], [lab for _, lab in handles.values()], loc="outside lower center", ncol=min(4, len(handles)), handlelength=2.6)
        if title:
            fig.suptitle(title, x=0.01, ha="left", color=INK, fontweight="bold")
        return save(fig, stem)


def count_figure(
    panels: Mapping[str, Mapping[str, Sequence[float]]], stem: str | Path, *, ylabel: str, title: str | None = None
) -> list[Path]:
    """One panel per key of ``panels``; in each, one column per series with a dot per run (ties
    side by side) and the median as an ink bar. The category axis names each series."""
    with style():
        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.0), sharey=True, squeeze=False, layout="constrained")
        for ax, (panel, columns) in zip(axes[0], panels.items()):
            keys = list(columns)
            for i, key in enumerate(keys):
                _, short, color, _ = series(key)
                vals = np.asarray(columns[key], dtype=float)
                xs = np.full(vals.shape, float(i))
                for v in np.unique(vals):
                    idx = np.flatnonzero(vals == v)
                    dx = min(0.07, 0.7 / max(len(idx), 1))
                    xs[idx] = i + (np.arange(len(idx)) - (len(idx) - 1) / 2) * dx
                ax.scatter(xs, vals, s=22, color=color, edgecolors=SURFACE, linewidths=0.6, zorder=3)
                if len(vals):  # behind the dots, and wider than any cluster of them (±0.35)
                    med = float(np.median(vals))
                    ax.plot([i - 0.44, i + 0.44], [med, med], color=INK, linewidth=1.4, zorder=2, solid_capstyle="butt")
            ax.set_xticks(range(len(keys)), [series(k)[1] for k in keys], rotation=20, ha="right")
            ax.set_xlim(-0.6, len(keys) - 0.4)
            ax.grid(axis="x", visible=False)
            ax.set_title(panel, loc="left")
        axes[0][0].set_ylabel(ylabel)
        axes[0][0].set_ylim(bottom=min(-0.5, axes[0][0].get_ylim()[0]))
        if title:
            fig.suptitle(title, x=0.01, ha="left", color=INK, fontweight="bold")
        return save(fig, stem)
