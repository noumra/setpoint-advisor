"""Example run: one safe-BO run on variant (a) of the benchmark plant, seed 0, 30 trials,
shown as an engineer would see it after every trial. Run from the repository root:

    python experiments/example_run/run.py

Writes:
- results/run.json: the run record (git-ignored);
- results/trials.csv and results/trials.md: per trial, what the engineer would see. At the
  proposal: the mode, the proposed setting, the hard constraint's predicted value ±2σ and
  margins, and the probability each soft constraint is met. After the trial: the measured
  outputs and margin, the stop signals active (and which fired for the first time), and the
  current recommendation with every output's predicted value ±2σ and the probability each soft
  constraint is met there. Everything comes from the engine's own log:
  at the proposal, the hard constraint's mean and SD are recovered from its logged predicted
  margin m⁰ and cautious margin m^β (σ = (m⁰ − m^β)/√β), and the probability a soft
  constraint is met is exp(log PoF) from the logged score. Predictions are of the true value,
  without measurement noise.
- figures/example_run.{png,svg}: top, the load per trial against its limit (measured, by
  trial mode; the prediction ±2σ at the proposal; the true value, which only a simulation
  knows), with a vertical line where each stop signal first fired; bottom, the cost at the
  recommendation after every trial (predicted ±2σ, and the true value).

Stop-signal lines sit between trials: little_left_to_gain is evaluated at the proposal for a
trial, so its line is just before that trial; the other signals are evaluated after a trial,
so theirs is just after it.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from common.plants import get_plant  # noqa: E402
from common.plotting import AXIS, INK, INK_2, SURFACE, save, series, style  # noqa: E402
from common.runner import Job, read_record, run_one, write_record  # noqa: E402
from common.summary import write_csv  # noqa: E402

VARIANT, SEED, BUDGET = "a", 0, 30
RESULTS, FIGURES = HERE / "results", HERE / "figures"
SIGNAL_NAMES = {
    "target_reached": "target reached",
    "budget_used": "budget used",
    "little_left_to_gain": "little left to gain",
    "stagnation": "stagnation",
}
AT_PROPOSAL = "little_left_to_gain"
# trial mode: (label, colour, marker). Colours in categorical order; the shape is the second cue.
# explore_fallback is an exploration step that found no eligible candidate and used the normal
# exploit score instead; it is shown in words.
MODES = {
    "initial": ("Initial design", "#9c9c9c", "o"),
    "exploit": ("Exploit", "#257de0", "o"),
    "explore": ("Explore", "#f47230", "^"),
    "explore_fallback": ("Exploration (fell back to normal score)", "#00b894", "D"),
    "safe_set_empty": ("Safe set empty (u0)", "#f2a600", "X"),
}


MODE_TEXT = {"explore_fallback": "exploration (fell back to normal score)"}  # how the exports show a mode


def active(value: Any) -> bool:
    """Whether a stop signal in the log is active (a dict with ``active``, a bool, or None)."""
    if isinstance(value, dict):
        return bool(value.get("active"))
    return bool(value)


def engineer_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per trial: what the engineer would see at the proposal and after the trial."""
    log = record["log"]
    cfg = log["config"]
    knobs = [i["name"] for i in cfg["inputs"]]
    outputs = [o["name"] for o in cfg["outputs"]]
    hard = [c for c in cfg["constraints"] if c["kind"] == "hard"]
    soft = [c for c in cfg["constraints"] if c["kind"] == "soft"]
    sqrt_beta = cfg["sqrt_beta"]
    rows = []
    for t, after in zip(log["trials"], log["after_trial"], strict=True):
        p, rec = t["proposal"], after["recommendation"]
        row: dict[str, Any] = {"trial": t["trial"], "mode": MODE_TEXT.get(t["mode"], t["mode"])}
        row.update({f"proposed_{k}": t["setting"][k] for k in knobs})
        for c in hard:
            name, lim = c["output"], c["limit"]
            m0 = mb = mu = sd = None
            if p is not None:
                m0, mb = p["predicted_margin"][name], p["cautious_margin"][name]
                mu = lim - m0 if c["sense"] == "<=" else lim + m0
                sd = (m0 - mb) / sqrt_beta
            row[f"{name}_predicted_at_proposal"] = mu
            row[f"{name}_predicted_at_proposal_lower"] = None if mu is None else mu - 2 * sd
            row[f"{name}_predicted_at_proposal_upper"] = None if mu is None else mu + 2 * sd
            row[f"{name}_margin_predicted_at_proposal"] = m0
            row[f"{name}_margin_cautious_at_proposal"] = mb
        for c in soft:
            row[f"p_{c['output']}_met_at_proposal"] = None if p is None else math.exp(p["score"]["log_pof"][c["output"]])
        row.update({f"measured_{o}": t["outputs"][o] for o in outputs})
        for c in hard:
            row[f"{c['output']}_margin_measured"] = t["measured_margin"][c["output"]]
        row["stop_signals_active"] = ";".join(s for s, v in after["stop_signals"].items() if active(v))
        row["stop_signals_first_fired"] = ";".join(s for s, ft in log["first_fired"].items() if ft == t["trial"])
        row["recommended_trial"] = rec.get("trial")
        row["recommendation_flag"] = rec.get("flag")
        row.update({f"recommended_{k}": (rec.get("setting") or {}).get(k) for k in knobs})
        for o in outputs:
            pv = (rec.get("predicted_true_value") or {}).get(o) or {}
            row[f"recommendation_{o}_predicted"] = pv.get("median", pv.get("mean"))
            row[f"recommendation_{o}_predicted_lower"] = pv.get("lower")
            row[f"recommendation_{o}_predicted_upper"] = pv.get("upper")
        for c in soft:
            row[f"recommendation_p_{c['output']}_met"] = (rec.get("pof") or {}).get(c["output"])
        rows.append(row)
    return rows


# ----------------------------------------------------------------- markdown


def _n(v: Any, fmt: str = "{:.4g}") -> str:
    return "–" if v is None else fmt.format(v)


def _p(v: float | None) -> str:
    if v is None:
        return "–"
    return "< 0.01" if v < 0.005 else "> 0.99" if v > 0.995 else f"{v:.2f}"


def _band(mid, lo, hi, symmetric: bool) -> str:
    if mid is None:
        return "–"
    return f"{mid:.3g} ± {(hi - lo) / 2:.2g}" if symmetric else f"{mid:.3g} [{lo:.3g}, {hi:.3g}]"


def markdown(record: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    log, plant = record["log"], record["plant"]
    cfg = log["config"]
    knobs = [i["name"] for i in cfg["inputs"]]
    outputs = cfg["outputs"]
    hard = [c for c in cfg["constraints"] if c["kind"] == "hard"]
    soft = [c for c in cfg["constraints"] if c["kind"] == "soft"]
    log_out = {o["name"] for o in outputs if o["transform"] == "log"}
    obj = cfg["objective"]
    lines = [
        f"# Example run: safe BO on the benchmark plant, variant {plant['description'].split(':')[0]}, seed {SEED}",
        "",
        f"{len(rows)} trials; objective: {obj['direction']} {obj['output']} (target {obj['target']}); constraints: "
        + "; ".join(f"{c['output']} {c['sense']} {c['limit']} ({c['kind']})" for c in cfg["constraints"])
        + ". Generic, fictional plant (experiments/common/plants.py).",
        "",
        "Predictions are of the true value, without measurement noise (±2σ; for a log-transformed output, "
        "the median with its [−2σ, +2σ] range). Stop signals: the ones active after the trial, in bold where one fired "
        "for the first time (`little_left_to_gain` is evaluated at the proposal for the trial).",
        "",
        "## At the proposal, and the measurement",
        "",
    ]
    head = ["Trial", "Mode", *knobs]
    head += [f"{c['output']} predicted ±2σ" for c in hard]
    head += [f"P({c['output']} met)" for c in soft]
    head += [f"{c['output']} margin: cautious / measured" for c in hard]
    head += [f"Measured {o['name']}" for o in outputs]
    head += ["Stop signals"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        first = set(filter(None, r["stop_signals_first_fired"].split(";")))
        sig = ", ".join(f"**{SIGNAL_NAMES[s]}**" if s in first else SIGNAL_NAMES[s] for s in filter(None, r["stop_signals_active"].split(";")))
        cells = [str(r["trial"]), r["mode"], *[_n(r[f"proposed_{k}"]) for k in knobs]]
        cells += [
            _band(r[f"{c['output']}_predicted_at_proposal"], r[f"{c['output']}_predicted_at_proposal_lower"], r[f"{c['output']}_predicted_at_proposal_upper"], True)
            for c in hard
        ]
        cells += [_p(r[f"p_{c['output']}_met_at_proposal"]) for c in soft]
        for c in hard:
            cautious, measured = r[c["output"] + "_margin_cautious_at_proposal"], r[c["output"] + "_margin_measured"]
            cells.append(_n(cautious, "{:.3g}") + " / " + _n(measured, "{:.3g}"))
        cells += [_n(r[f"measured_{o['name']}"]) for o in outputs]
        cells += [sig or "–"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## The recommendation after each trial", ""]
    head = ["Trial", "Recommended trial", *knobs, *[f"{o['name']} predicted" for o in outputs], *[f"P({c['output']} met)" for c in soft], "Flag"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [str(r["trial"]), _n(r["recommended_trial"], "{}"), *[_n(r[f"recommended_{k}"]) for k in knobs]]
        cells += [
            _band(r[f"recommendation_{o['name']}_predicted"], r[f"recommendation_{o['name']}_predicted_lower"], r[f"recommendation_{o['name']}_predicted_upper"], o["name"] not in log_out)
            for o in outputs
        ]
        cells += [_p(r[f"recommendation_p_{c['output']}_met"]) for c in soft]
        cells += [r["recommendation_flag"] or "–"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------- figure


def figure(record: dict[str, Any], rows: list[dict[str, Any]]) -> list[Path]:
    log, plant = record["log"], record["plant"]
    cfg = log["config"]
    hard = next(c for c in cfg["constraints"] if c["kind"] == "hard")
    h, obj = hard["output"], cfg["objective"]["output"]
    unit = {o["name"]: o["unit"] for o in cfg["outputs"]}
    true_trials = [t["values"] for t in record["true"]["trials"]]
    true_rec = [r["values"][obj] for r in record["true"]["recommendations"]]
    trials = [r["trial"] for r in rows]
    blue = series("safe_bo")[2]

    with style():
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.6, 6.2), sharex=True, layout="constrained", gridspec_kw={"height_ratios": [1.25, 1]})
        # top: the hard constraint per trial
        top.axhline(hard["limit"], color=INK, linewidth=1.0)
        top.annotate(f"limit {hard['limit']:g}", xy=(1, hard["limit"]), xytext=(0, 3), textcoords="offset points", color=INK, fontsize=7.5)
        for r in rows:
            lo, hi = r[f"{h}_predicted_at_proposal_lower"], r[f"{h}_predicted_at_proposal_upper"]
            if lo is not None:
                top.plot([r["trial"]] * 2, [lo, hi], color=AXIS, linewidth=2.2, solid_capstyle="butt", zorder=1)
        top.scatter(trials, [t[h] for t in true_trials], marker="_", s=70, color=INK, linewidths=1.2, zorder=2)
        for mode, (label, colour, marker) in MODES.items():
            shown = MODE_TEXT.get(mode, mode)
            xs = [r["trial"] for r in rows if r["mode"] == shown]
            if xs:
                top.scatter(xs, [r[f"measured_{h}"] for r in rows if r["mode"] == shown], marker=marker, s=34, color=colour, edgecolors=SURFACE, linewidths=0.6, zorder=3)
        top.set_ylabel(f"{h} [{unit[h]}]")
        top.set_title(f"{h} per trial against its limit", loc="left")
        modes_present = [m for m in MODES if any(r["mode"] == MODE_TEXT.get(m, m) for r in rows)]
        handles = [Line2D([], [], linestyle="", marker=MODES[m][2], markersize=6, color=MODES[m][1], markeredgecolor=SURFACE, label=f"measured: {MODES[m][0].lower()}") for m in modes_present]
        handles += [
            Line2D([], [], color=AXIS, linewidth=2.2, label="predicted ±2σ at the proposal"),
            Line2D([], [], linestyle="", marker="_", markersize=9, color=INK, label="true value (simulation only)"),
        ]
        top.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))

        # bottom: the objective at the recommendation
        mid = [r[f"recommendation_{obj}_predicted"] for r in rows]
        lo = [r[f"recommendation_{obj}_predicted_lower"] for r in rows]
        hi = [r[f"recommendation_{obj}_predicted_upper"] for r in rows]
        bottom.fill_between(trials, lo, hi, color=blue, alpha=0.15, linewidth=0, step="mid")
        bottom.plot(trials, mid, color=blue, linewidth=1.6, drawstyle="steps-mid", label="predicted ±2σ (median, range)")
        bottom.plot(trials, true_rec, color=INK, linewidth=1.2, linestyle="--", drawstyle="steps-mid", label="true value (simulation only)")
        best = plant["true_best"]["objective"]
        bottom.axhline(best, color=INK_2, linewidth=0.8, linestyle=":")
        bottom.annotate(f"true best {best:.3g}", xy=(trials[-1], best), xytext=(0, -10), textcoords="offset points", ha="right", color=INK_2, fontsize=7.5)
        target = cfg["objective"]["target"]
        bottom.axhline(target, color=INK_2, linewidth=0.8, linestyle="-.")
        bottom.annotate(f"target {target:g}", xy=(trials[-1], target), xytext=(0, 3), textcoords="offset points", ha="right", color=INK_2, fontsize=7.5)
        bottom.set_ylabel(f"{obj} at the recommendation [{unit[obj]}]")
        bottom.set_xlabel("Trial")
        bottom.set_title(f"{obj} at the recommendation after each trial", loc="left")
        bottom.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        bottom.set_xlim(0.5, trials[-1] + 0.9)

        # stop signals: a line where each first fired, labelled to its left in a band above the limit
        lo_y, hi_y = top.get_ylim()
        top.set_ylim(lo_y, max(hi_y, hard["limit"]) + 0.16 * (max(hi_y, hard["limit"]) - lo_y))
        firsts = sorted((ft - 0.5 if s == AT_PROPOSAL else ft + 0.5, s) for s, ft in log["first_fired"].items() if ft is not None)
        for k, (x, s) in enumerate(firsts):
            for ax in (top, bottom):
                ax.axvline(x, color=INK_2, linewidth=0.8, linestyle=(0, (2, 2)), zorder=0)
            top.annotate(SIGNAL_NAMES[s], xy=(x, 1.0), xycoords=("data", "axes fraction"), xytext=(-3, -3 - 10 * (k % 2)), textcoords="offset points", color=INK_2, fontsize=7, va="top", ha="right")
        return save(fig, FIGURES / "example_run")


def main() -> int:
    record = run_one(Job(plant=VARIANT, arm="safe_bo", seed=SEED, budget=BUDGET))
    write_record(record, RESULTS / "run.json")
    if record["status"] != "ok":
        print(record["error"])
        return 1
    record = read_record(RESULTS / "run.json")
    rows = engineer_rows(record)
    write_csv(rows, list(rows[0]), RESULTS / "trials.csv")
    (RESULTS / "trials.md").write_text(markdown(record, rows), encoding="utf-8")
    paths = figure(record, rows)
    log = record["log"]
    print(f"{get_plant(VARIANT).description}; seed {SEED}; {len(rows)} trials in {record['wall_time_s']:.1f} s")
    counts = {MODE_TEXT.get(m, m): sum(r["mode"] == MODE_TEXT.get(m, m) for r in rows) for m in MODES}
    print("modes: " + ", ".join(f"{m} {n}" for m, n in counts.items() if n))
    print("stop signals first fired: " + ", ".join(f"{SIGNAL_NAMES[s]} {ft if ft is not None else 'never'}" for s, ft in log["first_fired"].items()))
    print("engine warnings: " + str(len(log["warnings"])))
    print("wrote " + ", ".join(str(p.relative_to(HERE)) for p in [RESULTS / "trials.csv", RESULTS / "trials.md", *paths]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
