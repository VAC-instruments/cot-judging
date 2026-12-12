"""Figure: stopping rules on the same chains under four reward models.

Verdict accuracy against mean stopping step on the chains with a decided label, under each of the four reward
models, for six stopping rules swept over their thresholds. The cumulative-evidence stop and a fixed length on the
walk's posterior read the recalibrated walk, fitted on folds of problems; the last-step, running-minimum,
running-product and fixed-length rules read the raw step scores. Filled markers show the cumulative-evidence stop at
delta = 0.2, 0.1 and 0.05, an open marker shows the same stop on raw scores at delta = 0.05, and the dotted line is the
majority class. Pure plotter over results/problem_folds/stop_rules_four_scorers_curves.json (the swept curves),
results/problem_folds/stop_rules_four_scorers.json (the stops and the majority class) and
results/problem_folds/calibrate_then_stop.json (the stop on raw scores).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import figure_style as st  # noqa: E402

# The panels, left to right: the two Skywork models, then the two further families.
SCORERS = ("prm_a", "prm_b", "qwen_prm", "shepherd")
STYLE_KEY = {"prm_a": "skywork-1.5b", "prm_b": "skywork-7b", "qwen_prm": "qwen-prm-7b", "shepherd": "math-shepherd-7b"}
BLACK = st.OKABE_ITO["black"]
# Each rule's key in the stored curves, its label, color and line style. The two rules on the recalibrated walk are
# black, the four rules on raw step scores take colors, and both fixed lengths take dashed lines.
RULES = (
    ("r2lr", "cumulative evidence, recalibrated", BLACK, "-"),
    ("pfixed", "fixed length, recalibrated posterior", BLACK, "--"),
    ("last", "last step, raw scores", st.OKABE_ITO["vermillion"], "-"),
    ("min", "running minimum, raw scores", st.OKABE_ITO["blue"], "-"),
    ("prod", "running product, raw scores", st.OKABE_ITO["bluishgreen"], "-"),
    ("fixed", "fixed length, raw scores", st.OKABE_ITO["grey"], "--"),
)
# The cumulative-evidence stop at three error levels (filled markers), and on raw scores at the smallest (open). A thin
# white edge keeps the markers at delta = 0.1 and 0.05 apart where they sit half a step from each other.
DELTAS = (("0.2", "^"), ("0.1", "s"), ("0.05", "o"))
RAW_DELTA = "0.05"
FILLED = {"ms": 4.4, "color": BLACK, "mec": "white", "mew": 0.6}
OPEN = {"ms": 4.0, "mfc": "white", "mec": BLACK, "mew": 0.8}


def draw(res: Path, figdir: Path) -> Path:
    st.apply()
    rea = res / "problem_folds"
    swept = json.loads((rea / "stop_rules_four_scorers_curves.json").read_text())
    summary = json.loads((rea / "stop_rules_four_scorers.json").read_text())
    raw = json.loads((rea / "calibrate_then_stop.json").read_text())["new"]
    # The swept file is the summary with each rule's curve added, so its stops and majority class are the summary's.
    for s in SCORERS:
        for d, _ in DELTAS:
            if swept["new"][s][d]["ref"] != summary["new"][s][d]["ref"]:
                raise ValueError(f"{s} at delta {d}: the stop in the swept file differs from the summary")
    if swept["majority_class_v3"] != summary["majority_class_v3"]:
        raise ValueError("the majority class in the swept file differs from the summary")
    majority = summary["majority_class_v3"]["decided"]
    fig, axes = plt.subplots(1, len(SCORERS), figsize=(st.TEXTWIDTH_IN, 3.1), sharey=True, layout="constrained")
    for ax, s in zip(axes, SCORERS, strict=True):
        ax.axhline(majority, color=BLACK, lw=0.6, ls=":", zorder=1)
        for key, _, colour, ls in RULES:
            curve = swept["new"][s]["curves"][key]
            ax.plot([p["mean_T"] for p in curve], [p["accuracy"] for p in curve], color=colour, ls=ls, lw=1.0, zorder=2)
        for d, marker in DELTAS:
            ref = summary["new"][s][d]["ref"]
            ax.plot([ref["mean_T"]], [ref["accuracy"]], ls="none", marker=marker, zorder=4, **FILLED)
        stop = raw[s][f"raw_r2_{RAW_DELTA}"]
        ax.plot([stop["mean_T_decided"]], [stop["acc_all"]["decided"]], ls="none", marker="o", zorder=4, **OPEN)
        ax.set_title(st.SCORER_NAME[STYLE_KEY[s]])
        # The swept mean steps run from 1 to about 11.
        ax.set_xlim(0.5, 11.5)
        ax.set_xticks([2, 4, 6, 8, 10])
        ax.set_xlabel("mean stopping step\non decided chains")
    axes[0].set_ylim(0.4, 0.88)
    axes[0].set_yticks([0.4, 0.5, 0.6, 0.7, 0.8])
    axes[0].set_ylabel("verdict accuracy\non decided chains")
    # Two keys outside the panels: the six rules above, the markers and the majority line below.
    rule_keys = [Line2D([], [], color=colour, ls=ls, lw=1.0) for _, _, colour, ls in RULES]
    fig.legend(rule_keys, [label for _, label, _, _ in RULES], loc="outside upper center", ncol=3, handlelength=2.2,
               handletextpad=0.4, columnspacing=1.2)
    mark_keys = [Line2D([], [], ls="none", marker=marker, **FILLED) for _, marker in DELTAS]
    mark_keys.append(Line2D([], [], ls="none", marker="o", **OPEN))
    mark_keys.append(Line2D([], [], color=BLACK, lw=0.6, ls=":"))
    mark_labels = [rf"stop at $\delta = {d}$" for d, _ in DELTAS]
    mark_labels += [rf"stop on raw scores at $\delta = {RAW_DELTA}$", "majority class"]
    fig.legend(mark_keys, mark_labels, loc="outside lower center", ncol=len(mark_labels), handlelength=1.5,
               handletextpad=0.4, columnspacing=1.2)
    return st.save(fig, figdir / "stop_rules_pareto_4scorers.pdf")
