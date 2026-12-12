"""Figure: the fine-tuned policies scored by reward models of other families.

Terminal score and prefix evidence rate of each training arm's held-out chains at the first and last checkpoint,
under the Qwen2.5-Math and Math-Shepherd process reward models and, for the terminal score, the two Skywork scorers
of the training run, with the seed range at the last checkpoint. Pure plotter over
results/training/cross_family_scoring.json and results/training/dense_reward_four_arm_analysis.json (the seed ranges
of the two Skywork scorers).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figure_style as st  # noqa: E402


FAMILIES = ("qwen_prm", "shepherd")
# Each scorer's key in figure_style, which sets its color and display name in every figure.
STYLE_KEY = {"qwen_prm": "qwen-prm-7b", "shepherd": "math-shepherd-7b", "skywork_1p5b": "skywork-1.5b",
             "skywork_7b": "skywork-7b"}
# The role of each Skywork scorer in the training run, written after its name in the key.
ROLE = {"skywork_1p5b": " (training)", "skywork_7b": " (held out)"}

# Two lines each, so the labels of neighboring arms stay apart at print size.
ARM_LABEL = {"dense": "dense log-odds\nreward", "progress": "progress\nreward", "outcome": "outcome\nonly",
             "terminal": "terminal\nbonus"}


def _figure(out: dict[str, Any], by_arm: dict[str, Any], path: Path) -> Path:
    arms = out["arms"]
    first, last = out["steps"][0], out["steps"][-1]
    fams = list(FAMILIES) + (["skywork_1p5b", "skywork_7b"] if out.get("reference_skywork") else [])
    # Drawn at the width it prints (0.96 of the text width), so the text prints at the style's size.
    fig, axes = plt.subplots(1, 2, figsize=(0.96 * st.TEXTWIDTH_IN, 2.7), layout="constrained")
    for ax, key, title in ((axes[0], "p_T", "terminal score $p_T$"), (axes[1], "K_prefix4", "prefix evidence rate (first four steps)")):
        # The Skywork scorers appear in the terminal-score panel only, so each panel centers the scorers it draws on
        # the arm's tick.
        drawn = [f for f in fams if f in FAMILIES or key == "p_T"]
        for fi, fam in enumerate(drawn):
            xs = np.arange(len(arms)) + (fi - (len(drawn) - 1) / 2) * 0.16
            for xi, a in zip(xs, arms, strict=True):
                if fam in FAMILIES:
                    L0, L1 = out["families"][fam]["levels"][f"{a}_step{first}"][key], out["families"][fam]["levels"][f"{a}_step{last}"][key]
                    y0, y1, lo, hi = L0["mean"], L1["mean"], L1["min"], L1["max"]
                else:
                    if a not in out["reference_skywork"]:
                        continue
                    r = out["reference_skywork"][a]
                    y0, y1 = (r["p_T_first"], r["p_T_last"]) if fam == "skywork_1p5b" else (r["p7b_T_first"], r["p7b_T_last"])
                    # The seed range at the last checkpoint comes from the four-arm analysis, whose seed mean is the
                    # plotted point.
                    rec = by_arm[a]["steps"][str(last)]["greedy"]["p_T_mean" if fam == "skywork_1p5b" else "p7b_T_mean"]
                    if rec["mean"] != y1:
                        msg = f"{fam} {a}: four-arm seed mean {rec['mean']} differs from the plotted {y1}"
                        raise ValueError(msg)
                    lo, hi = rec["min"], rec["max"]
                col = st.SCORER_COLOR[STYLE_KEY[fam]]
                ax.plot([xi, xi], [y0, y1], color=col, lw=1.0)
                ax.plot(xi, y0, "o", mfc="white", mec=col, ms=4, mew=0.9)
                ax.errorbar(xi, y1, yerr=[[y1 - lo], [hi - y1]], fmt="o", color=col, ms=4, capsize=1.5,
                            elinewidth=0.8)
        ax.set_xticks(np.arange(len(arms)))
        ax.set_xticklabels([ARM_LABEL[a] for a in arms])
        # Half a unit on either side keeps the outer tick labels within the axes.
        ax.set_xlim(-0.5, len(arms) - 0.5)
        ax.set_title(title)
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel(f"open: step {first}; filled: step {last}\n(seed min-max)")
    # A key of markers, one color per scorer.
    handles = [plt.Line2D([], [], ls="none", marker="o", color=st.SCORER_COLOR[STYLE_KEY[f]]) for f in fams]
    labels = [st.SCORER_NAME[STYLE_KEY[f]] + ROLE.get(f, "") for f in fams]
    fig.legend(handles, labels, loc="outside lower center", ncol=len(fams), handletextpad=0.2, columnspacing=1.6)
    return st.save(fig, path)


def draw(res: Path, figdir: Path) -> Path:
    st.apply()
    out = json.loads((res / "training" / "cross_family_scoring.json").read_text())
    by_arm = json.loads((res / "training" / "dense_reward_four_arm_analysis.json").read_text())["by_arm"]
    return _figure(out, by_arm, figdir / "cross_family_scoring.pdf")
