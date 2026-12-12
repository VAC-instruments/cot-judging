"""Figure: four reward models of three families scoring the same chains.

All three panels draw the evidence reading, in which each scorer's step scores are read through the recalibrated
walk fitted on held-out folds of problems. (a) The evidence-per-step profile of each of the four scorers on the same
chains:
E|xi_t| at each of the first 12 steps, averaged over each problem's chains that reach the step, then over problems.
The reading stores no interval at a single step, so the panel draws none. (b) For each pair of scorers, the
residual second-scorer effect at the tau = 4 prefix rate at delta = 0.2, over all chains, with its BCa 95% interval,
against the exact-identity yardstick (mean and 2 standard deviations). (c) For each scorer's stop on the
recalibrated walk at delta = 0.05, verdict accuracy on the chains with a decided label where the stop fires, with
its 95% interval, against the mean stopping step over all chains (a chain that ends before crossing counted at its
length), and the confidence stated by the stop, 1 - delta: a verdict read from the posterior on the chain's history
is wrong with probability at most delta at either boundary. Pure plotter over the evidence reading of
results/problem_folds/scorer_families_analysis.json, stored under the key `new`: `profiles` for (a), `pairs` at
delta = 0.2 for (b) and `scorers` at delta = 0.05 for (c).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

import figure_style as st  # noqa: E402

# Each scorer's key in figure_style, which sets its color and display name in every figure.
STYLE_KEY = {"prm_a": "skywork-1.5b", "prm_b": "skywork-7b", "qwen_prm": "qwen-prm-7b", "shepherd": "math-shepherd-7b"}
COL = {s: st.SCORER_COLOR[k] for s, k in STYLE_KEY.items()}
NAME = {s: st.SCORER_NAME[k] for s, k in STYLE_KEY.items()}
SHORT = {"prm_a": "S-1.5B", "prm_b": "S-7B", "qwen_prm": "Qwen", "shepherd": "Sheph."}
# (b): the observed effect and the yardstick in black and gray, apart from the four scorer colors of the key; the
# error level the pairs are read at.
OBSERVED, YARDSTICK = st.OKABE_ITO["black"], st.OKABE_ITO["grey"]
PAIR_DELTA = "0.2"
# (c): the error level of the stop, and the step axis. The four mean steps lie between 10.4 and 11.0, since most
# chains end before the walk crosses its boundary; an axis from 0 would draw the intervals of the Qwen and Skywork 7B
# models on top of each other.
STOP_DELTA = "0.05"
STEP_LIM, STEP_TICKS = (10.2, 11.2), (10.4, 10.6, 10.8, 11.0)


def draw(res: Path, figdir: Path) -> Path:
    st.apply()
    new = json.loads((res / "problem_folds" / "scorer_families_analysis.json").read_text())["new"]
    # Drawn at the width it prints (the text width), so the text prints at the style's size; (b) is wider for its six
    # pair labels.
    fig, axes = plt.subplots(1, 3, figsize=(st.TEXTWIDTH_IN, 2.7), layout="constrained",
                             gridspec_kw={"width_ratios": (1, 1.25, 1)})
    ax = axes[0]
    # (a) The reading stores the interval of each profile's ramp and none at a single step, so the panel draws no band.
    for s in STYLE_KEY:
        m = np.array(new["profiles"][s]["mean"])
        t = np.arange(1, len(m) + 1)
        ax.plot(t, m, color=COL[s], lw=1.0, marker="o", ms=2.5)
    # The axis starts at the multiple of 0.05 below the four profiles and ends just above them.
    means = np.concatenate([new["profiles"][s]["mean"] for s in STYLE_KEY])
    ax.set_ylim(np.floor(means.min() / 0.05) * 0.05, means.max() + 0.05 * (means.max() - means.min()))
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.set_xticks([2, 4, 6, 8, 10, 12])
    ax.set_xlabel("step $t$")
    ax.set_ylabel(r"$\mathbb{E}\,|\xi_t|$ (nats, all chains)")
    ax = axes[1]
    # (b) Each pair is keyed "<first scorer>|<second scorer>"; the effect is the second scorer's.
    pairs = list(new[PAIR_DELTA]["pairs"].items())
    labels, obs, lo, hi, ys, ysd = [], [], [], [], [], []
    for key, rep in pairs:
        a, b = key.split("|")
        t4 = rep["tau4_bca"]["prm_indicator"]
        y = rep["yardstick"]["tau4_indicator"]
        labels.append(f"{SHORT[a]} → {SHORT[b]}")
        obs.append(t4["est"])
        lo.append(t4["ci95"][0])
        hi.append(t4["ci95"][1])
        ys.append(y["mean"])
        ysd.append(2 * y["sd"])
    x = np.arange(len(pairs))
    ax.errorbar(x - 0.12, obs, yerr=[np.array(obs) - np.array(lo), np.array(hi) - np.array(obs)], fmt="o",
                color=OBSERVED, ms=3.5, capsize=1.5, elinewidth=0.8)
    ax.errorbar(x + 0.12, ys, yerr=ysd, fmt="s", color=YARDSTICK, ms=3.2, capsize=1.5, elinewidth=0.8)
    ax.axhline(0, color="black", lw=0.6, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("residual second-scorer effect\n" r"in $\log \bar T^\star$ ($\tau=4$)")
    # The error level and the chains of (b), above the data at the left.
    lo_b = min(min(lo), min(np.array(ys) - np.array(ysd)))
    hi_b = max(max(hi), max(np.array(ys) + np.array(ysd)))
    ax.set_ylim(lo_b - 0.08 * (hi_b - lo_b), hi_b + 0.1 * (hi_b - lo_b))
    ax.text(0.03, 0.97, rf"$\delta = {PAIR_DELTA}$, all chains", transform=ax.transAxes, ha="left", va="top")
    ax = axes[2]
    stops = new[STOP_DELTA]["scorers"]
    if set(stops) != set(STYLE_KEY):
        raise ValueError(f"panel (c) needs the four scorers, found {sorted(stops)}")
    for s in STYLE_KEY:
        x, acc = stops[s]["mean_T"], stops[s]["acc_stopped"]
        if not STEP_LIM[0] < x < STEP_LIM[1]:
            raise ValueError(f"panel (c): the mean step of {s}, {x}, lies outside the step axis {STEP_LIM}")
        lo, hi = acc["ci95"]
        ax.errorbar([x], [acc["est"]], yerr=[[acc["est"] - lo], [hi - acc["est"]]], fmt="o", ms=4, color=COL[s],
                    mec="black", mew=0.5, capsize=1.5, elinewidth=0.8, zorder=3)
    # The confidence stated by the stop at its error level: a verdict at either boundary is wrong with probability at
    # most delta.
    delta = float(STOP_DELTA)
    ax.axhline(1 - delta, color="black", lw=0.6, ls=":")
    ax.set_xlabel(r"mean stopping step at $\delta = 0.05$" + "\n(all chains)")
    ax.set_ylabel("verdict accuracy\non stopped chains")
    ax.set_xlim(*STEP_LIM)
    ax.set_xticks(STEP_TICKS)
    ax.set_ylim(0.85, 0.97)
    ax.set_yticks([0.85, 0.90, 0.95])
    for a, lab in zip(axes, "abc", strict=True):
        st.panel_label(a, lab)
    # Two keys outside the panels: the scorer colors of (a) and (c) above; the two series of (b) and the dotted line
    # of (c) below.
    scorer_keys = [plt.Line2D([], [], ls="none", marker="o", color=COL[s]) for s in STYLE_KEY]
    fig.legend(scorer_keys, [NAME[s] for s in STYLE_KEY], loc="outside upper center", ncol=len(STYLE_KEY),
               handletextpad=0.2, columnspacing=1.6)
    series_keys = [plt.Line2D([], [], ls="none", marker="o", color=OBSERVED, ms=3.5),
                   plt.Line2D([], [], ls="none", marker="s", color=YARDSTICK, ms=3.2),
                   plt.Line2D([], [], color="black", lw=0.6, ls=":")]
    fig.legend(series_keys, ["(b) observed (BCa 95%)", "(b) exact-identity yardstick",
                             r"(c) stated confidence at $\delta = 0.05$"], loc="outside lower center",
               ncol=len(series_keys), handletextpad=0.5, columnspacing=1.6)
    return st.save(fig, figdir / "scorer_families_same_chains.pdf")
