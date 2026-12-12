"""Figure: the confidence target on real chains, realized information at the stop over the boundary.

Input: results/allocation/confidence_target_sweep.json (two reward-model scales x two seeds, 5,600 chains per
combination; per-target ratio of realized information at stopping to A(delta), with bootstrap intervals, for the
uncensored chains that stop at the upper boundary, and for those among the chains uncensored at every target; the
positive-step statistic E[xi^2 | xi > 0] / (2 E[xi | xi > 0]) of the score increments, which is not the
renewal-theory limit of the overshoot, since the steps take both signs).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import figure_style as st

SCORER = {"1.5B": "skywork-1.5b", "7B": "skywork-7b"}
MARK = {0: "o", 1: "s"}
JIT = {("1.5B", 0): 0.955, ("1.5B", 1): 0.985, ("7B", 0): 1.015, ("7B", 1): 1.045}


def draw(res: Path, figdir: Path) -> Path:
    st.apply()
    d = json.loads((res / "allocation" / "confidence_target_sweep.json").read_text())
    c_renewal = d["renewal_prediction"]["mean"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(st.TEXTWIDTH_IN, 2.45), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.45, 1.0]})

    # (a) ratio of realized information to the boundary, constant cohort filled, all chains open.
    a_grid = np.linspace(2.6, 10.0, 200)
    ax_a.plot(a_grid, 1 + c_renewal / a_grid, "--", color="black", lw=1.0,
              label="$1+c/A$, positive-step $c$")
    ax_a.axhline(1.0, color="#999999", lw=0.6)
    for key, filled in (("cells_constant_cohort", True), ("cells", False)):
        for cell in d[key]:
            rung, seed = cell["rung"], cell["seed"]
            color = st.SCORER_COLOR[SCORER[rung]]
            xs, ys, lo, hi = [], [], [], []
            for dk, v in cell["per_delta"].items():
                xs.append(v["A"] * JIT[(rung, seed)])
                ys.append(v["ratio_mean"])
                lo.append(v["ratio_mean"] - v["ratio_ci"][0])
                hi.append(v["ratio_ci"][1] - v["ratio_mean"])
            ax_a.errorbar(xs, ys, yerr=[lo, hi], fmt=MARK[seed], color=color, ms=3.6,
                          mfc=color if filled else "white", mew=0.9, elinewidth=0.7, capsize=1.2,
                          lw=0)
    ax_a.set_xscale("log")
    a_ticks = [cell for cell in d["cells"][0]["per_delta"].values()]
    ax_a.set_xticks([v["A"] for v in a_ticks])
    ax_a.set_xticklabels([f"{v['A']:.2f}\n($\\delta$={k})" for k, v in d["cells"][0]["per_delta"].items()])
    ax_a.minorticks_off()
    ax_a.set_xlabel("boundary $A(\\delta)=\\log((1-\\delta)/\\delta)$ (nats)")
    ax_a.set_ylabel("evidence at the stop, $\\Lambda_{T^\\star}/A(\\delta)$")
    st.panel_label(ax_a, "a")
    handles = [
        plt.Line2D([], [], ls="--", color="black", lw=1.0, label=f"$1+c/A$, positive-step $c={c_renewal:.3f}$"),
        plt.Line2D([], [], ls="", marker="o", color=st.SCORER_COLOR["skywork-1.5b"], label="1.5B reward model"),
        plt.Line2D([], [], ls="", marker="o", color=st.SCORER_COLOR["skywork-7b"], label="7B reward model"),
        plt.Line2D([], [], ls="", marker="o", color="#555555", mfc="#555555", label="chains uncensored at every target"),
        plt.Line2D([], [], ls="", marker="o", color="#555555", mfc="white", label="all uncensored chains"),
    ]
    ax_a.legend(handles=handles, loc="upper right", handlelength=1.6, borderaxespad=0.2)

    # (b) censored share by target, the reason the constant cohort is needed.
    for cell in d["cells"]:
        rung, seed = cell["rung"], cell["seed"]
        color = st.SCORER_COLOR[SCORER[rung]]
        xs = [v["A"] for v in cell["per_delta"].values()]
        ys = [v["censored_frac"] for v in cell["per_delta"].values()]
        ax_b.plot(xs, ys, "-", marker=MARK[seed], color=color, ms=3.6, lw=1.0,
                  label=f"{rung}, seed {seed}")
    ax_b.set_xscale("log")
    ax_b.set_xticks([v["A"] for v in a_ticks])
    ax_b.set_xticklabels([f"{v['A']:.2f}" for v in a_ticks])
    ax_b.minorticks_off()
    ax_b.set_xlabel("boundary $A(\\delta)$ (nats)")
    ax_b.set_ylabel("share of chains censored")
    ax_b.set_ylim(0, 0.56)
    ax_b.legend(loc="upper left", handlelength=1.6, borderaxespad=0.2)
    st.panel_label(ax_b, "b")

    return st.save(fig, figdir / "delta_sweep_real_chains.pdf")
