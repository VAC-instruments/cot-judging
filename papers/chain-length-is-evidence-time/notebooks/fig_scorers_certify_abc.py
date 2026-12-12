"""Figure: what a reward model's scores certify on real chains, in three panels.

Panel (a) spans the top row; panels (b) and (c) share the bottom row.

Each panel draws the reading that the paper's printed numbers about it use. The module plots stored values and fits
nothing.
(a) The raw-score reading. Evidence per step by depth, E|xi_t|, where xi_t = log(p_t / (1 - p_t)) is the log-odds of
    the raw score p_t of step t, for four public reward models scoring the same 6,400 chains, at steps 1 to 12, over
    the chains alive at each step, with the bootstrap interval over problems as a band.
    File: results/shared_chains/scorer_families_analysis.json, `profiles[s]` (`t`, `mean`, `lo`, `hi`); these
    profiles equal part `old` of results/reanalysis/scorer_families_analysis.json.
(b) The raw-score reading. The residual effect of the larger of the two Skywork scorers on log mean chain length
    when the rate is read on a prefix of tau = 2, 3, 4, 5 or 8 steps and on the whole chain, with its bootstrap
    interval over problems, beside the exact-identity yardstick (mean and 2 standard deviations across its six
    simulated worlds), which the file stores at tau = 3, 4, 5 and the whole chain.
    File: results/shared_chains/two_scorer_profile.json, `early_rate_tests[tau].prm_indicator` and
    `chain_average_test.prm_indicator` (`estimate`, `lo`, `hi`), and `matched_control_early_rate[k].prm_indicator`
    (`mean`, `sd`, `n`), where k = 1000000 is the whole chain.
(c) The evidence reading (part `new`). Verdict accuracy on the chains with a decided label against the mean stopping
    step over all 6,400 chains at delta = 0.05, for the stop on the raw scores (open markers) and the stop on the
    recalibrated walk fitted on held-out folds of problems (filled markers), with the majority class over the decided
    chains (dotted line).
    Files: results/problem_folds/calibrate_then_stop.json, `new[s]["raw_r2_0.05"]` and `new[s]["r2lr_0.05"]`
    (`mean_T`, `acc_all.decided`); results/problem_folds/stop_rules_four_scorers.json, `majority_class_v3.decided`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import figure_style as st

KEY = {"prm_a": "skywork-1.5b", "prm_b": "skywork-7b", "qwen_prm": "qwen-prm-7b", "shepherd": "math-shepherd-7b"}
DELTA = "0.05"
# (b): the prefix lengths of the rate; the whole chain is drawn after them, and the yardstick keys it as 1000000.
TAUS = ("2", "3", "4", "5", "8")
WHOLE = "1000000"


def draw(res: Path, figdir: Path) -> Path:
    st.apply()
    fam = json.loads((res / "shared_chains" / "scorer_families_analysis.json").read_text())["profiles"]
    prof = json.loads((res / "shared_chains" / "two_scorer_profile.json").read_text())
    cal = json.loads((res / "problem_folds" / "calibrate_then_stop.json").read_text())["new"]
    maj = json.loads((res / "problem_folds" / "stop_rules_four_scorers.json").read_text())["majority_class_v3"]["decided"]

    fig = plt.figure(figsize=(st.TEXTWIDTH_IN, 4.6), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])

    # (a) evidence per step by depth, with the bootstrap band over problems.
    for s in ("qwen_prm", "shepherd", "prm_b", "prm_a"):
        p = fam[s]
        t = np.array(p["t"])
        c = st.SCORER_COLOR[KEY[s]]
        ax_a.plot(t, p["mean"], "-o", color=c, ms=2.8, lw=1.1)
        ax_a.fill_between(t, p["lo"], p["hi"], color=c, alpha=0.18, lw=0)
        ax_a.text(t[-1] + 0.3, p["mean"][-1], st.SCORER_NAME[KEY[s]], color=c, fontsize=8, va="center")
    ax_a.set_yscale("log")
    ax_a.set_yticks([0.5, 1, 2, 5])
    ax_a.set_yticklabels(["0.5", "1", "2", "5"])
    ax_a.minorticks_off()
    ax_a.set_xlim(0.6, 17.5)
    ax_a.set_xticks([1, 4, 8, 12])
    ax_a.set_xlabel("reasoning step $t$")
    # 8.6 pt, so that the subscript t (set at 0.7 of the label size) prints at 6 pt or more.
    ax_a.set_ylabel(r"evidence per step $\mathbb{E}|\xi_t|$ (nats)", fontsize=8.6)
    st.panel_label(ax_a, "a")

    # (b) residual scorer effect against the prefix horizon, then the whole chain; the yardstick sits beside the
    # measured point at each horizon where the run stores one.
    xs = list(range(len(TAUS))) + [len(TAUS) + 0.6]
    lab = list(TAUS) + ["whole\nchain"]
    ests = [prof["early_rate_tests"][k]["prm_indicator"] for k in TAUS] + [prof["chain_average_test"]["prm_indicator"]]
    est = np.array([e["estimate"] for e in ests])
    lo = np.array([e["lo"] for e in ests])
    hi = np.array([e["hi"] for e in ests])
    ax_b.errorbar(xs, est, yerr=[est - lo, hi - est], fmt="o", color=st.SCORER_COLOR["skywork-7b"], ms=3.8,
                  capsize=1.8, elinewidth=0.9, lw=0)
    ctrl = prof["matched_control_early_rate"]
    cx, cy, ce = [], [], []
    for x, k in zip(xs, (*TAUS, WHOLE), strict=True):
        if k in ctrl:
            y = ctrl[k]["prm_indicator"]
            cx.append(x + 0.18)
            cy.append(y["mean"])
            ce.append(2 * y["sd"])
    ax_b.errorbar(cx, cy, yerr=ce, fmt="s", color=st.OKABE_ITO["grey"], ms=3.4, capsize=1.8,
                  elinewidth=0.9, lw=0)
    ax_b.axhline(0, color="black", lw=0.6)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(lab)
    ax_b.set_xlabel(r"prefix read by the rate, $\tau$ steps")
    ax_b.set_ylabel("larger scorer's residual effect\non log mean chain length")
    ax_b.text(0.02, 0.97, "measured", color=st.SCORER_COLOR["skywork-7b"], transform=ax_b.transAxes,
              va="top", fontsize=8)
    ax_b.text(0.02, 0.87, "exact-identity yardstick", color=st.OKABE_ITO["grey"], transform=ax_b.transAxes,
              va="top", fontsize=8)
    st.panel_label(ax_b, "b")

    # (c) verdict accuracy on the decided chains against mean stopping step over all chains, raw scores -> the
    # recalibrated walk. The markers sit above the arrows, so an arrow that crosses a marker passes behind the marker.
    ax_c.axhline(maj, color="black", lw=0.7, ls=":")
    ax_c.text(11.4, maj + 0.004, "majority class", fontsize=8, ha="right", va="bottom")
    for s in ("prm_a", "prm_b", "qwen_prm", "shepherd"):
        c = st.SCORER_COLOR[KEY[s]]
        r, q = cal[s][f"raw_r2_{DELTA}"], cal[s][f"r2lr_{DELTA}"]
        rx, ry = r["mean_T"], r["acc_all"]["decided"]
        qx, qy = q["mean_T"], q["acc_all"]["decided"]
        ax_c.annotate("", xy=(qx, qy), xytext=(rx, ry),
                      arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, mutation_scale=7, shrinkA=3, shrinkB=3))
        ax_c.plot(rx, ry, "o", mfc="white", mec=c, ms=4.2, mew=1.0, zorder=4)
        ax_c.plot(qx, qy, "o", color=c, ms=4.2, zorder=4)
    ax_c.set_xlim(0.8, 11.5)
    ax_c.set_ylim(0.55, 0.86)
    ax_c.set_xlabel(r"mean stopping step at $\delta = 0.05$ (all chains)")
    ax_c.set_ylabel("verdict accuracy")
    ax_c.plot([], [], "o", mfc="white", mec="#444444", ms=4.2, label="raw scores")
    ax_c.plot([], [], "o", color="#444444", ms=4.2, label="recalibrated")
    ax_c.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2)
    st.panel_label(ax_c, "c")

    return st.save(fig, figdir / "scorers_certify_abc.pdf")
