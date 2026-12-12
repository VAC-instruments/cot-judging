"""Appendix summary figure: the synthetic stages, one panel per stage.

No theorem predicts the coverage in (e) or the realized solved-count regret in (f) and (g).

Data (all in results/synthetic/):
(a) binary reward model, results/synthetic/synthetic_stages.json, stage d1 (300 chains per gap): mean stopping step against
    the gap, with Wald's A/K.
(b) multi-class reward model, the same file, stage d2 (200 chains per N): mean stopping step against the number of
    candidates N, with the bound (log N + log 1/delta)/K_min.
(c) depth decay, results/synthetic/depth_decay_decided_split.json (the d3 stage, 200 chains per rate, split by
    whether the test decided before the step cap; the all-chain values equal the stored d3 values): mean stopping step
    over A/mean(K_bar_T), for all chains and for the chains that decide.
(d) diffusive limit, results/synthetic/synthetic_stages_extended.json, stage d8 (1,000 chains per gap): mean stopping step over the Brownian first-passage
    mean (A/2) tanh(A/2) / Delta^2, computed here in closed form, and over Wald's A/K.
(e) ad hoc band, the extended file, stage d6 (200 calibration draws per size): coverage of the band against the calibration
    size, with the stage's 0.95 target and 0.90 minimum. No theorem predicts this coverage, so both lines take a style
    the key does not assign and are labeled in the panel.
(f) online allocation, results/synthetic/synthetic_stages.json, stage d5 (5 population seeds, exploration budget 30 steps): regret of the two-phase
    allocator against sqrt(N B), one line per budget per problem.
(g) population shape, the extended file, stage d9 (5 population seeds per shape): regret against sqrt(N B E_N[Delta^-2]), with
    the least-squares line.
The drift stage is panel (a) of the change-point figure, figures/drift_split_dial.pdf, and is not repeated here.
Output: figures/synthetic_summary.pdf.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerBase

import figure_style as st

STAGES: dict = {}
STAGES_EXT: dict = {}
DEPTH_SPLIT: list = []

EMP = st.OKABE_ITO["black"]
PRED = st.OKABE_ITO["blue"]
REF = st.OKABE_ITO["grey"]
LIMIT = st.OKABE_ITO["vermillion"]
# (c): the open rings are larger than the filled markers, so a filled marker at the same value shows inside its ring.
RING_MS, RING_MEW = 6.0, 0.8
# (d): the squares are drawn at this multiple of each gap, beside the circles.
SQUARE_GAP_FACTOR = 1.04
# (f): one viridis shade per budget per problem.
T_AVG_SHADES = ((200, 0.10), (500, 0.50), (1000, 0.80))


# A key sample of several lines stacked 3 pt apart, the first line on top.
class _StackedLines(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        out = []
        mid = (len(orig_handle) - 1) / 2
        for k, line in enumerate(orig_handle):
            y = height / 2 - ydescent + 3.0 * (mid - k)
            art = plt.Line2D([-xdescent, width - xdescent], [y, y], ls=line.get_linestyle(),
                             color=line.get_color(), lw=line.get_linewidth())
            art.set_transform(trans)
            out.append(art)
        return out


def _wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def panel_binary(ax) -> None:
    rows = STAGES["d1"]["summary"]
    d = np.array([r["Delta"] for r in rows])
    t = np.array([r["T_mean"] for r in rows])
    se = np.array([r["T_se"] for r in rows])
    grid = np.array([r["wald_pred"] for r in rows])
    ax.plot(d, grid, "--", color=PRED, lw=1.1)
    ax.errorbar(d, t, yerr=se, fmt="o", color=EMP, ms=3.2, capsize=1.4, elinewidth=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.4])
    ax.set_xticklabels([".05", ".1", ".2", ".4"])
    ax.minorticks_off()
    ax.set_yticks([10, 100, 500])
    ax.set_yticklabels(["10", "100", "500"])
    ax.set_xlabel(r"gap $\Delta$")
    ax.set_ylabel("mean stopping step")
    slope = STAGES["d1"]["slope_log_T_vs_log_Delta"]
    ax.text(0.97, 0.95, f"slope \u2212{abs(slope):.2f}", transform=ax.transAxes, ha="right", va="top")


def panel_multiclass(ax) -> None:
    rows = STAGES["d2"]["summary"]
    n = np.array([r["N"] for r in rows])
    t = np.array([r["T_mean"] for r in rows])
    se = np.array([r["T_se"] for r in rows])
    bound = np.array([r["bound_log_N_plus_log_delta_inv_over_Kmin"] for r in rows])
    ax.plot(n, bound, "--", color=PRED, lw=1.1)
    ax.errorbar(n, t, yerr=se, fmt="o", color=EMP, ms=3.2, capsize=1.4, elinewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks([3, 10, 30, 100])
    ax.set_xticklabels(["3", "10", "30", "100"])
    ax.minorticks_off()
    ax.set_xlabel(r"candidates $N$")
    ax.set_ylabel("mean stopping step")
    ax.set_ylim(60, 180)


def panel_depth_decay(ax) -> None:
    x = np.arange(len(DEPTH_SPLIT))
    all_r = np.array([r["ratio_all"] for r in DEPTH_SPLIT])
    dec_r = np.array([r["ratio_decided"] for r in DEPTH_SPLIT])
    ax.axhline(1.0, color=PRED, ls="--", lw=1.1)
    ax.plot(x, all_r, "o", color=EMP, ms=3.4)
    ax.plot(x, dec_r, "o", color=EMP, ms=RING_MS, mfc="none", mew=RING_MEW)
    for xi, r in zip(x, DEPTH_SPLIT):
        k = r["n_undecided_at_step_cap"]
        if k:
            ax.annotate(f"{k}/{r['n_chains']} undecided", (xi, r["ratio_all"]), xytext=(3, 6),
                        textcoords="offset points", ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.6, 900)
    ax.set_yticks([1, 10, 100])
    ax.set_yticklabels(["1", "10", "100"])
    ax.minorticks_off()
    ax.set_xticks(x)
    ax.set_xticklabels(["0", "1", "2", "5", "10"])
    ax.set_xlim(-0.5, len(DEPTH_SPLIT) - 0.4)
    ax.set_xlabel(r"decay rate $\alpha$ ($10^{-4}$ per step)")
    ax.set_ylabel(r"mean stop $\div\ A/\bar K_T$")


def panel_diffusive(ax) -> None:
    rows = STAGES_EXT["d8"]["summary"]
    a = STAGES_EXT["d8"]["A"]
    d = np.array([r["Delta"] for r in rows])
    t = np.array([r["T_mean"] for r in rows])
    se = np.array([r["T_se"] for r in rows])
    brown = (a / 2.0) * math.tanh(a / 2.0) / d ** 2
    wald = np.array([r["wald_pred"] for r in rows])
    ax.axhline(1.0, color=PRED, ls="--", lw=1.1)
    # Small caps on thin bars: at the largest gap the two bars overlap in height, and wider caps would touch.
    bars = {"capsize": 0.55, "capthick": 0.6, "elinewidth": 0.6}
    ax.errorbar(d, t / brown, yerr=se / brown, fmt="o", color=EMP, ms=3.2, **bars)
    ax.errorbar(d * SQUARE_GAP_FACTOR, t / wald, yerr=se / wald, fmt="s", color=REF, ms=2.8, **bars)
    ax.text(0.047, 1.085, "Brownian limit", ha="left", va="bottom")
    ax.text(0.047, 0.868, "Wald $A/K$", ha="left", va="top", color=REF)
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.3])
    ax.set_xticklabels([".05", ".1", ".2", ".3"])
    ax.minorticks_off()
    ax.set_ylim(0.84, 1.13)
    ax.set_xlabel(r"gap $\Delta$")
    ax.set_ylabel("mean stop $\\div$ prediction")


def panel_pac_bayes(ax) -> None:
    rows = STAGES_EXT["d6"]["summary"]
    n = np.array([r["n_calib"] for r in rows])
    cov = np.array([r["T_band_coverage"] for r in rows])
    k = np.array([r["n_seeds"] for r in rows])
    lo, hi = zip(*[_wilson(c, int(m)) for c, m in zip(cov, k)])
    ax.axhline(0.95, color=LIMIT, ls="-.", lw=1.1)
    ax.axhline(0.90, color=LIMIT, ls="-.", lw=1.1)
    ax.errorbar(n, cov, yerr=[cov - np.array(lo), np.array(hi) - cov], fmt="o", color=EMP, ms=3.2,
                capsize=1.4, elinewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks([10, 50, 100, 500])
    ax.set_xticklabels(["10", "50", "100", "500"])
    ax.minorticks_off()
    ax.set_ylim(0.74, 1.01)
    # Each label hangs below its line, between the n = 10 and n = 100 points.
    ax.text(0.079, 0.946, "target 0.95", transform=ax.get_yaxis_transform(), color=LIMIT, ha="left", va="top")
    ax.text(0.079, 0.896, "min. 0.90", transform=ax.get_yaxis_transform(), color=LIMIT, ha="left", va="top")
    ax.set_xlabel("calibration problems $n$")
    ax.set_ylabel("coverage of the band")


def panel_allocation(ax) -> None:
    rows = [r for r in STAGES["d5"]["summary"] if r["T_exp"] == 30]
    cmap = plt.get_cmap("viridis")
    for t_avg, c in T_AVG_SHADES:
        sub = sorted((r for r in rows if r["T_avg"] == t_avg), key=lambda r: r["sqrt_NB_predict"])
        x = np.array([r["sqrt_NB_predict"] for r in sub])
        y = np.array([r["regret_two_phase_mean"] for r in sub])
        e = np.array([r["regret_two_phase_se"] for r in sub])
        yf = np.array([r["regret_fixed_mean"] for r in sub])
        ax.errorbar(x, y, yerr=e, fmt="o-", color=cmap(c), ms=3.0, lw=1.0, capsize=1.4, elinewidth=0.8)
        ax.plot(x, yf, ":", color=cmap(c), lw=1.1)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylim(-40, 660)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([1e3, 1e4])
    ax.set_xticklabels([r"$10^3$", r"$10^4$"])
    ax.set_xlabel(r"$\sqrt{NB}$")
    ax.set_ylabel("regret (problems)")
    # The legend handles have no error bars, so no cap reaches the title.
    handles = [plt.Line2D([], [], marker="o", color=cmap(c), ms=3.0, lw=1.0) for _, c in T_AVG_SHADES]
    ax.legend(handles, [f"{t}" for t, _ in T_AVG_SHADES], title="steps per problem", loc="upper left",
              handletextpad=0.3, borderaxespad=0.1, title_fontsize=8, labelspacing=0.15, handlelength=1.4)


def panel_population(ax) -> None:
    d9 = STAGES_EXT["d9"]
    rows = d9["summary"]
    x = np.array([r["sqrt_NBE_inv_Delta2_predict"] for r in rows])
    y = np.array([r["regret_two_phase_mean"] for r in rows])
    e = np.array([r["regret_two_phase_se"] for r in rows])
    xx = np.linspace(x.min() * 0.9, x.max() * 1.05, 50)
    ax.plot(xx / 1e3, d9["regret_vs_sqrt_NBE_inv_Delta2_slope"] * xx + d9["regret_vs_sqrt_NBE_inv_Delta2_intercept"],
            ":", color=REF, lw=1.1)
    ax.errorbar(x / 1e3, y, yerr=e, fmt="o", color=EMP, ms=3.2, capsize=1.4, elinewidth=0.8)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel(r"$\sqrt{NB\,\hat{E}_N[\Delta^{-2}]}$ ($10^3$)")
    ax.set_ylabel("regret (problems)")


def draw(res: Path, figdir: Path) -> Path:
    global STAGES, STAGES_EXT, DEPTH_SPLIT
    STAGES = json.loads((res / "synthetic" / "synthetic_stages.json").read_text())
    STAGES_EXT = json.loads((res / "synthetic" / "synthetic_stages_extended.json").read_text())
    DEPTH_SPLIT = json.loads((res / "synthetic" / "depth_decay_decided_split.json").read_text())["rows"]
    st.apply()
    fig, axes = plt.subplots(2, 4, figsize=(st.TEXTWIDTH_IN, 3.75), layout="constrained")
    panels = [
        (axes[0, 0], panel_binary, "a"),
        (axes[0, 1], panel_multiclass, "b"),
        (axes[0, 2], panel_depth_decay, "c"),
        (axes[0, 3], panel_diffusive, "d"),
        (axes[1, 0], panel_pac_bayes, "e"),
        (axes[1, 1], panel_allocation, "f"),
        (axes[1, 2], panel_population, "g"),
    ]
    for ax, fn, letter in panels:
        fn(ax)
        st.panel_label(ax, letter)
    key = axes[1, 3]
    key.axis("off")
    cmap = plt.get_cmap("viridis")
    h = [plt.Line2D([], [], marker="o", ls="none", color=EMP, ms=3.2),
         plt.Line2D([], [], marker="o", ls="none", color=EMP, ms=RING_MS, mfc="none", mew=RING_MEW),
         plt.Line2D([], [], ls="--", color=PRED, lw=1.1),
         tuple(plt.Line2D([], [], ls=":", color=cmap(c), lw=1.1) for _, c in T_AVG_SHADES),
         plt.Line2D([], [], ls=":", color=REF, lw=1.1)]
    # The (f) sample shows the fixed-uniform lines in the three budget colors; the (g) sample is the gray line.
    key.legend(h, ["simulation", "(c) chains whose\ntest decides", "theorem's prediction",
                   "(f) fixed uniform", "(g) least squares"],
               loc="center left", handlelength=1.8, labelspacing=0.9, handler_map={tuple: _StackedLines()})
    return st.save(fig, figdir / "synthetic_summary.pdf")
