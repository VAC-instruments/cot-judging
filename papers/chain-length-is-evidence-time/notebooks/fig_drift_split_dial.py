"""Figure: the drift split on simulated populations, and a real change-point.

(a) Simulated piecewise-stationary populations: the non-stationary stage re-run with the tied problems funded in
    uniformly random order (15 population seeds per configuration, 40 tie orders per seed). Drift-blind regret
    minus drift-aware regret per configuration: the mean over seeds of each seed's mean over tie orders, with the
    run's 95% percentile bootstrap interval over seeds (20,000 resamples). Positive means restarting exploration
    at the change helps.
(b, c) The real change-point on the 350 problems of the cached panel, probe depth 3: solved fraction against the re-probed
    fraction rho of the post-change segment, one line per budget per problem, with the unprobed random order at
    equal total spend as a dotted line in the matching colour.
Inputs: results/allocation/tie_rule_readings.json (written by 0_tie_rule_readings.py from the stored rows),
results/allocation/changepoint_allocation_real_demerged.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import figure_style as st

RHO = [0.0, 0.10, 0.25, 0.50, 0.75, 1.00]
ARM = {0.0: "drift_blind", 0.10: "drift_aware_10", 0.25: "drift_aware_25", 0.50: "drift_aware_50",
       0.75: "drift_aware_75", 1.00: "drift_aware"}
BUDGETS = [3.0, 4.0, 6.0, 8.0]


def draw(res: Path, figdir: Path) -> Path:
    st.apply()
    d7 = json.loads((res / "allocation" / "tie_rule_readings.json").read_text())["primary_further_seeds"]["random"]["D7"]["cells"]
    real = json.loads((res / "allocation" / "changepoint_allocation_real_demerged.json").read_text())
    cmap = plt.get_cmap("viridis")
    bcol = {b: cmap(x) for b, x in zip(BUDGETS, (0.05, 0.33, 0.58, 0.80))}
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(st.TEXTWIDTH_IN, 2.55), layout="constrained",
                                           gridspec_kw={"width_ratios": [1.05, 1.0, 1.0]})

    # (a) drift-blind minus drift-aware regret, per configuration: tie-averaged mean with its seed-bootstrap interval.
    # The markers are small and have no edge (drawn radius 1 pt), so every interval, the shortest included, extends
    # past its marker. The zero line sits beneath the bars.
    cells = {(c["regime"], c["N"], c["T_avg"]): c for c in d7}
    order = [(g, n, t) for g in ("benign", "harsh") for n in (50, 200) for t in (500, 1000)]
    xs, labels = [], []
    for i, key in enumerate(order):
        m = float(cells[key]["mean"])
        lo, hi = (float(v) for v in cells[key]["ci95_seed_bootstrap"])
        x = i + (0.6 if key[0] == "harsh" else 0.0)
        col = st.OKABE_ITO["black"] if key[0] == "harsh" else st.OKABE_ITO["grey"]
        ax_a.errorbar(x, m, yerr=np.array([[m - lo], [hi - m]]), fmt="o", color=col, ms=2.0, mec="none",
                      capsize=1.6, elinewidth=0.9)
        xs.append(x)
        labels.append(f"{key[1]}/{key[2]}")
    ax_a.axhline(0, color="black", lw=0.6, zorder=1)
    ax_a.set_ylim(top=ax_a.get_ylim()[1] * 1.18)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(labels, rotation=90)
    ax_a.set_xlabel(r"problems $N$ / steps per problem $T_{\mathrm{avg}}$")
    ax_a.set_ylabel("regret without restart\nminus regret with restart")
    ax_a.text(1.5, 0.95, "benign shift", transform=ax_a.get_xaxis_transform(), ha="center", color=st.OKABE_ITO["grey"],
              fontsize=8)
    ax_a.text(6.1, 0.95, "harsh shift", transform=ax_a.get_xaxis_transform(), ha="center", fontsize=8)
    st.panel_label(ax_a, "a")

    # (b, c) the real change-point dial, both directions.
    for ax, (dkey, title), letter in zip((ax_b, ax_c), (("math->gsm8k", "MATH to GSM8K"),
                                                        ("gsm8k->math", "GSM8K to MATH")), "bc"):
        cells = {c["budget_mult"]: c for c in real["cells"] if c["direction"] == dkey and c["probe_depth"] == 3}
        for b in BUDGETS:
            c = cells[b]
            ax.plot(RHO, [c["arms"][ARM[r]]["solved_frac_mean"] for r in RHO], "o-", color=bcol[b], ms=3.0, lw=1.1,
                    label=f"$B/N={b:.0f}$")
            ax.axhline(c["random_order_null"]["mean"], color=bcol[b], ls=":", lw=1.1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
        ax.set_xlabel(r"re-probed fraction $\rho$")
        ax.set_title(title, fontsize=8)
        st.panel_label(ax, letter)
    ax_b.set_ylabel("fraction of problems solved")
    lo = min(ax_b.get_ylim()[0], ax_c.get_ylim()[0])
    hi = max(ax_b.get_ylim()[1], ax_c.get_ylim()[1])
    ax_b.set_ylim(lo, hi)
    ax_c.set_ylim(lo, hi)
    handles, labs = ax_b.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], ls=":", color="#555555"))
    labs.append("unprobed random order")
    fig.legend(handles, labs, loc="outside lower center", ncol=5, handlelength=1.8, columnspacing=1.0)

    return st.save(fig, figdir / "drift_split_dial.pdf")
