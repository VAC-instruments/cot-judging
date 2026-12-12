"""Figure: metering a problem's cost and allocating one budget across problems.

Inputs: results/allocation/metering_reliability_demerged.json (probe reliability against probe length, on the
cached panel's 350 problems) and results/allocation/budgeting_value_under_shift_demerged.json (the allocation sweep,
probe depth 3, on the same 350 problems).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import figure_style as st

TICKS = [2, 4, 8, 16, 40]


def _shade(ax, grid):
    bn = [r["budget_mult"] for r in grid]
    n = grid[0]["budget"] / grid[0]["budget_mult"]
    edge = grid[0]["budget_mult"] - grid[0]["slack_probe_free"] / n
    top = grid[0]["budget_mult"] - grid[0]["slack_metered"] / n
    ax.axvspan(min(bn) / 1.15, edge, color="#E4E4E4", zorder=0, lw=0)
    ax.axvspan(edge, top, color="#F2F2F2", zorder=0, lw=0)
    return edge, top


def _dodge(b: float, off: float, edges: tuple[float, float]) -> float:
    # A marker is offset sideways, but never across a band edge: it stays in the band of its budget.
    x = b * off
    return b if any(min(b, x) < e < max(b, x) for e in edges) else x


def _budget_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(TICKS)
    ax.set_xticklabels([str(t) for t in TICKS])
    ax.minorticks_off()
    ax.set_xlabel("budget per problem $B/N$ (steps)")


def draw(res: Path, figdir: Path) -> Path:
    st.apply()
    met = json.loads((res / "allocation" / "metering_reliability_demerged.json").read_text())["cells"]
    grid = json.loads((res / "allocation" / "budgeting_value_under_shift_demerged.json").read_text())["cells"]["sweep_all"]["by_probe_depth"]["3"]["grid"]
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(st.TEXTWIDTH_IN, 2.6), layout="constrained",
                                           gridspec_kw={"width_ratios": [1.0, 1.05, 1.0]})

    # (a) probe reliability and fidelity to realized cost, against probe length.
    rel = met["reliability_all"]
    m_fine = np.geomspace(1, 50, 200)
    ax_a.plot(m_fine, np.sqrt(rel["s2b"] / (rel["s2b"] + rel["s2w"] / m_fine)), color=st.OKABE_ITO["grey"], lw=1.1)
    ax_a.text(1.05, 0.995, "fidelity to the rate\n$\\sqrt{R(m)}$", color=st.OKABE_ITO["grey"], fontsize=8, va="top")
    dis = met["probelength_disjoint_k2"]["curve"]
    ms = [int(m) for m in dis]
    ab = np.array([dis[str(m)]["abs_rho"] for m in ms])
    ci = np.array([sorted(abs(x) for x in dis[str(m)]["ci"]) for m in ms])
    ax_a.errorbar(ms, ab, yerr=[ab - ci[:, 0], ci[:, 1] - ab], fmt="o-", color=st.POLICY_COLOR["ledger"], ms=3.2,
                  lw=1.1, capsize=1.5, elinewidth=0.8)
    ax_a.text(33.5, 0.257, "probe and cost\non disjoint chains", color=st.POLICY_COLOR["ledger"],
              fontsize=8, va="bottom", ha="right")
    same = met["probelength_samechain"]["curve"]
    ax_a.plot(ms, [same[str(m)]["abs_rho"] for m in ms], "s--", color=st.OKABE_ITO["vermillion"], ms=3.0, lw=1.0)
    ax_a.text(19, 0.865, "same chains\n(control)", color=st.OKABE_ITO["vermillion"], fontsize=8, va="center",
              ha="left")
    ax_a.set_xscale("log")
    ax_a.set_xticks([1, 3, 10, 50])
    ax_a.set_xticklabels(["1", "3", "10", "50"])
    ax_a.minorticks_off()
    ax_a.set_xlim(0.9, 60)
    ax_a.set_ylim(0.25, 1.0)
    ax_a.set_xlabel("probe length $m$ (steps)")
    ax_a.set_ylabel("correlation with realized cost")
    st.panel_label(ax_a, "a")

    # (b) solved fraction by budget per problem.
    series = [
        ("oracle_cost", "difficulty oracle", st.POLICY_COLOR["oracle"], "-", None),
        ("random_order", "random order, unprobed", st.POLICY_COLOR["random-unprobed"], "-", "s"),
        ("meter", "ledger order, probe charged", st.POLICY_COLOR["ledger"], "-", "o"),
        ("random_order_probed", "random order, same probe", st.POLICY_COLOR["random-probed"], "-", "^"),
        ("uniform", "uniform cap $B/N$", st.POLICY_COLOR["uniform"], "--", None),
    ]
    bn = [r["budget_mult"] for r in grid]
    for key, label, color, ls, mk in series:
        ax_b.plot(bn, [r[key] for r in grid], ls, color=color, marker=mk, label=label,
                  markersize=3.2 if mk else None, lw=1.1)
    edge, top = _shade(ax_b, grid)
    ax_b.text(2.1, 0.615, "budget binds", fontsize=8, color="#444444", va="top")
    _budget_axis(ax_b)
    ax_b.set_ylabel("fraction of problems solved")
    ax_b.set_ylim(-0.02, 0.63)
    st.panel_label(ax_b, "b")

    # (c) margins of the ledger order over the two random-order controls.
    edges = _shade(ax_c, grid)
    for key, color, mk, off in [
        ("meter_minus_random_probed_bca", st.POLICY_COLOR["random-probed"], "^", 0.96),
        ("meter_minus_random_bca", st.POLICY_COLOR["random-unprobed"], "s", 1.04),
    ]:
        xs = [_dodge(r["budget_mult"], off, edges) for r in grid]
        ys = np.array([r[key] for r in grid])
        lo = ys - np.array([r[key + "_ci"][0] for r in grid])
        hi = np.array([r[key + "_ci"][1] for r in grid]) - ys
        ax_c.errorbar(xs, ys, yerr=[lo, hi], fmt=mk + "-", color=color, ms=3.2, lw=1.0, capsize=1.5,
                      elinewidth=0.8)
    ax_c.axhline(0, color="black", lw=0.6)
    ax_c.text(15.5, 0.05, "vs. same\nprobe", fontsize=8, color=st.POLICY_COLOR["random-probed"], va="bottom")
    ax_c.text(15.5, -0.05, "vs. unprobed", fontsize=8, color=st.POLICY_COLOR["random-unprobed"], va="top")
    _budget_axis(ax_c)
    ax_c.set_ylabel("ledger order minus random order")
    st.panel_label(ax_c, "c")

    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, handlelength=1.8, columnspacing=1.2)

    return st.save(fig, figdir / "metering_allocation.pdf")
