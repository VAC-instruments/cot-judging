"""Allocation and metering tables, written as LaTeX ``tabular`` fragments.

Each function reads the stored results under ``results/allocation/`` and returns one table:

- the probe's rate against the realized cost, by probe length and for four meters read on the same probe;
- where in the chain the level-crossing mass and the evidence rate fall;
- drift-aware and drift-blind allocation on a real change-point;
- one budget allocated across the cached panel's 350 problems by several orders: the solved fraction, the meter's
  margin, the dual cost, and the information-rate order against a random-order null;
- the reliability of a short probe and the probe length a target reliability needs;
- evidence at the stop over the boundary, at four confidence targets.

The caption and label stay in the manuscript, which inputs the fragment.
"""
from __future__ import annotations

import json
from pathlib import Path


CELL_LABEL = {("1.5B", 0): "1.5B, seed 0", ("1.5B", 1): "1.5B, seed 1", ("7B", 0): "7B, seed 0", ("7B", 1): "7B, seed 1"}


def confidence_target_sweep(res: Path) -> str:
    """Evidence at the stop over the boundary, per reward model and seed, at four confidence targets."""
    d = json.loads((res / "allocation" / "confidence_target_sweep.json").read_text())
    deltas = ["0.05", "0.01", "0.001", "0.0001"]
    out = "\\begin{tabular}{lcccc}\n\\toprule\n"
    out += "Cell & $\\delta=0.05$ & $0.01$ & $0.001$ & $0.0001$ \\\\\n\\midrule\n"
    out += "\\multicolumn{5}{l}{\\emph{All uncensored chains (censored share dropped in parentheses)}} \\\\\n"
    for c in d["cells"]:
        v = c["per_delta"]
        out += CELL_LABEL[(c["rung"], c["seed"])] + " & " + " & ".join(
            f"{v[k]['ratio_mean']:.3f} ({v[k]['censored_frac']:.2f})" for k in deltas) + " \\\\\n"
    out += "\\midrule\n\\multicolumn{5}{l}{\\emph{Chains uncensored at every target}} \\\\\n"
    for c in d["cells_constant_cohort"]:
        v = c["per_delta"]
        out += CELL_LABEL[(c["rung"], c["seed"])] + " & " + " & ".join(f"{v[k]['ratio_mean']:.3f}" for k in deltas) + " \\\\\n"
    return out + "\\bottomrule\n\\end{tabular}\n"


RHO_ARMS = ("drift_blind", "drift_aware_10", "drift_aware_25", "drift_aware_50", "drift_aware_75", "drift_aware")


def changepoint_allocation(res: Path) -> str:
    """Solved fraction by re-probed fraction of the post-change segment, with the random order and the oracle."""
    d = json.loads((res / "allocation" / "changepoint_allocation_real_demerged.json").read_text())
    cells = {(c["direction"], c["budget_mult"]): c for c in d["cells"] if c["probe_depth"] == 3}
    out = "\\begin{tabular}{llcccccccc}\n\\toprule\n"
    out += "Direction & $B/N$ & $\\rho{=}0$ & $0.10$ & $0.25$ & $0.50$ & $0.75$ & $1.00$ & rand & oracle \\\\\n\\midrule\n"
    for i, (key, label) in enumerate((("math->gsm8k", "MATH$\\to$GSM8K"), ("gsm8k->math", "GSM8K$\\to$MATH"))):
        if i:
            out += "\\midrule\n"
        for j, b in enumerate((2.0, 3.0, 4.0, 6.0, 8.0, 10.0)):
            a = cells[(key, b)]["arms"]
            vals = [a[k]["solved_frac_mean"] for k in RHO_ARMS] + [a["random_order"]["solved_frac_mean"],
                                                                   a["oracle_cost"]["solved_frac_mean"]]
            out += (label if j == 0 else "") + f" & {b:.0f} & " + " & ".join(f"{v:.3f}" for v in vals) + " \\\\\n"
    return out + "\\bottomrule\n\\end{tabular}\n"


METER_M = (1, 2, 5, 10, 25, 50)


def metering_reliability(res: Path) -> str:
    """Reliability R(m) of an m-step probe, its ceiling sqrt(R), and the probe length a target reliability needs."""
    ra = json.loads((res / "allocation" / "metering_reliability_demerged.json").read_text())["cells"]["reliability_all"]
    curve = {r["m"]: r for r in ra["reliability_curve"]}
    need = ra["probe_steps_needed"]
    out = "\\begin{tabular}{rccc@{\\hskip 2em}rr}\n\\toprule\n"
    out += "$m$ & probe cost & $R(m)$ & ceiling $\\sqrt{R(m)}$ & target $R$ & $m$ required \\\\\n\\midrule\n"
    for i, m in enumerate(METER_M):
        r = curve[m]
        lo, hi = r["R_ci"]
        tail = (f"${need[i]['R_target']:.2f}$ & ${need[i]['m_required']:.1f}$" if i < len(need) else " & ")
        out += (f"${m}$ & ${100 * r['probe_cost_frac_of_generation']:.1f}\\%$ & ${r['R']:.3f}$ "
                f"{{\\scriptsize $[{lo:.3f},{hi:.3f}]$}} & ${r['ceiling_sqrt_R']:.3f}$ & {tail} \\\\\n")
    return out + "\\bottomrule\n\\end{tabular}\n"


PROBE_M = ("3", "5", "10", "15", "25", "40", "50")
PROBE_ARMS = ("probelength_disjoint_k1", "probelength_disjoint_k2", "probelength_disjoint_k4", "probelength_samechain")


def metering_probe_length(res: Path) -> str:
    """Rank correlation of the probe's rate with the realized cost, by probe length; disjoint and same-chain probes."""
    cells = json.loads((res / "allocation" / "metering_reliability_demerged.json").read_text())["cells"]
    arms = [cells[k] for k in PROBE_ARMS]
    out = "\\begin{tabular}{rccc@{\\hskip 2em}c}\n\\toprule\n"
    out += "& \\multicolumn{3}{c}{disjoint, $k$ chains withheld} & control \\\\\n"
    out += "\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}\n"
    out += "$m$ & $k=1$ & $k=2$ & $k=4$ & same-chain \\\\\n\\midrule\n"
    for m in PROBE_M:
        cols = []
        for a in arms:
            v = f"{a['curve'][m]['rho']:.3f}"
            cols.append(f"$\\mathbf{{{v}}}$" if str(a["m_star"]) == m else f"${v}$")
        out += f"${m}$ & " + " & ".join(cols) + " \\\\\n"
    out += "\\midrule\n"
    out += "full chain & " + " & ".join(f"${a['true_K']['rho']:.3f}$" for a in arms) + " \\\\\n"
    out += "\\midrule\n"
    out += "excess at best $m$ & " + " & ".join(f"${a['excess_over_full_chain']:+.2f}$" for a in arms) + " \\\\\n"
    out += " & " + " & ".join(f"{{\\scriptsize $[{a['excess_ci'][0]:.2f},{a['excess_ci'][1]:.2f}]$}}" for a in arms) + " \\\\\n"
    return out + "\\bottomrule\n\\end{tabular}\n"


def thousands(v: float, sign: bool = False) -> str:
    """An integer with the typeset thousands separator ``{,}``: 1,828 -> ``1{,}828``."""
    s = f"{abs(v):,.0f}".replace(",", "{,}")
    return ("-" if v < 0 else "+" if sign else "") + s


def _budget_grid(res: Path) -> list[dict]:
    d = json.loads((res / "allocation" / "budgeting_value_under_shift_demerged.json").read_text())
    return d["cells"]["sweep_all"]["by_probe_depth"]["3"]["grid"]


def budgeting_value_curve(res: Path) -> str:
    """Budget slack and the solved fraction of each order across budgets, probe depth 3."""
    grid = {r["budget_mult"]: r for r in _budget_grid(res)}
    out = "\\begin{tabular}{rrrccccc}\n\\toprule\n"
    out += "& \\multicolumn{2}{c}{slack} & & & Random & & Oracle \\\\\n\\cmidrule(lr){2-3}\n"
    out += "$B/N$ & unprobed & metered & Uniform & Random & $+$ probe & Meter & cheapest \\\\\n\\midrule\n"
    for b in (2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 40.0):
        r = grid[b]
        vals = [r["uniform"], r["random_order"], r["random_order_probed"], r["meter"], r["oracle_cost"]]
        out += (f"${b:.0f}$ & ${thousands(r['slack_probe_free'], sign=True)}$ & ${thousands(r['slack_metered'], sign=True)}$ & "
                + " & ".join(f"${v:.3f}$" for v in vals) + " \\\\\n")
    return out + "\\bottomrule\n\\end{tabular}\n"


def budgeting_value_margins(res: Path) -> str:
    """The meter's margin over the random order, without and with the probe paid by the control; the break-even probe."""
    grid = {r["budget_mult"]: r for r in _budget_grid(res)}
    out = "\\begin{tabular}{rccc}\n\\toprule\n"
    out += "& \\multicolumn{2}{c}{margin over the random order} & break-even probe \\\\\n\\cmidrule(lr){2-3}\n"
    out += "$B/N$ & control unprobed & control probed & (steps per problem) \\\\\n\\midrule\n"
    for b in (2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0):
        r = grid[b]
        # The BCa point estimate over problems, with its interval.
        a, (al, ah) = r["meter_minus_random_bca"], r["meter_minus_random_bca_ci"]
        c, (cl, ch) = r["meter_minus_random_probed_bca"], r["meter_minus_random_probed_bca_ci"]
        # The break-even probe is defined where the budget binds without a probe.
        bes = f"${r['break_even_probe']['break_even_per_problem']:.2f}$" if r["binding_probe_free"] else "---"
        out += (f"${b:.0f}$ & ${a:+.3f}$ {{\\scriptsize $[{al:+.3f},{ah:+.3f}]$}} & "
                f"${c:+.3f}$ {{\\scriptsize $[{cl:+.3f},{ch:+.3f}]$}} & {bes} \\\\\n")
    return out + "\\bottomrule\n\\end{tabular}\n"


def budgeting_value_dual(res: Path) -> str:
    """Steps spent to reach a target solved fraction, by order (probe depth 3)."""
    d = json.loads((res / "allocation" / "budgeting_value_under_shift_demerged.json").read_text())
    dual = d["cells"]["dual_spend_to_target"]["all"]["3"]
    out = "\\begin{tabular}{rccccc}\n\\toprule\n"
    out += "solved & Oracle & Random & Meter & Meter & Uniform \\\\\n"
    out += "target & cheapest & order & (probe stripped) & (probe paid) & \\\\\n\\midrule\n"
    for pct in (10, 20, 30, 40):
        r = dual[f"target_{pct}pct"]
        vals = [r["oracle_cost"], r["random_order"]["mean"], r["meter_uncharged"], r["meter"], r["uniform"]]
        out += f"${pct / 100:.2f}$ & " + " & ".join(f"${thousands(v)}$" for v in vals) + " \\\\\n"
    return out + "\\bottomrule\n\\end{tabular}\n"


def _levelcross(res: Path) -> dict:
    return json.loads((res / "allocation" / "levelcross_meter_demerged.json").read_text())["cells"]


def levelcross_profile(res: Path) -> str:
    """Where in the chain the level-crossing mass Q_t and the evidence rate K_t fall, by decile of the chain."""
    prof = _levelcross(res)["stage1_profile"]
    out = "\\begin{tabular}{lcccccccccc}\n\\toprule\n"
    out += "decile & " + " & ".join(f"${i}$" for i in range(1, 11)) + " \\\\\n\\midrule\n"
    for key, label in (("Q_t", "$Q_t$"), ("K_t", "$K_t$")):
        shares = [x["share"] for x in sorted(prof[key]["decile_shares"], key=lambda x: x["decile"])]
        out += label + " & " + " & ".join(f"${s:.3f}$" for s in shares) + " \\\\\n"
    return out + "\\bottomrule\n\\end{tabular}\n"


METERS = (("mean_rate", "mean rate"), ("S_KL_over_A", "cumulative $\\sum K_t$"), ("S_LLR_over_A", "signed cumulative"),
          ("crossing_rate", "crossed within probe"))


def levelcross_headtohead(res: Path) -> str:
    """Four meters read on the same probe: rank correlation with the cost and with solvability, at three probe lengths."""
    cells = _levelcross(res)
    out = "\\begin{tabular}{llcccc}\n\\toprule\n"
    out += "probe & meter & $\\rho$ (cost) & $\\Delta|\\rho|$ & $\\rho$ (solvable) & area \\\\\n\\midrule\n"
    for i, m in enumerate((5, 10, 40)):
        if i:
            out += "\\midrule\n"
        c = cells[f"stage2_m{m}_k1"]
        cost, solv = c["channels"]["A_cost_given_solvable"]["meters"], c["channels"]["B_solvability"]["meters"]
        lead = [f"${m}$ steps", f"${100 * c['probe_cost_frac_of_generation']:.1f}\\%$", "", ""]
        for j, (key, label) in enumerate(METERS):
            a, b = cost[key], solv[key]
            if key == "mean_rate":
                dr = "---"
            else:
                lo, hi = a["d_abs_rho_ci"]
                dr = f"${a['d_abs_rho_vs_mean_rate']:+.3f}$ {{\\scriptsize $[{lo:.2f},{hi:.2f}]$}}"
            out += f"{lead[j]} & {label} & ${a['rho']:.3f}$ & {dr} & ${b['rho']:+.3f}$ & ${b['auc']:.3f}$ \\\\\n"
    return out + "\\bottomrule\n\\end{tabular}\n"


def _rate_to_cost(res: Path) -> dict:
    return json.loads((res / "allocation" / "rate_to_cost_demerged.json").read_text())["cells"]


RATE_ORDER_BUDGETS = (4.0, 6.0, 8.0, 12.0, 18.0)


def rate_order_allocation(res: Path) -> str:
    """Solved fraction at a fixed total budget, per budget multiple B/N: uniform caps, the information-rate order,
    the random-order null (mean of 200 permutations, 2.5/97.5 percentiles), the true-rate order and the oracle.
    Slack is the smallest over the twelve seed subsets."""
    grid = {r["budget_mult"]: r for r in _rate_to_cost(res)["allocation_all"]["grid"]}
    out = "\\begin{tabular}{rrccccc}\n\\toprule\n"
    out += "$B/N$ & slack & Uniform & LedgerAlloc & Random order & True-rate order & Oracle \\\\\n\\midrule\n"
    for bn in RATE_ORDER_BUDGETS:
        r = grid[bn]
        lo, hi = r["random_order_pct"]
        slack = f"+{r['slack']}" if r["slack"] > 0 else f"{r['slack']}"
        out += (f"${bn:.0f}$ & ${slack}$ & ${r['uniform']:.3f}$ & ${r['ledger']:.3f}$ & "
                f"${r['random_order']:.3f}$ {{\\scriptsize $[{lo:.3f},{hi:.3f}]$}} & ${r['true_rate']:.3f}$ & "
                f"${r['oracle']:.3f}$ \\\\\n")
    return out + "\\bottomrule\n\\end{tabular}\n"


TABLES = {
    "levelcross_profile": levelcross_profile,
    "levelcross_headtohead": levelcross_headtohead,
    "budgeting_value_curve": budgeting_value_curve,
    "budgeting_value_margins": budgeting_value_margins,
    "budgeting_value_dual": budgeting_value_dual,
    "metering_reliability": metering_reliability,
    "metering_probe_length": metering_probe_length,
    "confidence_target_sweep": confidence_target_sweep,
    "changepoint_allocation_real": changepoint_allocation,
    "rate_order_allocation": rate_order_allocation,
}


def write_all(res: Path, tabdir: Path) -> list[Path]:
    tabdir.mkdir(parents=True, exist_ok=True)
    out = []
    for name, fn in TABLES.items():
        p = tabdir / f"{name}.tex"
        p.write_text(fn(res))
        out.append(p)
    return out
