"""Tables of three closed-form checks on simulated chains, written as LaTeX ``tabular`` fragments.

- ``asymmetric_bachelier``: the symmetric anchor of the asymmetric-boundary first-passage check;
- ``bernstein_band``: coverage of the Taylor band and the additive band, by prior and calibration size;
- ``knapsack_heavy_tail``: rate fits of the greedy allocator's gap to the oracle, by tail of the gap law.

The caption and label stay in the manuscript, which inputs the fragment.
"""
from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

TOP = "\\begin{tabular}{%s}\n\\toprule\n"
END = "\\bottomrule\n\\end{tabular}\n"


def half_up(v: float, d: int) -> str:
    """``v`` at ``d`` decimals, rounding a decimal tie upward (0.945 -> 0.95), as the typeset tables do."""
    return str(Decimal(repr(v)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def _load(res: Path, name: str) -> dict:
    return json.loads((res / "theory_checks" / name).read_text())


def asymmetric_bachelier(res: Path) -> str:
    """Symmetric boundaries (a_+ = a_-): mean first-passage step against the Bachelier mean, five gaps."""
    d = _load(res, "asymmetric_bachelier.json")
    out = TOP % "ccccccc"
    out += ("$\\Delta$ & $a_+/a_-$ & $\\bar T_{\\rm asy}$ & $\\E_\\mu[T_{\\rm asy}]$ &\n"
            "ratio & in $[0.90,1.10]$ & $P_{\\rm fr}$ ok \\\\\n"
            "\\midrule\n")
    for r in d["symmetric_anchor_rows"]:
        yes = lambda b: "yes" if b else "no"  # noqa: E731
        out += (f"${r['Delta']:.2f}$ & ${r['ratio_apam']:.1f}$ & ${r['T_mean']:.1f}$ & ${r['E_T_pred']:.1f}$ & "
                f"${r['ratio_T_to_pred']:.2f}$ & {yes(r['in_band_090_110'])} & {yes(r['P_fr_within_002_or_wilson'])} \\\\\n")
    return out + END


PRIOR_LABEL = {"Beta28": "\\mathrm{Beta}(2,8)", "Beta55": "\\mathrm{Beta}(5,5)", "Beta11": "\\mathrm{Beta}(1,1)"}
BAND_ROWS = [("Beta28", 10), ("Beta28", 50), ("Beta28", 100), ("Beta28", 250), ("Beta28", 500), ("Beta28", 1000),
             ("Beta28", 2000), ("Beta55", 500), ("Beta11", 500)]


def bernstein_band(res: Path) -> str:
    """Coverage of the Taylor band and of the additive band; the posterior's median length where it is finite."""
    d = _load(res, "bernstein_pac_bayes_band.json")
    rows = {(r["prior"], r["n_calib"]): r for r in d["rows"]}
    out = TOP % "ccccc"
    out += ("prior & $n$ & cov.\\ $T_{\\rm band}$ & cov.\\ $T_{\\rm add}$ & $T_{\\rm post}$ (med.) \\\\\n"
            "\\midrule\n")
    for prior, n in BAND_ROWS:
        r = rows[(prior, n)]
        post = f"${r['T_post_median']:.1f}$" if prior == "Beta28" and n in (10, 50) else "—"
        out += (f"${PRIOR_LABEL[prior]}$ & ${n}$ & ${half_up(r['coverage_taylor'], 2)}$ & "
                f"${half_up(r['coverage_rigorous'], 2)}$ & {post} \\\\\n")
    return out + END


TAIL_LABEL = {"light_beta28": "Beta(2,8) (light)", "pareto_beta1.2": "Pareto $\\beta=1.2$",
              "pareto_beta1.5": "Pareto $\\beta=1.5$", "pareto_beta2.0": "Pareto $\\beta=2.0$",
              "pareto_beta3.0": "Pareto $\\beta=3.0$"}


def knapsack_heavy_tail(res: Path) -> str:
    """Slope of log gap on log N, and the constants and residuals of the N and N log N fits, by tail."""
    d = _load(res, "knapsack_greedy_heavy_tail.json")
    out = TOP % "cccccc"
    out += ("tail & slope ($\\log G$-vs-$\\log N$) & $c_1$ ($N$ fit) &\n"
            "$c_2$ ($N\\log N$ fit) & residual $N$ & residual $N\\log N$ \\\\\n"
            "\\midrule\n")
    for r in d["rate_fits"]:
        c2 = f"{r['c2_for_NlogN']:.4f}" if r["c2_for_NlogN"] < 0.01 else f"{r['c2_for_NlogN']:.3f}"
        rn = f"{r['residual_N']:.2f}" if r["residual_N"] < 2 else f"{r['residual_N']:.1f}"
        rnl = f"{r['residual_NlogN']:.2f}" if r["residual_NlogN"] < 2 else f"{r['residual_NlogN']:.1f}"
        out += (f"{TAIL_LABEL[r['tail']]} & ${r['slope_log_G_log_N']:.2f}$ & ${r['c1_for_N']:.3f}$ & ${c2}$ & "
                f"${rn}$ & ${rnl}$ \\\\\n")
    return out + END


TABLES = {
    "asymmetric_bachelier_anchor": asymmetric_bachelier,
    "bernstein_band_coverage": bernstein_band,
    "knapsack_heavy_tail_fits": knapsack_heavy_tail,
}


def write_all(res: Path, tabdir: Path) -> list[Path]:
    tabdir.mkdir(parents=True, exist_ok=True)
    out = []
    for name, fn in TABLES.items():
        p = tabdir / f"{name}.tex"
        p.write_text(fn(res))
        out.append(p)
    return out
