"""The adversarial-reward-model table, written as a LaTeX ``tabular`` fragment.

``wasserstein_ball`` reads the simulated adversary's per-radius results. The caption and label stay in the
manuscript, which inputs the fragment.
"""
from __future__ import annotations

import json
from pathlib import Path

TOP = "\\begin{tabular}{%s}\n\\toprule\n"
END = "\\bottomrule\n\\end{tabular}\n"


def wasserstein_ball(res: Path) -> str:
    """Chain length at each Wasserstein radius: the bound's leading term, the mean with its 95% CI half-width."""
    d = json.loads((res / "adversarial" / "wasserstein_ball_summary.json").read_text())["result"]
    crit = d["params"]["critical_radius"]
    out = TOP % "r r r r r r"
    out += ("$\\varepsilon$ & $\\varepsilon/(K^\\circ/(2L))$ & $K^r$ & $A_\\delta/(K^\\circ - 2L\\varepsilon)$ & "
            "$\\bar T$ ($\\pm$ 95\\% CI) & $\\bar T / \\text{leading term}$ \\\\\n"
            "\\midrule\n")
    for r in d["per_eps"]:
        half = (r["T_ci_hi"] - r["T_ci_lo"]) / 2
        out += (f"${r['eps']:.3f}$ & ${r['eps'] / crit:.2f}$ & ${r['K_realised']:.4f}$ & "
                f"${r['T_bound_first_order']:.1f}$ & ${r['T_mean']:.1f} \\pm {half:.1f}$ & "
                f"${r['ratio_Tmean_over_bound']:.2f}$ \\\\\n")
    return out + END


TABLES = {
    "adversarial_wasserstein_ball": wasserstein_ball,
}


def write_all(res: Path, tabdir: Path) -> list[Path]:
    tabdir.mkdir(parents=True, exist_ok=True)
    out = []
    for name, fn in TABLES.items():
        p = tabdir / f"{name}.tex"
        p.write_text(fn(res))
        out.append(p)
    return out
