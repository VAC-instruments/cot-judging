"""The synthetic-check tables of the appendix, written as LaTeX ``tabular`` fragments.

Each function reads the stored stage results and returns the tabular text; ``write_all`` writes them to
``tables/``. The caption, its bold lead and the label stay in the manuscript, which inputs the fragment.

Stage keys: ``synthetic_stages.json`` has the binary (d1), multi-class (d2), depth-decay (d3) and online-allocation
(d5) stages; ``synthetic_stages_extended.json`` has the calibration-band (d6), diffusive-limit (d8) and
population-shape (d9) stages; ``tie_rule_readings.json``, which ``0_tie_rule_readings.py`` computes from the stored
rows, has the readings of the online-allocation, non-stationary and population-shape stages re-run with tied
problems funded in random order.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from scipy import integrate, stats

TOP = "\\begin{tabular}{%s}\n\\toprule\n"
END = "\\bottomrule\n\\end{tabular}\n"


def _load(res: Path) -> tuple[dict, dict, dict]:
    stages = json.loads((res / "synthetic" / "synthetic_stages.json").read_text())
    ext = json.loads((res / "synthetic" / "synthetic_stages_extended.json").read_text())
    tie = json.loads((res / "allocation" / "tie_rule_readings.json").read_text())
    return stages, ext, tie


def pad(s: str, width: int, split: bool = False) -> str:
    """Left-pad a number's integer part to ``width`` digits with invisible ones, as the typeset table aligns them."""
    n = len(s.split(".")[0].lstrip("-+"))
    k = max(0, width - n)
    if not k:
        return s
    return ("\\phantom{1}" * k if split else "\\phantom{%s}" % ("1" * k)) + s


def signed(v: float, d: int = 1) -> str:
    """A signed value at ``d`` decimals; one more decimal when it would otherwise print as zero."""
    s = f"{v:+.{d}f}"
    if float(s) == 0.0 and v != 0.0:
        s = f"{v:+.{d + 1}f}"
    return s


def ci(lo: float, hi: float) -> str:
    return f"$[{signed(lo)}, {signed(hi)}]$"


def binary_stage(res: Path) -> str:
    """Binary reward model: mean stopping step against Wald's A/K and the Pinsker bound A/(2 Delta^2)."""
    stages, _, _ = _load(res)
    d1 = stages["d1"]
    a = d1["A"]
    out = TOP % "cccccc"
    out += ("$\\Delta$ & $K(p_c\\|p_w)$ & $\\bar T$ (emp.) & Wald $A/K$ & Pinsker bound $A/(2\\Delta^2)$ & ratio \\\\\n"
            "\\midrule\n")
    for r in d1["summary"]:
        pins = a / (2 * r["Delta"] ** 2)
        out += (f"${r['Delta']:.2f}$ & ${r['K']:.5f}$ & ${pad(format(r['T_mean'], '.1f'), 3)}$ & "
                f"${pad(format(r['wald_pred'], '.1f'), 3)}$ & ${pad(f'{pins:.1f}', 3)}$ & ${r['ratio_T_over_wald']:.2f}$ \\\\\n")
    return out + END


def multiclass_stage(res: Path) -> str:
    """Multi-class reward model: mean stopping step against the bound (log N + log 1/delta) / K_min."""
    stages, _, _ = _load(res)
    out = TOP % "cccccc"
    out += ("$N$ & $K_{\\min}$ & $(\\log N + \\log\\delta^{-1})/K_{\\min}$ & $\\bar T$ (emp.) & ratio & accuracy \\\\\n"
            "\\midrule\n")
    for r in stages["d2"]["summary"]:
        out += (f"${r['N']}$ & ${r['K_min']:.4f}$ & "
                f"${pad(format(r['bound_log_N_plus_log_delta_inv_over_Kmin'], '.1f'), 3)}$ & "
                f"${pad(format(r['T_mean'], '.1f'), 3)}$ & ${r['ratio_T_over_bound']:.3f}$ & ${r['accuracy']:.2f}$ \\\\\n")
    return out + END


def depth_decay_stage(res: Path) -> str:
    """Depth decay: mean stopping step against A over the realized mean rate, and the ramp scale S."""
    stages, _, _ = _load(res)
    out = TOP % "cccccc"
    out += ("$\\alpha$ & $\\bar T$ (emp.) & $\\bar K_T$ (real.) & $A/\\bar K_T$ & ratio & $S_{\\rm ramp}$ \\\\\n"
            "\\midrule\n")
    for r in stages["d3"]["summary"]:
        ratio = r["ratio_T_over_realized_pred"]
        rs = f"{ratio:.2f}" if ratio < 10 else f"{ratio:.1f}"
        s_inf = r["S_inf_theoretical"]
        ss = "\\infty" if math.isinf(s_inf) else pad(f"{s_inf:.1f}", 2)
        out += (f"${r['alpha']:.4f}$ & ${pad(format(r['T_mean'], '.1f'), 4, split=True)}$ & ${r['bar_K_mean']:.4f}$ & "
                f"${pad(format(r['T_pred_using_realized_bar_K'], '.1f'), 4, split=True)}$ & ${rs}$ & ${ss}$ \\\\\n")
    return out + END


def online_allocation_stage(res: Path) -> str:
    """Online allocation: two-phase solved count minus fixed-uniform solved count, tie-averaged, with seed-bootstrap
    CIs."""
    _, _, tie = _load(res)
    cfg = {(c["N"], c["T_exp"], c["T_avg"]): c for c in tie["primary_further_seeds"]["random"]["D5"]["configs"]}
    out = TOP % "cccc"
    out += ("$N$ & $T_\\text{exp}$ & $T_\\text{avg} = 200$ & $T_\\text{avg} = 500$ \\\\\n"
            "\\midrule\n")
    for n in (50, 200, 1000):
        for te in (10, 30, 100):
            cells = []
            for ta in (200, 500):
                c = cfg[(n, te, ta)]
                lo, hi = c["ci95_seed_bootstrap"]
                cells.append(f"${signed(c['mean'])}$ {ci(lo, hi)}")
            out += f"${n}$ & ${te}$ & {cells[0]} & {cells[1]} \\\\\n"
    return out + END


def calibration_band_stage(res: Path) -> str:
    """Ad hoc calibration band: predicted and empirical median chain lengths and the band's coverage."""
    _, ext, _ = _load(res)
    out = TOP % "ccccccc"
    out += ("$n$ & $\\KL/n$ & $T_{\\rm post}$ med. & $T_{\\rm band}$ med. & $T_{\\rm band}$ p90 & $T_{\\rm emp}$ med. & coverage \\\\\n"
            "\\midrule\n")
    for r in ext["d6"]["summary"]:
        kl_per = r["KL_post_to_prior_mean"] / r["n_calib"]
        out += (f"${r['n_calib']}$ & ${kl_per:.3f}$ & ${pad(format(r['T_post_secmom_pred_median'], '.1f'), 3)}$ & "
                f"${pad(format(r['T_band_pred_median'], '.1f'), 3)}$ & ${pad(format(r['T_band_pred_p90'], '.1f'), 4)}$ & "
                f"${r['T_emp_median']:.1f}$ & ${r['T_band_coverage']:.3f}$ \\\\\n")
    return out + END


def nonstationary_stage(res: Path) -> str:
    """Non-stationary populations: drift-blind minus drift-aware regret, tie-averaged, with seed-bootstrap CIs."""
    _, _, tie = _load(res)
    cells = {(c["regime"], c["N"], c["T_avg"]): c for c in tie["primary_further_seeds"]["random"]["D7"]["cells"]}
    out = TOP % "ccccc"
    out += ("regime & $N$ & $T_{\\rm avg}$ & regret$_\\text{blind}$ $-$ regret$_\\text{aware}$ & "
            "regret$_\\text{blind}$ / regret$_\\text{aware}$ \\\\\n"
            "\\midrule\n")
    for g in ("benign", "harsh"):
        if g == "harsh":
            out += "\\midrule\n"
        for n in (50, 200):
            for ta in (500, 1000):
                c = cells[(g, n, ta)]
                lo, hi = c["ci95_seed_bootstrap"]
                ratio = f"${c['ratio_blind_over_aware']:.2f}$" if g == "harsh" else ""
                out += f"{g} & ${n}$ & ${ta}$ & ${signed(c['mean'])}$ {ci(lo, hi)} & {ratio} \\\\\n"
    return out + END


def diffusive_stage(res: Path) -> str:
    """Diffusive limit: mean stopping step against Wald, the discrete-LLR refinement and the Brownian limit."""
    _, ext, _ = _load(res)
    out = TOP % "cccccc"
    out += ("$\\Delta$ & $\\bar T$ (emp.) & Wald $A/K$ & discrete-LLR & Brownian limit & ratio$_{\\mathrm{Brown}}$ \\\\\n"
            "\\midrule\n")
    for r in ext["d8"]["summary"]:
        out += (f"${r['Delta']:.2f}$ & ${pad(format(r['T_mean'], '.2f'), 3)}$ & ${pad(format(r['wald_pred'], '.2f'), 3)}$ & "
                f"${pad(format(r['wald_bartlett_pred'], '.2f'), 3)}$ & ${pad(format(r['brownian_first_passage_pred'], '.2f'), 3)}$ & "
                f"${r['ratio_T_over_brownian']:.3f}$ \\\\\n")
    return out + END


def clipped_inverse_second_moment(a: float, b: float, lo: float = 0.02, hi: float = 0.49) -> float:
    """E[Delta^-2] for Delta = 0.5 u clipped to [lo, hi], u ~ Beta(a, b): the population moment of the clipped law."""
    law = stats.beta(a, b)
    below = law.cdf(2 * lo) * lo ** -2
    above = law.sf(2 * hi) * hi ** -2
    mid, _ = integrate.quad(lambda u: (0.5 * u) ** -2 * law.pdf(u), 2 * lo, 2 * hi, limit=200)
    return float(below + mid + above)


def _regret(v: float) -> str:
    s = f"{abs(v):.1f}"
    return ("-" + pad(s, 2).replace("\\phantom{1}", "\\phantom{0}")) if v < 0 else "\\phantom{-}" + s


def population_shape_stage(res: Path) -> str:
    """Population shape: the inverse second moment of each gap law, the rate expression and the regrets."""
    _, ext, tie = _load(res)
    d9 = ext["d9"]
    stored = tie["stored_seeds"]["random"]["D9"]
    out = TOP % "cccccccc"
    out += (" & & & & & \\multicolumn{2}{c}{two-phase regret} & \\\\\n"
            "\\cmidrule(lr){6-7}\n"
            "Population & $\\widehat\\E_N[\\Delta_i]$ & $\\E_\\cP[\\Delta_i^{-2}]$ & $\\widehat\\E_N[\\Delta_i^{-2}]$ & "
            "$\\sqrt{NB\\cdot\\widehat\\E_N[\\Delta^{-2}]}$ & default order & random order & fixed regret \\\\\n"
            "\\midrule\n")
    for i, r in enumerate(d9["summary"]):
        a, b = r["alpha_p"], r["beta_p"]
        pop = clipped_inverse_second_moment(a, b)
        rate = f"{r['sqrt_NBE_inv_Delta2_predict']:.0f}"
        out += (f"$\\mathrm{{Beta}}({a:g}, {b:g})$ & ${r['Delta_mean_population_avg']:.3f}$ & ${pop:.1f}$ & "
                f"${r['E_inv_Delta2_pop_avg']:.1f}$ & ${pad(rate, 6)}$ & ${_regret(r['regret_two_phase_mean'])}$ & "
                f"${_regret(stored['regret_two_phase_tie_mean'][i])}$ & ${r['regret_fixed_mean']:.1f}$ \\\\\n")
    return out + END


TABLES = {
    "synthetic_binary_stage": binary_stage,
    "synthetic_multiclass_stage": multiclass_stage,
    "synthetic_depth_decay_stage": depth_decay_stage,
    "synthetic_online_allocation_stage": online_allocation_stage,
    "synthetic_calibration_band_stage": calibration_band_stage,
    "synthetic_nonstationary_stage": nonstationary_stage,
    "synthetic_diffusive_limit_stage": diffusive_stage,
    "synthetic_population_shape_stage": population_shape_stage,
}


def write_all(res: Path, tabdir: Path) -> list[Path]:
    tabdir.mkdir(parents=True, exist_ok=True)
    out = []
    for name, fn in TABLES.items():
        p = tabdir / f"{name}.tex"
        p.write_text(fn(res))
        out.append(p)
    return out
