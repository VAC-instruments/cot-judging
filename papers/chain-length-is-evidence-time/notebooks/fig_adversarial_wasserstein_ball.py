"""Figure: chain length under an adversarial reward model in a Wasserstein ball.

Left: expected chain length (log scale) against the Wasserstein radius epsilon, with the leading term
A_delta / (K - 2 L epsilon) of the bound. Right: inverse chain length against epsilon, with the bound's inverse
and a least-squares line. Pure plotter over results/adversarial/wasserstein_ball_summary.json. The figure is drawn
at the width it prints, 0.96 of the text width.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figure_style as st  # noqa: E402


def plot_d10(d10: dict, out_dir: Path) -> Path:
    """Chain length against the adversarial budget epsilon, and its inverse."""
    per_eps = d10["per_eps"]
    eps = np.array([e["eps"] for e in per_eps])
    T_mean = np.array([e["T_mean"] for e in per_eps])
    T_ci_lo = np.array([e["T_ci_lo"] for e in per_eps])
    T_ci_hi = np.array([e["T_ci_hi"] for e in per_eps])
    T_bound = np.array([e["T_bound_first_order"] for e in per_eps])

    # The right panel is wider so that its key fits in the empty lower left, below the bound's line.
    fig, axes = plt.subplots(1, 2, figsize=(0.96 * st.TEXTWIDTH_IN, 2.6), layout="constrained", width_ratios=(1, 1.25))
    ax = axes[0]
    ax.errorbar(eps, T_mean, yerr=[T_mean - T_ci_lo, T_ci_hi - T_mean],
                fmt="o-", color="#0072B2", label=r"empirical $\bar T(\varepsilon)$",
                capsize=2.5)
    ax.plot(eps, T_bound, "s--", color="#D55E00",
            label=r"bound $A_\delta/(K^\circ - 2L\varepsilon)$")
    ax.set_xlabel(r"Wasserstein radius $\varepsilon$")
    ax.set_ylabel("expected chain length")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7, frameon=True, framealpha=1.0, edgecolor="none")

    ax = axes[1]
    inv_T = 1.0 / T_mean
    inv_T_bound = 1.0 / T_bound
    ax.plot(eps, inv_T, "o-", color="#0072B2", label=r"empirical $1/\bar T$")
    ax.plot(eps, inv_T_bound, "s--", color="#D55E00",
            label=r"bound $(K^\circ - 2L\varepsilon)/A_\delta$")
    fit = d10["fit"]
    ax.plot(eps, fit["intercept_inv_T_vs_eps"] + fit["slope_inv_T_vs_eps"] * eps,
            ":", color="#009E73",
            label=f"linear fit (slope {fit['slope_inv_T_vs_eps']:.2f}, "
                  f"predicted {fit['predicted_slope_inv_T_vs_eps']:.2f})")
    ax.set_xlabel(r"Wasserstein radius $\varepsilon$")
    ax.set_ylabel(r"$1/\bar T$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=7, frameon=True, framealpha=1.0, edgecolor="none")
    with plt.rc_context({"savefig.bbox": "standard"}):
        return st.save(fig, out_dir / "adversarial_wasserstein_ball.pdf")


def draw(res: Path, figdir: Path) -> Path:
    st.apply()
    d10 = json.loads((res / "adversarial" / "wasserstein_ball_summary.json").read_text())["result"]
    return plot_d10(d10, figdir)
