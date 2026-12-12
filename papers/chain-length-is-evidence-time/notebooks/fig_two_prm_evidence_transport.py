"""Figure: two reward models of one family scoring the same chains.

The 6,400 chains scored by the Skywork 1.5B and 7B reward models, read at delta = 0.05, with the rate from the
even-indexed chains of a problem and the stopping time from the odd-indexed ones.
(a) Evidence per step E|xi_t| at each of the first 12 steps for the two scorers, with the bootstrap 95% interval over
problems stored at each step. The band spans the two scorers' median stopping steps.
(b) Paired transport at the chain-average rate: the slope across problems of the log-ratio of stopping times on the
odd chains on the log-ratio of the stopping times predicted from the rates on the even chains, min((A + o)/K, n) with
overshoot o and censoring cap n, with its BCa 95% interval over the 400 problems, against the exact-identity yardstick
(mean and 2 standard deviations over its matched worlds) and against slope 1, which the identity predicts. The reading
stores this slope and not the 400 per-problem points, so the panel draws the slope.
(c) The residual effect of the larger scorer in log T* against the prefix horizon the rate is read at, with BCa 95%
intervals over the 400 problems, beside the yardstick at the horizons where the reading stores one (tau = 3, 4, 5
and the chain average).
Pure plotter over the S4 reading, the one the paper's text reports: results/shared_chains/two_scorer_profile.json and
results/shared_chains/two_scorer_analysis.json, byte copies of the analysis files the text was written from.
(a) `profile` and `real.{prm_a,prm_b}_median_T`; (b) `chain_average_test.paired_slope` and
`matched_control_early_rate["1000000"].paired_slope`; (c) `early_rate_tests[tau].prm_indicator`,
`chain_average_test.prm_indicator` and `matched_control_early_rate[tau].prm_indicator`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figure_style as st  # noqa: E402

# Each scorer's key in the stored reading, and its key in figure_style (color and display name).
SCORERS = {"prm_a": "skywork-1.5b", "prm_b": "skywork-7b"}
# The prefix lengths of the rate in (c); the chain average follows them.
TAUS = ("2", "3", "4", "5", "8")
CHAIN_AVERAGE = "1000000"  # the key under which the reading stores the yardstick at the chain average
MEASURED, YARDSTICK, BAND = st.SCORER_COLOR["skywork-7b"], st.OKABE_ITO["grey"], st.OKABE_ITO["grey"]


def _ci(v: dict[str, float]) -> list[list[float]]:
    return [[v["estimate"] - v["lo"]], [v["hi"] - v["estimate"]]]


def draw(res: Path, figdir: Path) -> Path:
    st.apply()
    prof = json.loads((res / "shared_chains" / "two_scorer_profile.json").read_text())
    real = json.loads((res / "shared_chains" / "two_scorer_analysis.json").read_text())["real"]
    yard = prof["matched_control_early_rate"]
    # Drawn at the width it prints (the text width). (c) takes the full width for its six horizons.
    fig = plt.figure(figsize=(st.TEXTWIDTH_IN, 4.3), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=(1.55, 1))
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    # (a) evidence per step by depth with its interval at each step, and the band of the median stopping steps.
    t = np.array(prof["profile"]["t"])
    for s, k in SCORERS.items():
        pr = prof["profile"][s]
        ax_a.fill_between(t, pr["inc_lo"], pr["inc_hi"], color=st.SCORER_COLOR[k], alpha=0.2, lw=0)
        ax_a.plot(t, pr["inc_abs_mean"], color=st.SCORER_COLOR[k], lw=1.2, marker="o", ms=3,
                  label=st.SCORER_NAME[k])
    med = [real[f"{s}_median_T"] for s in SCORERS]
    ax_a.axvspan(min(med) - 0.5, max(med) + 0.5, color=BAND, alpha=0.15, lw=0)
    ax_a.text((min(med) + max(med)) / 2, 0.97, f"median stop\n$\\delta = {real['delta']:g}$",
              transform=ax_a.get_xaxis_transform(), ha="center", va="top", color="#444444")
    ax_a.set_xticks([2, 4, 6, 8, 10, 12])
    ax_a.set_xlabel("step $t$")
    ax_a.set_ylabel("evidence per step (nats)")
    ax_a.legend(loc="lower right", handlelength=1.6, borderaxespad=0.2)

    # (b) the transport slope at the chain-average rate against its yardstick and against slope 1.
    obs = prof["chain_average_test"]["paired_slope"]
    ys = yard[CHAIN_AVERAGE]["paired_slope"]
    ax_b.errorbar([obs["estimate"]], [0], xerr=_ci(obs), fmt="o", color=MEASURED, ms=4, capsize=2, elinewidth=0.9)
    ax_b.errorbar([ys["mean"]], [1], xerr=[2 * ys["sd"]], fmt="s", color=YARDSTICK, ms=3.6, capsize=2,
                  elinewidth=0.9)
    ax_b.text(obs["estimate"], -0.22, f"{obs['estimate']:.3f}", ha="center", va="bottom", color=MEASURED)
    ax_b.text(ys["mean"], 0.78, f"{ys['mean']:.3f}", ha="center", va="bottom", color="#444444")
    ax_b.axvline(1.0, color="black", lw=0.6, ls=":")
    ax_b.text(0.985, 1.45, "identity,\nslope 1", ha="right", va="bottom")
    ax_b.set_yticks([0, 1])
    ax_b.set_yticklabels(["observed", "exact-identity\nyardstick"])
    ax_b.set_ylim(1.6, -0.7)
    ax_b.set_xlim(0.4, 1.06)
    ax_b.set_xlabel("transport slope at the chain-average rate\n(odd chains on even chains)")

    # (c) the residual effect against the prefix horizon, with the yardstick where the reading stores one.
    keys = (*TAUS, CHAIN_AVERAGE)
    tests = [prof["early_rate_tests"][k]["prm_indicator"] for k in TAUS] + [prof["chain_average_test"]["prm_indicator"]]
    xs = np.array([*range(len(TAUS)), len(TAUS) + 0.6])
    est = np.array([e["estimate"] for e in tests])
    lo = np.array([e["lo"] for e in tests])
    hi = np.array([e["hi"] for e in tests])
    ax_c.errorbar(xs - 0.08, est, yerr=[est - lo, hi - est], fmt="o", color=MEASURED, ms=4, capsize=2,
                  elinewidth=0.9, lw=0, label="observed (BCa 95%)")
    yx = [x + 0.08 for x, k in zip(xs, keys, strict=True) if k in yard]
    yy = [yard[k]["prm_indicator"]["mean"] for k in keys if k in yard]
    ye = [2 * yard[k]["prm_indicator"]["sd"] for k in keys if k in yard]
    ax_c.errorbar(yx, yy, yerr=ye, fmt="s", color=YARDSTICK, ms=3.6, capsize=2, elinewidth=0.9, lw=0,
                  label="exact-identity yardstick ($\\pm 2$ sd)")
    ax_c.axhline(0, color="black", lw=0.6, ls=":")
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels([f"$\\tau = {k}$" for k in TAUS] + ["chain average"])
    ax_c.set_xlabel("prefix horizon the rate is read at")
    ax_c.set_ylabel("residual 7B effect\nin log stopping time")
    ax_c.legend(loc="upper center", ncol=2, handletextpad=0.3, columnspacing=1.4, borderaxespad=0.2)

    for a, lab in zip((ax_a, ax_b, ax_c), "abc", strict=True):
        st.panel_label(a, lab)
    return st.save(fig, figdir / "two_prm_evidence_transport.pdf")
