# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Numbers: four closed-form checks and the synthetic stages
#
# This notebook computes numbers about four closed-form checks on simulated chains (first passage
# with asymmetric boundaries, two inflations of the calibration plug-in, the greedy allocator under heavy-tailed gaps,
# and the plug-in level-crossing stop) and about the partial and negative outcomes of the synthetic stages. Every value
# is computed here from the stored results at full precision and written to `../results/numbers_theory_and_synthetic.json`.
#
# It reads `../results/theory_checks/` (`asymmetric_bachelier.json`, `bernstein_pac_bayes_band.json`,
# `knapsack_greedy_heavy_tail.json`, `plugin_level_crossing.json`), `../results/synthetic/`
# (`synthetic_stages.json`, `synthetic_stages_extended.json`, `exact_stopping_means.json`) and three settings in
# `../configs/theory_and_synthetic.json`: the minimum coverage drawn in the calibration panel of the synthetic-summary
# figure, the offset of the emission floor above the wrong-step emission probability in the level-crossing generator,
# and the band of posterior probabilities whose exit ends each chain of that generator. Each entry of the file
# describes its setting in plain words. It runs on a CPU in about six minutes.
#
# Beyond the stored values, it computes the largest departure of the greedy allocator's fitted slope from 1, and the
# standard error of each fitted slope. It also computes the log-log decay exponents of the per-step rate of the
# level-crossing generator up to its oracle crossing step at the smallest error level, and the margin of the exact mean
# stopping step in the diffusive limit over the Brownian first-passage prediction.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`). A few values the
# paper prints also have the words just before the number (`at`), so that each is compared only with the number printed
# there. Run it from this directory.

# %% [markdown]
# Before the first run, install the pinned packages from this directory: `pip install -r ../requirements.txt`.

# %%
# One OpenBLAS kernel on every x86 host with AVX2 and FMA fixes the numeric path, so that records repeat bit for bit.
from __future__ import annotations

import os
from pathlib import Path

cpuinfo = Path("/proc/cpuinfo")
if cpuinfo.exists() and {"avx2", "fma"} <= set(cpuinfo.read_text().split()):
    os.environ["OPENBLAS_CORETYPE"] = "Haswell"

# %%
import inspect  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from decimal import Decimal  # noqa: E402

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
from scipy import stats  # noqa: E402

import fig_synthetic_summary  # noqa: E402
import tables_synthetic  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_theory_and_synthetic.json"
CONFIG = json.loads((ROOT / "configs" / "theory_and_synthetic.json").read_text())

def load(*parts: str) -> dict:
    return json.loads(RES.joinpath(*parts).read_text())

def exact_diff(a: float, b: float) -> float:
    """``a - b`` on the stored decimals: 0.99 - 0.885 is 0.105, where float subtraction gives 0.10499999999999998."""
    return float(Decimal(repr(a)) - Decimal(repr(b)))

def stage_with(record: dict, key: str) -> dict:
    """The one stage of a synthetic-stages file whose record has ``key``."""
    hits = [v for v in record.values() if isinstance(v, dict) and key in v]
    assert len(hits) == 1, key
    return hits[0]

def key_levels(record: dict, prefix: str) -> list[float]:
    """The levels a flag's key names, with a decimal point after the first digit: ``in_band_090_110`` gives 0.90, 1.10."""
    (key,) = [k for k in record if k.startswith(prefix)]
    return [int(d) / 10 ** (len(d) - 1) for d in re.findall(r"\d+", key)]

numbers: dict = {}

# %% [markdown]
# ## Settings
#
# The settings absent from the stored results, each with a short description.

# %%
for key, entry in CONFIG.items():
    print(f"{key} = {entry['value']}  ({entry['about']})")

# %% [markdown]
# ## First passage with asymmetric boundaries
#
# The run names each tolerance of its checks in the key of the flag it sets: `in_band_090_110` is the band
# [0.90, 1.10] on the ratio of the mean first-passage step to the Bachelier mean, `P_fa_within_002_or_wilson` the
# tolerance 0.02 on an error probability (or the Wilson half-width, if larger), and `ratio_match_07_14` the band
# [0.7, 1.4] on the cost-optimal split. Each tolerance is read from its key and applied to the stored values to
# recompute the stored flags.

# %%
asym = load("theory_checks", "asymmetric_bachelier.json")
rows = asym["rows"]
anchor = asym["symmetric_anchor_rows"]
cost = asym["cost_optimal_table"]

band_lo, band_hi = key_levels(rows[0], "in_band_")
(tolerance,) = key_levels(rows[0], "P_fa_within_")
cost_lo, cost_hi = key_levels(cost[0], "ratio_match_")

checked = rows + anchor
same_band = sum((band_lo <= r["ratio_T_to_pred"] <= band_hi) == r["in_band_090_110"] for r in checked)
same_tolerance = sum(
    (abs(r["P_fa_emp_under_h1"] - r["P_fa_pred"]) <= max(tolerance, r["wilson_half_h1"]))
    == r["P_fa_within_002_or_wilson"]
    for r in checked
)
same_cost = sum(
    (cost_lo <= c["r_apam_emp_min"] / c["r_apam_pred_foc"] <= cost_hi) == c["ratio_match_07_14"] for c in cost
)
print(f"stored flags recomputed: band {same_band}/{len(checked)}, error tolerance {same_tolerance}/{len(checked)}, "
      f"cost split {same_cost}/{len(cost)}")

outside = [r for r in rows if not r["in_band_090_110"]]
worst = max(outside, key=lambda r: abs(r["ratio_T_to_pred"] - 1))
anchor_ratios = [r["ratio_T_to_pred"] for r in anchor]
upper_smaller = [r for r in rows if r["ratio_apam"] < 1]
upper_larger = [r for r in rows if r["ratio_apam"] > 1]

numbers["asymmetric_boundaries"] = {
    "_in": "asymmetric-diffusive-bachelier",
    "gap_grid": asym["deltas_grid"],
    "boundary_ratio_grid": asym["ratios_apam_grid"],
    "mean_ratio_band": [band_lo, band_hi],
    "error_probability_tolerance": tolerance,
    "cost_split_band": [cost_lo, cost_hi],
    "worst_mean_ratio_outside_band": worst["ratio_T_to_pred"],
    "symmetric_mean_ratio_range": [min(anchor_ratios), max(anchor_ratios)],
    "mean_abs_ratio_departure_upper_boundary_smaller": sum(abs(r["ratio_T_to_pred"] - 1) for r in upper_smaller)
    / len(upper_smaller),
    "mean_abs_ratio_departure_upper_boundary_larger": sum(abs(r["ratio_T_to_pred"] - 1) for r in upper_larger)
    / len(upper_larger),
}
print(f"{len(outside)} of {len(rows)} configurations outside the band")

# %% [markdown]
# ## Additive and multiplicative inflations of the calibration plug-in
#
# Coverage of the multiplicative band and of the additive inflation, by prior and calibration size, with the coverage
# the calibration stage measured at the same size. The coverage gap at each size is the difference of the two stored
# coverages, taken on their decimals. The minimum coverage is a setting of the configuration file; the cell counts the
# cells on each side of that minimum.
#
# The two inflations follow different growth laws: that of the multiplicative band, r T_post, grows as T_post squared,
# and that of the additive form, (f - 1) T_post, as the square root of T_post. Scaled at the median T_post of the
# Beta(2, 8), n = 50 configuration, with r its mean inflation and f its additive inflation factor, the two laws cross
# at T_post = median T_post ((f - 1) / r)^(2/3). The text prints the range of the median T_post, r and the additive
# inflation factor f; the crossing is not printed.

# %%
band = load("theory_checks", "bernstein_pac_bayes_band.json")
ext = load("synthetic", "synthetic_stages_extended.json")
calibration = stage_with(ext, "alpha_prior")
calibration_500 = next(r for r in calibration["summary"] if r["n_calib"] == 500)

by_cell = {(r["prior"], r["n_calib"]): r for r in band["rows"]}
sizes = band["n_calibs"]
skewed = [by_cell[("Beta28", n)] for n in sizes]
small_sizes = [r for r in skewed if r["n_calib"] <= 100]
prior = skewed[0]
coverage_minimum = CONFIG["calibration_coverage_minimum"]["value"]
other_priors = [r for r in band["rows"] if r["prior"] != prior["prior"]]
cell_50 = by_cell[("Beta28", 50)]
assert abs(cell_50["T_rigorous_median"] / cell_50["T_post_median"] - cell_50["rigorous_inflation_factor"]) <= 1e-12
growth_laws_cross = cell_50["T_post_median"] * ((cell_50["rigorous_inflation_factor"] - 1)
                                                / cell_50["r_taylor_mean"]) ** (2 / 3)
print(f"growth laws cross at T_post = {growth_laws_cross:.6f}")
print(f"band coverage at or above the minimum {coverage_minimum}: "
      f"{sum(r['coverage_taylor'] >= coverage_minimum for r in small_sizes)}/{len(small_sizes)} cells at n <= 100 "
      f"under the first prior; {sum(r['coverage_taylor'] >= coverage_minimum for r in other_priors)}/{len(other_priors)} "
      "cells under the other two")

numbers["calibration_band_inflations"] = {
    "_in": "bernstein-pac-bayes-band",
    "coverage_target": band["delta_target"],
    "coverage_minimum": coverage_minimum,
    "calibration_stage_band_coverage_n500": calibration_500["T_band_coverage"],
    "rerun_band_coverage_n500": by_cell[("Beta28", 500)]["coverage_taylor"],
    "mean_band_inflation_r_n50": by_cell[("Beta28", 50)]["r_taylor_mean"],
    "additive_inflation_factor_n50": by_cell[("Beta28", 50)]["rigorous_inflation_factor"],
    "median_t_post_n50": cell_50["T_post_median"],
    "additive_inflation_excess_n50": exact_diff(cell_50["rigorous_inflation_factor"], 1.0),
    "growth_laws_crossing_t_post_n50": {"value": growth_laws_cross},
    "band_minus_additive_coverage_by_size": [exact_diff(r["coverage_taylor"], r["coverage_rigorous"]) for r in skewed],
    "mean_band_inflation_r_range_up_to_n100": [min(r["r_taylor_mean"] for r in small_sizes),
                                              max(r["r_taylor_mean"] for r in small_sizes)],
    "max_band_coverage_beta_5_5_prior": max(by_cell[("Beta55", n)]["coverage_taylor"] for n in sizes),
    "max_band_coverage_beta_1_1_prior": max(by_cell[("Beta11", n)]["coverage_taylor"] for n in sizes),
    "beta_2_8_prior_mean": prior["alpha_prior"] / (prior["alpha_prior"] + prior["beta_prior"]),
    "true_correct_emission_probability": band["true_p_c"],
}
print(f"{len(sizes)} calibration sizes, {len(band['rows'])} prior-size cells")

# %% [markdown]
# ## The greedy allocator under light-tailed and heavy-tailed gaps
#
# The slope of the log gap on log N and the constants and residuals of the two rate fits, by tail; the mean margin of
# greedy funding over the best of the random funding orders; and how much a log N factor changes across the tested N.
# The largest departure of a slope from 1 is taken over every tail, with its upper bound at two decimals. The slopes
# and their standard errors are written for the sentence that prints them, after the words "sits at" and
# "standard error".
#
# Each slope is recomputed as the least-squares slope of log G on log N, with G the mean gap over the populations at
# each N, and its standard error comes from the delta method. The variance of log G at each N is
# $s^2 / ((n - 1) G^2)$, with $s$ the stored standard deviation over the $n$ populations, which divides by $n$; the
# least-squares weights pass these variances to the slope.
#
# For each population at the N values with a random-order envelope, the run stores the number of problems greedy funds
# and the most that any random funding order funds. Its flag `greedy_dominates` holds when greedy funds at least as
# many problems as the best random order. On the light-tailed control the text counts the populations in which greedy
# funds strictly more, and the mean share of the problems that greedy funds at each N; the range printed runs from the
# smallest to the largest of those mean shares.

# %%
knap = load("theory_checks", "knapsack_greedy_heavy_tail.json")
fits = {f["tail"]: f for f in knap["rate_fits"]}
light = next(t for t in fits if t.startswith("light"))
pareto = [t for t in fits if t.startswith("pareto_beta")]
steepest = max(pareto, key=lambda t: float(t.removeprefix("pareto_beta")))


def mean_margin(row: dict) -> float:
    env = row["random_envelope"]
    return sum(e["greedy"] - e["best_random"] for e in env) / len(env)


with_envelope = [r for r in knap["separation_table"] if r["random_envelope"]]
ns = sorted({r["N"] for r in knap["separation_table"]})
slope_departure = {t: abs(f["slope_log_G_log_N"] - 1) for t, f in fits.items()}
widest_departure = max(slope_departure.values())

# The slope is the sum of log G weighted by (log N - mean log N) / Sxx; the same weights pass the variance of each
# log G to the slope.
slope_with_error = {}
for tail, fit in fits.items():
    by_n = sorted((r for r in knap["separation_table"] if r["tail"] == tail), key=lambda r: r["N"])
    log_n = [math.log(r["N"]) for r in by_n]
    log_n_mean = sum(log_n) / len(log_n)
    log_n_sxx = sum((x - log_n_mean) ** 2 for x in log_n)
    weights = [(x - log_n_mean) / log_n_sxx for x in log_n]
    refit_slope = sum(w * math.log(r["G_mean"]) for w, r in zip(weights, by_n))
    assert abs(refit_slope - fit["slope_log_G_log_N"]) <= 1e-12, tail
    var_log_mean = [r["G_std"] ** 2 / ((r["n_pops"] - 1) * r["G_mean"] ** 2) for r in by_n]
    slope_with_error[tail] = {
        "slope": fit["slope_log_G_log_N"],
        "standard_error": math.sqrt(sum(w**2 * v for w, v in zip(weights, var_log_mean))),
    }
print(f"slopes recomputed with their standard errors: {len(slope_with_error)} tails")

assert all(
    e["greedy_dominates"] == (e["greedy"] >= e["best_random"]) for r in with_envelope for e in r["random_envelope"]
)
light_rows = sorted((r for r in with_envelope if r["tail"] == light), key=lambda r: r["N"])
populations_light = {str(r["N"]): len(r["random_envelope"]) for r in light_rows}
strictly_more_light = {
    str(r["N"]): sum(e["greedy"] > e["best_random"] for e in r["random_envelope"]) for r in light_rows
}
funded_share_light = {
    str(r["N"]): sum(e["greedy"] for e in r["random_envelope"]) / (len(r["random_envelope"]) * r["N"])
    for r in light_rows
}
print(f"light tail, populations where greedy funds strictly more: {strictly_more_light} of {populations_light}")

numbers["greedy_allocation"] = {
    "_in": "ttc-knapsack-greedy-optimality",
    "slope_log_gap_on_log_n": {t: f["slope_log_G_log_N"] for t, f in fits.items()},
    "slope_log_gap_on_log_n_with_standard_error": {"at": ["sits at", "standard error"], **slope_with_error},
    "pareto_tail_exponents": [float(t.removeprefix("pareto_beta")) for t in pareto],
    "mean_greedy_margin_light_tail_by_n": {str(r["N"]): mean_margin(r) for r in with_envelope if r["tail"] == light},
    "max_mean_greedy_margin_pareto_tails": max(mean_margin(r) for r in with_envelope if r["tail"] in pareto),
    "residuals_light_tail": {"n_fit": fits[light]["residual_N"], "n_log_n_fit": fits[light]["residual_NlogN"]},
    "residuals_steepest_pareto_tail": {"n_fit": fits[steepest]["residual_N"],
                                       "n_log_n_fit": fits[steepest]["residual_NlogN"]},
    "log_n_growth_over_n_range": math.log(ns[-1]) / math.log(ns[0]),
    "log_n_growth_over_upper_half": math.log(ns[-1]) / math.log(ns[len(ns) // 2]),
    "n_fit_constant_light_tail": fits[light]["c1_for_N"],
    "n_fit_constant_range_pareto_tails": [min(fits[t]["c1_for_N"] for t in pareto),
                                          max(fits[t]["c1_for_N"] for t in pareto)],
    "max_slope_departure_from_one_all_tails": {"at": ["is within", "sit within"], "value": widest_departure,
                                               "upper_bound_two_decimals": math.ceil(100 * widest_departure) / 100},
    "light_tail_populations_greedy_funds_strictly_more_by_n": {
        "at": "strict dominance appears only on the beta(2,8) regime:",
        "populations": populations_light,
        "greedy_funds_strictly_more": strictly_more_light,
    },
    "light_tail_mean_share_funded_by_greedy": {
        "at": "greedy funds",
        "by_n": funded_share_light,
        "smallest_and_largest": [min(funded_share_light.values()), max(funded_share_light.values())],
    },
}
print(f"{len(fits)} tails, {len(with_envelope)} rows with a random-order envelope, N from {ns[0]} to {ns[-1]}")

# %% [markdown]
# ## The plug-in level-crossing stop
#
# The generator's emission probabilities and decay rates, the ladder of error levels with the coverage target
# 1 - delta at each, the coverage of the deviation envelope at the fastest decay, delta = 0.05 and window 100, and the
# posterior exit band of the configuration file.
#
# The correct-step emission probability falls linearly from p_c0 to a floor, p_c(t) = max(p_w + offset,
# p_c0 - alpha (t - 1)), with the offset of the configuration file, and the per-step rate is K_t = KL(p_c(t) || p_w).
# Its log-log decay exponent at each decay rate is minus the least-squares slope of log K_t on log t over the steps
# 1 to T. The horizon T is the stored oracle crossing step of the boundary at the smallest error level of the ladder,
# at that decay rate: the first step at which the summed rate reaches that boundary. The horizon comes from the rate
# schedule alone; the three horizons are written for the sentence that prints them, after the words "Over the first".
# A simulated chain ends at the first step where the posterior probability of the correct hypothesis leaves the exit
# band, or at the length cap, at every error level.

# %%
plug = load("theory_checks", "plugin_level_crossing.json")
ladder = plug["delta_ladder"]
decay_rates = sorted(plug["gamma_alpha_map"].values())
cells = {(r["delta"], r["alpha"], r["w"]): r for r in plug["rows"]}
emission_floor = plug["p_w"] + CONFIG["emission_floor_offset_above_wrong_emission"]["value"]
exit_band = CONFIG["posterior_exit_band"]["value"]


def kl_bernoulli(p: float, q: float) -> float:
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def decay_exponent(alpha: float, horizon: int) -> float:
    steps = np.arange(1, horizon + 1, dtype=float)
    rate = np.array([kl_bernoulli(max(emission_floor, plug["p_c0"] - alpha * (int(s) - 1)), plug["p_w"])
                     for s in steps])
    return -float(np.polyfit(np.log(steps), np.log(rate), 1)[0])


horizons = []
for alpha in decay_rates:
    (horizon,) = {r["T_cross_oracle"] for r in plug["rows"] if r["alpha"] == alpha and r["delta"] == min(ladder)}
    horizons.append(horizon)
decay_exponents = [decay_exponent(alpha, h) for alpha, h in zip(decay_rates, horizons)]
print(f"horizons {horizons} steps; log-log decay exponents {[round(e, 5) for e in decay_exponents]}")

numbers["plugin_level_crossing"] = {
    "_in": "plugin-level-crossing-stopping",
    "initial_correct_emission_probability": plug["p_c0"],
    "wrong_emission_probability": plug["p_w"],
    "correct_emission_floor": emission_floor,
    "decay_rates": decay_rates,
    "oracle_crossing_steps_smallest_error_level": {"at": "Over the first", "ordered_by_decay_rate": horizons},
    "log_log_decay_exponents_of_rate": {"at": "decay exponents of", "ordered_by_decay_rate": decay_exponents},
    "delta_ladder": ladder,
    "coverage_target_by_delta": [exact_diff(1.0, d) for d in ladder],
    "envelope_coverage_fastest_decay_delta_005_window_100": cells[(0.05, decay_rates[-1], 100)]["coverage_frac"],
    "posterior_exit_band": {"at": ["posterior first leaves", "end of the chain, the $\\delta ="], "value": exit_band},
}
print(f"{len(plug['rows'])} configurations, {len(ladder)} error levels, {len(decay_rates)} decay rates")

# %% [markdown]
# ## Partial and negative outcomes of the synthetic stages
#
# The coverage of the calibration band at n = 500. The decay rates at which chains are still undecided at the step cap,
# with the ratio of the mean stopping step to the Wald prediction there, and the drop in the emission probability that
# closes the gap. The largest margin of the Brownian first-passage mean over the discrete-LLR refinement. The clip that
# the population-shape table applies to the sampled gaps, and the ranges of the five population shapes.
#
# The exact mean stopping step of the diffusive-limit gaps is read from the grid of exact means that contains every gap
# of the stage, at the stage's error level; its margin over the Brownian first-passage prediction is recorded at the
# smallest and the largest gap. The minimum coverage of the calibration stage, a setting of the configuration file, is
# recorded once for this section and the synthetic-summary figure.

# %%
stages = load("synthetic", "synthetic_stages.json")
depth = stage_with(stages, "p_correct_0")
diffusive = stage_with(ext, "Deltas")
shape = stage_with(ext, "regret_vs_sqrt_NBE_inv_Delta2_slope")
undecided = [r for r in depth["summary"] if r["n_timeout"] > 0]
clip = inspect.signature(tables_synthetic.clipped_inverse_second_moment).parameters
inverse_moments = [r["E_inv_Delta2_pop_avg"] for r in shape["summary"]]
mean_gaps = [r["Delta_mean_population_avg"] for r in shape["summary"]]

exact = load("synthetic", "exact_stopping_means.json")
gaps = diffusive["Deltas"]
(exact_grid,) = [g for g, grid_gaps in exact["grids"].items() if set(gaps) <= set(grid_gaps)]
error_level = exact_diff(1.0, diffusive["delta_target"])
exact_mean = {c["Delta"]: c["ET_exact"] for c in exact["cells"]
              if c["grid"] == exact_grid and c["delta_target"] == error_level}
brownian = {r["Delta"]: r["brownian_first_passage_pred"] for r in diffusive["summary"]}
exact_above_brownian = {g: exact_mean[g] - brownian[g] for g in gaps}
print(f"exact mean above the Brownian prediction at {sum(v > 0 for v in exact_above_brownian.values())}/{len(gaps)} "
      f"gaps, at error level {error_level}")

numbers["synthetic_partial_and_negative"] = {
    "_in": "sec:synthetic-negatives",
    "calibration_band_coverage_n500": calibration_500["T_band_coverage"],
    "coverage_target": calibration["delta_target"],
    "decay_rates_with_undecided_chains": [r["alpha"] for r in undecided],
    "ratio_to_wald_with_undecided_chains": [r["ratio_T_over_realized_pred"] for r in undecided],
    "emission_drop_that_closes_the_gap": exact_diff(depth["p_correct_0"], depth["p_wrong"]),
    "diffusive_gap_grid": diffusive["Deltas"],
    "max_brownian_minus_discrete_llr": max(r["brownian_first_passage_pred"] - r["wald_bartlett_pred"]
                                           for r in diffusive["summary"]),
    "exact_mean_above_brownian_prediction": {"at": "brownian prediction by",
                                             "smallest_gap": exact_above_brownian[min(gaps)],
                                             "largest_gap": exact_above_brownian[max(gaps)]},
    "calibration_coverage_minimum": {"in": ["sec:synthetic-negatives", "fig:synthetic-summary"],
                                     "value": coverage_minimum},
    "gap_clip": [clip["lo"].default, clip["hi"].default],
    "population_inverse_second_moment_range": [min(inverse_moments), max(inverse_moments)],
    "population_mean_gap_range": [min(mean_gaps), max(mean_gaps)],
}
print(f"{len(undecided)} decay rates with undecided chains, {len(shape['summary'])} population shapes")

# %% [markdown]
# ## The synthetic-summary figure
#
# The coverage target drawn in the calibration panel, and the level of the Wilson intervals the figure draws, from the
# normal quantile its interval function uses. The multiple of the gap at which the diffusive-limit panel (d) draws its
# squares is read from the figure's module and written for item (d) of the caption, after the words "drawn at".

# %%
wilson_z = inspect.signature(fig_synthetic_summary._wilson).parameters["z"].default
numbers["synthetic_summary_figure"] = {
    "_in": "fig:synthetic-summary",
    "coverage_target": calibration["delta_target"],
    "wilson_interval_level": float(2 * stats.norm.cdf(wilson_z) - 1),
    "panel_d_square_gap_factor": {"at": "drawn at", "value": fig_synthetic_summary.SQUARE_GAP_FACTOR},
}

# %% [markdown]
# ## Write the numbers

# %%
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"{sum(len(group) - 1 for group in numbers.values())} entries in {len(numbers)} groups")

# %% [markdown]
# ## The discrete walk between asymmetric boundaries, enumerated exactly
#
# Each configuration of the asymmetric-boundary check runs the log-likelihood-ratio walk of a binary reward model with
# the stored emission probabilities $p_c$ and $p_w$: a correct label moves it up by $u = \log(p_c/p_w)$ nats and a
# wrong one down by $v = -\log((1 - p_c)/(1 - p_w))$, between $-a_-$ and $a_+$. Moving the probability of every
# lattice state forward one step at a time gives the exact mean stopping step, the probability of each exit and the
# mean value of the walk at the upper exit, up to the mass still running when the recursion stops (below `tol`).
#
# From these laws the section computes the mean overshoot past $a_+$ of a chain drawn as correct, and the exact mean over
# the stored Bachelier mean (whose drift parameter is $\theta = 2\mu/\sigma^2$). It also computes the exact mean over the
# same closed form with each boundary moved outward by half the step that crosses it and $\theta = 1$, its value in the
# diffusive limit. At the smallest drift it also searches the split of the fixed total $a_+ + a_- = 2A$ that minimizes
# the stored cost, the false acceptances under the wrong-chain law weighted by $c_{\rm fa}$, the false rejections under
# the correct-chain law weighted by $c_{\rm fr}$ and the mean steps under the correct-chain law weighted by $c_T$. The
# search runs over 61 ratios $a_+/a_-$ evenly spaced in log between 0.12 and 3.5, then over 21 ratios evenly spaced in
# log within a factor $e^{\pm 0.06}$ of the best. It then runs over every interval of ratios on which the cost is
# constant within a factor of at least $e^{\pm 0.012}$ of the second best. It states the ratio of lowest cost over the
# split the cost condition predicts on that total, $(2A + d)/(2A - d)$ with $d = \log(c_{\rm fa}/c_{\rm fr})/\theta$.


# %%
def strip_law(p: float, up: float, down: float, upper: float, lower: float, tol: float = 1e-15) -> dict:
    # The walk after n steps with i correct labels is at i * up - (n - i) * down; the live states form one run of i.
    first = 0
    mass = np.array([1.0])
    survival = 1.0
    mean = p_up = p_lo = s_up = 0.0
    margin = math.inf
    n = 0
    while survival >= tol:
        mean += survival
        n += 1
        step = np.zeros(mass.size + 1)
        step[1:] += p * mass
        step[:-1] += (1.0 - p) * mass
        i = np.arange(first, first + step.size)
        s = i * up - (n - i) * down
        seen = step > 1e-30
        if seen.any():
            margin = min(margin, float(np.abs(s[seen] - upper).min()), float(np.abs(s[seen] + lower).min()))
        top = s >= upper
        bottom = s <= -lower
        p_up += float(step[top].sum())
        s_up += float((s[top] * step[top]).sum())
        p_lo += float(step[bottom].sum())
        kept = np.nonzero(~(top | bottom))[0]
        if kept.size == 0:
            survival = 0.0
            break
        mass = step[kept[0] : kept[-1] + 1]
        first += int(kept[0])
        survival = float(mass.sum())
    return {"mean": mean, "upper": p_up, "lower": p_lo, "s_upper": s_up, "running": survival, "margin": margin}


def closed_mean(mu: float, theta: float, upper: float, lower: float) -> float:
    # The Bachelier mean first-passage time of a drifted Brownian walk from 0 out of the strip [-lower, upper].
    width = upper + lower
    return (width * (1.0 - math.exp(-theta * lower)) / (1.0 - math.exp(-theta * width)) - lower) / mu


def close_rel(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


p_w_asym = asym["p_w"]
total = 2.0 * asym["A"]
exact_rows = []
for r in rows:
    u = math.log(r["p_c"] / p_w_asym)
    v = -math.log((1.0 - r["p_c"]) / (1.0 - p_w_asym))
    assert close_rel(r["a_plus"] + r["a_minus"], total) and close_rel(r["a_plus"] / r["a_minus"], r["ratio_apam"])
    theta = 2.0 * r["mu"] / r["sigma2"]
    assert close_rel(closed_mean(r["mu"], theta, r["a_plus"], r["a_minus"]), r["E_T_pred"], 1e-6)
    law = strip_law(r["p_c"], u, v, r["a_plus"], r["a_minus"])
    assert law["running"] < 1e-15 and law["margin"] > 1e-11 and close_rel(law["upper"] + law["lower"], 1.0)
    corrected = closed_mean(r["mu"], 1.0, r["a_plus"] + u / 2.0, r["a_minus"] + v / 2.0)
    overshoot = (law["s_upper"] - r["a_plus"] * law["upper"]) / law["upper"]
    exact_rows.append({"row": r, "u": u, "law": law, "over_closed": law["mean"] / r["E_T_pred"],
                       "over_corrected": law["mean"] / corrected, "overshoot": overshoot})

exact_outside = [e["over_closed"] for e in exact_rows if not band_lo <= e["over_closed"] <= band_hi]
largest_drift = max(asym["deltas_grid"])
smallest_ratio = min(asym["ratios_apam_grid"])
(far,) = [e for e in exact_rows if e["row"]["Delta"] == largest_drift and e["row"]["ratio_apam"] == smallest_ratio]
print(f"exact means inside the band: {len(exact_rows) - len(exact_outside)} of {len(exact_rows)}")


# %% [markdown]
# ### The cost-minimizing split at the smallest drift
#
# The stored cost table gives the weights of each cost setting at each drift. At the smallest drift every ratio of the
# search is enumerated under both laws, the correct-chain law for the false rejections and the mean steps and the
# wrong-chain law for the false acceptances.
#
# The cost is a step function of the ratio: it changes only where a boundary crosses a value the walk can take. A grid
# therefore finds the lowest cost only to within its spacing, so a third stage finds it exactly. It takes every value of
# the walk that either boundary crosses in a bracket of ratios, up to the last step the walk runs there. Between
# consecutive crossings the cost is constant, so the stage evaluates it once on each of these intervals, at its
# midpoint, with all intervals computed together, and keeps the interval of lowest cost. The bracket starts two
# second-stage steps to each side of the second stage's best ratio and grows by two steps on a side while the lowest
# interval lies within one step of that side. The stored ratio is the midpoint of the lowest interval. The cell asserts
# that the interval is interior to the bracket, and that the cost at 201 ratios spread evenly in log across the bracket
# equals the cost of the interval that contains each of them. It also asserts that every interval within $10^{-12}$
# of the lowest cost lies within $10^{-4}$ times the predicted split of the stored ratio, and that the one-strip
# computation above gives the same cost at the stored ratio and at the second stage's best.
#
# The paper prints the three settings that charge a false acceptance at most as much as a false rejection together, and
# the settings that charge it more after their own words, so the two groups are stored with their own anchors.

# %%
smallest_drift = min(asym["deltas_grid"])
small_rows = [e for e in exact_rows if e["row"]["Delta"] == smallest_drift]
p_c_small = small_rows[0]["row"]["p_c"]
u_small = small_rows[0]["u"]
v_small = -math.log((1.0 - p_c_small) / (1.0 - p_w_asym))
theta_small = 2.0 * small_rows[0]["row"]["mu"] / small_rows[0]["row"]["sigma2"]
settings_small = [c for c in cost if c["Delta"] == smallest_drift]


split_laws: dict[float, tuple[dict, dict]] = {}


def split_cost(ratio: float, setting: dict) -> float:
    # The laws at each searched ratio are computed once and shared by the cost settings.
    if ratio not in split_laws:
        lower = total / (1.0 + ratio)
        upper = ratio * lower
        correct = strip_law(p_c_small, u_small, v_small, upper, lower)
        wrong = strip_law(p_w_asym, u_small, v_small, upper, lower)
        assert correct["margin"] > 1e-11 and wrong["margin"] > 1e-11
        split_laws[ratio] = (correct, wrong)
    correct, wrong = split_laws[ratio]
    return setting["c_fa"] * wrong["upper"] + setting["c_fr"] * correct["lower"] + setting["c_T"] * correct["mean"]


def strip_laws(p: float, up: float, down: float, uppers: np.ndarray, lowers: np.ndarray, tol: float = 1e-15) -> dict:
    # strip_law for many strips at once, one row per strip, each row stopped where strip_law stops the row's strip. A
    # step moves the walk by less than the spacing of its values, so at each step at most one value of a row crosses
    # each boundary: the lowest at or above the upper boundary and the highest at or below the lower one.
    rows = np.arange(uppers.size)
    top_limit, bottom_limit = float(uppers.max()), -float(lowers.max())
    first = n = 0
    mass = np.ones((uppers.size, 1))
    survival = np.ones(uppers.size)
    mean = np.zeros(uppers.size)
    p_up = np.zeros(uppers.size)
    p_lo = np.zeros(uppers.size)
    while True:
        stopped = survival < tol
        mass[stopped] = 0.0
        survival[stopped] = 0.0
        if not survival.any():
            break
        mean += survival
        n += 1
        step = np.zeros((uppers.size, mass.shape[1] + 1))
        step[:, 1:] += p * mass
        step[:, :-1] += (1.0 - p) * mass
        i = np.arange(first, first + step.shape[1])
        s = i * up - (n - i) * down
        hit = np.searchsorted(s, uppers, side="left")
        on = hit < s.size
        p_up[on] += step[rows[on], hit[on]]
        step[rows[on], hit[on]] = 0.0
        hit = np.searchsorted(s, -lowers, side="right") - 1
        on = hit >= 0
        p_lo[on] += step[rows[on], hit[on]]
        step[rows[on], hit[on]] = 0.0
        kept = np.nonzero((s > bottom_limit) & (s < top_limit))[0]
        if kept.size == 0:
            break
        mass = step[:, kept[0] : kept[-1] + 1]
        first += int(kept[0])
        survival = mass.sum(axis=1)
    return {"mean": mean, "upper": p_up, "lower": p_lo, "steps": n}


def walk_values(low: float, high: float, steps: int) -> np.ndarray:
    # Every value i * up - (n - i) * down of the walk at the smallest drift with 0 <= i <= n <= steps, strictly between
    # low and high, by the expression strip_law uses.
    n = np.arange(1, steps + 1)[:, None]
    spacing = u_small + v_small
    i = np.floor((low + n * v_small) / spacing).astype(int) - 1 + np.arange(math.ceil((high - low) / spacing) + 3)
    s = i * u_small - (n - i) * v_small
    return s[(i >= 0) & (i <= n) & (s > low) & (s < high)]


def costs_at(ratios: np.ndarray, setting: dict) -> tuple[np.ndarray, int]:
    lowers = total / (1.0 + ratios)
    uppers = ratios * lowers
    correct = strip_laws(p_c_small, u_small, v_small, uppers, lowers)
    wrong = strip_laws(p_w_asym, u_small, v_small, uppers, lowers)
    values = setting["c_fa"] * wrong["upper"] + setting["c_fr"] * correct["lower"] + setting["c_T"] * correct["mean"]
    return values, max(correct["steps"], wrong["steps"])


def constant_pieces(low: float, high: float, setting: dict) -> tuple[np.ndarray, np.ndarray]:
    # The ends of the intervals of ratios in [low, high] on which the cost is constant, and the cost on each.
    ends = np.array([low, high])
    horizon = int(1.2 * costs_at(ends, setting)[1]) + 100
    lower_ends = total / (1.0 + ends)
    upper_ends = ends * lower_ends
    upper_crossings = walk_values(float(upper_ends[0]), float(upper_ends[1]), horizon)
    lower_crossings = walk_values(-float(lower_ends[0]), -float(lower_ends[1]), horizon)
    crossings = np.concatenate([upper_crossings / (total - upper_crossings), total / -lower_crossings - 1.0])
    edges = np.concatenate([[low], np.unique(crossings[(crossings > low) & (crossings < high)]), [high]])
    mids = 0.5 * (edges[:-1] + edges[1:])
    spread = np.exp(np.linspace(math.log(low), math.log(high), 203))[1:-1]
    values, steps = costs_at(np.concatenate([mids, spread]), setting)
    assert steps <= horizon
    on_mids, on_spread = values[: mids.size], values[mids.size :]
    assert np.abs(on_spread - on_mids[np.searchsorted(edges, spread, side="right") - 1]).max() <= 1e-12
    return edges, on_mids


coarse = np.exp(np.linspace(math.log(0.12), math.log(3.5), 61))
over_target_at_most = {}
over_target_more = {}
for setting in settings_small:
    best = min(coarse, key=lambda x: split_cost(float(x), setting))
    fine = np.exp(np.linspace(math.log(best) - 0.06, math.log(best) + 0.06, 21))
    second = float(min(fine, key=lambda x: split_cost(float(x), setting)))
    d = math.log(setting["c_fa"] / setting["c_fr"]) / theta_small
    target = (total + d) / (total - d)
    name = f"false_acceptance_cost_{setting['c_fa']:g}_false_rejection_cost_{setting['c_fr']:g}"
    # The third stage: the bracket starts two second-stage steps to each side of the second stage's best and grows by
    # two steps on a side while the lowest interval lies within one step of that side.
    step_log = float(np.log(fine[1] / fine[0]))
    low, high = second * math.exp(-2.0 * step_log), second * math.exp(2.0 * step_log)
    while True:
        edges, on_mids = constant_pieces(low, high, setting)
        mids = 0.5 * (edges[:-1] + edges[1:])
        k = int(np.argmin(on_mids))
        found, lowest = float(mids[k]), float(on_mids[k])
        if math.log(found / low) < step_log:
            low *= math.exp(-2.0 * step_log)
        elif math.log(high / found) < step_log:
            high *= math.exp(2.0 * step_log)
        else:
            break
        assert coarse[0] <= low and high <= coarse[-1]
    assert 0 < k < mids.size - 1 and on_mids[0] > lowest and on_mids[-1] > lowest
    near = mids[on_mids <= lowest + 1e-12]
    assert max(found - near.min(), near.max() - found) / target < 1e-4
    assert close_rel(split_cost(found, setting), lowest, 1e-12)
    at_second = float(on_mids[np.searchsorted(edges, second, side="right") - 1])
    assert close_rel(split_cost(second, setting), at_second, 1e-12) and lowest <= at_second
    group = over_target_more if setting["c_fa"] > setting["c_fr"] else over_target_at_most
    group[name] = found / target
    print(f"{name}: predicted {target!r}; second stage {second / target!r} times it, cost {at_second!r}; "
          f"{mids.size} intervals between {low / target:.6f} and {high / target:.6f} times it; lowest cost {lowest!r} "
          f"on [{float(edges[k]) / target!r}, {float(edges[k + 1]) / target!r}] times it; stored {found / target!r}")

assert len(over_target_at_most) + len(over_target_more) == len(settings_small)
numbers["asymmetric_boundaries_exact_walk"] = {
    "_in": "asymmetric-diffusive-bachelier",
    "cost_minimizing_ratio_over_predicted_split": {
        "at": ["exact cost-minimizing ratio", "continuous scale"],
        **over_target_at_most,
    },
    "cost_minimizing_ratio_over_predicted_split_where_false_acceptance_costs_more": {
        "at": "exact optimum lies at",
        **over_target_more,
    },
    "step_toward_upper_boundary_at_largest_drift": {"at": "step toward $a_+$", "value": far["u"]},
    "overshoot_at_largest_drift_smallest_ratio": {
        "at": "ends past $a_+",
        "upper_boundary": far["row"]["a_plus"],
        "mean_overshoot_past_upper_boundary": far["overshoot"],
        "overshoot_share_of_upper_boundary": far["overshoot"] / far["row"]["a_plus"],
    },
    "largest_exact_mean_over_closed_form_outside_band": {"at": "ratios up to", "value": max(exact_outside)},
    "exact_mean_over_corrected_closed_form_range": {
        "at": "exact mean lies between",
        "value": [min(e["over_corrected"] for e in exact_rows), max(e["over_corrected"] for e in exact_rows)],
    },
}
print(f"outside the band: {sorted(round(x, 4) for x in exact_outside)}")

# %% [markdown]
# ## The plug-in rule with chains continued to a long cap
#
# A re-run of the faithful plug-in stopping rule on the same seeded chains continues every chain to a long step cap. For
# each confidence target, decay rate, window and cap, it stores the rule's mean regret and the share of chains that have
# not stopped by the cap (`../results/synthetic/plugin_rule_and_drift_rereadings.json`, the rows of its identity arm).
# At the slowest decay rate and the two tightest targets the section takes the largest spread of the mean regret across
# the windows, and at the fastest decay rate the largest share of chains not stopped by the cap.

# %%
rereadings = load("synthetic", "plugin_rule_and_drift_rereadings.json")
plug_rows = rereadings["PL"]["PL_ID"]["rows"]
long_cap = max((r["cap"] for r in plug_rows if r["cap"].isdigit()), key=int)
long_rows = [r for r in plug_rows if r["cap"] == long_cap]
slowest = min(r["alpha"] for r in long_rows)
fastest = max(r["alpha"] for r in long_rows)
tightest_two = sorted({r["delta"] for r in long_rows})[:2]
spreads = [
    max(r["mean_regret"].values()) - min(r["mean_regret"].values())
    for r in long_rows
    if r["alpha"] == slowest and r["delta"] in tightest_two
]
unfired = [max(r["share_unfired_at_cap"].values()) for r in long_rows if r["alpha"] == fastest]
assert len(spreads) == 2 and len(unfired) == len({r["delta"] for r in long_rows})
numbers["plugin_rule_continued_to_long_cap"] = {
    "_in": "plugin-level-crossing-stopping",
    "largest_window_spread_of_mean_regret": {"at": "windows differ by", "value": max(spreads)},
    "largest_share_not_stopped_by_cap": {"at": "have not stopped by step", "value": max(unfired)},
}
print(f"cap {long_cap}: spreads {spreads}, largest share not stopped {max(unfired)}")

# %% [markdown]
# ## Write the numbers, with the exact walk and the long cap

# %%
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"{sum(len(group) - 1 for group in numbers.values())} entries in {len(numbers)} groups")

# %% [markdown]
# ## The printed range of the exact mean over the corrected closed form, rounded outward
#
# The paper prints the range of the exact mean over the corrected closed form across the 25 configurations rounded
# outward at its printed precision of two decimals: the smallest ratio is rounded down and the largest up, so that the
# printed range contains every exact value. The cell below rounds the exact ends computed above in that way and checks
# that the rounded range contains them. The exact ends stay recorded above.

# %%
from decimal import ROUND_CEILING, ROUND_FLOOR  # noqa: E402

PRINTED_DECIMALS = 2  # the precision at which the paper prints this range


def round_outward(low: float, high: float, decimals: int) -> list[float]:
    # The lower end rounded down and the upper end rounded up, at the given number of decimals.
    unit = Decimal(1).scaleb(-decimals)
    return [
        float(Decimal(low).quantize(unit, rounding=ROUND_FLOOR)),
        float(Decimal(high).quantize(unit, rounding=ROUND_CEILING)),
    ]


over_corrected = [e["over_corrected"] for e in exact_rows]
corrected_outward = round_outward(min(over_corrected), max(over_corrected), PRINTED_DECIMALS)
assert corrected_outward[0] <= min(over_corrected) <= max(over_corrected) <= corrected_outward[1]
numbers["asymmetric_boundaries_exact_walk_printed_range"] = {
    "_in": "asymmetric-diffusive-bachelier",
    "exact_mean_over_corrected_closed_form_range_rounded_outward": {
        "at": "exact mean lies between",
        "value": corrected_outward,
    },
}
print(f"exact mean over the corrected closed form: exact {min(over_corrected)!r} to {max(over_corrected)!r}, "
      f"rounded outward {corrected_outward}")

# %% [markdown]
# ## Write the numbers, with the printed range

# %%
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"{sum(len(group) - 1 for group in numbers.values())} entries in {len(numbers)} groups")
