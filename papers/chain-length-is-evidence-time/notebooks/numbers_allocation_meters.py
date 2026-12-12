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
# # Numbers: metering the information rate, the level-crossing meter, and the cost of a problem
#
# This notebook computes, at full precision, numbers about three analyses of the scored reasoning chains. The first is
# how reliably a short probe measures a problem's per-step information rate, and the ceiling that reliability puts on a
# downstream Pearson correlation. The second is whether a level-crossing statistic read off the probe ranks problems
# better than the probe's mean rate. The third is how the probe's rate ranks problems by cost and by solvability, and
# where a step budget binds an allocation.
#
# It reads the stored summaries `../results/allocation/metering_reliability_demerged.json`,
# `../results/allocation/levelcross_meter_demerged.json` and `../results/allocation/rate_to_cost_demerged.json` (the 350
# separated problems, on raw scores), `../results/allocation/levelcross_meter_separated_problems.json` and
# `../results/allocation/metering_and_transfer_full_count.json` (the 350 separated problems, each committed chain counted
# in full), the held-out readings of `../results/allocation/reanalysis_independent_port.json`, and one setting of the
# run not stored in those summaries from `../configs/allocation_meters.json`, whose entry describes the setting in plain
# words. Most values are stored values or parameters of the run. The rest is arithmetic on stored values: the
# reliability of a probe as long as one split half, and correlations divided by the square root of a probe's reliability
# (the disattenuated correlations). The same arithmetic gives the budget per problem at which the whole panel's bill
# (every solvable problem funded, plus exploration) fits, and the paired difference largest in magnitude over three
# meters. It also gives the smallest and largest of a set of stored values where the text prints a range, and two
# bounds rounded outward at two decimals.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`) and the words just
# before the number (`at`), so that it is compared only with the number printed there. The output is
# `../results/numbers_allocation_meters.json`. It runs on a CPU in a few seconds.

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
import json  # noqa: E402
import math  # noqa: E402
from collections import Counter  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_allocation_meters.json"
CONFIG = ROOT / "configs" / "allocation_meters.json"

def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))

def load(name: str) -> dict:
    return json.loads((RES / "allocation" / name).read_text())["cells"]


# %% [markdown]
# ## Settings of the run
#
# The one setting not stored in the summaries, with a short description: the share of the problems drawn into
# each of the resampled subsets on which the allocation comparison is read.

# %%
config = json.loads(CONFIG.read_text())
run = {key: entry["value"] for key, entry in config.items()}
for key, entry in config.items():
    print(f"{key} = {entry['value']}  ({entry['about']})")

# %% [markdown]
# ## The reliability of a short probe and the attenuation ceiling
#
# A problem's per-step information rate $K$ is estimated by its mean over $m$ probe steps. A one-way random-effects
# decomposition over the scored chains splits the variance of $K$ into a between-problem part $\sigma^2_b$ and a
# within-problem part $\sigma^2_w$. The reliability of an $m$-step mean is
# $R(m) = \sigma^2_b / (\sigma^2_b + \sigma^2_w / m)$, and under classical attenuation $\sqrt{R(m)}$ caps the Pearson
# correlation of the probe with any target uncorrelated with its measurement error; for a rank correlation it is the
# probe's label-free fidelity to the rate, not a cap. The stored summary contains the decomposition over all problems
# and within each suite, the reliability curve, and a split-half check on disjoint step sets. It also contains the rank
# correlation of the probe with the realized cost against probe length (on chains withheld from the cost, and on the
# chains the cost accrues over), and a label-free card at three probe lengths.
#
# The split-half check is compared with the reliability the variance components predict at the mean length of a half.
# A disattenuated correlation is the magnitude of the ten-step correlation over the square root of the ten-step
# reliability.
#
# The summary read here counts the 350 separated problems one by one. Two numbers are bounds: the largest loss in
# magnitude the paired interval admits, and how close the disattenuated disjoint estimates come to the full-chain rate.
# Each is the stored value rounded outward at two decimals, so that the rounded value is still a bound.

# %%
metering = load("metering_reliability_demerged.json")
strata = {c["stratum"]: c for c in metering.values() if "stratum" in c}
arms = {c["probe_chains_k"]: c for c in metering.values() if "probe_chains_k" in c}
cards = next(c for c in metering.values() if "cards" in c)["cards"]


def reliability(s2b: float, s2w: float, m: float) -> float:
    return s2b / (s2b + s2w / m)


def at_ten_steps(stratum: dict) -> dict:
    return next(r for r in stratum["reliability_curve"] if r["m"] == 10)


def rounded_outward(x: float, places: int) -> float:
    scale = 10**places
    return math.ceil(x * scale - 1e-9) / scale


pooled = strata["all"]
s2b, s2w = pooled["s2b"], pooled["s2w"]
curve = {r["m"]: r for r in pooled["reliability_curve"]}
assert all(close(reliability(s2b, s2w, m), r["R"]) for m, r in curve.items())
assert all(close(math.sqrt(r["R"]), r["ceiling_sqrt_R"]) for r in curve.values())
r10 = curve[10]["R"]
ceiling10 = curve[10]["ceiling_sqrt_R"]
split = pooled["split_half"]
grade_school, competition = strata["gsm8k"], strata["math"]

same_chain_arm = arms[None]
withheld = [arms[k] for k in (1, 2, 4)]
two_withheld = arms[2]
shortest = min(two_withheld["curve"], key=int)
longest = max(two_withheld["curve"], key=int)
same_rho10 = same_chain_arm["curve"]["10"]["rho"]
share10 = curve[10]["probe_cost_frac_of_generation"]

card10 = next(c for c in cards.values() if c["probe_m"] == 10)
assert close(card10["reliability"], r10) and close(card10["ceiling_sqrt_R"], ceiling10)
assert close(card10["probe_cost_fraction_of_generation"], share10)

withheld_disattenuated = [abs(a["curve"]["10"]["rho"]) / math.sqrt(r10) for a in withheld]
withheld_full_chain = [abs(a["true_K"]["rho"]) for a in withheld]
largest_gap = max(abs(x - y) for x, y in zip(withheld_disattenuated, withheld_full_chain, strict=True))
largest_loss = -two_withheld["excess_ci"][0]
print(f"largest gap to the full-chain rate {largest_gap:.6f}, largest loss the interval admits {largest_loss:.6f}")

metering_numbers = {
    "_in": ["metering-reliability-and-attenuation-ceiling", "sec:metering-reliability", "sec:supp-meter-readings"],
    "between_problem_variance": {"at": "between-problem variance is", "value": s2b},
    "within_problem_variance": {"at": "within-problem variance", "value": s2w},
    "variance_ratio": {"at": "a ratio of", "value": pooled["ratio"], "ci": pooled["ratio_ci"]},
    "length_weighted_variance_ratio": {"at": "which gives a ratio of", "value": pooled["ratio_weighted"]},
    "weighted_and_unweighted_ratio_gap": {"at": "which gives a ratio of", "value": pooled["weighted_vs_unweighted_ratio_gap"]},
    "ten_step_probe_cost_share": {
        "at": ["A probe of $10$ steps (", "$10$-step probe,", "$10$-step probe ("],
        "value": share10,
    },
    "reliability_at_ten_steps": {"at": "$R =", "value": r10},
    "reliability_at_twenty_five_steps": {"at": "A probe of $25$ steps", "value": curve[25]["R"]},
    "ceiling_at_ten_steps": {"at": ["that ceiling is", "ceiling at"], "value": ceiling10},
    "grade_school_problems": {
        "at": "problems alone the ratio is",
        "variance_ratio": grade_school["ratio"],
        "reliability_at_ten_steps": at_ten_steps(grade_school)["R"],
    },
    "competition_problems": {
        "at": "competition problems it is",
        "variance_ratio": competition["ratio"],
        "reliability_at_ten_steps": at_ten_steps(competition)["R"],
    },
    "split_half_check": {
        "at": "avoids this and gives",
        "correlation": split["r_half"],
        "mean_steps_per_half": split["mean_half_steps"],
        "predicted_reliability_at_half_length": reliability(s2b, s2w, split["mean_half_steps"]),
    },
    "two_chains_withheld": {
        "at": ["the correlation is", "generated output)"],
        "ten_step_correlation": two_withheld["curve"]["10"]["rho"],
        "full_chain_correlation": two_withheld["true_K"]["rho"],
    },
    "two_chains_withheld_shortest_and_longest_probe_magnitudes": {
        "at": "probe's correlation is",
        "probe_steps": [int(shortest), int(longest)],
        "value": [abs(two_withheld["curve"][shortest]["rho"]), abs(two_withheld["curve"][longest]["rho"])],
    },
    "two_chains_withheld_paired_interval": {"at": "probe minus full-chain rate", "value": two_withheld["excess_ci"]},
    "two_chains_withheld_largest_loss_admitted": {"at": "a loss of up to", "value": rounded_outward(largest_loss, 2)},
    "same_chain_ten_step_correlation": {"at": "$10$-step rank correlation rises to", "value": same_rho10},
    "same_chain_excess_over_full_chain": {
        "at": "excess over the full-chain rate of",
        "value": same_chain_arm["excess_over_full_chain"],
        "ci": same_chain_arm["excess_ci"],
    },
    "same_chain_against_ceiling": {
        "at": ["excluding zero", "divided by"],
        "correlation": same_rho10,
        "ceiling": ceiling10,
    },
    "same_chain_disattenuated": {"at": "divided by", "value": abs(same_rho10) / math.sqrt(r10)},
    "full_chain_rate_correlation_magnitudes": {
        "at": "full-chain rate",
        "same_chains": abs(same_chain_arm["true_K"]["rho"]),
        "one_two_four_chains_withheld": withheld_full_chain,
    },
    "withheld_disattenuated_one_two_four_chains": {
        "at": "estimates disattenuate to",
        "value": withheld_disattenuated,
    },
    "withheld_disattenuated_largest_gap_to_full_chain_rate": {
        "at": "chains withheld for the probe",
        "value": rounded_outward(largest_gap, 2),
    },
    "label_free_card_at_ten_steps": {
        "at": "summary reads: reliability",
        "reliability": card10["reliability"],
        "ceiling": card10["ceiling_sqrt_R"],
    },
    "label_free_probe_cost_share": {"at": ", probe cost", "value": card10["probe_cost_fraction_of_generation"]},
    "label_free_share_of_problems_never_confident": {"at": "per-step scores, and", "value": card10["unreachable_fraction"]},
    "label_free_share_of_chains_crossing_neither_boundary": {
        "at": "in either direction) gives",
        "value": card10["unreachable_chain_fraction"],
    },
}
print(f"strata: {len(strata)}, probe arms: {len(arms)}, values: {len(metering_numbers) - 1}")

# %% [markdown]
# ## The posterior increment, the drift rate, and the level-crossing meter
#
# The posterior increment $Q_t$ and the drift rate $K_t$ are profiled over position deciles of a chain and stratified by
# the saturation of the posterior each step acted on. Four meters are then read off the same probe steps and scored on
# chains withheld from the probe: the mean rate, the cumulative information $\sum K_t$, the signed cumulative
# log-likelihood ratio over the boundary, and whether the probe crossed the boundary. Each meter's rank correlation with
# the cost of a confident correct answer and with solvability has a paired difference against the mean rate, with a
# bias-corrected and accelerated interval resampled over problems. The numbers printed come from one probe chain, at five
# and ten probe steps, at the run's main error level.

# %%
levelcross = load("levelcross_meter_demerged.json")
profile = next(c for c in levelcross.values() if "saturation_mechanism" in c)
probes = [c for c in levelcross.values() if "channels" in c]
main_delta = Counter(c["delta"] for c in probes).most_common(1)[0][0]
probe = {(c["m"], c["k"]): c for c in probes if c["delta"] == main_delta}

q, k_t = profile["Q_t"], profile["K_t"]
uniform = profile["uniform_reference_share"]
saturation = profile["saturation_mechanism"]


def tercile_means(quantity: dict) -> list[float]:
    return [t["mean"] for t in sorted(quantity["tertile_means"], key=lambda t: t["tertile"])]


q_terciles = tercile_means(saturation["Q_t"])
k_terciles = tercile_means(saturation["K_t"])
assert close(q_terciles[0] / q_terciles[-1], saturation["Q_t"]["ratio_low_to_high_saturation"])
assert close(max(abs(s["share"] - uniform) for s in k_t["decile_shares"]), k_t["max_decile_deviation_from_uniform"])
q_first_decile = min(q["decile_shares"], key=lambda s: s["decile"])["share"]

five, ten = probe[(5, 1)], probe[(10, 1)]
cost5 = five["channels"]["A_cost_given_solvable"]["meters"]
cost10 = ten["channels"]["A_cost_given_solvable"]["meters"]
solvable5 = five["channels"]["B_solvability"]["meters"]
variants = ("S_KL_over_A", "S_LLR_over_A", "crossing_rate")
largest_solvability_difference = max((solvable5[v]["d_abs_rho_vs_mean_rate"] for v in variants), key=abs)
calibration = five["channel_B_calibration"]
leave_one_out = [calibration["meters"][v]["loo_predicted_unrecoverable_fraction"] for v in ("mean_rate", *variants)]

levelcross_numbers = {
    "_in": "levelcross-vs-meanrate-meter",
    "posterior_increment_first_decile_share": {"at": "delivers", "value": q_first_decile},
    "uniform_decile_share": {"at": "against a uniform", "value": uniform},
    "posterior_increment_first_to_last_third_ratio": {
        "at": "averaged over problems, is",
        "value": q["first_third_over_last_third"],
    },
    "drift_rate_largest_decile_departure_from_uniform": {
        "at": "by at most",
        "value": k_t["max_decile_deviation_from_uniform"],
    },
    "drift_rate_first_to_last_third_ratio": {
        "at": "same averaged ratio is",
        "value": k_t["first_third_over_last_third"],
        "ci": k_t["first_third_ci"],
    },
    "drift_rate_slope_against_chain_position": {
        "at": "chain position is",
        "value": k_t["slope_vs_normalised_position"],
        "ci": k_t["slope_ci"],
    },
    "posterior_increment_saturation_tercile_means": {"at": "falls from", "value": q_terciles},
    "posterior_increment_collapse_factor": {
        "at": "by a factor of",
        "value": saturation["Q_t"]["ratio_low_to_high_saturation"],
    },
    "drift_rate_saturation_tercile_means": {"at": "it runs", "value": k_terciles},
    "cost_correlation_five_step_probe": {
        "at": "shorter probe depths:",
        "signed_cumulative": cost5["S_LLR_over_A"]["rho"],
        "mean_rate": cost5["mean_rate"]["rho"],
    },
    "cost_correlation_ten_step_probe": {
        "at": "five-step probe, and",
        "signed_cumulative": cost10["S_LLR_over_A"]["rho"],
        "mean_rate": cost10["mean_rate"]["rho"],
    },
    "signed_cumulative_paired_intervals_five_and_ten_steps": {
        "at": "in both cases, at",
        "value": [cost5["S_LLR_over_A"]["d_abs_rho_ci"], cost10["S_LLR_over_A"]["d_abs_rho_ci"]],
    },
    "cumulative_information_five_step_probe": {
        "at": "five-step probe",
        "cumulative": cost5["S_KL_over_A"]["rho"],
        "mean_rate": cost5["mean_rate"]["rho"],
        "paired_interval": cost5["S_KL_over_A"]["d_abs_rho_ci"],
    },
    "crossed_within_probe_paired_difference": {
        "at": "worse than the mean rate by",
        "value": cost5["crossing_rate"]["d_abs_rho_vs_mean_rate"],
        "ci": cost5["crossing_rate"]["d_abs_rho_ci"],
    },
    "solvability_mean_rate_five_step_probe": {
        "at": "ranks solvability at",
        "rank_correlation": solvable5["mean_rate"]["rho"],
        "area_under_curve": solvable5["mean_rate"]["auc"],
    },
    "solvability_paired_difference_largest_in_magnitude": {
        "at": "paired difference largest in magnitude is",
        "value": largest_solvability_difference,
    },
    "unrecoverable_share": {
        "at": "unrecoverable share of",
        "leave_one_out_by_meter": leave_one_out,
        "realised": calibration["realised_unrecoverable_fraction"],
    },
}
print(f"probe cells at the main error level: {len(probe)}, values: {len(levelcross_numbers) - 1}")

# %% [markdown]
# ### The same meters on the 350 separated problems
#
# The summary `../results/allocation/levelcross_meter_separated_problems.json` contains the four meters read on the 350
# separated problems, with each committed chain counted in full, at a five-step and a ten-step probe. Each cell is one
# reading and one probe depth: raw scores at an error level of 0.05, or the held-out recalibration at an error level of
# 0.2, with undecided chains counted wrong or counted correct. `S_LLR_over_A` is the signed cumulative statistic with the
# recalibration's intercept and `S_LLR_over_A_nob0` the same statistic without the intercept; `channel_B` gives each
# meter's area under the curve for the problems no withheld chain solves.
#
# Each range printed in the text is written as its smallest and largest stored values. Two ranges are written here,
# each pooled over the three model-and-subject groups under the recalibration, at both probe depths and both label
# treatments. The first is the cost advantage over the mean rate of the crossing rate and of the statistic with its
# intercept. The second is the area of the statistic with its intercept. The pooled range of the statistics free of the
# intercept is written in a later section.

# %%
separated = json.loads((RES / "allocation" / "levelcross_meter_separated_problems.json").read_text())
cells_by_reading = separated["level_crossing_against_mean_rate"]
recalibrated = [v for k, v in cells_by_reading.items() if k.startswith("recalibrated_delta_0.2_")]
assert len(recalibrated) == 4
raw_correct_five = cells_by_reading["raw_delta_0.05_undecided_right|m5"]["channel_B"]
cost_advantages = [cell[s]["d_abs_rho"][0] for cell in recalibrated for s in ("crossing_rate", "S_LLR_over_A")]
with_intercept_areas = [cell["channel_B"]["S_LLR_over_A"]["auc_unrecoverable"] for cell in recalibrated]

levelcross_numbers["separated_problems_recalibrated_cost_advantage_range"] = {
    "at": "cost better than the mean rate",
    "value": [min(cost_advantages), max(cost_advantages)],
}
levelcross_numbers["separated_problems_solvability_undecided_counted_correct_five_step_probe"] = {
    "at": "chains counted correct",
    "signed_cumulative_area": raw_correct_five["S_LLR_over_A"]["auc_solvable_harness_convention"],
    "mean_rate_area": raw_correct_five["mean_rate"]["auc_solvable_harness_convention"],
}
levelcross_numbers["separated_problems_unrecoverable_area_with_intercept_range"] = {
    "at": "signed cumulative statistic",
    "value": [min(with_intercept_areas), max(with_intercept_areas)],
}
print(f"values on the separated problems: 3, values in the group: {len(levelcross_numbers) - 1}")

# %% [markdown]
# ## The probe's rate against cost, and where the budget binds
#
# The probe's rate is ranked against the realized cost of each solvable problem and against solvability, with the probe
# read from one, two or four chains withheld from the cost, or from the chains the cost accrues over (the control). The
# excess of the control over a withheld column is the inflation from the shared prefix, and a correlation over the
# square root of the reliability of the probe is its disattenuated value. The allocation summary of the whole panel
# contains, at each budget per problem, the smallest slack over the resampled subsets (a negative slack marks a binding
# budget), the ledger order's margin over a random order, and its interval resampled over problems. The budget at which
# the panel's constraint releases is the bill of every solvable problem plus the exploration cost, per problem.

# %%
rate = load("rate_to_cost_demerged.json")
sweep = next(c for c in rate.values() if "variants" in c)
same_chain = sweep["variants"]["same_chain"]
disjoint = [sweep["variants"][f"disjoint_k{k}"] for k in (1, 2, 4)]
two = sweep["variants"]["disjoint_k2"]

solvable = [v["rows"]["infosat_solvable"] for v in disjoint]
same_solvable = same_chain["rows"]["infosat_solvable"]
inflation = [sweep["circularity_inflation_abs_rho"][f"infosat_solvable_k{k}"] for k in (1, 2, 4)]
assert all(close(abs(same_solvable["rho"]) - abs(r["rho"]), x) for r, x in zip(solvable, inflation))
assert all(close(r["rho"] / v["sqrt_R"], r["disattenuated_rho"]) for r, v in zip(solvable, disjoint))
assert close(math.sqrt(two["reliability_at_T_exp"]), two["sqrt_R"])

panel = max((c for c in rate.values() if "grid" in c), key=lambda c: c["n_problems"])
grid = sorted(panel["grid"], key=lambda r: r["budget_mult"])
binding = [r for r in grid if r["binding"]]
lower, headline = binding[:-1], binding[-1]
first_free = next(r for r in grid if not r["binding"])
release = (panel["bill_to_fund_all_solvable"] + panel["exploration_cost_total"]) / panel["n_problems"]
assert headline["budget_mult"] < release < first_free["budget_mult"]

rate_numbers = {
    "_in": ["sec:metering-bindingness", "sec:supp-allocator-readings", "ledgeralloc-ttc-allocation", "sec:allocator"],
    "controller_cost_solvable_two_probe_chains": {
        "at": ["three-step probe", "among the solvable problems at"],
        "value": two["rows"]["infosat_solvable"]["rho"],
    },
    "solvability_two_probe_chains": {"at": "rate ranks solvability at", "value": two["rows"]["solvability_channel"]["rho"]},
    "controller_cost_solvable_same_chain": {"at": "controller cost rises to", "value": same_solvable["rho"]},
    "controller_cost_solvable_one_two_four_probe_chains": {
        "at": ["it falls to", "the correlation is"],
        "value": [r["rho"] for r in solvable],
    },
    "shared_prefix_inflation_one_two_four_probe_chains": {"at": "shared prefix is thus", "value": inflation},
    "three_step_probe": {
        "at": "three-step probe has reliability",
        "reliability": two["reliability_at_T_exp"],
        "ceiling": two["sqrt_R"],
    },
    "same_chain_disattenuation": {
        "at": "so the same-chain",
        "correlation": same_solvable["rho"],
        "disattenuated": same_solvable["rho"] / same_chain["sqrt_R"],
    },
    "disattenuated_one_two_four_probe_chains": {
        "at": "estimates disattenuate to",
        "value": [r["disattenuated_rho"] for r in solvable],
    },
    "whole_panel_release": {
        "at": "constraint releases at",
        "bill_to_fund_every_solvable_problem": panel["bill_to_fund_all_solvable"],
        "exploration_steps": panel["exploration_cost_total"],
        "steps_per_problem": release,
    },
    "resampled_subsets": {
        "at": "twelve resampled",
        "count": panel["n_seed_subsets"],
        "share_of_problems": run["resampled_subset_fraction"],
    },
    "worst_subset_release_steps_per_problem": {"at": "the worst subset's,", "value": panel["bindingness_point_BoverN"]},
    "margin_over_random_order_at_headline_budget": {"at": "has shrunk to", "value": headline["ledger_minus_random_bca"]},
    "oracle_solved_fraction_at_first_free_budget": {"at": "difficulty oracle's", "value": first_free["oracle"]},
    "margin_over_random_order_whole_panel_binding_budgets": {
        "at": "of the random order, is",
        "budgets_per_problem": [r["budget_mult"] for r in lower],
        "value": [r["ledger_minus_random_bca"] for r in lower],
    },
    "margin_over_random_order_subset_mean_binding_budgets": {
        "at": "differ by",
        "value": [r["ledger_minus_random"] for r in lower],
    },
    "margin_intervals_binding_budgets": {
        "at": "accelerated intervals of",
        "value": [r["ledger_minus_random_bca_ci"] for r in lower],
    },
    "margin_interval_at_headline_budget": {"at": "the same interval is", "value": headline["ledger_minus_random_bca_ci"]},
}
print(f"budgets: {len(grid)} ({len(binding)} binding), values: {len(rate_numbers) - 1}")

# %% [markdown]
# ### The same checks on the 350 separated problems, each committed chain counted in full
#
# The summary `../results/allocation/metering_and_transfer_full_count.json` gives, for the 350 separated problems with
# each committed chain counted in full as cost, a reading under the held-out recalibration at an error level of 0.2:
# the three-step probe's reliability `R3`, its square root, and the same-chain rank correlation with cost (estimate
# first, then its interval), with undecided chains counted wrong or counted correct. A disattenuated correlation is
# that correlation over the square root of the reliability.

# %%
full_count = json.loads((RES / "allocation" / "metering_and_transfer_full_count.json").read_text())
held_out = full_count["metering_reliability_full_count"]
held_out_wrong = held_out["recalibrated_delta_0.2_undecided_wrong"]
held_out_right = held_out["recalibrated_delta_0.2_undecided_right"]
assert close(held_out_wrong["R3"], held_out_right["R3"])
assert all(close(math.sqrt(c["R3"]), c["sqrtR3"]) for c in (held_out_wrong, held_out_right))
assert all(close(abs(c["same_chain_rho"][0]) / c["sqrtR3"], c["disatt_same"]) for c in (held_out_wrong, held_out_right))

rate_numbers["held_out_three_step_probe_reliability"] = {"at": "$R(3)$ is", "value": held_out_wrong["R3"]}
rate_numbers["held_out_same_chain_full_count"] = {
    "at": ["same-chain correlations", "undecided chains counted wrong", "them counted correct"],
    "correlation_undecided_wrong": held_out_wrong["same_chain_rho"][0],
    "correlation_undecided_right": held_out_right["same_chain_rho"][0],
    "disattenuated_undecided_wrong": held_out_wrong["same_chain_rho"][0] / held_out_wrong["sqrtR3"],
    "disattenuated_undecided_right": held_out_right["same_chain_rho"][0] / held_out_right["sqrtR3"],
}
print(f"values on the separated problems: 2, values in the group: {len(rate_numbers) - 1}")

# %% [markdown]
# ### The ten-step probe under the held-out recalibration
#
# The meter's detailed readings print the ten-step probe's rank correlation with cost under the held-out recalibration
# at an error level of 0.2, each committed chain counted in full, with its interval, from the stored independent
# re-analysis `../results/allocation/reanalysis_independent_port.json`. Each reading gives, for the probe read on two
# chains withheld from the cost, the estimate at ten steps followed by its interval, and the number of solvable problems.
# The estimate is checked against the probe's curve at ten steps.

# %%
port = json.loads((RES / "allocation" / "reanalysis_independent_port.json").read_text())["results"]
held_out_probe = {name: port[name]["metering_reliability"]["k2"] for name in ("R20lo", "R20hi")}
for cell in held_out_probe.values():
    assert close(cell["m10_ci"][0], cell["curve"]["10"])
    assert cell["m10_ci"][1] < 0 < cell["m10_ci"][2]
held_out_probe_numbers = {
    "_in": "sec:supp-meter-readings",
    "ten_step_probe_undecided_counted_wrong": {
        "at": "rank correlation with cost is",
        "value": held_out_probe["R20lo"]["m10_ci"][0],
        "ci": held_out_probe["R20lo"]["m10_ci"][1:],
        "n": held_out_probe["R20lo"]["n_solvable"],
    },
    "ten_step_probe_undecided_counted_correct": {
        "at": "counted correct, it is",
        "value": held_out_probe["R20hi"]["m10_ci"][0],
        "n": held_out_probe["R20hi"]["n_solvable"],
    },
}
print({name: [round(x, 6) for x in cell["m10_ci"]] + [cell["n_solvable"]] for name, cell in held_out_probe.items()})

# %% [markdown]
# ## The pooled areas of the statistics free of the intercept
#
# One more range on the 350 separated problems is printed in the text. It is read under the held-out recalibration at an
# error level of 0.2, with undecided chains counted wrong. Its values are areas under the curve for the problems
# unsolvable on their withheld chains, pooled over the three model-and-subject groups. Two statistics free of the
# recalibration's intercept are read, the mean rate and `S_LLR_over_A_nob0`, each at the five-step and the ten-step
# probe. The smallest and the largest of these four areas are written as one entry.

# %%
wrong_labels = [v for k, v in cells_by_reading.items() if k.startswith("recalibrated_delta_0.2_undecided_wrong|")]
assert len(wrong_labels) == 2
pooled_free_areas = [
    cell["channel_B"][s]["auc_unrecoverable"] for cell in wrong_labels for s in ("mean_rate", "S_LLR_over_A_nob0")
]
print("pooled areas free of the intercept, undecided counted wrong:", [round(x, 6) for x in pooled_free_areas])

levelcross_numbers["separated_problems_unsolvable_area_without_intercept_pooled_range"] = {
    "at": "withheld chains at an area under the curve",
    "value": [min(pooled_free_areas), max(pooled_free_areas)],
}
print(f"values on the separated problems: 1, values in the group: {len(levelcross_numbers) - 1}")

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "probe_reliability_and_attenuation_ceiling": metering_numbers,
    "level_crossing_against_mean_rate": levelcross_numbers,
    "budget_bindingness_and_probe_cost": rate_numbers,
    "ten_step_probe_under_the_held_out_recalibration": held_out_probe_numbers,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")
