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
# # Numbers: two scorers of one family on the same chains
#
# Two process reward models of one family, at 1.5B and 7B parameters, score every step of the same 6,400 chains: 200
# GSM8K test problems with 16 chains each, sampled once per seed from a 1.5B generator over two seeds. Only the scorer
# changes between the two readings. This notebook computes, at full precision, numbers about that comparison.
#
# It reads two stored summaries. `../results/shared_chains/two_scorer_analysis.json` stores the paired analysis pooled
# over both seeds: per scorer the stopping steps, the censored share, the rates, the evidence per step, the
# late-to-early evidence ratio and the verdict accuracy, and the transport tests with their exact-identity yardstick.
# `../results/shared_chains/two_scorer_profile.json` stores the evidence per step by depth for each scorer and the
# transport tests with the rate read on a prefix of tau steps, at tau = 2, 3, 4, 5 and 8 and at the chain average,
# with the exact-identity yardstick read the same way at tau = 3, 4 and 5 and at the chain average.
#
# Most values are stored values. The rest is arithmetic on stored values: the share by which the larger scorer's chains
# stop later (the stored mean per-problem ratio of stopping steps, less one), and the excess of the larger scorer's
# chain length over the exact identity (the exponential of the residual minus its yardstick, less one). It also gives
# the level of the smaller scorer's flat profile (the median of its twelve per-depth means).
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`) and the words just
# before the number (`at`), so that it is compared only with the number printed there. Where the words before a number
# already anchor another notebook's values, the same words are listed beside the name of the quantity. The output is
# `../results/numbers_two_prm_transport.json`. It runs on a CPU in a few seconds.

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
import statistics  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
SHARED = RES / "shared_chains"
OUT = RES / "numbers_two_prm_transport.json"


def close(a: float, b: float, rel: float = 1e-12) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


analysis = json.loads((SHARED / "two_scorer_analysis.json").read_text())
profile = json.loads((SHARED / "two_scorer_profile.json").read_text())

pooled = analysis["real"]
small, large = "prm_a", "prm_b"
CHAIN_AVERAGE, FOUR_STEPS = "1000000", "4"
average_test = profile["chain_average_test"]
prefix_test = profile["early_rate_tests"][FOUR_STEPS]
average_yardstick = profile["matched_control_early_rate"][CHAIN_AVERAGE]
prefix_yardstick = profile["matched_control_early_rate"][FOUR_STEPS]
print(f"chains: {pooled['n_chains_paired']}, problems: {pooled['n_problems_paired']}, stop level: {pooled['delta']}")

# %% [markdown]
# ## Stopping, rates and evidence per scorer
#
# For each scorer the stored summary gives, pooled over both seeds, the mean stopping step over all chains (a censored
# chain counted at its length) and the share of chains censored. It also gives the chain-average rate and the rate over
# the stopped prefix in nats per step, the mean evidence per step, and the late-to-early evidence ratio.
#
# A scorer's verdict accuracy is the share of the chains it stops whose verdict agrees with the chain's label. The
# verdict accuracies here are read on the labels stored with the run.

# %%
def per_scorer(key: str) -> dict:
    return {"smaller_scorer": pooled[f"{small}_{key}"], "larger_scorer": pooled[f"{large}_{key}"]}


scorers = {
    "smaller_scorer_stopping": {
        "at": "a mean of",
        "mean_stopping_step": pooled[f"{small}_mean_T"],
        "censored_share": pooled[f"{small}_censored_frac"],
    },
    "larger_scorer_stopping": {
        "at": "$7$B scorer",
        "mean_stopping_step": pooled[f"{large}_mean_T"],
        "censored_share": pooled[f"{large}_censored_frac"],
    },
    "chain_average_rate": {"at": ["chain-average rate", "chain-average rates are"], **per_scorer("mean_K_full")},
    "evidence_per_step": {"at": "evidence per step", **per_scorer("mean_abs_xi")},
    "stopped_prefix_rate": {"at": ["stopped prefix", "the rates are"], **per_scorer("mean_K_stop")},
    "late_to_early_evidence_ratio": {"at": "late-to-early evidence ratio", **per_scorer("late_over_early_abs")},
    "verdict_accuracy_on_stopped_chains_with_stored_labels": {
        "at": "verdict accuracies",
        **per_scorer("verdict_accuracy_uncensored"),
    },
}
for name, block in scorers.items():
    print(name, {k: round(v, 6) for k, v in block.items() if k != "at"})

# %% [markdown]
# ## Transport across the two scorers at the chain-average rate
#
# The larger scorer's chains stop later: the stored mean over problems of the ratio of the two scorers' mean stopping
# steps, less one, is the share by which they stop later.
#
# The three counts of the identity at the chain-average rate are read with one estimator, on disjoint chains (the rate
# from the even-indexed chains of a problem, the stopping time from the odd-indexed ones). They are the paired transport
# slope across problems, the share of problems on which the scorer with the faster evidence also stops faster (the
# ordering agreement), and the residual effect of the larger scorer on log stopping time. Each has its bias-corrected
# and accelerated (BCa) 95 percent interval over problems. Each is judged against the mean of the same estimator over
# the exact-identity worlds, in which every chain has independent Gaussian increments matched chain by chain to its
# observed increment mean, spread and length. The notebook checks that the three counts equal the paired analysis's
# values of the same estimator.
#
# The excess of the larger scorer's chain length over an exact identity with its own increments is
# $\exp(\text{residual} - \text{yardstick}) - 1$.

# %%
assert close(average_test["paired_slope"]["estimate"], pooled["paired_slope_renewal"])
assert close(average_test["order_agreement"]["estimate"], pooled["order_agreement_renewal"])
assert close(average_test["prm_indicator"]["estimate"], pooled["pooled_chainrenewal_prm_indicator"])
assert average_test["n_problems"] == pooled["n_problems_disjoint"]


def estimate_and_interval(test: dict, key: str) -> dict:
    return {"value": test[key]["estimate"], "interval": [test[key]["lo"], test[key]["hi"]]}


stops_later_share = pooled["mean_T_ratio_b_over_a"] - 1.0
excess = math.exp(average_test["prm_indicator"]["estimate"] - average_yardstick["prm_indicator"]["mean"]) - 1.0

transport = {
    "transport_slope_at_chain_average_rate": {
        "at": ["transport slope", "transport slope is"],
        **estimate_and_interval(average_test, "paired_slope"),
    },
    "yardsticks_at_chain_average_rate": {
        "at": "yardstick's",
        "transport_slope": average_yardstick["paired_slope"]["mean"],
        "residual_larger_scorer": average_yardstick["prm_indicator"]["mean"],
    },
    "ordering_agreement_at_chain_average_rate": {
        "at": ["faster-stopping one", "faster-stopping one is"],
        **estimate_and_interval(average_test, "order_agreement"),
        "yardstick": average_yardstick["order_agreement"]["mean"],
    },
    "residual_larger_scorer_at_chain_average_rate": {
        "at": ["residual effect of the larger scorer", "the larger scorer is"],
        **estimate_and_interval(average_test, "prm_indicator"),
    },
    "excess_chain_length_over_exact_identity": {"at": "yardstick's", "value": excess},
}
print(f"stops later by {stops_later_share:.6f} (mean per-problem ratio {pooled['mean_T_ratio_b_over_a']:.6f})")
for name, block in transport.items():
    print(name, {k: v for k, v in block.items() if k != "at"})

# %% [markdown]
# ## The evidence per step by depth
#
# The stored profile gives, for each scorer, the mean evidence per step at each depth from 1 to 12 over the chains alive
# there, averaged within problems and then over problems. The smaller scorer's profile is flat; its level is the median
# of its twelve per-depth means (their mean is printed beside the median). The larger scorer's evidence per step is read
# at the second and at the twelfth step.

# %%
depths = profile["profile"]["t"]
small_profile = profile["profile"][small]["inc_abs_mean"]
large_profile = profile["profile"][large]["inc_abs_mean"]
assert depths == list(range(1, 13)) and len(small_profile) == len(large_profile) == 12

depth_profile = {
    "smaller_scorer_evidence_per_step_across_depths": {
        "at": "chain depth",
        "median_over_depths_one_to_twelve": statistics.median(small_profile),
    },
    "larger_scorer_evidence_per_step_by_depth": {
        "at": ["larger scorer's", "larger scorer's rises from"],
        "second_step": large_profile[depths.index(2)],
        "twelfth_step": large_profile[depths.index(12)],
    },
}
print("smaller scorer, per depth:", [round(v, 4) for v in small_profile])
print(f"median {statistics.median(small_profile):.6f}, mean {statistics.fmean(small_profile):.6f}")
print("larger scorer, per depth:", [round(v, 4) for v in large_profile])

# %% [markdown]
# ## The rate read on a prefix of four steps
#
# The same three counts with the rate read on the first four steps of each even-indexed chain, each against the
# exact-identity yardstick read the same way.

# %%
prefix = {
    "transport_slope_on_four_step_prefix": {
        "at": ["transport slope", "transport slope is"],
        **estimate_and_interval(prefix_test, "paired_slope"),
    },
    "transport_slope_yardstick_on_four_step_prefix": {
        "at": "yardstick of",
        "value": prefix_yardstick["paired_slope"]["mean"],
    },
    "ordering_agreement_on_four_step_prefix": {
        "at": "ordering agreement",
        **estimate_and_interval(prefix_test, "order_agreement"),
        "yardstick": prefix_yardstick["order_agreement"]["mean"],
    },
    "residual_larger_scorer_on_four_step_prefix": {
        "at": "residual scorer effect",
        **estimate_and_interval(prefix_test, "prm_indicator"),
        "yardstick": prefix_yardstick["prm_indicator"]["mean"],
    },
}
for name, block in prefix.items():
    print(name, {k: v for k, v in block.items() if k != "at"})

# %% [markdown]
# ## Opposite verdicts
#
# Of the chains both scorers stop, the share on which they stop on opposite sides of the boundary.

# %%
opposite = {
    "opposite_verdicts_where_both_stop": {
        "at": "opposite sides of the boundary",
        "value": pooled["verdict_disagreement_frac_both_uncensored"],
    }
}
print(f"opposite verdicts: {pooled['verdict_disagreement_frac_both_uncensored']:.6f}")

# %% [markdown]
# ## The same reading where the main text states it
#
# The main text states the chain-average rates, the share by which the larger scorer's chains stop later, the residual
# effect at the chain-average rate against its yardstick, and the residual on the four-step prefix.

# %%
main_text = {
    "_in": "sec:exp-rate",
    "chain_average_rate": {
        "at": ["chain-average rate", "chain-average rate is higher,"],
        "larger_scorer": pooled[f"{large}_mean_K_full"],
        "smaller_scorer": pooled[f"{small}_mean_K_full"],
    },
    "residual_larger_scorer_at_chain_average_rate": {
        "at": ["residual effect of the larger scorer", "on log chain length is"],
        **estimate_and_interval(average_test, "prm_indicator"),
        "yardstick": average_yardstick["prm_indicator"]["mean"],
    },
    "residual_larger_scorer_on_four_step_prefix": {
        "at": ["prefix of four steps", "residual to"],
        **estimate_and_interval(prefix_test, "prm_indicator"),
    },
}

# %% [markdown]
# ## Write the numbers

# %%
numbers = {
    "two_scorers_of_one_family": {
        "_in": "two-prm-paired-sufficiency",
        **scorers,
        **transport,
        **depth_profile,
        **prefix,
        **opposite,
    },
    "larger_scorer_stops_later": {
        "_in": ["two-prm-paired-sufficiency", "sec:exp-rate"],
        "share_above_one_of_mean_per_problem_ratio": stops_later_share,
    },
    "rate_that_sets_the_stop": main_text,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"wrote {OUT.relative_to(ROOT)}")

# %% [markdown]
# ## The interval printed beside the transport slope at the chain-average rate
#
# The sentence that prints the transport slope at the chain-average rate judges it against that estimator's own
# exact-identity yardstick, so the interval printed beside it is the BCa interval of the same estimator: the paired slope
# of the chain-average test in the stored profile. The paired analysis also stores a slope adjusted for the overshoot of
# the boundary, on the same chains, with its own interval and its own yardstick. That interval is printed below for
# contrast and is not written to the numbers, so the printed interval is compared only with the interval of the
# estimator the sentence reads. The anchor is the interval's whole name, which ends after the printed confidence level,
# so the level keeps the binding it has from the reported settings.

# %%
slope_interval =profile["chain_average_test"]["paired_slope"]
adjusted = pooled["bca"]["paired_slope_disjoint_adj"]
adjusted_yardstick = analysis["matched_control"]["paired_slope_disjoint_adj"]["mean"]
assert slope_interval["lo"] <= slope_interval["estimate"] <= slope_interval["hi"]
assert close(slope_interval["estimate"], average_test["paired_slope"]["estimate"])
assert (adjusted["lo"], adjusted["hi"]) != (slope_interval["lo"], slope_interval["hi"])
print(
    f"transport slope at the chain-average rate {slope_interval['estimate']:.6f}, "
    f"BCa interval [{slope_interval['lo']:.6f}, {slope_interval['hi']:.6f}], "
    f"yardstick {average_yardstick['paired_slope']['mean']:.6f}"
)
print(
    f"overshoot-adjusted slope {adjusted['estimate']:.6f}, "
    f"BCa interval [{adjusted['lo']:.6f}, {adjusted['hi']:.6f}], yardstick {adjusted_yardstick:.6f}"
)

transport_slope_interval = {
    "_in": "two-prm-paired-sufficiency",
    "transport_slope_interval_at_chain_average_rate": {
        "at": "BCa $95\\%$ interval",
        "lower": slope_interval["lo"],
        "upper": slope_interval["hi"],
    },
}

# %% [markdown]
# ## The yardstick on synthetic worlds where the identity holds
#
# This section reads a third stored file, `../results/two_prm/yardstick_on_synthetic_identity_worlds.json`, the output
# of an independent check run on a cloud machine, not of the paired analysis. The check built synthetic worlds in which
# the identity holds by construction, at the real design: each world draws independent Gaussian increments from the real
# chains' moments, at the real chains' lengths, so the estimators read on the world itself give the values an exact
# identity gives at these lengths. A world's yardstick is the mean of the same estimator over matched worlds built from
# that world's increments, the way the yardstick of the real chains is built, with each chain's increment mean shrunk
# toward the mean of the problem's chains that drift the same way (the stored `shrink` block). For each estimator the
# file stores the mean over worlds of the yardstick minus the world's own reading, and its standard error. The means are
# taken over 300 worlds with 4 matched worlds each for the transport slope at the chain-average rate and on the
# four-step prefix, and over 24 worlds with 2 matched worlds each for the slope adjusted for the overshoot. The file
# also stores the check's estimator read on the real chains, which the notebook compares with the stored profile, so that
# the check's estimator is the one that produced the printed slopes.
#
# For each of the three slopes the paragraph reads, the 95% upper bound of the gap between the yardstick and the world's
# own slope is the end of the gap's 95% interval farther from zero: the absolute mean gap plus z standard errors, with z
# the 97.5% quantile of the standard normal. The largest of the three bounds is printed as its ceiling at two decimals,
# the smallest two-decimal number at or above the bound. The gaps with each chain's own increment mean (the stored `raw`
# block) are printed for contrast; they are not the yardstick the paper reads.

# %%
validation = json.loads((RES / "two_prm" / "yardstick_on_synthetic_identity_worlds.json").read_text())
design = validation["design"]
assert design["n_chains"] == pooled["n_chains_paired"] and design["n_problems"] == pooled["n_problems_paired"]
for horizon, test in ((CHAIN_AVERAGE, average_test), (FOUR_STEPS, prefix_test)):
    on_real_chains = validation["pc_real"][horizon]["paired_slope"]
    assert close(on_real_chains["stored"], test["paired_slope"]["estimate"]), horizon
    assert abs(on_real_chains["mine"] - on_real_chains["stored"]) < 1e-12, horizon

identity_worlds = validation["partB"]["summary"]
gap_records = {
    "transport_slope_at_chain_average_rate": identity_worlds[CHAIN_AVERAGE]["paired_slope"]["shrink"],
    "transport_slope_on_four_step_prefix": identity_worlds[FOUR_STEPS]["paired_slope"]["shrink"],
    "overshoot_adjusted_slope": validation["partB_adj"]["summary"]["paired_slope_disjoint_adj"],
}
z = statistics.NormalDist().inv_cdf(0.975)
upper_bounds = {name: abs(gap["diff_mean"]) + z * gap["diff_se"] for name, gap in gap_records.items()}
largest_bound = max(upper_bounds.values())
largest_bound_two_decimals = math.ceil(100 * largest_bound) / 100
assert largest_bound <= largest_bound_two_decimals < largest_bound + 0.01
for name, gap in gap_records.items():
    print(
        f"{name}: yardstick minus own slope {gap['diff_mean']:+.6f} (standard error {gap['diff_se']:.6f}), "
        f"95% upper bound of the gap {upper_bounds[name]:.6f}"
    )
print(f"largest bound {largest_bound:.6f}, its ceiling at two decimals {largest_bound_two_decimals:.2f}")
for horizon, name in ((CHAIN_AVERAGE, "chain-average rate"), (FOUR_STEPS, "four-step prefix")):
    raw_gap = identity_worlds[horizon]["paired_slope"]["raw"]
    print(
        f"for contrast, each chain's own mean, {name}: {raw_gap['diff_mean']:+.6f} "
        f"(standard error {raw_gap['diff_se']:.6f})"
    )

yardstick_validation = {
    "_in": "two-prm-paired-sufficiency",
    "largest_gap_between_yardstick_and_own_slope": {
        "at": ["own slope", "world's own slope"],
        "upper_bound": largest_bound,
        "upper_bound_two_decimals": largest_bound_two_decimals,
    },
}

# %% [markdown]
# ## Writing the numbers, with the interval and the synthetic check

# %%
numbers["transport_slope_interval_at_chain_average_rate"] = transport_slope_interval
numbers["yardstick_on_synthetic_identity_worlds"] = yardstick_validation
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"wrote {OUT.relative_to(ROOT)}")
