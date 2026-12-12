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
# # Numbers: four scorers on the same chains, on raw and on recalibrated step scores
#
# Four process reward models from three families score every step of the same 6,400 chains: two models of one family
# at 1.5B and 7B parameters, a 7B Qwen2.5-Math process reward model and Math-Shepherd. The chains answer 200 GSM8K test
# problems per seed, 16 chains per problem, sampled from a 1.5B generator over two seeds. This notebook computes, at
# full precision, five readings of these chains:
#
# - the Kendall concordance, per problem, between the four scorers' mean stopping times and their prefix rates, with
#   its bootstrap interval over problems, read on the raw step log-odds;
# - for the two models whose step scores sit near zero or one, how far the verdict accuracy of the cumulative stop on
#   their raw step log-odds lies above the majority class at the strictest confidence target, the smaller and the
#   larger of the two models' margins;
# - the best verdict accuracy of the running-minimum rule on Math-Shepherd's raw step scores. The running minimum calls
#   a chain wrong at the first step whose score falls to its threshold or below, and right if no step does, so it waits
#   for a confident negative;
# - for the figure of the four scorers on the recalibrated walk: the stated confidence of the stop at the strictest
#   target, and the smallest and largest share, over the four scorers, of the chains with a decided label that end
#   before their evidence reaches the boundary;
# - for the same two models at the strictest confidence target: the mean stopping step of the cumulative stop on their
#   raw step log-odds over all chains, and how far its verdict accuracy lies above the majority class. The main text's
#   section on calibration, its detailed readings in the supplement and the summary of the real-chain findings print
#   both values.
#
# It reads `../results/shared_chains/scorer_families_analysis.json`, the stored summary of the four-scorer run, and
# checks the concordance against the reading of the same run kept in `../results/reanalysis/scorer_families_analysis.json`
# (`old`). The readings on raw scores are the current ones (`new`) of `../results/reanalysis/calibrate_then_stop.json`
# and `../results/reanalysis/stop_rules_four_scorers.json`, in which a verdict is scored on the chains whose label the
# answer checker could decide. The readings on the recalibrated walk, fitted on folds of problems, are the current ones
# of `../results/problem_folds/scorer_families_analysis.json`, which notebook `0_problem_fold_reading` writes.
#
# Most values are stored values. The rest is arithmetic on stored values: a stored accuracy less the majority class,
# the stated confidence $1 - \delta$ at the stored target, and one less the share of the decided chains a stop ends
# on. Each value is written with the label of the part of the paper that reports its analysis (`_in`). A value the
# paper prints also has the words just before the number (`at`), so that it is compared only with the number printed
# there. Where the words before a number already anchor another notebook's values, the same words are listed beside
# the name of the quantity. The output is `../results/numbers_scorer_families_chains.json`. It runs on a CPU in a few
# seconds.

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

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_scorer_families_chains.json"


def close(a: float, b: float, rel: float = 1e-12) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


four_scorer_run = json.loads((RES / "shared_chains" / "scorer_families_analysis.json").read_text())
four_scorer_readings = json.loads((RES / "reanalysis" / "scorer_families_analysis.json").read_text())
four_scorer_by_problem = json.loads((RES / "problem_folds" / "scorer_families_analysis.json").read_text())
stop_rules_readings = json.loads((RES / "reanalysis" / "stop_rules_four_scorers.json").read_text())
raw_and_recalibrated = json.loads((RES / "reanalysis" / "calibrate_then_stop.json").read_text())["new"]
four_scorer_reread, four_scorer_current = four_scorer_readings["old"], four_scorer_by_problem["new"]
stop_rules = stop_rules_readings["new"]

SCORERS = ("prm_a", "prm_b", "qwen_prm", "shepherd")
SATURATED = ("qwen_prm", "shepherd")  # the two models whose step scores sit near zero or one
assert tuple(four_scorer_run["scorers"]) == SCORERS
TARGETS = sorted((key for key in four_scorer_current if key.replace(".", "", 1).isdigit()), key=float, reverse=True)
STRICTEST = TARGETS[-1]
print(f"chains: {four_scorer_run['n_chains']}, scorers: {len(SCORERS)}, confidence targets: {[float(t) for t in TARGETS]}")

# %% [markdown]
# ## The ordering of stopping times by the prefix rate
#
# For each problem the stored run splits the problem's chains by alternation into two halves. On one half it reads,
# for each scorer, the stopping step predicted from the prefix rate: the stop boundary plus an overshoot term, divided
# by the absolute mean step log-odds over the first four steps and capped at the chain's length, averaged over the
# chains. On the other half it reads each scorer's mean stopping step, the first step at which the running sum of the
# raw step log-odds reaches the boundary in either direction (a chain that never does counts at its length). The
# concordance of a problem counts, over the six pairs of scorers, the pairs in which the scorer with the shorter
# predicted step (the higher prefix rate) also stops earlier, less the pairs in which it stops later, divided by six.
# The stored value is its mean over the 400 problems of both seeds, with a bias-corrected and accelerated (BCa)
# bootstrap interval over problems.

# %%
pooled = four_scorer_run["pooled_four_tau4"]
assert pooled["tau"] == 4 and pooled["n_problems"] == 400
kendall = pooled["kendall_rate_vs_T"]
reread = four_scorer_reread["pooled_four_tau4"]["kendall_rate_vs_T"]
assert all(close(kendall[k], reread[k]) for k in ("estimate", "lo", "hi"))

rate_section_numbers = {
    "_in": "sec:exp-rate",
    "kendall_concordance_of_stopping_time_with_prefix_rate_on_raw_scores": {
        "at": ["kendall concordance", "kendall concordance of"],
        "value": kendall["estimate"],
        "ci": [kendall["lo"], kendall["hi"]],
    },
}
print(f"problems: {pooled['n_problems']}, concordance {kendall['estimate']!r} [{kendall['lo']!r}, {kendall['hi']!r}]")

# %% [markdown]
# ## The over-confident scorers on their raw scores
#
# On the raw step log-odds the cumulative stop is applied at each confidence target. Its verdict accuracy counts the
# chains with a decided label; a chain that ends before its evidence reaches the boundary takes the sign of its final
# evidence as its verdict. The majority class is the accuracy of the better of the two constant verdicts on the same
# decided chains. The notebook prints the margin of each model at each target. The section on the four scorers, and
# the appendix on related work, print the two models' margins at the strictest target as the ends of a range, so the
# notebook writes the smaller and the larger of the two margins at that target.
#
# The stored comparison of stop rules sweeps the running minimum's threshold on the raw step scores and keeps, for each
# scorer, the highest verdict accuracy along the sweep (the peak). The peak does not depend on the confidence target of
# the cumulative stop, so the notebook checks that the stored value agrees across targets. The paper's comparison of
# stop rules prints this peak for Math-Shepherd, and its section on the four scorers cites it there.

# %%
share_correct = stop_rules_readings["majority_class_v3"]["base_rate"]
majority = max(share_correct["decided"], 1.0 - share_correct["decided"])
above_majority = {}
for s in SATURATED:
    for target in TARGETS:
        raw = raw_and_recalibrated[s][f"raw_r2_{target}"]
        assert close(raw["delta"], float(target)) and raw["acc_all"]["n_decided"] == share_correct["n_decided"]
        above_majority[(s, target)] = raw["acc_all"]["decided"] - majority
        print(f"{s} at {target}: mean step {raw['mean_T']:.4f}, above the majority class {above_majority[(s, target)]:.6f}")

peak_by_target = {target: record["min_max_accuracy"] for target, record in stop_rules["shepherd"].items()}
peak = peak_by_target[TARGETS[0]]
assert sorted(peak_by_target, key=float, reverse=True) == TARGETS
assert all(close(value, peak) for value in peak_by_target.values())
margin = {s: above_majority[(s, STRICTEST)] for s in SATURATED}

family_numbers = {
    "_in": ["scorer-families-same-chains", "app:related-work"],
    "raw_stop_accuracy_above_majority_class_at_the_strictest_target": {
        "at": "two steps",
        "smallest": min(margin.values()),
        "largest": max(margin.values()),
    },
    "running_minimum_peak_accuracy_on_math_shepherd_raw_scores": {
        "at": ["rejection rule", "confident negative"],
        "value": peak,
    },
}
print(f"majority class {majority!r}; at target {STRICTEST}: {margin!r}; running-minimum peak on Math-Shepherd {peak!r}")

# %% [markdown]
# ## The figure of the four scorers on the recalibrated walk
#
# The figure's last panel draws each scorer's stop at the strictest confidence target $\delta$, with the stated
# confidence $1 - \delta$ as a reference line: the panel plots verdict accuracy on the chains that cross a boundary, and
# a verdict read from the posterior on the chain's history is stated to be wrong with probability at most $\delta$ at
# either boundary. For each scorer the stored summary gives the number of chains with a decided label and the number of
# those the stop ends on; one less their ratio is the share of the decided chains that end before their evidence
# reaches the boundary.

# %%
delta = float(STRICTEST)
stated_confidence = 1.0 - delta
ended_before_crossing = {}
for s in SCORERS:
    record = four_scorer_current[STRICTEST]["scorers"][s]
    ended_before_crossing[s] = 1.0 - record["acc_stopped"]["n_decided"] / record["acc_all"]["n_decided"]

figure_numbers = {
    "_in": "fig:scorer-families",
    "stated_confidence_at_the_strictest_target": {
        "at": ["stated confidence", "stated confidence $1 - \\delta ="],
        "value": stated_confidence,
    },
    "share_of_decided_chains_ending_before_the_boundary": {
        "at": "scorer's decided chains",
        "smallest": min(ended_before_crossing.values()),
        "largest": max(ended_before_crossing.values()),
    },
}
print(f"stated confidence {stated_confidence!r};", {s: round(v, 6) for s, v in ended_before_crossing.items()})

# %% [markdown]
# ## The over-confident scorers at the strictest target, in the main text and in the summary of the findings
#
# The main text's section on calibration, its detailed readings in the supplement and the summary of the real-chain
# findings print, for the two models whose step scores sit near zero or one, two readings of the cumulative stop on
# their raw step log-odds at the strictest confidence target. The first is the stored mean stopping step over all 6,400
# chains, in which a chain that ends before its evidence reaches the boundary counts at its length. The second is the
# margin of the section above at that target: the verdict accuracy over the decided chains, where such a chain takes
# the sign of its final evidence as its verdict, less the majority class.
#
# All three print the target before the mean stopping steps. The main text and the detailed readings name the quantity
# of the margins, verdict accuracy, just before them. The summary prints the margins right after the mean stopping
# steps, so the words before them are the unit of those steps.

# %%
strictest = {s: raw_and_recalibrated[s][f"raw_r2_{STRICTEST}"] for s in SATURATED}
target_read = {record["delta"] for record in strictest.values()}
assert len(target_read) == 1 and close(target_read.pop(), delta)
mean_step = {s: record["mean_T"] for s, record in strictest.items()}


def strictest_target_readings(step_words: str, margin_words: str) -> dict:
    return {
        "raw_mean_stopping_step_at_the_strictest_target": {
            "at": step_words,
            "qwen": mean_step["qwen_prm"],
            "math_shepherd": mean_step["shepherd"],
        },
        "raw_stop_accuracy_above_majority_class_at_the_strictest_target": {
            "at": margin_words,
            "qwen": margin["qwen_prm"],
            "math_shepherd": margin["shepherd"],
        },
    }


calibration_section_numbers = {
    "_in": ["sec:exp-calibration", "sec:supp-calibration-readings"],
    **strictest_target_readings("their chains", "verdict accuracy"),
}
findings_summary_numbers = {
    "_in": "sec:eval-real-summary",
    **strictest_target_readings("two further families", "steps on average"),
}
print(f"target {strictest['qwen_prm']['delta']!r}: mean stopping step {mean_step!r}; above the majority class {margin!r}")

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "rate_that_sets_the_stop": rate_section_numbers,
    "four_scorer_families_on_the_same_chains": family_numbers,
    "figure_of_the_four_scorers": figure_numbers,
    "calibration_hypothesis_in_the_main_text": calibration_section_numbers,
    "summary_of_the_real_chain_findings": findings_summary_numbers,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}, values: {sum(len(group) - 1 for group in numbers.values())}")
