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
# # Numbers: two scorers on the same chains, and four scorers of three families
#
# This notebook computes, at full precision, numbers about two readings of the same scored reasoning chains. The first
# is two process reward models of one family (1.5B and 7B parameters) scoring the same 6,400 chains of a 1.5B generator.
# The second is the same chains scored by two further reward-model families.
#
# It reads the reading stored under `new` in two summaries, in which a verdict is scored on the chains whose label
# the answer checker could decide and the stop is read on a walk recalibrated on held-out folds. On the 6,400 shared
# chains the folds are folds of problems, so that every chain of a problem is in one fold: the summaries
# `../results/problem_folds/two_scorer_analysis.json` and `../results/problem_folds/scorer_families_analysis.json` that
# notebook `0_problem_fold_reading` writes. It also reads the sampling settings of the generation run from the stored
# chains `../results/shared_chains/two_scorer_chains.jsonl.gz`.
#
# Most values are stored values. The rest is arithmetic on stored values: the distance of a yardstick from the nearer
# end of an interval, and the smallest and largest distance of an observed effect from its yardstick over the pairs
# whose interval excludes the yardstick. Last is the share of the decided chains a stop leaves censored (one minus the
# stopped decided chains over all decided chains).
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`) and the words just
# before the number (`at`), so that it is compared only with the number printed there. The output is
# `../results/numbers_scorer_families.json`. It runs on a CPU in a few seconds.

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
import gzip  # noqa: E402
import json  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_scorer_families.json"

def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))

def current_reading(name: str, folder: str = "problem_folds") -> dict:
    return json.loads((RES / folder / name).read_text())["new"]

def error_levels(reading: dict) -> list[str]:
    keys = []
    for key in reading:
        try:
            float(key)
        except ValueError:
            continue
        keys.append(key)
    return sorted(keys, key=float, reverse=True)

two = current_reading("two_scorer_analysis.json")
families = current_reading("scorer_families_analysis.json")

LEVELS = error_levels(two)
assert LEVELS == error_levels(families)
FIRST, LAST = LEVELS[0], LEVELS[-1]
FOUR_STEPS = "4"
print("error levels:", [float(k) for k in LEVELS])

# %% [markdown]
# ## Settings of the generation run
#
# The chains were sampled once per seed; each stored row has the settings of its run. The sampling temperature and the
# nucleus (top-p) threshold are read from those rows, and every row must agree.

# %%
with gzip.open(RES / "shared_chains" / "two_scorer_chains.jsonl.gz", "rt") as handle:
    run_settings = [json.loads(line)["config"] for line in handle if line.strip()]
temperature = {row["temperature"] for row in run_settings}
top_p = {row["top_p"] for row in run_settings}
assert len(temperature) == 1 and len(top_p) == 1
temperature, top_p = temperature.pop(), top_p.pop()
print(f"rows: {len(run_settings)}, temperature {temperature}, top-p {top_p}")

# %% [markdown]
# ## Two scorers of one family on the same chains
#
# For each scorer and error level the stored summary gives the mean stopping step over all 6,400 chains (a censored
# chain counted at its length), the share of chains censored, and the rate over the full chain. It also gives the
# larger scorer's evidence per step by depth. The rate tests read the identity's transport across the two scorers on a
# prefix of four steps, each against an exact-identity yardstick: the paired slope, and the residual effect of the
# larger scorer on log stopping time with its bias-corrected and accelerated (BCa) interval.
#
# The chain-average rate does not depend on the error level; the notebook checks that the stored values agree across
# levels.

# %%
small, large = "prm_a", "prm_b"
for s in (small, large):
    assert all(close(two[k][s]["mean_K_full"], two[FIRST][s]["mean_K_full"]) for k in LEVELS)


def scorer_pair(level: str, key: str) -> dict:
    return {"skywork_1_5b": two[level][small][key], "skywork_7b": two[level][large][key]}


def rate_test(level: str, tau: str) -> tuple[dict, dict, dict]:
    test = two[level]["rate_tests"][tau]
    return test["points"], test["bca"], two[level]["yardstick"][tau]


prefix = {k: rate_test(k, FOUR_STEPS) for k in LEVELS}
larger_profile = two["profile"][large]["mean"]

two_scorer_numbers = {
    "_in": ["two-prm-paired-sufficiency", "scorer-families-same-chains"],
    # The levels have no anchor, so each is compared with every number printed in its part. They are kept to the
    # section of the two scorers, which prints none of them.
    "error_levels": {"_in": "two-prm-paired-sufficiency", "value": [float(k) for k in LEVELS]},
    "sampling_settings": {"at": ["temperature", "top-$p$"], "temperature": temperature, "top_p": top_p},
    "mean_stopping_step_at_first_level": {"at": "stops at a mean of", **scorer_pair(FIRST, "mean_T")},
    "censored_share_at_last_level": {"at": "censored shares are", **scorer_pair(LAST, "censored_frac")},
    "chain_average_rate": {"at": "chain-average rates are", **scorer_pair(FIRST, "mean_K_full")},
    "larger_scorer_evidence_by_depth": {
        "at": "larger scorer's rises from",
        "second_step": larger_profile[1],
        "twelfth_step": larger_profile[11],
    },
    "transport_slope_four_step_prefix_at_first_level": {
        "at": "transport slope is",
        "value": prefix[FIRST][0]["paired_slope"],
        "yardstick": prefix[FIRST][2]["paired_slope"]["mean"],
    },
    "residual_larger_scorer_four_step_prefix_at_first_level": {
        "at": "residual scorer effect is",
        "value": prefix[FIRST][0]["prm_indicator"],
        "ci": prefix[FIRST][1]["prm_indicator"]["ci95"],
        "yardstick": prefix[FIRST][2]["prm_indicator"]["mean"],
    },
}
for k in LEVELS:
    print(
        f"delta {float(k)}: mean steps {two[k][small]['mean_T']:.4f} / {two[k][large]['mean_T']:.4f}, "
        f"four-step residual {prefix[k][0]['prm_indicator']:+.6f} against {prefix[k][2]['prm_indicator']['mean']:+.6f}"
    )
print(f"values: {len(two_scorer_numbers) - 1}")

# %% [markdown]
# ## Four scorers of three families on the same chains
#
# Two further reward models score the same chains, a 7B Qwen2.5-Math model (`qwen_prm`) and Math-Shepherd (`shepherd`).
# Per error level the stored summary gives each model's mean stopping step and its accuracy over the decided chains it
# stops (with the counts). It also gives the paired transport of each of the six pairs on a four-step prefix rate with
# BCa intervals against its exact-identity yardstick, and the Kendall concordance of the four models' mean stopping
# times with their prefix rates. It also gives each model's evidence per step by depth with the ratio of the tenth step
# to the second (the ramp) and its BCa interval.
#
# The notebook checks that the first family's records equal those of the two-scorer summary. The share of the decided
# chains a stop leaves censored is one minus the decided chains it stops over all decided chains. A yardstick outside an
# interval is reported by its distance from the nearer end, and the pairs with a new family that the yardstick misses
# by the smallest and the largest distance of the observed effect from the yardstick.

# %%
new_models = ("qwen_prm", "shepherd")
names = {"prm_a": "skywork_1_5b", "prm_b": "skywork_7b", "qwen_prm": "qwen", "shepherd": "math_shepherd"}
first_pair = families[FIRST]["pairs"][f"{small}|{large}"]
assert all(close(a, b) for a, b in zip(first_pair["mean_K_full"], (two[FIRST][small]["mean_K_full"], two[FIRST][large]["mean_K_full"]), strict=True))
assert close(first_pair["tau4_points"]["prm_indicator"], prefix[FIRST][0]["prm_indicator"])
for k in LEVELS:
    for s in (small, large):
        assert close(families[k]["scorers"][s]["mean_T"], two[k][s]["mean_T"])
        assert close(families[k]["scorers"][s]["acc_stopped"]["est"], two[k][s]["verdict_accuracy_stopped"]["decided"])
for s in (small, large):
    assert close(families["profiles"][s]["ramp_bca"]["est"], two["profile"][s]["ramp_bca"]["est"])

chain_rate = {}
for key, pair in families[FIRST]["pairs"].items():
    for model, rate in zip(key.split("|"), pair["mean_K_full"], strict=True):
        assert model not in chain_rate or close(chain_rate[model], rate)
        chain_rate[model] = rate


def by_model(values: dict) -> dict:
    return {names[m]: values[m] for m in ("qwen_prm", "shepherd", "prm_a", "prm_b")}


def ramp(model: str) -> dict:
    record = families["profiles"][model]["ramp_bca"]
    assert close(record["est"], families["profiles"][model]["ramp_10_over_2"])
    return {"value": record["est"], "ci": record["ci95"]}


def residual(level: str, pair: str) -> dict:
    record = families[level]["pairs"][pair]
    return {
        "value": record["tau4_points"]["prm_indicator"],
        "ci": record["tau4_bca"]["prm_indicator"]["ci95"],
        "yardstick": record["yardstick"]["tau4_indicator"]["mean"],
    }


def distance_outside(level: str, pair: str) -> float:
    record = residual(level, pair)
    low, high = record["ci"]
    return max(low - record["yardstick"], record["yardstick"] - high)


new_family_misses = {
    key: pair["gap_to_yardstick"]
    for key, pair in families[FIRST]["pairs"].items()
    if not pair["yardstick_inside_ci"] and any(m in key.split("|") for m in new_models)
}
for key, gap in new_family_misses.items():
    r = residual(FIRST, key)
    assert close(gap, abs(r["value"] - r["yardstick"]))
both_new = "|".join(new_models)
assert both_new in new_family_misses and distance_outside(FIRST, both_new) > 0

kendall = {k: families[k]["pooled_four_tau4"]["kendall_rate_vs_T"] for k in LEVELS}
last_scorers = families[LAST]["scorers"]
decided_all = {m: last_scorers[m]["acc_all"]["n_decided"] for m in new_models}
decided_stopped = {m: last_scorers[m]["acc_stopped"]["n_decided"] for m in new_models}
shepherd_profile = families["profiles"]["shepherd"]["mean"]

family_numbers = {
    "_in": "scorer-families-same-chains",
    "error_levels": {"at": "\\delta =", "value": [float(k) for k in LEVELS]},
    "chain_average_rate": {
        "at": ["chain-average rates are", "per step, against"],
        **by_model(chain_rate),
    },
    "mean_stopping_step_at_first_level": {
        "at": ["stop at a mean of", "first family's chains stop at"],
        **by_model({m: families[FIRST]["scorers"][m]["mean_T"] for m in names}),
    },
    "qwen_ramp": {"at": "with a ramp of", **ramp("qwen_prm")},
    "math_shepherd_evidence_by_depth": {
        "at": "math-shepherd's decays",
        "first_step": shepherd_profile[0],
        "twelfth_step": shepherd_profile[11],
    },
    "math_shepherd_ramp": {"at": "its ramp is", **ramp("shepherd")},
    "kendall_concordance_of_stopping_time_with_prefix_rate": {
        "at": ["kendall concordance of", "the concordance falls to", "\\delta ="],
        "value_at_first_level": kendall[FIRST]["est"],
        "ci_at_first_level": kendall[FIRST]["ci95"],
        "value_at_other_levels": [kendall[k]["est"] for k in LEVELS[1:]],
    },
    "residual_skywork_7b_against_qwen_at_first_level": {
        "at": ["qwen scorer the residual is", "against a yardstick of"],
        **residual(FIRST, "prm_b|qwen_prm"),
    },
    "residual_skywork_7b_against_math_shepherd_at_first_level": {
        "at": "math-shepherd the residual is",
        **residual(FIRST, "prm_b|shepherd"),
    },
    "yardstick_outside_interval_new_families_against_each_other_at_first_level": {
        "at": ["against each other at every", "it lies"],
        "value": distance_outside(FIRST, both_new),
    },
    "distance_from_yardstick_of_missed_new_family_pairs_at_first_level": {
        "at": "pairs involving a new family",
        "smallest": min(new_family_misses.values()),
        "largest": max(new_family_misses.values()),
    },
    "stopped_decided_chain_accuracy_at_last_level": {
        "at": ["verdicts at the stop", "verdicts are correct on"],
        "qwen": last_scorers["qwen_prm"]["acc_stopped"]["est"],
        "math_shepherd": last_scorers["shepherd"]["acc_stopped"]["est"],
    },
    "agreement_of_new_families_where_both_stop_at_last_level": {
        "at": "agree with each other on",
        "value": families[LAST]["agree_qwen_shepherd_both_stopped"],
    },
    "censored_share_of_decided_chains_at_last_level": {
        "at": "under the two scorers",
        "qwen": 1.0 - decided_stopped["qwen_prm"] / decided_all["qwen_prm"],
        "math_shepherd": 1.0 - decided_stopped["shepherd"] / decided_all["shepherd"],
    },
}
print("missed new-family pairs:", {k: round(v, 6) for k, v in new_family_misses.items()})
print("kendall:", {float(k): round(v["est"], 6) for k, v in kendall.items()})
print(f"values: {len(family_numbers) - 1}")

# %% [markdown]
# ## The rate that sets the stop
#
# The paper's section on the stop asks which rate the stop converts. This group restates, for that question, the
# two-scorer and four-scorer readings above. Each value has its own error level, so that a level printed beside a value
# is compared with that value's record only.

# %%
rate_section_numbers = {
    "_in": ["sec:exp-rate", "scorer-families-same-chains"],
    "chain_average_rates": {
        "at": "chain-average rate is higher,",
        "skywork_7b": two[FIRST][large]["mean_K_full"],
        "skywork_1_5b": two[FIRST][small]["mean_K_full"],
    },
    "residual_larger_scorer_four_step_prefix_at_last_level": {
        "at": "brings the residual to",
        "value": prefix[LAST][0]["prm_indicator"],
        "error_level": float(LAST),
    },
    "yardstick_of_the_four_step_prefix_residual_at_last_level": {
        "at": "exact-identity value",
        "value": prefix[LAST][2]["prm_indicator"]["mean"],
    },
    "kendall_concordance_of_stopping_time_with_prefix_rate": {
        "at": ["kendall concordance of", "falling to"],
        "value": kendall[FIRST]["est"],
        "ci": kendall[FIRST]["ci95"],
        "value_at_last_level": kendall[LAST]["est"],
        "error_level": [float(FIRST), float(LAST)],
    },
}
print(f"values: {len(rate_section_numbers) - 1}")

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "two_scorers_on_the_same_chains": two_scorer_numbers,
    "four_scorer_families_on_the_same_chains": family_numbers,
    "rate_that_sets_the_stop": rate_section_numbers,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")
