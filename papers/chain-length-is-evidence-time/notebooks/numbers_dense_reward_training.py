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
# # Numbers: fine-tuning the generator on the dense reward, and scoring its chains with other families
#
# This notebook computes, at full precision, numbers about one training study. A small generator
# is fine-tuned for 200 updates under four rewards, three seeds each: the per-step log-odds increment of the training
# scorer (the dense reward), a progress bonus in probability units, the outcome reward alone, and the dense reward's
# return credited at the last step alone (the terminal bonus). Each run is evaluated on 200 held-out problems at five
# checkpoints, by one greedy chain and four sampled chains per problem. The greedy chains of the first and the last
# checkpoint are then scored again by process-reward models of two other families.
#
# It reads three stored summaries. `../results/training/dense_reward_four_arm_analysis.json` stores, for each reward and
# checkpoint, the seed mean and the seed range of each metric. It also gives the paired contrasts at the last checkpoint
# against the outcome-only arm and against the dense arm, each with a bias-corrected and accelerated interval resampled
# over problems within a seed. Last come the base policy's sampled chains split by correctness, and summaries of the
# training curves. `../results/training/cross_family_scoring.json` stores the same kinds of summary for the scoring by
# the two other families. `../results/shared_chains/two_scorer_analysis.json` stores the error level that sets the
# reward's unit, the log-odds of one confidence boundary. The run settings stored with the chains of the two-scorer
# study, `../results/shared_chains/two_scorer_chains.jsonl.gz`, give the sampling temperature and nucleus threshold of
# that corpus, both reused by the held-out sampled chains.
#
# Most values are stored values. The rest is arithmetic on stored values: the confidence level as one minus the error
# level, and the share of chains on which the cumulative stop fires as one minus the stored share of chains it never
# stops. It also gives the smallest and largest of a quantity over seeds, the largest magnitude of a set of paired
# differences, and means of the stored per-run summaries of the training curves.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`). Where many values
# print close together, a value the paper prints also has the name printed just before the number (`at`), so that it is
# compared only with the number printed there. A few interval ends print too far from any name and have the label
# alone. The output is `../results/numbers_dense_reward_training.json`. It runs on a CPU in a few seconds.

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
import math  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_dense_reward_training.json"
ARMS = ("dense", "progress", "outcome", "terminal")
SHAPED_AND_OUTCOME = ("dense", "progress", "outcome")

def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))

def read(*parts: str) -> dict:
    return json.loads(RES.joinpath(*parts).read_text())

def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)

def paired(entry: dict) -> dict:
    return {"point": entry["point"], "ci": [entry["lo"], entry["hi"]]}

four_arms = read("training", "dense_reward_four_arm_analysis.json")
cross_family = read("training", "cross_family_scoring.json")
two_scorers = read("shared_chains", "two_scorer_analysis.json")

# %% [markdown]
# ## The reward's unit
#
# The dense reward divides each log-odds increment of the training scorer by $A = \log((1 - \delta) / \delta)$, the
# log-odds of one confidence boundary at error level $\delta$. The stored summary of the two-scorer study gives $\delta$
# and $A$; the check below confirms that they agree.

# %%
delta = two_scorers["real"]["delta"]
assert close(math.log((1.0 - delta) / delta), two_scorers["real"]["a_delta"])
reward_unit = {"at": "a = \\log(", "boundary_confidence_level": 1.0 - delta, "boundary_error_level": delta}
print(f"error level {delta}, confidence level {1.0 - delta}, unit {two_scorers['real']['a_delta']:.4f}")

# %% [markdown]
# ## The sampling settings of the held-out sampled chains
#
# The four sampled chains per held-out problem are drawn at the settings of the two-scorer study's corpus. Each stored
# row of that corpus (one per seed) stores its run settings; the check below confirms that the rows agree.

# %%
with gzip.open(RES / "shared_chains" / "two_scorer_chains.jsonl.gz", "rt") as fh:
    corpus_settings = [json.loads(line)["config"] for line in fh if line.strip()]
assert len({(c["temperature"], c["top_p"]) for c in corpus_settings}) == 1
sampling_settings = {
    "at": ["temperature", "top-$p$"],
    "temperature": corpus_settings[0]["temperature"],
    "top_p": corpus_settings[0]["top_p"],
}
print(f"corpus rows {len(corpus_settings)}: temperature {sampling_settings['temperature']}, top-p {sampling_settings['top_p']}")

# %% [markdown]
# ## Held-out accuracy, chain length and accuracy per hundred tokens
#
# Every metric below is read on the greedy chain of each held-out problem, as the mean over the three seeds of each arm,
# with the smallest and largest seed beside it where the paper prints a seed range. The first checkpoint is the base
# policy, the same for every arm, as the check below confirms. A margin is the paired difference over problems between
# two arms trained with the same seed, with its 95% interval.

# %%
steps = four_arms["checkpoint_steps"]
first, last = str(min(steps)), str(max(steps))
by_arm = four_arms["by_arm"]


def greedy(arm: str, step: str, metric: str) -> dict:
    return by_arm[arm]["steps"][step]["greedy"][metric]


def at_first(metric: str) -> float:
    value = greedy("dense", first, metric)["mean"]
    assert all(close(greedy(a, first, metric)["mean"], value) for a in ARMS)
    return value


def at_last(arm: str, metric: str) -> float:
    return greedy(arm, last, metric)["mean"]


def seed_range(arm: str, metric: str) -> list[float]:
    record = greedy(arm, last, metric)
    return [record["min"], record["max"]]


contrasts = four_arms["contrasts_at_last_checkpoint"]


def per_seed(kind: str, name: str) -> dict[int, dict]:
    return {entry["seed"]: entry for entry in contrasts[kind][name]["per_seed"]}


dense_vs_outcome = per_seed("greedy", "dense_minus_outcome")
progress_vs_outcome = per_seed("greedy", "progress_minus_outcome")
progress_margin = contrasts["greedy"]["progress_minus_outcome"]["seed_mean"]["accuracy"]
assert close(progress_margin, mean(e["accuracy"]["point"] for e in progress_vs_outcome.values()))
assert all(e["accuracy"]["lo"] <= 0.0 <= e["accuracy"]["hi"] for e in progress_vs_outcome.values())

selection = four_arms["selection_at_init"]
gaps = {e["seed"]: e["within_problem_gap_tokens_incorrect_minus_correct"] for e in selection["per_seed"]}
per_hundred_last = {a: at_last(a, "accuracy_per_100_tokens") for a in SHAPED_AND_OUTCOME}
assert max(per_hundred_last, key=per_hundred_last.get) == "outcome"

accuracy_numbers = {
    "held_out_greedy_accuracy": {
        "at": ["greedy accuracy", "dense reward", "progress bonus", "seed ranges"],
        "first_checkpoint": at_first("accuracy"),
        "last_checkpoint_seed_mean": {a: at_last(a, "accuracy") for a in SHAPED_AND_OUTCOME},
        "last_checkpoint_seed_range": {a: seed_range(a, "accuracy") for a in SHAPED_AND_OUTCOME},
    },
    "dense_accuracy_margin_over_outcome_first_two_seeds": {
        "at": "margin",
        "seed_0": paired(dense_vs_outcome[0]["accuracy"]),
        "seed_1": paired(dense_vs_outcome[1]["accuracy"]),
    },
    "progress_accuracy_margin_over_outcome_seed_mean": {"at": "progress arm", "value": progress_margin},
    "chain_length": {
        "at": "tokens",
        "first_checkpoint_tokens": at_first("mean_tokens"),
        "first_checkpoint_steps": at_first("mean_steps"),
        "last_checkpoint_tokens": {a: at_last(a, "mean_tokens") for a in ARMS},
        "last_checkpoint_steps": {a: at_last(a, "mean_steps") for a in ARMS},
        "base_policy_sampled_chains": {
            key: selection["seed_mean"][key]
            for key in ("tokens_correct", "tokens_incorrect", "steps_correct", "steps_incorrect")
        },
    },
    "incorrect_minus_correct_tokens_within_a_problem": {
        "at": "incorrect chain",
        **{f"seed_{s}": paired(g) for s, g in sorted(gaps.items())},
    },
    "dense_token_excess_over_outcome": {
        "at": "token excess",
        **{f"seed_{s}": paired(e["mean_tokens"]) for s, e in sorted(dense_vs_outcome.items())},
    },
    "accuracy_per_hundred_tokens": {
        "at": ["hundred tokens", "outcome reward"],
        "first_checkpoint": at_first("accuracy_per_100_tokens"),
        "last_checkpoint": per_hundred_last,
    },
}
print(f"base accuracy {at_first('accuracy')}, last-checkpoint accuracy per hundred tokens {per_hundred_last}")

# %% [markdown]
# ## Confidence, evidence rate and the cumulative stop
#
# The terminal score is the scorer's probability at the last step of a greedy chain, under the training scorer and
# under its larger sibling, which never entered training. The prefix evidence rate is the mean log-odds increment over
# the first four steps under the training scorer. The cumulative stop is the scorer's sequential test at the boundary
# above; a chain it never stops is censored at its last step, and the share of chains it fires on is one minus the
# censored share. The verdict accuracy is the share of chains whose verdict at the stop agrees with their correctness.
# The scorer summaries in the second file restate the first file's terminal scores; the check below confirms that the
# two files agree.

# %%
reference = cross_family["reference_skywork"]
for a in SHAPED_AND_OUTCOME:
    assert close(reference[a]["p_T_first"], at_first("p_T_mean"))
    assert close(reference[a]["p7b_T_first"], at_first("p7b_T_mean"))
    assert close(reference[a]["p_T_last"], at_last(a, "p_T_mean"))
    assert close(reference[a]["p7b_T_last"], at_last(a, "p7b_T_mean"))

fires_on = {a: 1.0 - at_last(a, "censored_frac") for a in ("dense", "outcome")}

confidence_numbers = {
    "training_scorer_terminal_score": {
        "at": ["training scorer", "two shaped arms"],
        "first_checkpoint": at_first("p_T_mean"),
        "last_checkpoint": {a: at_last(a, "p_T_mean") for a in SHAPED_AND_OUTCOME},
    },
    "held_out_scorer_terminal_score": {
        "at": "7b scorer",
        "first_checkpoint": at_first("p7b_T_mean"),
        "last_checkpoint": {a: at_last(a, "p7b_T_mean") for a in SHAPED_AND_OUTCOME},
    },
    "prefix_evidence_rate": {
        "at": ["shaped rewards", "prefix evidence rate"],
        "first_checkpoint": at_first("K_prefix4_mean"),
        "last_checkpoint": {a: at_last(a, "K_prefix4_mean") for a in SHAPED_AND_OUTCOME},
    },
    "dense_prefix_rate_margin_over_outcome_first_two_seeds": {
        "at": "margin",
        "seed_0": paired(dense_vs_outcome[0]["K_prefix4_mean"]),
        "seed_1": paired(dense_vs_outcome[1]["K_prefix4_mean"]),
    },
    "cumulative_stop_and_verdict": {
        "at": ["cumulative stop", "dense arm's chains", "verdict"],
        "share_of_chains_the_stop_fires_on": fires_on,
        "dense_mean_stop_step": at_last("dense", "mean_T"),
        "verdict_accuracy": {a: at_last(a, "verdict_accuracy") for a in ("dense", "outcome")},
    },
    "outcome_mean_stop_step": {"at": ["outcome arm's", "dense arm's chains"], "value": at_last("outcome", "mean_T")},
}
print(f"share of chains the stop fires on {fires_on}")

# %% [markdown]
# ## The terminal-bonus arm
#
# The fourth arm is read at the last checkpoint on its own, and then against the dense arm and against the outcome arm
# by the paired contrasts of the same seed. Against the dense arm the paper prints the per-seed token difference, the
# largest magnitude of the terminal-score difference under either scorer, and the per-seed difference in prefix rate.
# Against the outcome arm it prints the largest magnitude of the accuracy difference (every interval covers zero, which
# the check below confirms), and the smallest and largest per-seed difference in tokens and in terminal score.

# %%
terminal_vs_dense = per_seed("greedy", "terminal_minus_dense")
terminal_vs_outcome = per_seed("greedy", "terminal_minus_outcome")
assert all(e["accuracy"]["lo"] <= 0.0 <= e["accuracy"]["hi"] for e in terminal_vs_outcome.values())


def point_range(entries: dict[int, dict], metric: str) -> list[float]:
    points = [e[metric]["point"] for e in entries.values()]
    return [min(points), max(points)]


terminal_numbers = {
    "terminal_arm_greedy_accuracy": {
        "at": "greedy accuracy",
        "seed_mean": at_last("terminal", "accuracy"),
        "seed_range": seed_range("terminal", "accuracy"),
    },
    "terminal_arm_terminal_scores": {
        "at": ["terminal score", "training scorer"],
        "training_scorer": at_last("terminal", "p_T_mean"),
        "held_out_scorer": at_last("terminal", "p7b_T_mean"),
    },
    "terminal_arm_prefix_evidence_rate": {"at": "prefix evidence rate", "value": at_last("terminal", "K_prefix4_mean")},
    "terminal_minus_dense_tokens": {
        "at": "token count",
        **{f"seed_{s}": paired(e["mean_tokens"]) for s, e in sorted(terminal_vs_dense.items())},
    },
    "terminal_minus_dense_largest_terminal_score_difference": {
        "at": "terminal score",
        "value": max(abs(e[m]["point"]) for e in terminal_vs_dense.values() for m in ("p_T_mean", "p7b_T_mean")),
    },
    "terminal_minus_dense_prefix_rate": {
        "at": "prefix rate",
        "seed_0": paired(terminal_vs_dense[0]["K_prefix4_mean"]),
        "seed_1": paired(terminal_vs_dense[1]["K_prefix4_mean"]),
        "seed_2_point": terminal_vs_dense[2]["K_prefix4_mean"]["point"],
    },
    "terminal_minus_outcome_accuracy_and_tokens": {
        "at": "accuracy within",
        "largest_accuracy_difference": max(abs(e["accuracy"]["point"]) for e in terminal_vs_outcome.values()),
        "token_difference_range": point_range(terminal_vs_outcome, "mean_tokens"),
    },
    "terminal_minus_outcome_training_scorer_range": {
        "at": "terminal score",
        "value": point_range(terminal_vs_outcome, "p_T_mean"),
    },
    "terminal_minus_outcome_held_out_scorer_range": {
        "at": ["training scorer", "terminal score"],
        "value": point_range(terminal_vs_outcome, "p7b_T_mean"),
    },
}
print(f"terminal arm accuracy {at_last('terminal', 'accuracy')}, prefix rate {at_last('terminal', 'K_prefix4_mean')}")

# %% [markdown]
# ## Scoring by two other families
#
# The greedy chains of the first and the last checkpoint are scored by Qwen2.5-Math-PRM-7B and by Math-Shepherd. The
# paper prints each family's terminal score at the first checkpoint and for each arm at the last, and the dense arm's
# per-seed margin over the outcome arm in terminal score (and its range over seeds in log-odds under the Qwen scorer).
# It also prints the dense arm's seed-mean margin under the two Skywork scorers and under the two other families, and
# the per-seed margin in prefix evidence rate under each family. The checks below confirm that the first checkpoint is
# the same for every arm and that the stored seed-mean margins restate the per-seed ones.

# %%
qwen, shepherd = cross_family["families"]["qwen_prm"], cross_family["families"]["shepherd"]
first_step, last_step = min(cross_family["steps"]), max(cross_family["steps"])


def level(family: dict, arm: str, step: int) -> float:
    return family["levels"][f"{arm}_step{step}"]["p_T"]["mean"]


def family_first(family: dict) -> float:
    value = level(family, "dense", first_step)
    assert all(close(level(family, a, first_step), value) for a in SHAPED_AND_OUTCOME)
    return value


def family_vs_outcome(family: dict) -> dict[int, dict]:
    return {e["seed"]: e for e in family["contrast_vs_outcome_last"]["dense_minus_outcome"]["per_seed"]}


qwen_vs_outcome, shepherd_vs_outcome = family_vs_outcome(qwen), family_vs_outcome(shepherd)
other_family_margin = {}
for name, key, family, seeds in (
    ("qwen", "qwen_prm", qwen, qwen_vs_outcome),
    ("shepherd", "shepherd", shepherd, shepherd_vs_outcome),
):
    stored = family["contrast_vs_outcome_last"]["dense_minus_outcome"]["seed_mean"]["p_T"]
    assert close(stored, mean(e["p_T"]["point"] for e in seeds.values()))
    assert close(stored, cross_family["criteria"][key]["dense"]["seed_mean_delta_p_T"])
    other_family_margin[name] = stored
skywork_margin = contrasts["greedy"]["dense_minus_outcome"]["seed_mean"]
qwen_log_odds = [e["logit_T"]["point"] for e in qwen_vs_outcome.values()]

family_numbers = {
    "qwen_terminal_score": {
        "at": "held-out chains",
        "first_checkpoint": family_first(qwen),
        "last_checkpoint": {a: level(qwen, a, last_step) for a in ("dense", "progress")},
    },
    "qwen_terminal_score_outcome_arm": {
        "at": ["shaped rewards", "held-out chains"],
        "value": level(qwen, "outcome", last_step),
    },
    "qwen_terminal_score_margin_first_two_seeds": {
        "at": "margin",
        "seed_0": paired(qwen_vs_outcome[0]["p_T"]),
        "seed_1": paired(qwen_vs_outcome[1]["p_T"]),
    },
    "qwen_log_odds_margin_range": {"at": ["across seeds", "log-odds"], "value": [min(qwen_log_odds), max(qwen_log_odds)]},
    "shepherd_terminal_score": {
        "at": "shepherd",
        "first_checkpoint": family_first(shepherd),
        "last_checkpoint": {a: level(shepherd, a, last_step) for a in SHAPED_AND_OUTCOME},
    },
    "shepherd_terminal_score_margin": {
        "at": "margins",
        "seed_0": paired(shepherd_vs_outcome[0]["p_T"]),
        "seed_1": paired(shepherd_vs_outcome[1]["p_T"]),
        "seed_2_point": shepherd_vs_outcome[2]["p_T"]["point"],
    },
    "skywork_scorers_dense_margin_seed_mean": {
        "at": "skywork scorers",
        "training_scorer": skywork_margin["p_T_mean"],
        "held_out_scorer": skywork_margin["p7b_T_mean"],
    },
    "other_families_dense_margin_seed_mean": {"at": "other families", **other_family_margin},
    "qwen_prefix_rate_margin": {
        "at": ["outcome arm's", "qwen scorer"],
        "seed_0": paired(qwen_vs_outcome[0]["K_prefix4"]),
        "seed_1": paired(qwen_vs_outcome[1]["K_prefix4"]),
        "seed_2_point": qwen_vs_outcome[2]["K_prefix4"]["point"],
        "seed_2_lower_end": qwen_vs_outcome[2]["K_prefix4"]["lo"],
    },
    "shepherd_prefix_rate_margin": {
        "at": "shepherd",
        "seed_0": paired(shepherd_vs_outcome[0]["K_prefix4"]),
        "seed_1": paired(shepherd_vs_outcome[1]["K_prefix4"]),
        "seed_2_point": shepherd_vs_outcome[2]["K_prefix4"]["point"],
    },
}
print(f"seed-mean margin in terminal score: other families {other_family_margin}")

# %% [markdown]
# ## The training curves
#
# From the training curves the paper prints the mean tokens per sampled chain over the first and the last ten updates,
# and the relative entropy to the initial policy over the last ten updates, as the mean over the twelve runs and, for
# each arm, over its three seeds. The margins of the sampled chains are read with undecided labels set aside, in the
# section on that reading below.

# %%
curves = four_arms["training_curves"]

curve_numbers = {
    "training_curve_tokens_per_seed": {
        "at": "shaped arms' chains",
        "first_ten_updates": {a: [r["tokens_first10"] for r in curves[a]] for a in SHAPED_AND_OUTCOME},
        "last_ten_updates": {a: [r["tokens_last10"] for r in curves[a]] for a in SHAPED_AND_OUTCOME},
    },
    "relative_entropy_last_ten_updates": {
        "at": "relative entropy",
        "all_runs": mean(r["kl_last10"] for a in ARMS for r in curves[a]),
        "by_arm": {a: mean(r["kl_last10"] for r in curves[a]) for a in ARMS},
    },
}
entropy = curve_numbers["relative_entropy_last_ten_updates"]
print(f"relative entropy over the last ten updates: {entropy['all_runs']:.4f} over all runs")

# %% [markdown]
# ## Interval ends printed far from any name
#
# The third seed's interval in a list of three is printed more than a line's width after the name of its quantity, so
# these ends have only the label of the part of the paper where they print.

# %%
far_from_a_name = {
    "dense_accuracy_margin_over_outcome_seed_2": paired(dense_vs_outcome[2]["accuracy"]),
    "dense_prefix_rate_margin_over_outcome_seed_2": paired(dense_vs_outcome[2]["K_prefix4_mean"]),
    "qwen_terminal_score_margin_seed_2": paired(qwen_vs_outcome[2]["p_T"]),
    "shepherd_terminal_score_margin_seed_2_interval": [shepherd_vs_outcome[2]["p_T"]["lo"], shepherd_vs_outcome[2]["p_T"]["hi"]],
    "terminal_minus_dense_prefix_rate_seed_2_interval": [
        terminal_vs_dense[2]["K_prefix4_mean"]["lo"],
        terminal_vs_dense[2]["K_prefix4_mean"]["hi"],
    ],
    "qwen_prefix_rate_margin_seed_2_upper_end": qwen_vs_outcome[2]["K_prefix4"]["hi"],
    "shepherd_prefix_rate_margin_seed_2_interval": [
        shepherd_vs_outcome[2]["K_prefix4"]["lo"],
        shepherd_vs_outcome[2]["K_prefix4"]["hi"],
    ],
}
print(f"interval ends without a name: {len(far_from_a_name)} records")

# %% [markdown]
# ## The summary in the main text
#
# The main text's section on the dense reward and the detailed readings of the training study in the supplement
# restate the training scorer's terminal score of the three arms at the last checkpoint. They also restate the greedy
# accuracy of the base policy and of the dense and outcome arms, from the reading with undecided labels set aside in
# the next section. This group writes the greedy accuracy over every held-out problem as well.

# %%
summary_numbers = {
    "_in": ["sec:exp-training", "sec:supp-training-readings"],
    "greedy_accuracy": {
        "first_checkpoint": at_first("accuracy"),
        "last_checkpoint": {a: at_last(a, "accuracy") for a in ("dense", "outcome")},
    },
    "training_scorer_terminal_score_last_checkpoint": {a: at_last(a, "p_T_mean") for a in SHAPED_AND_OUTCOME},
}

# %% [markdown]
# ## The reading with undecided labels set aside
#
# The paper reads the study again with the chains that have no decided label set aside. Two more stored files give that
# reading. `../results/training/dense_reward_reanalysis.json` stores, for each reward, checkpoint and decoding, the seed
# mean, the smallest and the largest seed of each metric (`levels`). The metrics are the accuracy over the chains with a
# decided label, the accuracy per hundred tokens, and the cumulative stop under the training scorer recalibrated on each
# trained policy's whole chains at three error levels. For the stop they are the share of chains it fires on, its mean
# stopping step over those chains, and its verdict accuracy. It also stores the paired contrasts between rewards at the
# last checkpoint, the base policy's sampled chains split by correctness (`selection_at_init`), and the verdicts of the
# two other families on the greedy chains (`xfam`). Its independent port,
# `../results/training/dense_reward_reanalysis_independent_port.json`, stores the prefix evidence rate under the
# recalibration fitted on the first four steps of each policy's chains, with intervals that refit the recalibration in
# every bootstrap replicate; only the port computes that rate.
#
# On the sampled chains the paper prints, for the two shaped arms, the seed-mean margin over the outcome arm in accuracy
# and in tokens, and the number of seeds whose 95% interval of the accuracy margin excludes zero. For the terminal-bonus
# arm it prints the smallest and largest per-seed margin, and every interval of its accuracy margin excludes zero. Each
# margin is the stored paired contrast of the sampled chains, with undecided labels set aside, and the stored contrast
# stores the count of seeds whose interval lies above zero (`n_seeds_ci_lo_gt_0`).
#
# Most values are stored values. The rest is arithmetic on stored values: the smallest and largest verdict accuracy over
# the three error levels, the smallest and largest per-seed margin of the terminal-bonus arm's sampled chains, and the
# largest magnitude of a set of paired differences. For the two other families it gives the verdict accuracy minus the
# arm's accuracy, with its smallest and largest value over the two families, the three error levels and the three arms.
# The checks below confirm that the first checkpoint is the same for every arm, that the port's greedy accuracies
# restate the reading's, and that the stored seed mean of a contrast restates its seeds. They also confirm that each
# stored count of seeds restates the seeds' intervals, and that the token margins of the sampled chains restate the
# first file's, which do not depend on the labels.

# %%
reading = read("training", "dense_reward_reanalysis.json")
port = read("training", "dense_reward_reanalysis_independent_port.json")["dense"]
levels = reading["levels"]
reading_contrasts = reading["contrasts"]


def decided(arm: str, step: str, metric: str) -> dict:
    return levels[f"{arm}|{step}|greedy"][metric]


decided_first = decided("dense", first, "acc")["mean"]
assert all(close(decided(a, first, "acc")["mean"], decided_first) for a in ARMS)
for a in ARMS:
    for step in (first, last):
        assert close(port["greedy_accuracy"][f"{a}|{step}"]["decided_mean"], decided(a, step, "acc")["mean"])
per_hundred_first = decided("dense", first, "apt_acc")["mean"]
assert all(close(decided(a, first, "apt_acc")["mean"], per_hundred_first) for a in ARMS)


def contrast_points(name: str, metric: str) -> list[float]:
    return [e["point"] for e in reading_contrasts[f"greedy|{name}"][metric]["per_seed"]]


dense_margin = contrast_points("dense-outcome", "acc")
progress_margin_decided = reading_contrasts["greedy|progress-outcome"]["acc"]["seed_mean"]
assert close(progress_margin_decided, mean(contrast_points("progress-outcome", "acc")))
terminal_vs_outcome_decided = contrast_points("terminal-outcome", "acc")

sampled_margin = {a: reading_contrasts[f"sampled|{a}-outcome"] for a in ("dense", "progress", "terminal")}


def sampled_points(arm: str, metric: str) -> list[float]:
    return [e["point"] for e in sampled_margin[arm][metric]["per_seed"]]


for a, entry in sampled_margin.items():
    for metric in ("acc", "tokens"):
        assert close(entry[metric]["seed_mean"], mean(sampled_points(a, metric)))
    assert entry["acc"]["n_seeds_ci_lo_gt_0"] == sum(e["ci95"][0] > 0.0 for e in entry["acc"]["per_seed"])
    first_file_tokens = per_seed("sampled", f"{a}_minus_outcome")
    assert [e["seed"] for e in entry["tokens"]["per_seed"]] == sorted(first_file_tokens)
    assert all(
        close(e["point"], first_file_tokens[e["seed"]]["mean_tokens"]["point"]) for e in entry["tokens"]["per_seed"]
    )
seeds_per_arm = len(sampled_margin["dense"]["acc"]["per_seed"])
assert all(len(entry["acc"]["per_seed"]) == seeds_per_arm for entry in sampled_margin.values())
assert all(e["ci95"][0] > 0.0 for e in sampled_margin["terminal"]["acc"]["per_seed"])

prefix_rate_margin = port["readings"]["p"]["K4_Q_refit_bootstrap"]["dense-outcome"]
assert [e["seed"] for e in prefix_rate_margin] == sorted(e["seed"] for e in prefix_rate_margin)
assert all(e["ci95"][0] <= 0.0 <= e["ci95"][1] for e in prefix_rate_margin)

stop_levels = sorted(
    {key.split("|")[2] for key in levels[f"dense|{last}|greedy"] if key.startswith("fired|P|")}, key=float
)
loosest, strictest = stop_levels[-1], stop_levels[0]


def stop(arm: str, metric: str, stop_level: str) -> float:
    return decided(arm, last, f"{metric}|P|{stop_level}")["mean"]


def verdict_range(arm: str) -> list[float]:
    values = [stop(arm, "vok", s) for s in stop_levels]
    return [min(values), max(values)]


families = reading["xfam"]["families"]
verdict_over_accuracy = [
    families[f]["levels"][f"{a}|{last}"][f"vok|P|{s}"]["mean"] - families[f]["levels"][f"{a}|{last}"]["acc"]["mean"]
    for f in families
    for a in SHAPED_AND_OUTCOME
    for s in stop_levels
]
assert all(
    close(families[f]["levels"][f"{a}|{last}"]["acc"]["mean"], decided(a, last, "acc")["mean"])
    for f in families
    for a in SHAPED_AND_OUTCOME
)

decided_numbers = {
    "_in": "dense-reward-finetune",
    "greedy_accuracy_with_undecided_set_aside": {
        "at": "greedy accuracy",
        "first_checkpoint": decided_first,
        "dense_last_checkpoint": decided("dense", last, "acc")["mean"],
    },
    "greedy_accuracy_with_undecided_set_aside_progress": {
        "at": "dense reward",
        "last_checkpoint": decided("progress", last, "acc")["mean"],
    },
    "greedy_accuracy_with_undecided_set_aside_outcome": {
        "at": "progress bonus",
        "last_checkpoint": decided("outcome", last, "acc")["mean"],
    },
    "accuracy_margin_with_undecided_set_aside": {
        "at": "margin",
        "dense_over_outcome_by_seed": dense_margin,
        "progress_over_outcome_seed_mean": progress_margin_decided,
    },
    "base_policy_sampled_steps_with_undecided_set_aside": {
        "at": "tokens",
        **{key: reading["selection_at_init"]["seed_mean_decided"][key] for key in ("steps_correct", "steps_incorrect")},
    },
    "accuracy_per_hundred_tokens_with_undecided_set_aside": {
        "at": ["hundred tokens", "shaped ones"],
        "first_checkpoint": per_hundred_first,
        "last_checkpoint": {a: decided(a, last, "apt_acc")["mean"] for a in SHAPED_AND_OUTCOME},
    },
    "prefix_rate_margin_on_first_four_steps_recalibration": {
        "at": "margin",
        "dense_over_outcome_by_seed": [e["est"] for e in prefix_rate_margin],
    },
    "cumulative_stop_dense_arm_and_stop_steps": {
        "at": "the stop",
        "dense_share_fired_loosest_level": stop("dense", "fired", loosest),
        "dense_share_fired_strictest_level": stop("dense", "fired", strictest),
        "mean_stop_step_where_it_fires_loosest_level": {a: stop(a, "Tstop", loosest) for a in ("dense", "outcome")},
    },
    "cumulative_stop_outcome_arm": {
        "at": "dense arm's chains",
        "share_fired_loosest_level": stop("outcome", "fired", loosest),
        "share_fired_strictest_level": stop("outcome", "fired", strictest),
        "verdict_accuracy_smallest_and_largest_over_levels": verdict_range("outcome"),
    },
    "cumulative_stop_dense_arm_verdict": {
        "at": "verdict",
        "verdict_accuracy_smallest_and_largest_over_levels": verdict_range("dense"),
    },
    "terminal_arm_greedy_accuracy_with_undecided_set_aside": {
        "at": "greedy accuracy",
        "seed_mean": decided("terminal", last, "acc")["mean"],
        "seed_range": [decided("terminal", last, "acc")["min"], decided("terminal", last, "acc")["max"]],
    },
    "terminal_minus_outcome_largest_accuracy_difference_with_undecided_set_aside": {
        "at": "accuracy within",
        "value": max(abs(x) for x in terminal_vs_outcome_decided),
    },
    "other_families_verdict_accuracy_over_arm_accuracy": {
        "at": "arm's accuracy",
        "smallest_and_largest": [min(verdict_over_accuracy), max(verdict_over_accuracy)],
    },
    # The token margins print more than a window's width after "shaped arms", so the words just before them anchor too.
    "sampled_chains_shaped_arms_margin_seed_mean_with_undecided_set_aside": {
        "at": ["shaped arms", "of accuracy at"],
        "accuracy": {a: sampled_margin[a]["acc"]["seed_mean"] for a in ("dense", "progress")},
        "tokens": {a: sampled_margin[a]["tokens"]["seed_mean"] for a in ("dense", "progress")},
    },
    # The counts print as words ("one seed of three"), so no number in the text is compared with them.
    "sampled_chains_seeds_whose_accuracy_interval_excludes_zero": {
        "at": ["intervals of these leads", "exclude zero"],
        "dense_arm": sampled_margin["dense"]["acc"]["n_seeds_ci_lo_gt_0"],
        "progress_arm": sampled_margin["progress"]["acc"]["n_seeds_ci_lo_gt_0"],
        "terminal_bonus_arm": sampled_margin["terminal"]["acc"]["n_seeds_ci_lo_gt_0"],
        "seeds_per_arm": seeds_per_arm,
    },
    # Likewise its token margins print after the words on its intervals.
    "sampled_chains_terminal_arm_margin_range_with_undecided_set_aside": {
        "at": ["terminal-bonus arm", "intervals excluding zero"],
        "accuracy": [min(sampled_points("terminal", "acc")), max(sampled_points("terminal", "acc"))],
        "tokens": [min(sampled_points("terminal", "tokens")), max(sampled_points("terminal", "tokens"))],
    },
}
decided_summary_numbers = {
    "_in": ["sec:exp-training", "sec:supp-training-readings"],
    "at": ["greedy accuracy", "dense reward"],
    "first_checkpoint": decided_first,
    "last_checkpoint": {a: decided(a, last, "acc")["mean"] for a in ("dense", "outcome")},
}
print(f"error levels of the stop {stop_levels}; accuracy {decided_first} at the first checkpoint")
print(f"verdict accuracy over arm accuracy, other families: {min(verdict_over_accuracy):.6f} to "
      f"{max(verdict_over_accuracy):.6f}")

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "dense_reward_fine_tuning": {
        "_in": "dense-reward-finetune",
        "reward_unit": reward_unit,
        "held_out_sampling_settings": sampling_settings,
        **accuracy_numbers,
        **confidence_numbers,
        **terminal_numbers,
        **family_numbers,
        **curve_numbers,
        "interval_ends_far_from_a_name": far_from_a_name,
    },
    "training_summary_in_the_main_text": summary_numbers,
    "dense_reward_fine_tuning_with_undecided_set_aside": decided_numbers,
    "training_summary_in_the_main_text_with_undecided_set_aside": decided_summary_numbers,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers['dense_reward_fine_tuning']) - 1} in the appendix, {len(summary_numbers) - 1} in the main text")

# %% [markdown]
# ## The power of the prefix-rate reading, and the margin under one map shared by both arms
#
# A further analysis of the same per-problem records reads the prefix evidence rate of the dense and the outcome arm at
# the last checkpoint in three ways. Under the recalibration fitted on the first four steps of each policy's own chains
# (the reading above), the scorer's map is refitted for each policy and in every bootstrap replicate. Under one map
# shared by both arms, the map is either the base policy's (fitted on the chains of the first checkpoint) or the one
# fitted on every arm's chains at the last checkpoint. The file
# `../results/training/dense_reward_prefix_rate_power_and_plants.json` gives, for each reading, the paired margin of the
# dense arm over the outcome arm in each seed with its interval (`real_step200`), and the margin pooled over the seeds
# with its interval. It also gives the smallest margin each comparison detects with probability 0.8 by a two-sided test
# at the 5 percent level (`power`): the standard error times `z80`, the sum of the two standard normal quantiles. It
# also stores the mean size, in log-odds, of the rises it plants on the dense arm's first four step scores
# (`plant_paths`). The file `../results/training/dense_reward_prefix_rate_uniform_plant.json` adds one rise of that mean
# size, rounded to four decimals, to the log-odds of the first four step scores of every dense-arm chain. It stores the
# change of each reading's margin in each seed. Under the base policy's map the change is the rise read in probability
# units per step, and under the refitted recalibration it is zero to the fit's tolerance.
#
# Most values are stored values. The rest is arithmetic on stored values: the power level, recovered from `z80` as the
# standard normal probability below `z80` less the 97.5% quantile; and the mean over the three seeds of the base map's
# reading of the uniform rise. The checks below confirm that the uniform plant is the stored mean size rounded to four
# decimals, that both files store the same unplanted margins, and that the per-seed margins under the shared maps
# restate the independent port's to its stored precision.

# %%
from statistics import NormalDist  # noqa: E402

power_file = read("training", "dense_reward_prefix_rate_power_and_plants.json")
uniform_file = read("training", "dense_reward_prefix_rate_uniform_plant.json")
power = power_file["power"]
margins_last = power_file["real_step200"]["k4"]

normal = NormalDist()
power_level = normal.cdf(power_file["z80"] - normal.inv_cdf(0.975))
refit_reading = power["k4_Q_refit"]
smallest_detected_by_seed = refit_reading["per_seed_mde80_ibv_draws"]
smallest_detected_pooled = refit_reading["pooled_mde80"]

base_map_by_seed = [e["est"] for e in margins_last["B1"]]
last_map_by_seed = [e["est"] for e in margins_last["C"]]
base_map_pooled = paired({"point": power["k4_B1_fixed"]["pooled"]["est"],
                          "lo": power["k4_B1_fixed"]["pooled"]["ci95"][0],
                          "hi": power["k4_B1_fixed"]["pooled"]["ci95"][1]})
last_map_pooled = paired({"point": power["k4_C_fixed"]["pooled"]["est"],
                          "lo": power["k4_C_fixed"]["pooled"]["ci95"][0],
                          "hi": power["k4_C_fixed"]["pooled"]["ci95"][1]})
assert uniform_file["unplanted"]["B1"] == base_map_by_seed
assert uniform_file["unplanted"]["C"] == last_map_by_seed
port_readings = port["readings"]["p"]
for name, values in (("K4_B1", base_map_by_seed), ("K4_C", last_map_by_seed)):
    port_values = [e["est"] for e in port_readings[name]["contrasts_step200"]["dense-outcome"]]
    assert all(abs(a - b) < 1e-6 for a, b in zip(port_values, values, strict=True))

planted_sizes = {float(key): key for key in uniform_file["plants"]}
uniform_rise = max(planted_sizes)
assert uniform_rise == round(power_file["plant_paths"]["0.12"]["delta_raw_mean"], 4)
uniform_plant = uniform_file["plants"][planted_sizes[uniform_rise]]
base_map_reading_of_rise = mean(e["known"] for e in uniform_plant["B1"])
refit_change = max(abs(e["shift"]) for e in uniform_plant["Q"])

prefix_rate_power_numbers = {
    "_in": "dense-reward-finetune",
    "prefix_rate_reading_smallest_margin_detected": {
        "at": ["probability", "three seeds"],
        "power_level": power_level,
        "by_seed": smallest_detected_by_seed,
        "pooled_over_seeds": smallest_detected_pooled,
    },
    "uniform_log_odds_rise_on_the_first_four_step_scores": {"at": "rise of", "value": uniform_rise},
    "uniform_rise_read_by_the_base_policy_map_per_step": {
        "at": "base policy's map",
        "seed_mean": base_map_reading_of_rise,
    },
    "prefix_rate_margin_under_the_base_policy_map_by_seed": {"at": "margin is", "value": base_map_by_seed},
    "prefix_rate_margin_under_the_base_policy_map_pooled": {"at": "base policy's calibration", **base_map_pooled},
    # These three print right after the pooled interval of the base policy's map and before their own name, so the
    # word that labels that interval is the nearest text before them.
    "prefix_rate_margin_under_the_last_checkpoint_map_by_seed": {"at": "pooled", "value": last_map_by_seed},
    "prefix_rate_margin_under_the_last_checkpoint_map_pooled": {"at": "last checkpoint", **last_map_pooled},
}
prefix_rate_power_summary = {
    "_in": ["sec:exp-training", "sec:supp-training-readings"],
    "prefix_rate_reading_smallest_margin_detected": {
        "at": "probability",
        "power_level": power_level,
        "pooled_over_seeds": smallest_detected_pooled,
    },
    "prefix_rate_margin_under_one_shared_map_pooled": {
        "at": ["margin over the outcome arm", "base policy's map"],
        "base_policy_map": base_map_pooled,
        "last_checkpoint_map": last_map_pooled,
    },
}
print(f"power level {power_level:.12f}; smallest margin detected {smallest_detected_by_seed}, pooled "
      f"{smallest_detected_pooled:.6f}")
print(f"uniform rise {uniform_rise} in log-odds: base map reads {base_map_reading_of_rise:.6f} per step (seed mean); "
      f"largest change of the refitted reading {refit_change:.2e}")
print(f"base map margins {base_map_by_seed}, pooled {base_map_pooled}")
print(f"last-checkpoint map margins {last_map_by_seed}, pooled {last_map_pooled}")

numbers["dense_reward_prefix_rate_power_and_shared_maps"] = prefix_rate_power_numbers
numbers["training_summary_in_the_main_text_prefix_rate_power_and_shared_maps"] = prefix_rate_power_summary
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups written: {len(numbers)}")
