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
# # Numbers: values the main text and the supplement restate
#
# This notebook computes, at full precision, numbers about results that the paper restates in a figure caption and in
# the parts of its supplement that set up and summarize the experiments; the studies are reported in full elsewhere in
# the paper. The numbers are the statistic of the positive score increments behind the dashed curve of the
# confidence-target figure, the share of the intrinsic time accrued in the first tenth of the reasoning steps, and the
# mean emitted chain length of the scored panel. They also include the error level of the synthetic checks with its
# implied error odds.
#
# One section serves the main text's section on the allocator. It writes the margins between ordering problems by the
# metered rate and an unprobed random order at the budgets that bind. The paper prints none of them.
#
# Four further sections serve the supplement and the main text's section on calibrating the scorer. The first reads the
# second population-shape sweep of the two-phase allocation rule, which keeps the mean gap fixed across the laws, and
# gives its gap mean, the range of its regret and the bound on the regret of the laws whose mean slack is positive. The
# second reads the margins of the rule with a one-increment probe at the tightest budget. The third computes the worked
# instance of the proposition on calibration at a stop from the inputs the text states. The fourth reads a second run of
# the rule, in which each problem's chain continues from its probe, and gives its margins at the tightest budget.
#
# It reads the stored summaries `../results/allocation/confidence_target_sweep.json`,
# `../results/intrinsic_time/real_panel_ledger.json`, `../results/intrinsic_time/real_panel_generation_cells.jsonl`,
# `../results/synthetic/synthetic_stages.json`, `../results/allocation/budgeting_value_under_shift_demerged.json`,
# `../results/synthetic/two_phase_tight_budget_readings.json`, `../results/synthetic/synthetic_stages_extended.json` and
# `../results/synthetic/two_phase_continued_chain_margins.json`.
# Most values are stored values. The rest is arithmetic on stored values: the error level as one minus the stored
# confidence target, the error odds, the smallest and the largest share over the three generation configurations, the
# regret at the laws with the smallest and the largest moment, and the bound on the regret. The worked instance is a
# computation from its stated inputs.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`). A value the paper
# prints also has the words just before the number (`at`), so that it is compared only with the number printed there.
# The output is `../results/numbers_main_and_supplement.json`. It runs on a CPU in a few seconds.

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
from decimal import Decimal  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import logsumexp, ndtr  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_main_and_supplement.json"


def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def read(*parts: str) -> dict:
    return json.loads(RES.joinpath(*parts).read_text())


def read_rows(*parts: str) -> list[dict]:
    return [json.loads(line) for line in RES.joinpath(*parts).read_text().splitlines() if line.strip()]


def exact_diff(a: float, b: float) -> float:
    # a - b on the stored decimals: 1 - 0.95 is 0.05, where float subtraction gives 0.050000000000000044
    return float(Decimal(repr(a)) - Decimal(repr(b)))


# %% [markdown]
# ## The positive-step statistic in the confidence-target figure
#
# The figure of the confidence-target sweep draws the curve $1 + c/A$ beside the measured ratio of the evidence at the
# stop to the boundary. Its constant $c$ is the statistic $E[\xi^2 \mid \xi > 0] / (2 E[\xi \mid \xi > 0])$ of the
# positive score increments $\xi$, computed in each of the four cells of the sweep (two reward-model scales, two seeds)
# and averaged over them. The stored mean is checked against the four stored cell values.

# %%
sweep = read("allocation", "confidence_target_sweep.json")
positive_step = sweep["renewal_prediction"]
assert len(positive_step["per_cell"]) == 4
assert close(sum(positive_step["per_cell"]) / len(positive_step["per_cell"]), positive_step["mean"])

figure_numbers = {
    "_in": "fig:delta-sweep",
    "positive_step_statistic": {"at": "$c =", "value": positive_step["mean"]},
}
print(f"positive-step statistic c = {positive_step['mean']:.6f} (mean over four cells)")

# %% [markdown]
# ## The intrinsic-time profile and chain lengths restated in the overview of the experiments
#
# The panel was generated in three configurations: Qwen2.5-1.5B on grade-school problems, and Qwen2.5-7B-Instruct on
# grade-school and on competition problems, eight chains per problem. The stored ledger summary gives, by dataset, the
# share of the total intrinsic time accrued in each tenth of the chain and the mean emitted chain length; the stored
# generation cells give the same for each configuration. The overview of the experiments in the supplement restates the
# share in the first tenth by dataset, and the mean emitted chain length on grade-school problems by generator. The
# pooled grade-school length is checked against the two generators' lengths weighted by their chain counts, and each
# dataset's share against the configurations that generated the dataset.

# %%
panel = {r["dataset"]: r for r in read("intrinsic_time", "real_panel_ledger.json")["grid_rows"]}
generators = {
    (r["config"]["base_model"], r["config"]["dataset"]): r["measurements"]
    for r in read_rows("intrinsic_time", "real_panel_generation_cells.jsonl")
}
larger = generators[("Qwen/Qwen2.5-7B-Instruct", "gsm8k")]
smaller = generators[("Qwen/Qwen2.5-1.5B", "gsm8k")]
competition = generators[("Qwen/Qwen2.5-7B-Instruct", "math")]
assert larger["n_chains"] + smaller["n_chains"] == panel["gsm8k"]["n_chains"]
assert close(
    panel["gsm8k"]["mean_chain_len"],
    (larger["n_chains"] * larger["mean_chain_len"] + smaller["n_chains"] * smaller["mean_chain_len"])
    / panel["gsm8k"]["n_chains"],
)
assert competition["n_chains"] == panel["math"]["n_chains"]
assert close(competition["frac_tau_per_decile"][0], panel["math"]["frac_tau_per_decile"][0])
first_tenth = {name: panel[name]["frac_tau_per_decile"][0] for name in ("gsm8k", "math")}

experiments_numbers = {
    "_in": "sec:experiments",
    "first_tenth_share_of_intrinsic_time": {
        "at": ["tenth of reasoning steps", "cumulative intrinsic time"],
        "grade_school": first_tenth["gsm8k"],
        "competition": first_tenth["math"],
    },
    "mean_emitted_chain_length_on_grade_school_problems_by_generator": {
        "at": "GSM8K chain length",
        "larger_generator": larger["mean_chain_len"],
        "smaller_generator": smaller["mean_chain_len"],
    },
}
print(f"first-tenth share: grade school {first_tenth['gsm8k']:.4f}, competition {first_tenth['math']:.4f}")
print(f"mean emitted grade-school chain length: larger generator {larger['mean_chain_len']} over "
      f"{larger['n_chains']} chains, smaller generator {smaller['mean_chain_len']} over {smaller['n_chains']} chains")

# %% [markdown]
# ## The error level of the synthetic checks
#
# Every synthetic stage that sets a confidence target sets the same one, $1 - \delta$. The metrics paragraph of the
# supplement's setup prints the error level $\delta$, the target $1 - \delta$ and the error odds
# $\delta / (1 - \delta)$, the level below which the binary stage's stopping-time error rate is predicted to sit. The
# stored boundary $A$ of the binary stage is checked against $\log((1 - \delta) / \delta)$.

# %%
stages = read("synthetic", "synthetic_stages.json")
targets = {stage["delta_target"] for stage in stages.values() if isinstance(stage, dict) and "delta_target" in stage}
assert len(targets) == 1
(confidence_target,) = targets
error_level = exact_diff(1.0, confidence_target)
binary = next(stage for stage in stages.values() if isinstance(stage, dict) and "slope_log_T_vs_log_Delta" in stage)
assert close(binary["A"], math.log(confidence_target / error_level))

setup_numbers = {
    "_in": "sec:eval-baselines",
    "error_level_of_the_synthetic_checks": {
        "at": "\\delta/(1-\\delta)",
        "error_level": error_level,
        "confidence_target": confidence_target,
        "error_odds": error_level / confidence_target,
    },
}
print(f"error level {error_level}, confidence target {confidence_target}, error odds {error_level / confidence_target:.6f}")

# %% [markdown]
# ## Restated in the summary of the real-chain findings
#
# The summary gives the range of the first-tenth share over the three generation configurations, the smallest and the
# largest of the three stored shares.

# %%
shares = [generators[key]["frac_tau_per_decile"][0] for key in sorted(generators)]
assert len(shares) == 3

summary_numbers = {
    "_in": "sec:eval-real-summary",
    "first_tenth_share_of_intrinsic_time_over_generation_configurations": {
        "at": ["intrinsic-time profile", "front-loaded"],
        "smallest_and_largest": [min(shares), max(shares)],
    },
}
print(f"first-tenth share over configurations: {min(shares):.4f} to {max(shares):.4f}")

# %% [markdown]
# ## The metered order and an unprobed random order at the budgets that bind
#
# Panel (c) of the paper's first figure draws the solved fraction of the order metered by a three-step probe and of a
# random order that pays for no probe. The section on the allocator cites that panel. This section writes the margins
# of the metered order over that random order, on raw scores. It takes them at the budgets per problem that bind for an
# unprobed arm and at which either probed arm solves anything. The paper prints none of them.
#
# The stored budgeting summary sweeps the total budget per problem over the 350 problems with a three-step probe. Each
# margin is its stored estimate against the mean of the random order's permutations. The selection of budgets follows
# the stored flags and is checked to give four, six and eight steps per problem.

# %%
budgeting = read("allocation", "budgeting_value_under_shift_demerged.json")["cells"]
whole_panel = budgeting["sweep_all"]["by_probe_depth"]["3"]
headline = [
    r for r in whole_panel["grid"]
    if r["binding_probe_free"] and (r["meter"] > 0 or r["random_order_probed"] > 0)
]
assert [r["budget_mult"] for r in headline] == [4, 6, 8]
margin = {r["budget_mult"]: r["meter_minus_random_bca"] for r in headline}

allocator_numbers = {
    "_in": "sec:allocator",
    "metered_order_minus_unprobed_random_order_at_binding_budgets": {
        "four_steps_per_problem": margin[4],
        "six_steps_per_problem": margin[6],
        "eight_steps_per_problem": margin[8],
    },
}
print("metered minus unprobed random order: " + ", ".join(f"{m:+.4f} at {b:g}" for b, m in margin.items()))

# %% [markdown]
# ## The second population-shape sweep, at a fixed gap mean
#
# The list of partial and negative synthetic outcomes in the supplement reports a second sweep of the population shape
# for the two-phase allocation rule, and the summary of the synthetic checks prints its gap mean. The sweep keeps the
# mean gap near 0.10 across five Beta laws and adds a uniform and a two-point law at the same mean. Its stored readings
# give, for each law, the finite-sample inverse second moment of the
# gaps, the realized solved-count regret of the two-phase rule averaged over the seeds, and the rule's mean cost per
# problem. The sweep runs at the population size, the budget per problem and the exploration length of the first shape
# sweep, so the budget per problem is read from the first sweep's stored settings.
#
# The supplement prints the regret at the laws with the smallest and the largest moment, which are also the smallest
# and the largest regret over the seven laws. It then bounds the regret of the laws whose mean slack, the budget per
# problem less the mean cost per problem, is positive: three Beta shapes and both other laws. The bound is the largest
# absolute regret over those five laws rounded up at the printed precision of one decimal.

# %%
two_phase = read("synthetic", "two_phase_tight_budget_readings.json")
fixed_mean = two_phase["readings"]["fixed_mean_shape_sweep"]
first_sweep = read("synthetic", "synthetic_stages_extended.json")["d9"]
budget_per_problem = first_sweep["T_avg"]
n_seeds = len(two_phase["config"]["seeds"])

laws = {
    name: {"moment": moment, "regret": regret, "mean_cost": cost}
    for name, moment, regret, cost in zip(
        fixed_mean["laws"], fixed_mean["E_inv"], fixed_mean["regret"], fixed_mean["T0_two_mean"], strict=True
    )
}
for name, law in fixed_mean["nonbeta"].items():
    laws[name] = {"moment": law["E_inv"], "regret": law["regret"], "mean_cost": law["T0_two_mean"]}
assert len(laws) == 7
assert all(abs(mean - 0.10) < 0.005 for mean in fixed_mean["Delta_mean"])

smallest_moment = min(laws, key=lambda name: laws[name]["moment"])
largest_moment = max(laws, key=lambda name: laws[name]["moment"])
regrets = [law["regret"] for law in laws.values()]
assert laws[smallest_moment]["regret"] == min(regrets)
assert laws[largest_moment]["regret"] == max(regrets)

positive_slack = [name for name, law in laws.items() if budget_per_problem - law["mean_cost"] > 0]
assert len(positive_slack) == 5 and set(fixed_mean["nonbeta"]) <= set(positive_slack)
# a Beta law has positive mean slack exactly where the rule's cost fits the budget at every seed
assert all(
    (name in positive_slack) == (count == n_seeds) for name, count in zip(fixed_mean["laws"], fixed_mean["nonbinding_two"], strict=True)
)
largest_abs_regret = max(abs(laws[name]["regret"]) for name in positive_slack)
largest_abs_regret_rounded_up_1dp = math.ceil(largest_abs_regret * 10) / 10

shape_sweep_numbers = {
    "_in": ["sec:synthetic-negatives", "sec:synthetic-summary"],
    "gap_mean_of_the_fixed_mean_sweep": {
        "at": "gap mean",
        "smallest_and_largest_over_the_beta_shapes": [min(fixed_mean["Delta_mean"]), max(fixed_mean["Delta_mean"])],
    },
    "regret_of_the_two_phase_rule_over_the_laws_of_the_fixed_mean_sweep": {
        "at": "moment",
        "at_the_smallest_moment": laws[smallest_moment]["regret"],
        "at_the_largest_moment": laws[largest_moment]["regret"],
    },
    "largest_absolute_regret_over_the_laws_with_positive_mean_slack": {
        "at": "regret",
        "max_abs_regret_rounded_up_1dp": largest_abs_regret_rounded_up_1dp,
    },
}
for name, law in laws.items():
    print(f"{name}: moment {law['moment']:.3f}, regret {law['regret']:+.4f}, "
          f"mean slack per problem {budget_per_problem - law['mean_cost']:+.3f}")
print(f"regret from {laws[smallest_moment]['regret']:.6f} ({smallest_moment}) "
      f"to {laws[largest_moment]['regret']:.6f} ({largest_moment})")
print(f"largest |regret| with positive mean slack {largest_abs_regret:.6f}, rounded up {largest_abs_regret_rounded_up_1dp}")
print(f"gap mean over the Beta shapes: {min(fixed_mean['Delta_mean']):.4f} to {max(fixed_mean['Delta_mean']):.4f}")

# %% [markdown]
# ## The two-phase rule with a one-increment probe, at the tightest budget
#
# The budget-allocation stage of the supplement reports a variant of the two-phase rule whose probe reads one score
# increment in place of the label counts. It runs on nine configurations of the population size and the exploration
# length at a budget of 200 per problem, on the same seeds. The stored readings give, for each configuration, the
# rule's mean margin over fixed-uniform in solved problems. The supplement prints the smallest and the largest of the nine
# margins, which are all positive.

# %%
cells = two_phase["readings"]["D5_cells"]
tightest = {name: cell["exact"]["mean"] for name, cell in cells.items() if name.endswith("|Tavg200")}
assert len(tightest) == 9 and all(margin > 0 for margin in tightest.values())

one_increment_probe_numbers = {
    "_in": "sec:exp-d5",
    "margin_over_fixed_uniform_with_a_one_increment_probe_at_the_tightest_budget": {
        "at": "exploration charge",
        "smallest_and_largest_over_the_nine_configurations": [min(tightest.values()), max(tightest.values())],
    },
}
print(f"margin with a one-increment probe at a budget of 200: {min(tightest.values()):.4f} to "
      f"{max(tightest.values()):.4f} problems over {len(tightest)} configurations")

# %% [markdown]
# ## The worked instance of calibration at a stop
#
# The main text's section on calibrating the scorer works one instance of the second part of the proposition on
# calibration at a stop, and the detailed readings of calibration in the supplement restate it. The supplement's
# sentence reads:
#
# > At $p_c = 0.65$ and $\delta = 0.05$, under the prior $(1/2, 1/2)$, a verdict for $H_{\rm corr}$ at the first step
# > with $p_t \notin (\delta, 1-\delta)$ is wrong with probability $0.0825$, against $0.0446$ for the stop [the
# > symmetric stopping rule of the binary model] on the same evidence without the noise.
#
# The instance reads the binary model with fresh noise. Under each hypothesis the step labels are independent, positive
# with probability $p_c$ on a correct chain and $p_w = 1/2$ on a wrong one. After $t$ steps with $k$ positive labels the
# evidence is $\Lambda = k \log(p_c / p_w) + (t - k) \log((1 - p_c) / (1 - p_w))$. The score at step $t$ is
# $p_t = P(H_{\rm corr} \mid z_t)$, with $z_t = \Lambda_t + N_t$ and independent standard normal $N_t$. Its log-odds is
# increasing in $z_t$, so the stop at step $t$ is $z_t \ge c_t^+$ or $z_t \le c_t^-$, at the two points where the log-odds
# equals $\pm\log((1 - \delta) / \delta)$ (an infinite threshold where it never gets there). Given the hypothesis and
# the count, $z_t$ is normal with unit variance around the count's evidence, independently of the earlier noise. A
# recursion over the step and the count therefore gives each hypothesis's probability of a stop at the upper threshold,
# which is a verdict for $H_{\rm corr}$, from normal tail probabilities. It runs to step 450, where the
# probability of no stop is checked to be below $10^{-8}$ under each hypothesis. Under the prior, the verdict is wrong
# with probability $P(H_{\rm wr} \mid V)$.
#
# The comparison in the sentence is the symmetric stopping rule of the binary model, applied to the same evidence
# without the noise: its verdict comes when the posterior given the labels so far leaves $(\delta, 1 - \delta)$. Under
# the prior $(1/2, 1/2)$ that is the evidence $\Lambda_t$ leaving the interval
# $(-\log((1 - \delta)/\delta), \log((1 - \delta)/\delta))$. The same recursion without noise gives its probability of a
# wrong verdict for $H_{\rm corr}$. Without noise a chain stops later, so this recursion runs to step 2000, with
# the same check on the probability of no stop.

# %%
P_C = 0.65  # probability of a positive label on a correct chain
P_W = 0.5  # on a wrong chain
DELTA = 0.05  # error level of the stop
PRIOR_CORRECT = 0.5  # prior probability of a correct chain
STEPS = 450  # steps the recursion runs to

boundary = math.log((1 - DELTA) / DELTA)
prior_log_odds = math.log(PRIOR_CORRECT / (1 - PRIOR_CORRECT))
step_up, step_down = math.log(P_C / P_W), math.log((1 - P_C) / (1 - P_W))


def evidence(t: int) -> np.ndarray:
    k = np.arange(t + 1)
    return k * step_up + (t - k) * step_down


def log_binomial(t: int, q: float) -> np.ndarray:
    k = np.arange(t + 1)
    log_choose = np.array([math.lgamma(t + 1) - math.lgamma(j + 1) - math.lgamma(t - j + 1) for j in range(t + 1)])
    return log_choose + k * math.log(q) + (t - k) * math.log(1 - q)


def score_log_odds(z: float, lam: np.ndarray, log_c: np.ndarray, log_w: np.ndarray) -> float:
    # log-odds of P(H_corr | z_t = z) under the prior
    quad = -0.5 * (z - lam) ** 2
    return prior_log_odds + float(logsumexp(log_c + quad) - logsumexp(log_w + quad))


def threshold(level: float, lam: np.ndarray, log_c: np.ndarray, log_w: np.ndarray) -> float:
    # the point where the increasing log-odds equals `level`; infinite where it never gets there
    lowest, highest = prior_log_odds + lam[0], prior_log_odds + lam[-1]
    if level >= highest:
        return math.inf
    if level <= lowest:
        return -math.inf
    lo, hi = lam[0] - 60.0, lam[-1] + 60.0
    assert score_log_odds(lo, lam, log_c, log_w) < level < score_log_odds(hi, lam, log_c, log_w)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if score_log_odds(mid, lam, log_c, log_w) < level:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


noisy_tails = {}  # per step: probability of a stop above and below the score's thresholds, for each count
for t in range(1, STEPS + 1):
    lam = evidence(t)
    log_c, log_w = log_binomial(t, P_C), log_binomial(t, P_W)
    c_plus = threshold(boundary, lam, log_c, log_w)
    c_minus = threshold(-boundary, lam, log_c, log_w)
    # P(z >= c_plus) = P(N >= c_plus - lam) and P(z <= c_minus) = P(N <= c_minus - lam)
    noisy_tails[t] = (ndtr(lam - c_plus), ndtr(c_minus - lam))


def label_tails(t: int) -> tuple[np.ndarray, np.ndarray]:
    # the stop on the label posterior: the evidence itself, without noise, at or past either boundary
    lam = prior_log_odds + evidence(t)
    return (lam >= boundary).astype(float), (lam <= -boundary).astype(float)


def stop_probabilities(q: float, tails, steps: int) -> tuple[float, float, float]:
    # under a label probability q: probability of a stop above, of a stop below, and of no stop by `steps`
    alive = np.array([1.0])
    above = below = 0.0
    for t in range(1, steps + 1):
        pred = np.zeros(t + 1)
        pred[:-1] += alive * (1 - q)
        pred[1:] += alive * q
        up, down = tails(t)
        above += float(pred @ up)
        below += float(pred @ down)
        alive = pred * (1.0 - up - down)
    return above, below, float(alive.sum())


def wrong_verdict_probability(tails, steps: int) -> tuple[float, float, float]:
    correct_above, correct_below, correct_open = stop_probabilities(P_C, tails, steps)
    wrong_above, wrong_below, wrong_open = stop_probabilities(P_W, tails, steps)
    for above, below, still_open in ((correct_above, correct_below, correct_open), (wrong_above, wrong_below, wrong_open)):
        assert close(above + below + still_open, 1.0, rel=1e-10)
    wrong = (1 - PRIOR_CORRECT) * wrong_above / ((1 - PRIOR_CORRECT) * wrong_above + PRIOR_CORRECT * correct_above)
    return wrong, correct_open, wrong_open


# the stop on the label posterior has no noise to end a chain early, so it runs further
HISTORY_STEPS = 2000
wrong_noisy, open_correct, open_wrong = wrong_verdict_probability(noisy_tails.__getitem__, STEPS)
wrong_history, history_open_correct, history_open_wrong = wrong_verdict_probability(label_tails, HISTORY_STEPS)
print(f"no stop by step {STEPS} on the per-step score: {open_correct:.3e} (correct chain), {open_wrong:.3e} (wrong chain)")
print(f"no stop by step {HISTORY_STEPS} on the label posterior: {history_open_correct:.3e} (correct chain), "
      f"{history_open_wrong:.3e} (wrong chain)")
assert max(open_correct, open_wrong, history_open_correct, history_open_wrong) < 1e-8
assert wrong_noisy > DELTA >= wrong_history

calibration_instance_numbers = {
    "_in": ["sec:exp-calibration", "sec:supp-calibration-readings"],
    "worked_instance_of_calibration_at_a_stop": {
        "stated_inputs": {
            "at": "p_c",
            "positive_label_probability_on_a_correct_chain": P_C,
            "error_level": DELTA,
            "prior_probability_of_a_correct_chain": PRIOR_CORRECT,
        },
        "probability_that_a_verdict_for_a_correct_chain_is_wrong": {
            "at": "probability",
            "stop_on_the_score_calibrated_at_each_step": wrong_noisy,
            "stop_on_the_posterior_on_the_label_history": wrong_history,
        },
    },
}
print(f"verdict for a correct chain is wrong: {wrong_noisy:.10f} at the stop on the per-step score, "
      f"{wrong_history:.10f} at the stop on the same evidence without the noise")

# %% [markdown]
# ## The two-phase rule with each chain continued from its probe, at the tightest budget
#
# The budget-allocation stage of the supplement reports a second run of the two-phase rule, in which each problem's
# chain continues from its probe, with the same 15 seeds, probes, chain seeds and tie orders. For each configuration of
# the population size and the exploration length, at budgets of 200 and 500 per problem, the stored cells give each
# probe variant's mean margin over fixed-uniform in solved problems, with its 95% percentile bootstrap interval over the
# seeds. At a budget of 200 the supplement prints, for the probe that reads the label counts, its smallest loss to
# fixed-uniform, at a population of 50 with the longest exploration length, and the number of seeds at which the rule
# trails there. It also prints that probe's loss at a population of 1000 with the shortest and with the longest
# exploration length, and the largest lead over fixed-uniform of the rule that estimates each rate by the mean of the
# observed increments. The printed losses are the magnitudes of the stored negative margins.
#
# The supplement also states that at that budget every interval of the label-count probe lies below zero, and that each
# interval of the increment-mean rule has its upper end at zero or above. Both statements are checked against the
# stored interval ends.

# %%
continued = read("synthetic", "two_phase_continued_chain_margins.json")
assert len(continued["config"]["seeds"]) == 15 and 200 in continued["config"]["tavgs"]


def configuration(name: str) -> dict[str, int]:
    # a cell name such as "N1000|Texp10|Tavg200": population size, exploration length, budget per problem
    population, exploration, budget = name.split("|")
    return {"N": int(population[1:]), "T_exp": int(exploration[4:]), "T_avg": int(budget[4:])}


tight = {name: cell for name, cell in continued["cells"].items() if configuration(name)["T_avg"] == 200}
assert len(tight) == 9
label_probe = {name: cell["label_c"] for name, cell in tight.items()}
increment_mean = {name: cell["incmean_c"] for name, cell in tight.items()}
every_label_interval_below_zero = all(arm["ci95"][1] < 0 for arm in label_probe.values())
some_increment_mean_interval_below_zero = any(arm["ci95"][1] < 0 for arm in increment_mean.values())
assert every_label_interval_below_zero and not some_increment_mean_interval_below_zero

smallest_loss = max(label_probe, key=lambda name: label_probe[name]["S"])
assert configuration(smallest_loss) == {"N": 50, "T_exp": 100, "T_avg": 200}
assert all(arm["S"] < 0 for arm in label_probe.values())
weak = label_probe[smallest_loss]
assert weak["n_pos"] + weak["n_neg"] == len(weak["per_seed"]) == len(continued["config"]["seeds"])
largest_population = [name for name in tight if configuration(name)["N"] == 1000]
shortest = min(largest_population, key=lambda name: configuration(name)["T_exp"])
longest = max(largest_population, key=lambda name: configuration(name)["T_exp"])
assert (configuration(shortest)["T_exp"], configuration(longest)["T_exp"]) == (10, 100)
largest_lead = max(increment_mean, key=lambda name: increment_mean[name]["S"])
assert configuration(largest_lead) == {"N": 1000, "T_exp": 100, "T_avg": 200}

continued_chain_numbers = {
    "_in": "sec:exp-d5",
    "label_count_probe_margin_over_fixed_uniform": {
        "at": "loss",
        "smallest_loss_at_a_population_of_50_with_the_longest_exploration_length": weak["S"],
        "seeds_at_which_the_rule_trails_in_that_configuration": weak["n_neg"],
        "seeds": len(weak["per_seed"]),
        "at_a_population_of_1000_with_the_shortest_exploration_length": label_probe[shortest]["S"],
        "at_a_population_of_1000_with_the_longest_exploration_length": label_probe[longest]["S"],
    },
    "increment_mean_rule_largest_margin_over_fixed_uniform": {
        "at": "fixed-uniform",
        "value": increment_mean[largest_lead]["S"],
    },
}
for name in sorted(tight, key=lambda name: tuple(configuration(name).values())):
    label, increments = label_probe[name], increment_mean[name]
    print(f"{name}: label counts {label['S']:+.4f} [{label['ci95'][0]:+.4f}, {label['ci95'][1]:+.4f}]; "
          f"increment mean {increments['S']:+.4f} [{increments['ci95'][0]:+.4f}, {increments['ci95'][1]:+.4f}]")
print(f"every label-count interval below zero: {every_label_interval_below_zero}; "
      f"an increment-mean interval below zero: {some_increment_mean_interval_below_zero}")
print(f"smallest label-count loss {-weak['S']:.1f} ({smallest_loss}), trailing at {weak['n_neg']} of "
      f"{len(weak['per_seed'])} seeds")
print(f"label-count loss at N = 1000: {-label_probe[shortest]['S']:.1f} ({shortest}) to "
      f"{-label_probe[longest]['S']:.1f} ({longest}); largest increment-mean lead "
      f"{increment_mean[largest_lead]['S']:.1f} ({largest_lead})")

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "positive_step_statistic_in_the_confidence_target_figure": figure_numbers,
    "restated_in_the_experiments_section": experiments_numbers,
    "error_level_in_the_setup_metrics": setup_numbers,
    "restated_in_the_summary_of_the_real_chain_findings": summary_numbers,
    "unprobed_random_order_in_the_allocator_section": allocator_numbers,
    "second_population_shape_sweep_in_the_synthetic_outcomes": shape_sweep_numbers,
    "one_increment_probe_in_the_budget_allocation_stage": one_increment_probe_numbers,
    "worked_instance_in_the_calibration_subsection": calibration_instance_numbers,
    "continued_chains_in_the_budget_allocation_stage": continued_chain_numbers,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")
