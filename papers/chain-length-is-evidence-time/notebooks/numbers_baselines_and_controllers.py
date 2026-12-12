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
# # Numbers: the allocation comparisons and the real reasoning panel
#
# This notebook computes, at full precision, numbers about the comparisons of the allocation experiments and about the
# real reasoning panel on which they run. The numbers cover the value of ordering problems by the estimated information
# rate at a fixed total budget, against a random order with the same probe, and re-probing at a real change of
# workload. They also cover the live generate-score-stop loop, and the intrinsic-time profile and chain lengths of the
# panel. Then comes the overshoot of the evidence at the stop as the confidence target is swept, with the share of
# chains and of score increments set aside by that sweep. A last section gathers the values that other parts of the
# paper restate.
#
# It reads the stored summaries `../results/allocation/ledger_allocation_demerged.json`,
# `../results/allocation/rate_to_cost_demerged.json`, `../results/allocation/changepoint_allocation_real_demerged.json`,
# `../results/allocation/information_saturation_stop_demerged.json` (each over the 350 problems of the cached panel,
# eight chains per problem), `../results/allocation/confidence_target_sweep.json` and
# `../results/intrinsic_time/real_panel_ledger.json`; the stored rows `../results/allocation/live_loop_cells.jsonl` and
# `../results/intrinsic_time/real_panel_generation_cells.jsonl`; the stored chains of the confidence-target sweep,
# `../results/shared_chains/two_scale_chains.jsonl.gz`; and three run parameters not stored in those files, from
# `../configs/baselines_and_controllers.json`. In each entry of that file the value is given with a short description
# of the setting and of its run. Most values are stored values or parameters of the run. The rest is arithmetic on
# stored values or counts on the sweep's stored chains: a saving written as an extra share, the shares of chains and of
# score increments the sweep sets aside, and the ratio of the evidence at the stop to the boundary recomputed with a
# second per-chain field.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`) and with the words
# just before the number (`at`), so that it is compared only with the number printed after those words. The output is
# `../results/numbers_baselines_and_controllers.json`. It runs on a CPU in a few seconds.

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
OUT = RES / "numbers_baselines_and_controllers.json"
CONFIG = ROOT / "configs" / "baselines_and_controllers.json"

def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))

def read(name: str) -> dict:
    return json.loads((RES / name).read_text())

def read_rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (RES / name).read_text().splitlines() if line.strip()]


# %% [markdown]
# ## Settings of the run
#
# Three parameters not stored in the result files: the percentile levels of the band of the random-order null in the
# allocation comparison, and the sampling temperature and nucleus threshold with which the chains of the panel were
# generated.

# %%
config = json.loads(CONFIG.read_text())
run = {key: entry["value"] for key, entry in config.items()}
for key, entry in config.items():
    print(f"{key} = {entry['value']}  ({entry['about']})")

# %% [markdown]
# ## Allocation by the information rate at a fixed total budget
#
# The allocator funds each problem's full solve cost in the order of its estimated information rate. The stored sweep
# gives its values at each total budget per problem, averaged over twelve overlapping subsets of the panel: the solved
# fraction of uniform allocation, of the allocator, of a random order with the same probe (a mean over 200
# permutations, with a percentile band), of the order by the true rate and of the oracle. It also gives the slack of the
# budget and the margin over the random order, as a difference of arm means and as a bias-corrected and accelerated
# estimate with its interval. The same sweep is stored for the grade-school and the competition problems. The budgets of
# four, six and eight steps per problem are checked to bind. The sweep also gives the rank correlation of the estimated
# rate with the realized solve cost on the solvable problems, for the rate estimated on two chains and the cost priced on
# the held-out chains, and for both read on the same chain.
#
# A separate run of the allocator at twelve steps per problem gives the correlation of the estimated difficulty with
# the true one. Its solved fractions at that budget equal those of the sweep, which is checked below.

# %%
twelve_step_run = {r["stratum"]: r for r in read("allocation/ledger_allocation_demerged.json")["grid_rows"]}
rate = read("allocation/rate_to_cost_demerged.json")["cells"]
sweep = {s: {r["budget_mult"]: r for r in rate[f"allocation_{s}"]["grid"]} for s in ("all", "gsm8k", "math")}
for stratum, row in twelve_step_run.items():
    at_twelve = sweep[stratum][12.0]
    assert at_twelve["budget"] == row["head_budget"]
    for arm, key in (("ledger", "solved_ledgeralloc"), ("uniform", "solved_uniform"), ("oracle", "solved_oracle")):
        assert close(at_twelve[arm], row[key])
whole = sweep["all"]
binding = [whole[m] for m in (4.0, 6.0, 8.0)]
assert all(r["binding"] for r in binding)
twelve = whole[12.0]
grade_school, competition = sweep["gsm8k"][12.0], sweep["math"][12.0]
variants = rate["costdef_sweep"]["variants"]

allocation_numbers = {
    "_in": "ledgeralloc-ttc-allocation",
    "estimated_against_true_difficulty": {
        "at": "difficulty correlation is",
        "value": twelve_step_run["all"]["K_hat_vs_true_corr"],
    },
    "rate_against_solve_cost_on_held_out_chains": {
        "at": "solve cost at Spearman",
        "value": variants["disjoint_k2"]["rows"]["infosat_solvable"]["rho"],
    },
    "rate_against_solve_cost_on_the_same_chain": {
        "at": "the same-chain value,",
        "value": variants["same_chain"]["rows"]["infosat_solvable"]["rho"],
    },
    "random_order_band_percentile_levels": {
        "at": ["permutations with", "random-order column"],
        "value": run["random_order_null_percentile_levels"],
    },
    "grade_school_problems_at_twelve_steps": {
        "at": ["there LedgerAlloc reaches", "for the random order and", "with an oracle of"],
        "allocator": grade_school["ledger"],
        "random_order": grade_school["random_order"],
        "uniform": grade_school["uniform"],
        "oracle": grade_school["oracle"],
    },
    "competition_problems_at_twelve_steps": {
        "at": ["the random order and the oracle", "against uniform's"],
        "allocator": competition["ledger"],
        "random_order": competition["random_order"],
        "oracle": competition["oracle"],
        "uniform": competition["uniform"],
    },
    "margin_over_probed_random_order_at_twelve_steps": {
        "at": "margin over the random order is",
        "value": twelve["ledger_minus_random_bca"],
        "ci": twelve["ledger_minus_random_bca_ci"],
    },
}
print(f"budgets in the sweep: {len(whole)} ({len(binding)} binding read), values: {len(allocation_numbers) - 1}")

# %% [markdown]
# ## Re-probing at a real change of workload
#
# The panel's grade-school and competition problems form two segments, and the boundary between them is a change of
# workload. The stored summary gives each segment's count of solvable problems, which fixes the oracle's solved fraction
# once no arm is bound. The paper prints the segments' readings on recalibrated scores, which this summary does not
# contain. For each direction of the change, each budget and each probe depth it gives the solved fraction of each arm
# averaged over twelve arrival orders. The arms are full re-probing of the post-change segment, no re-probing, four
# interior re-probe fractions, an unprobed random order and the oracle. The summary also gives the difference between
# full and no re-probing. For each direction it also gives that difference at eight steps per problem as a
# bias-corrected and accelerated estimate with a problem-level interval. Every value read here is at the three-step
# probe. The oracle is read at the budgets that bind no arm.

# %%
changepoint = read("allocation/changepoint_allocation_real_demerged.json")
segments = changepoint["segment_separation"]


def changepoint_cell(direction: str, budget_mult: float) -> dict:
    return next(
        c for c in changepoint["cells"]
        if c["direction"] == direction and c["budget_mult"] == budget_mult and c["probe_depth"] == 3
    )


tie = changepoint_cell("gsm8k->math", 10.0)["arms"]
assert close(tie["drift_aware"]["solved_frac_mean"], tie["drift_blind"]["solved_frac_mean"])
eight_steps = changepoint_cell("math->gsm8k", 8.0)
arms = eight_steps["arms"]
assert close(eight_steps["aware_minus_blind"], arms["drift_aware"]["solved_frac_mean"] - arms["drift_blind"]["solved_frac_mean"])
paired = changepoint["bca_aware_minus_blind"]
assert all(paired[direction]["at_budget_mult"] == 8.0 for direction in paired)
unbound = [c["arms"]["oracle_cost"]["solved_frac_mean"] for c in changepoint["cells"] if not c["slacks"]["binding_metered"]]
assert all(close(v, unbound[0]) for v in unbound)
n_solvable = segments["gsm8k"]["n_solvable"] + segments["math"]["n_solvable"]
assert close(unbound[0], n_solvable / (segments["gsm8k"]["n"] + segments["math"]["n"]))

changepoint_numbers = {
    "_in": "changepoint-allocation-real-workload",
    "tie_at_ten_steps_grade_school_to_competition": {
        "at": "The ties fall at",
        "full_reprobe": tie["drift_aware"]["solved_frac_mean"],
        "no_reprobe": tie["drift_blind"]["solved_frac_mean"],
    },
    "full_minus_no_reprobe_competition_to_grade_school_at_eight_steps": {
        "at": ["full re-probing loses", "by the BCa estimate,", "by the BCa estimate, $-0.056$ with interval"],
        "estimate": paired["math->gsm8k"]["point"],
        "difference_of_arm_means": eight_steps["aware_minus_blind"],
        "ci": paired["math->gsm8k"]["ci"],
    },
    "full_minus_no_reprobe_grade_school_to_competition_at_eight_steps": {
        "_in": ["changepoint-allocation-real-workload", "sec:supp-allocator-readings"],
        "at": ["the difference is", "with an interval of"],
        "estimate": paired["gsm8k->math"]["point"],
        "ci": paired["gsm8k->math"]["ci"],
    },
    "oracle_once_no_arm_is_bound": {"at": "meet at the oracle's", "value": unbound[0]},
}
print(f"cells: {len(changepoint['cells'])}, unbound cells: {len(unbound)}, values: {len(changepoint_numbers) - 1}")

# %% [markdown]
# ## The live generate-score-stop loop
#
# The live loop generates with Qwen2.5-1.5B on grade-school problems (GSM8K), and a process reward model scores each
# step. Its stored measurements give the tokens per problem of the ledger-adaptive and fixed-length policies, the
# ledger-adaptive policy's saving against fixed length, and the mean step at which the stop fires.

# %%
live = next(
    r["measurements"]
    for r in read_rows("allocation/live_loop_cells.jsonl")
    if r["config"]["base_model"] == "Qwen/Qwen2.5-1.5B" and r["config"]["dataset"] == "gsm8k"
)
assert close(
    live["token_saving_infosat_vs_fixed"],
    1 - live["mean_infosat_tokens_per_problem"] / live["mean_fixed_tokens_per_problem"],
)
loop_numbers = {
    "_in": "ledger-controllers-live-loop",
    "tokens_per_problem": {
        "at": "policy spends",
        "ledger_adaptive": live["mean_infosat_tokens_per_problem"],
        "fixed_length": live["mean_fixed_tokens_per_problem"],
    },
    "token_saving_against_fixed_length": {
        "at": "for fixed-length generation,",
        "value": live["token_saving_infosat_vs_fixed"],
    },
    "mean_stop_step": {"at": ["mean InfoSat stop at step", "the live stop at step"], "value": live["mean_infosat_stop_step"]},
}
print(f"values: {len(loop_numbers) - 1}")

# %% [markdown]
# ## The intrinsic-time profile and chain lengths of the real panel
#
# The panel was generated in three configurations: Qwen2.5-1.5B on grade-school problems, and Qwen2.5-7B-Instruct on
# grade-school and on competition problems, eight chains per problem. The stored ledger summary gives, by dataset, the
# share of the total intrinsic time accrued in each tenth of the chain and the mean emitted chain length. The
# per-configuration rows give the same for each generator. The pooled grade-school length is checked against the two
# generators' lengths weighted by their chain counts. The sampling settings come from the configuration file.

# %%
panel = {r["dataset"]: r for r in read("intrinsic_time/real_panel_ledger.json")["grid_rows"]}
generators = {
    (r["config"]["base_model"], r["config"]["dataset"]): r["measurements"]
    for r in read_rows("intrinsic_time/real_panel_generation_cells.jsonl")
}
larger = generators[("Qwen/Qwen2.5-7B-Instruct", "gsm8k")]
smaller = generators[("Qwen/Qwen2.5-1.5B", "gsm8k")]
assert larger["n_chains"] + smaller["n_chains"] == panel["gsm8k"]["n_chains"]
assert close(
    panel["gsm8k"]["mean_chain_len"],
    (larger["n_chains"] * larger["mean_chain_len"] + smaller["n_chains"] * smaller["mean_chain_len"])
    / panel["gsm8k"]["n_chains"],
)

scale_numbers = {
    "_in": "intrinsic-time-ledger-real-reasoning-at-scale",
    "sampling_settings": {
        "_in": ["intrinsic-time-ledger-real-reasoning-at-scale", "sec:ledger"],
        "at": "temperature",
        "temperature": run["sampling_temperature"],
        "top_p": run["sampling_top_p"],
    },
    "first_tenth_share_of_intrinsic_time": {
        "at": ["steps accounts for", "intrinsic time on GSM8K and"],
        "grade_school": panel["gsm8k"]["frac_tau_per_decile"][0],
        "competition": panel["math"]["frac_tau_per_decile"][0],
    },
    "mean_emitted_chain_length": {
        "at": "grows with problem difficulty,",
        "grade_school": panel["gsm8k"]["mean_chain_len"],
        "competition": panel["math"]["mean_chain_len"],
    },
    "mean_emitted_chain_length_by_generator_on_grade_school_problems": {
        "at": ["mean emitted chain length is", "chains) and"],
        "larger_generator": larger["mean_chain_len"],
        "smaller_generator": smaller["mean_chain_len"],
    },
}
print(f"configurations: {len(generators)}, values: {len(scale_numbers) - 1}")

# %% [markdown]
# ## The overshoot at the stop as the confidence target is swept
#
# On real chains at two scales over two seeds, the stored summary gives, for each of four confidence targets, the ratio
# of the evidence at the stop to the boundary, averaged over the uncensored chains that stop at the upper boundary, with
# the censored share. It gives the ratio once over all uncensored chains and once over the chains uncensored at every
# target. The implied overshoot is the ratio minus one, times the boundary. The summary gives its mean and standard
# deviation over the sixteen combinations of scale, seed and target for both sets of chains, with the value of log 2
# beside them, and the positive-step statistic of the score increments in each of the four cells with its mean and
# standard deviation. The smaller rung's censored share is read for its first seed at the largest and the smallest
# target. The sixteen implied overshoots and the four values of the statistic are recomputed below to check the stored
# means and standard deviations. Each stored standard deviation divides by n - 1, a sample standard deviation, the
# reading the text uses, so the values enter without conversion.

# %%
targets = read("allocation/confidence_target_sweep.json")
deltas = targets["deltas"]
assert float(deltas[0]) == max(map(float, deltas)) and float(deltas[-1]) == min(map(float, deltas))


def implied_overshoots(cells: list[dict]) -> list[float]:
    return [(c["per_delta"][d]["ratio_mean"] - 1) * c["per_delta"][d]["A"] for c in cells for d in deltas]


def sample_sd(values: list[float]) -> float:  # divides by n - 1
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


checked = 0
for name, cells in (
    ("implied_overshoot_all", targets["cells"]),
    ("implied_overshoot_constant_cohort", targets["cells_constant_cohort"]),
):
    values = implied_overshoots(cells)
    assert len(values) == targets[name]["n"] and close(sum(values) / len(values), targets[name]["mean"])
    assert close(sample_sd(values), targets[name]["sd"], 1e-6)
    checked += 1
renewal = targets["renewal_prediction"]
assert close(sum(renewal["per_cell"]) / len(renewal["per_cell"]), renewal["mean"])
assert close(sample_sd(renewal["per_cell"]), renewal["sd"], 1e-6)
checked += 1
smaller_rung = next(c for c in targets["cells"] if c["rung"] == "1.5B" and c["seed"] == 0)

confidence_numbers = {
    "_in": "confidence-target-sweep-real-chains",
    "implied_overshoot_chains_uncensored_at_every_target": {
        "at": ["seed and target gives", "nats on the lower block"],
        "mean": targets["implied_overshoot_constant_cohort"]["mean"],
        "sd": targets["implied_overshoot_constant_cohort"]["sd"],
    },
    "implied_overshoot_all_uncensored_chains": {
        "at": "the average is",
        "mean": targets["implied_overshoot_all"]["mean"],
        "sd": targets["implied_overshoot_all"]["sd"],
    },
    "censored_share_smaller_rung_first_seed": {
        "_in": ["confidence-target-sweep-real-chains", "sec:exp-rate", "sec:supp-stop-readings"],
        "at": "The censored share rises from",
        "largest_target": smaller_rung["per_delta"][deltas[0]]["censored_frac"],
        "smallest_target": smaller_rung["per_delta"][deltas[-1]]["censored_frac"],
    },
    "implied_overshoot_both_sets_of_chains": {
        "at": "the implied constant moves from",
        "all_uncensored_chains": targets["implied_overshoot_all"]["mean"],
        "chains_uncensored_at_every_target": targets["implied_overshoot_constant_cohort"]["mean"],
    },
    "positive_step_statistic": {"at": "The statistic is", "mean": renewal["mean"], "sd": renewal["sd"]},
    "log_two": {"at": "Its proximity to", "value": targets["implied_overshoot_all"]["log2"]},
}
print(f"standard deviations checked: {checked}, values: {len(confidence_numbers) - 1}")

# %% [markdown]
# ## The chains and the score increments the confidence-target sweep sets aside
#
# The stored chains of the sweep give, for each combination of scale and seed, every chain's per-step scores and the step
# at which the sequential test crosses the boundary at each target. They also give whether the chain is censored there,
# and a per-chain field with the relative entropy of the score to a coin flip. At each target the sweep keeps an
# uncensored chain whose drift, the mean log-likelihood-ratio increment over the stopped prefix, is positive. The count
# kept is checked against the stored summary, and the share of uncensored chains set aside is read per rung, lowest and
# highest over its seeds and targets. The positive-step statistic keeps the positive increments over all chains. Its
# value is checked against the stored summary, and the share of increments set aside is read per rung, lowest and highest
# over its two seeds. Both shares are written in percent. The ratio of the evidence at the stop to the boundary is also
# recomputed with the coin-flip field in place of the drift, averaged over the kept chains of each combination and then
# over the sixteen combinations.

# %%
with gzip.open(RES / "shared_chains" / "two_scale_chains.jsonl.gz", "rt") as handle:
    sweep_chains = [json.loads(line) for line in handle if line.strip()]
assert [c["cell_id"] for c in sweep_chains] == [c["cell_id"] for c in targets["cells"]]


def clipped_log_odds(p: float) -> float:  # each score is clipped to [0.0001, 0.9999] as the sweep does
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


chains_set_aside: dict[str, list[float]] = {}
increments_set_aside: dict[str, list[float]] = {}
coin_flip_ratios = []
other_exclusions = 0
for chains, stored, statistic in zip(sweep_chains, targets["cells"], renewal["per_cell"], strict=True):
    trajectories = chains["trajectory"]
    for delta in deltas:
        per_delta = stored["per_delta"][delta]
        uncensored = [r for r in trajectories if not r["censored"][delta]]
        assert close(1 - len(uncensored) / len(trajectories), per_delta["censored_frac"])
        kept, ratios = 0, []
        for r in uncensored:
            t = r["sprt_cross"][delta]
            if t is None or t <= 0 or len(r["p_t"]) < t:
                other_exclusions += 1
                continue
            drift = sum(clipped_log_odds(p) for p in r["p_t"][:t]) / t
            if math.isfinite(drift) and drift > 0:
                kept += 1
                ratios.append(t * r["k_mean"] / per_delta["A"])
        assert kept == per_delta["n"], (stored["cell_id"], delta, kept, per_delta["n"])
        chains_set_aside.setdefault(stored["rung"], []).append(100 * (1 - kept / len(uncensored)))
        coin_flip_ratios.append(sum(ratios) / len(ratios))
    increments = [clipped_log_odds(p) for r in trajectories for p in r["p_t"]]
    positive = [x for x in increments if x > 0]
    assert close(sum(x * x for x in positive) / (2 * sum(positive)), statistic)
    increments_set_aside.setdefault(stored["rung"], []).append(100 * (1 - len(positive) / len(increments)))

smaller = smaller_rung["rung"]
larger = next(rung for rung in chains_set_aside if rung != smaller)
set_aside_numbers = {
    "_in": "confidence-target-sweep-real-chains",
    "percent_of_uncensored_chains_set_aside_for_nonpositive_drift": {
        "at": ["nonpositive", "1.5b rung"],
        "smaller_rung_lowest": min(chains_set_aside[smaller]),
        "smaller_rung_highest": max(chains_set_aside[smaller]),
        "larger_rung_lowest": min(chains_set_aside[larger]),
        "larger_rung_highest": max(chains_set_aside[larger]),
    },
    "percent_of_score_increments_set_aside_as_nonpositive": {
        "at": ["restriction", "overall mean drift"],
        "smaller_rung_lowest": min(increments_set_aside[smaller]),
        "smaller_rung_highest": max(increments_set_aside[smaller]),
        "larger_rung_lowest": min(increments_set_aside[larger]),
        "larger_rung_highest": max(increments_set_aside[larger]),
    },
    "ratio_with_the_coin_flip_field_in_place_of_the_drift": {
        "at": "ratio near",
        "value": sum(coin_flip_ratios) / len(coin_flip_ratios),
    },
}
print(f"chains: {sum(len(c['trajectory']) for c in sweep_chains)}, combinations: {len(coin_flip_ratios)}, "
      f"uncensored chains without a usable crossing: {other_exclusions}")
print({rung: [round(v, 3) for v in values] for rung, values in chains_set_aside.items()})
print({rung: [round(v, 3) for v in values] for rung, values in increments_set_aside.items()})
print(f"coin-flip ratio: mean over combinations {set_aside_numbers['ratio_with_the_coin_flip_field_in_place_of_the_drift']['value']:.4f}, "
      f"range {min(coin_flip_ratios):.4f} to {max(coin_flip_ratios):.4f}")

# %% [markdown]
# ## The same quantities where other parts of the paper restate them
#
# The appendix on the live loop restates the cached panel's saving: the share of steps the InfoSat stop
# saves against fixed length at a matched budget, pooled and on the competition problems, read from
# `../results/allocation/information_saturation_stop_demerged.json`. The main text's paragraph on the stop as a
# controller restates the live loop's tokens, the summary of the real-chain findings restates the live loop's saving
# of tokens, and the overview of the experiments restates the panel's chain lengths.

# %%
saturation = {r["stratum"]: r for r in read("allocation/information_saturation_stop_demerged.json")["grid_rows"]}
saving_pooled = saturation["all"]["infosat_token_saving_vs_fixed_frac"]
saving_competition = saturation["math"]["infosat_token_saving_vs_fixed_frac"]
assert close(twelve["ledger_minus_random"], twelve["ledger"] - twelve["random_order"])

restated_in_the_appendix = {
    "cached_panel_share_saved_in_the_live_loop_appendix": {
        "_in": "ledger-controllers-live-loop",
        "at": ["vs-fixed-length}", "pooled"],
        "pooled_extra_share_charged_to_the_stop": -saving_pooled,
        "competition_problems_share_saved": saving_competition,
    },
}
restated_in_the_summary = {
    "_in": "sec:eval-real-summary",
    "live_loop_share_of_tokens_saved": {
        "at": "generate-score-stop loop",
        "value": live["token_saving_infosat_vs_fixed"],
    },
}
restated_in_the_main_text = {
    "_in": "sec:exp-realm",
    "live_loop_tokens": {
        "_in": ["sec:exp-realm", "sec:controller"],
        "at": ["policy spends", "smaller open model"],
        "share_saved_against_fixed_length": live["token_saving_infosat_vs_fixed"],
        "ledger_adaptive_per_problem": live["mean_infosat_tokens_per_problem"],
        "fixed_length_per_problem": live["mean_fixed_tokens_per_problem"],
    },
    "cached_panel_share_saved": {
        "at": ["on the cached panel", "pooled"],
        "pooled_extra_share_charged_to_the_stop": -saving_pooled,
        "competition_problems_share_saved": saving_competition,
    },
}
restated_chain_lengths = {
    "_in": "sec:experiments",
    "mean_emitted_chain_length": {
        "at": ["grows with difficulty", "generator configurations"],
        "grade_school_pooled_over_generators": panel["gsm8k"]["mean_chain_len"],
        "competition": panel["math"]["mean_chain_len"],
    },
}

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "allocation_by_the_information_rate": allocation_numbers,
    "re_probing_at_a_real_change_of_workload": changepoint_numbers,
    "live_generate_score_stop_loop": loop_numbers,
    "real_panel_profile_and_chain_lengths": scale_numbers,
    "overshoot_across_confidence_targets": confidence_numbers,
    "chains_and_increments_the_confidence_sweep_sets_aside": set_aside_numbers,
    "restated_in_the_appendix": restated_in_the_appendix,
    "restated_in_the_summary_of_the_real_chain_findings": restated_in_the_summary,
    "restated_in_the_live_loop_appendix": restated_in_the_main_text,
    "restated_chain_lengths": restated_chain_lengths,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}, values: {sum(len(group) - 1 for group in numbers.values())}")
