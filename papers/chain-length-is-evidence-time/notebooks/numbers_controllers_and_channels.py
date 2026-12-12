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
# # Numbers: the stop against fixed length and the change of workload
#
# This notebook computes, at full precision, numbers about three readings of the cached real reasoning panel. The panel
# has 350 problems, 250 grade-school and 100 competition problems, each with eight chains.
#
# 1. The change of workload between the grade-school and the competition problems, read on recalibrated scores at a
#    confidence target of 0.2 with every step of each committed chain counted. The values are each segment's share of
#    problems solved at some budget, its mean cost per solved problem and its solves per funded step. They also include
#    the share of the panel's chains the stop leaves without a verdict (censored), and the solved fraction every arm
#    meets once the budget stops binding. Each value is read once with undecided labels counted wrong and once with them
#    counted right.
# 2. The InfoSat stop against fixed length on recalibrated scores over all 350 problems at the matched
#    budget, under both label counts, with a bias-corrected and accelerated interval of the difference from 20,000
#    resamples. It also includes the median over 100 random tuning and evaluation splits of the extra steps the stop is
#    charged when the chains that supply its answers count at full length, on recalibrated and on raw scores.
# 3. On raw scores over the 350 problems: the censored share of the panel's chains, and the stop against fixed length
#    problem by problem at every budget of the sweep, with the exact McNemar test at a budget of 28 steps.
#
# It reads the independent re-derivation of the cached-panel re-analysis,
# `../results/allocation/reanalysis_independent_port.json`. Its `configs` list names each reading: the grouping by key
# or by problem, the score reading, the confidence target, the label count and the step charge. It also reads the
# re-analysis under the full-chain charge `../results/allocation/reanalysis_full_chain_charge_demerged.json.gz`, the
# stored summary of the InfoSat stop `../results/allocation/information_saturation_stop_demerged.json`,
# and the stored chains of the panel `../results/shared_chains/real_panel_chains.jsonl.gz`.
#
# Every value is a stored value except the paired comparison at each budget on raw scores, recomputed from the stored
# chains and checked against the stored summary at two budgets. Each value is written with the label of the part of the
# paper that reports its analysis (`_in`) and, where that part prints other numbers, the words just before the number
# (`at`), so that it is compared only with the number printed after those words. The output is
# `../results/numbers_controllers_and_channels.json`. It runs on a CPU in a few seconds.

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
OUT = RES / "numbers_controllers_and_channels.json"


def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def read(name: str) -> dict:
    return json.loads((RES / name).read_text())


port = read("allocation/reanalysis_independent_port.json")
readings = {c["name"]: c for c in port["configs"]}
results = port["results"]


def reading_of(name: str) -> tuple:
    c = readings[name]
    return c["grouping"], c["reading"], c["delta"], c["labels"], c["charge"]


# Recalibrated scores at a confidence target of 0.2, every chain step charged, undecided labels counted wrong (lo) and
# counted right (hi); raw scores at the run's own boundary, likewise by problem and with the full-chain charge.
LO, HI, RAW, RAW_STOP_CHARGE = "R20lo", "R20hi", "DFlo", "D0"
assert reading_of(LO) == ("demerged", "R2LR", 0.2, "v2lo", "full")
assert reading_of(HI) == ("demerged", "R2LR", 0.2, "v2hi", "full")
assert reading_of(RAW) == ("demerged", "R3", 0.05, "v2lo", "full")
assert reading_of(RAW_STOP_CHARGE) == ("demerged", "R3", 0.05, "panel", "stop")
print({name: reading_of(name) for name in (LO, HI, RAW)})

# %% [markdown]
# ## The change of workload on recalibrated scores
#
# For each segment the stored reading has the problem count, the number and share of problems solved at some budget,
# the mean cost of a solved problem, and the solves per funded step, which is the reciprocal of that mean cost. It
# also names the segment each reading finds harder, and gives the solved fraction of the whole panel once the budget
# stops binding, where every arm meets the oracle. The censored share is the share of all chains whose evidence
# never reaches the boundary.

# %%
segments = {name: results[name]["changepoint_allocation_real"] for name in (LO, HI)}
for name, seg in segments.items():
    assert seg["gsm8k"]["n"] + seg["math"]["n"] == 350
    for part in ("gsm8k", "math"):
        assert close(seg[part]["yield"], 1 / seg[part]["cond_cost_mean"])
        assert close(seg[part]["solvable_frac"], seg[part]["n_solvable"] / seg[part]["n"])
# The readings name the competition segment the harder one at every recalibrated target, under both label counts.
recalibrated = [name for name, c in readings.items() if c["reading"] == "R2LR"]
assert len(recalibrated) == 6
for name in recalibrated:
    seg = results[name]["changepoint_allocation_real"]
    assert not seg["readings_disagree"]
    assert seg["harder_by_yield"] == seg["harder_by_conditional_cost"] == seg["harder_by_unsolvable_share"] == "math"
censored = results[LO]["stop_profile"]["censored_share_all"]
assert close(censored, results[HI]["stop_profile"]["censored_share_all"])

lo, hi = segments[LO], segments[HI]
workload_numbers = {
    "_in": ["changepoint-allocation-real-workload", "sec:supp-allocator-readings"],
    "segments_with_undecided_labels_counted_wrong": {
        "at": ["undecided labels counted wrong,", "solved at some budget", "conditional cost of",
               "steps per solved problem"],
        "grade_school_share_solved_at_some_budget": lo["gsm8k"]["solvable_frac"],
        "competition_share_solved_at_some_budget": lo["math"]["solvable_frac"],
        "grade_school_cost_per_solved_problem": lo["gsm8k"]["cond_cost_mean"],
        "competition_cost_per_solved_problem": lo["math"]["cond_cost_mean"],
    },
    "segments_with_undecided_labels_counted_right": {
        "at": "counted right the shares are",
        "grade_school_share_solved_at_some_budget": hi["gsm8k"]["solvable_frac"],
        "competition_share_solved_at_some_budget": hi["math"]["solvable_frac"],
        "grade_school_cost_per_solved_problem": hi["gsm8k"]["cond_cost_mean"],
        "competition_cost_per_solved_problem": hi["math"]["cond_cost_mean"],
    },
    "solves_per_funded_step_with_undecided_labels_counted_wrong": {
        "at": "Solves per funded step,",
        "grade_school": lo["gsm8k"]["yield"],
        "competition": lo["math"]["yield"],
    },
    "solved_fraction_once_the_budget_stops_binding": {
        "at": "meet the oracle at",
        "undecided_labels_counted_wrong": lo["ceiling_solvable_share_all"],
        "undecided_labels_counted_right": hi["ceiling_solvable_share_all"],
    },
}
for key, value in workload_numbers.items():
    if key != "_in":
        print(key, {k: v for k, v in value.items() if k != "at"})
print(f"censored share at a target of 0.2: {censored:.6f}")

# %% [markdown]
# ## The stop against fixed length over all problems, and the steps it is charged
#
# The stored re-derivation runs the stop over all 350 problems at the matched budget and stores both solved fractions
# and the difference with its interval, as a triple of the point value and the interval's ends. Over 100 random tuning
# and evaluation splits it stores the 2.5th, 50th and 97.5th percentiles of the share by which the stop's steps exceed
# fixed length's when the chains that supply the stop's answers count at full length. On raw scores that share does not
# depend on the label count or on the step charge, so the two raw readings give the same percentiles.
#
# The comparison with undecided labels counted wrong is written a second time under the label of the main text's
# paragraph on the stop as a controller, and the raw-score share a second time on its own, each with other words before
# the number.

# %%
full = {name: results[name]["information_saturation_stop"]["all_problems"] for name in (LO, HI)}
for name, row in full.items():
    assert row["n"] == 350
    triple = row["delta_bca20000"]
    assert close(triple[0], row["solved_infosat"] - row["solved_fixed"])
    assert triple[1] <= triple[0] <= triple[2]
spread = {name: results[name]["information_saturation_stop"]["split_spread"] for name in (LO, RAW, RAW_STOP_CHARGE)}
assert all(s["n_splits"] == 100 for s in spread.values())
increase_recalibrated = spread[LO]["full_increase_p2.5_p50_p97.5"][1]
increase_raw = spread[RAW]["full_increase_p2.5_p50_p97.5"][1]
assert close(increase_raw, spread[RAW_STOP_CHARGE]["full_increase_p2.5_p50_p97.5"][1])


def stop_against_fixed(row: dict) -> dict:
    triple = row["delta_bca20000"]
    return {"stop": row["solved_infosat"], "fixed_length": row["solved_fixed"], "difference": triple[0],
            "ci": [triple[1], triple[2]]}


controller_numbers = {
    "stop_against_fixed_length_undecided_labels_counted_wrong": {
        "_in": ["infosat-controller-vs-fixed-length", "sec:controller"],
        "at": ["the stop solves", "fixed length's", "the difference is", "with interval"],
        **stop_against_fixed(full[LO]),
    },
    "stop_against_fixed_length_undecided_labels_counted_wrong_in_the_main_text": {
        "_in": "sec:controller",
        "at": ["$\\delta = 0.2$ it solves", "$350$ problems against", "the difference is", "with interval"],
        **stop_against_fixed(full[LO]),
    },
    "stop_against_fixed_length_undecided_labels_counted_right": {
        "_in": "infosat-controller-vs-fixed-length",
        "at": ["the stop solves", "the difference is", "with interval"],
        **stop_against_fixed(full[HI]),
    },
    "censored_share_at_a_target_of_0_2": {
        "_in": [
            "changepoint-allocation-real-workload", "infosat-controller-vs-fixed-length", "sec:supp-allocator-readings"
        ],
        "at": ["at this $\\delta$,", "censored share is"],
        "value": censored,
    },
    "median_extra_steps_charged_over_100_splits": {
        "_in": ["infosat-controller-vs-fixed-length", "sec:controller"],
        "at": ["takes a median of", "median increase is"],
        "recalibrated_scores": increase_recalibrated,
        "raw_scores": increase_raw,
    },
    "median_extra_steps_charged_on_raw_scores_in_the_main_text": {
        "_in": "infosat-controller-vs-fixed-length",
        "at": "recalibrated scores at $\\delta = 0.2$",
        "value": increase_raw,
    },
}
for key, value in controller_numbers.items():
    print(key, {k: v for k, v in value.items() if k not in ("at", "_in")})

# %% [markdown]
# ## Raw scores over the 350 problems
#
# The censored share on raw scores is stored by the re-analysis under the full-chain charge, per producer cell and over
# all chains; the independent re-derivation stores the same share. The stored summary of the InfoSat
# stop stores, on the evaluation half of the 350 problems, the stop's and fixed length's solved fractions and the
# percentile interval of their difference at two budgets. The paired comparison at every budget of the sweep is
# recomputed here, problem by problem, from the stored chains of the panel,
# `../results/shared_chains/real_panel_chains.jsonl.gz`.
#
# A problem is a generation run and the problem's index in that run's draw. The three runs are stored one after the
# other (7B grade-school, 7B competition, 1.5B grade-school), so a grade-school chain stored after the first competition
# chain belongs to the 1.5B run, and every problem then has eight chains with one reference answer, which is checked.
# The evidence of a chain is the running sum of log(p_t / 0.5), each score clipped to [0.0001, 0.9999]; a chain stops
# when its magnitude reaches log 19, and a chain that ends first takes the sign of its last value as its verdict. The
# stop attempts a problem's chains in stored order within the remaining budget and commits to the first chain with an
# upward verdict, else to the last chain attempted; fixed length answers with the problem's first chain. The evaluation
# half is the second half of a seeded permutation of the sorted problem names, as in the stored run. The recomputed
# solved fractions at the two stored budgets, and the interval at 28 steps (seed 1, 2,000 resamples), are checked against
# the stored summary. The exact McNemar p-value is twice the binomial tail at one half of the problems gained and lost.

# %%
import numpy as np  # noqa: E402

with gzip.open(RES / "allocation" / "reanalysis_full_chain_charge_demerged.json.gz") as fh:
    full_charge = json.load(fh)
raw_censored = full_charge["corrections"]["censoring"]["all"]["censored_share"]
assert close(raw_censored, results["M0"]["stop_profile"]["censored_share_all"])

summary = read("allocation/information_saturation_stop_demerged.json")
pooled = next(r for r in summary["grid_rows"] if r["stratum"] == "all")

A_RAW = math.log(19.0)
GRID = (4, 6, 8, 10, 12, 16, 20, 28, 40, 60, 100)
TAG = {"first": "c1", "math": "c2", "second": "c3"}

rows_by_key: dict[tuple[str, int], list[tuple[int, dict]]] = {}
first_math_row = None
with gzip.open(RES / "shared_chains" / "real_panel_chains.jsonl.gz", "rt") as fh:
    for i, line in enumerate(line for line in fh if line.strip()):
        r = json.loads(line)
        if first_math_row is None and r["q_id"].startswith("math_"):
            first_math_row = i
        rows_by_key.setdefault((r["q_id"], int(r["chain_id"])), []).append((i, r))
problems: dict[str, list[dict]] = {}
for (q_id, _chain), rows in rows_by_key.items():
    parts, cur, prev = [], [], -1
    for i, r in rows:
        if int(r["step_t"]) <= prev and cur:
            parts.append(cur)
            cur = []
        cur.append((i, r))
        prev = int(r["step_t"])
    parts.append(cur)
    dataset, index = q_id.split("_")
    for part in parts:
        run = "math" if dataset == "math" else ("first" if part[0][0] < first_math_row else "second")
        problems.setdefault(f"{dataset}_{TAG[run]}_{int(index):03d}", []).append({
            "p": np.array([float(r["p_t"]) for _, r in part]),
            "correct": bool(part[-1][1]["final_correct"]),
            "gold": str(part[-1][1]["gold"]),
        })
assert len(problems) == 350 and all(len(v) == 8 and len({c["gold"] for c in v}) == 1 for v in problems.values())


def stop_at(p: np.ndarray, budget: int) -> tuple[int, int]:
    walk = np.cumsum(np.log(np.clip(p, 1e-4, 1 - 1e-4) / 0.5))
    cap = min(len(p), budget)
    for t in range(cap):
        if abs(walk[t]) >= A_RAW:
            return t + 1, (1 if walk[t] > 0 else -1)
    if cap == 0:
        return 0, 0
    return cap, (1 if walk[cap - 1] > 0 else -1)


def stop_solves(chains: list[dict], budget: int) -> bool:
    spent, last = 0, None
    for c in chains:
        if budget - spent <= 0:
            break
        steps, verdict = stop_at(c["p"], budget - spent)
        spent += steps
        last = c["correct"]
        if verdict >= 1:
            return c["correct"]
    return bool(last) if last is not None else False


def percentile_interval(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 2000) -> list[float]:
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n_boot, len(a)))
    d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


names = sorted(problems)
order = np.random.default_rng(0).permutation(len(names))
evaluation = [names[i] for i in order[len(names) // 2:]]
assert len(evaluation) == pooled["n_eval_problems"] == 175
fixed = np.array([1.0 if problems[q][0]["correct"] else 0.0 for q in evaluation])
per_budget = {}
for budget in GRID:
    stop = np.array([1.0 if stop_solves(problems[q], budget) else 0.0 for q in evaluation])
    gained, lost = int(np.sum(stop > fixed)), int(np.sum(stop < fixed))
    discordant = gained + lost
    tail = sum(math.comb(discordant, k) for k in range(min(gained, lost) + 1)) / 2**discordant if discordant else 1.0
    per_budget[budget] = {"stop": float(stop.mean()), "fixed_length": float(fixed.mean()), "gained": gained,
                          "lost": lost, "mcnemar_p": min(1.0, 2 * tail),
                          "interval": percentile_interval(stop, fixed, 1)}
at_28 = per_budget[pooled["best_of_n_feasible_budget"]]
assert pooled["best_of_n_feasible_budget"] == 28
assert close(at_28["stop"], pooled["solved_infosat_at_bon_budget"])
assert close(at_28["fixed_length"], pooled["solved_best_of_n_at_bon_budget"])
assert all(close(a, b) for a, b in zip(at_28["interval"], pooled["delta_infosat_minus_best_of_n_ci"]))
assert close(per_budget[pooled["match_budget"]]["stop"], pooled["solved_infosat_at_match"])
interval_excludes_zero = [b for b, r in per_budget.items() if r["interval"][0] > 0 or r["interval"][1] < 0]

# Charges against the budget, problem by problem. Charged for the full chain whose answer it is credited with, the stop
# pays the steps of the chains it rejected plus the whole committed (or last attempted) chain. Best-of-N draws
# floor(budget / mean chain length) chains, at most eight, and pays their full lengths; the mean chain length is taken
# over the evaluation problems' chains, as in the stored run. The mean charges are checked against the stored curves.


def stop_full_charge(chains: list[dict], budget: int) -> int:
    spent, charge = 0, 0
    for c in chains:
        if budget - spent <= 0:
            break
        steps, verdict = stop_at(c["p"], budget - spent)
        charge = spent + len(c["p"])
        spent += steps
        if verdict >= 1:
            break
    return charge


mean_length = float(np.mean([len(c["p"]) for q in evaluation for c in problems[q]]))
stop_cells = summary["cells"]["infosat_all"]
assert close(mean_length, stop_cells["mean_chain_len"])


def best_of_n_charge(chains: list[dict], budget: int) -> int:
    n = min(int(budget // max(mean_length, 1.0)), len(chains))
    return sum(len(c["p"]) for c in chains[:n])


with gzip.open(RES / "allocation" / "reanalysis_full_chain_charge_demerged.json.gz") as fh:
    full_curves = json.load(fh)["harnesses"]["information_saturation_stop"]["cells"]["infosat_all"]["curves"]
full_stop_tokens = {r["budget"]: r["mean_tokens"] for r in full_curves["infosat"]}
best_of_n_tokens = {r["budget"]: r["mean_tokens"] for r in stop_cells["curves"]["best_of_n"]}
charges = {}
for budget in (28, 100):
    stop_charge = [stop_full_charge(problems[q], budget) for q in evaluation]
    vote_charge = [best_of_n_charge(problems[q], budget) for q in evaluation]
    assert close(float(np.mean(stop_charge)), full_stop_tokens[float(budget)])
    assert close(float(np.mean(vote_charge)), best_of_n_tokens[float(budget)])
    charges[budget] = {"stop_within_budget": sum(x <= budget for x in stop_charge),
                       "best_of_n_over_budget": sum(x > budget for x in vote_charge)}
print("charges against the budget:", charges)

raw_numbers = {
    "censored_share_on_raw_scores": {
        "_in": ["infosat-controller-vs-fixed-length", "tab:changepoint-alloc", "fig:drift-split-dial"],
        "value": raw_censored,
    },
    "paired_comparison_at_28_steps": {
        "_in": "infosat-controller-vs-fixed-length",
        "at": ["problems gained and", "exact McNemar"],
        "gained": at_28["gained"],
        "lost": at_28["lost"],
        "two_sided_p": at_28["mcnemar_p"],
    },
    "budgets_whose_interval_excludes_zero": {
        "_in": "infosat-controller-vs-fixed-length",
        "at": "the interval excludes zero at",
        "value": interval_excludes_zero,
    },
    "evaluation_half_by_dataset": {
        "_in": "infosat-controller-vs-fixed-length",
        "at": "evaluation problems,",
        "grade_school": sum(q.startswith("gsm8k_") for q in evaluation),
        "competition": sum(q.startswith("math_") for q in evaluation),
    },
    "charges_against_the_budget": {
        "_in": "infosat-controller-vs-fixed-length",
        "at": ["within the budget on", "more than the budget on"],
        "stop_charged_in_full_within_100_steps": charges[100]["stop_within_budget"],
        "best_of_n_over_28_steps": charges[28]["best_of_n_over_budget"],
        "best_of_n_over_100_steps": charges[100]["best_of_n_over_budget"],
    },
}
print(f"raw censored share {raw_censored:.6f}")
for budget, r in per_budget.items():
    print(budget, round(r["stop"], 4), round(r["fixed_length"], 4), r["gained"], r["lost"], round(r["mcnemar_p"], 5),
          [round(x, 4) for x in r["interval"]])

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "change_of_workload_on_recalibrated_scores": workload_numbers,
    "stop_against_fixed_length_on_all_problems": controller_numbers,
    "raw_scores_over_the_problems": raw_numbers,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")
