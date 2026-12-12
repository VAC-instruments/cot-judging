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
# # Numbers: the InfoSat stop
#
# This notebook computes, at full precision, numbers about the InfoSat controller on the cached real-PRM
# panel. The controller halts a chain once its evidence reaches the boundary, and it is compared with fixed-length
# chains and with best-of-N self-consistency. The notebook also computes the steps the stop is charged when it pays for
# the full chains whose answers it is credited with.
#
# It reads the stored summary `../results/allocation/information_saturation_stop_demerged.json` with its cells, and the
# stored re-analysis under the full-chain charge `../results/allocation/reanalysis_full_chain_charge_demerged.json.gz`,
# each on raw scores over the 350 problems of the panel, eight chains per problem. Most values are stored values. The
# rest is arithmetic on stored values: the share of steps the stop saves against fixed length, and the extra share of
# steps the stop is charged for full chains.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`), and where that part
# prints other numbers, the words just before the number (`at`), so that it is compared only with the number printed
# there. The output is `../results/numbers_internal_signals.json`. It runs on a CPU in a few seconds.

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
from pathlib import Path  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_internal_signals.json"


def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def read(name: str) -> dict:
    return json.loads((RES / name).read_text())


def read_rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (RES / name).read_text().splitlines() if line.strip()]


# %% [markdown]
# ## The InfoSat stop against fixed-length chains and best-of-N
#
# The controller halts a chain when its evidence reaches the boundary. On the evaluation half of the cached panel, the
# stored summary gives, over all problems and over the grade-school and competition problems apart, the solved fraction
# of the stop and of fixed-length chains at a matched budget. It also gives their paired difference with a percentile
# bootstrap interval, the steps each is charged, and the stop's share of steps saved. At the smallest budget at which
# best-of-N is feasible, it gives the solved fractions of the stop and of best-of-N with their paired difference and
# interval. The stored rows give each policy's solved fraction and steps charged at every budget of the sweep.
# Best-of-N is read at its smallest feasible budget, where it draws a single full chain per problem, and at the largest
# budget. The saving is recomputed from the steps charged, and the summary is checked against the stored rows. A
# second record repeats the two solved fractions at the matched budget.

# %%
stop_summary = read("allocation/information_saturation_stop_demerged.json")
summary = {r["stratum"]: r for r in stop_summary["grid_rows"]}
cells = {cell_id.split("_", 1)[1]: m for cell_id, m in stop_summary["cells"].items()}  # infosat_<stratum>
assert set(summary) == set(cells)
for stratum, row in summary.items():
    cell = cells[stratum]
    for key, value in row.items():
        if isinstance(value, float):
            assert close(value, cell[key]), (stratum, key)
    saving = 1 - cell["mean_tokens_infosat_at_match"] / cell["mean_tokens_fixed_at_match"]
    assert close(saving, row["infosat_token_saving_vs_fixed_frac"])

pooled, competition = summary["all"], summary["math"]
pooled_cell = cells["all"]
curves = {name: {c["budget"]: c for c in curve} for name, curve in pooled_cell["curves"].items()}
first_budget = float(pooled["best_of_n_feasible_budget"])
largest_budget = max(curves["best_of_n"])
feasible = sorted(b for b, c in curves["best_of_n"].items() if c["feasible_frac"] > 0)
assert feasible[0] == first_budget
at_first, at_largest = curves["best_of_n"][first_budget], curves["best_of_n"][largest_budget]
assert close(at_first["solved_frac"], pooled["solved_best_of_n_at_bon_budget"])
assert close(curves["infosat"][first_budget]["solved_frac"], pooled["solved_infosat_at_bon_budget"])
assert close(curves["infosat"][pooled["match_budget"]]["mean_tokens"], pooled_cell["mean_tokens_infosat_at_match"])

stop_numbers = {
    "_in": "infosat-controller-vs-fixed-length",
    "evaluation_problems": {
        "all": pooled["n_eval_problems"],
        "grade_school": summary["gsm8k"]["n_eval_problems"],
        "competition": competition["n_eval_problems"],
    },
    "solved_fraction_at_a_matched_budget": {
        "stop": pooled["solved_infosat_at_match"],
        "fixed_length": pooled["solved_fixed_at_match"],
    },
    "stop_minus_fixed_length_at_a_matched_budget": {
        "value": pooled["delta_infosat_minus_fixed"],
        "ci": pooled["delta_infosat_minus_fixed_ci"],
    },
    "steps_charged_at_a_matched_budget": {
        "stop": pooled_cell["mean_tokens_infosat_at_match"],
        "fixed_length": pooled_cell["mean_tokens_fixed_at_match"],
        "share_saved_by_the_stop": pooled["infosat_token_saving_vs_fixed_frac"],
    },
    "extra_share_charged_to_the_stop": -pooled["infosat_token_saving_vs_fixed_frac"],
    "share_saved_on_competition_problems": competition["infosat_token_saving_vs_fixed_frac"],
    "at_the_smallest_feasible_best_of_n_budget": {
        "budget": first_budget,
        "stop_solved": pooled["solved_infosat_at_bon_budget"],
        "best_of_n_solved": pooled["solved_best_of_n_at_bon_budget"],
        "difference": pooled["delta_infosat_minus_best_of_n"],
        "ci": pooled["delta_infosat_minus_best_of_n_ci"],
        "best_of_n_steps_one_full_chain_per_problem": at_first["mean_tokens"],
    },
    "at_the_largest_budget": {
        "budget": largest_budget,
        "best_of_n_solved": at_largest["solved_frac"],
        "stop_solved": curves["infosat"][largest_budget]["solved_frac"],
        "best_of_n_steps": at_largest["mean_tokens"],
    },
}
stop_numbers_in_the_main_text = {
    "_in": "infosat-controller-vs-fixed-length",
    "solved_fraction_at_a_matched_budget_restated": {
        "at": "fixed-length accuracy",
        "stop": pooled["solved_infosat_at_match"],
        "fixed_length": pooled["solved_fixed_at_match"],
    },
}
print(f"strata: {len(summary)}, budgets in the sweep: {len(curves['infosat'])}, values: {len(stop_numbers) - 1}")

# %% [markdown]
# ## The InfoSat stop charged for the full chains it is credited with
#
# The stop is credited with the final answer of the full chain, while the summary above charges it only for the steps
# before it fires. The stored re-analysis under the full-chain charge charges every policy for the full chains whose
# answers it is credited with. Its solved fractions and differences equal those above, which is checked; only the steps
# charged change. Over all problems it gives the steps charged to the stop and to fixed length at the matched budget,
# and the stop's steps at every budget of the sweep, read here at the smallest budget at which best-of-N is feasible.
# Fixed length is charged its first chain in full, the same chain best-of-N draws at that budget, so the two charges
# are equal, which is checked. The extra share of steps charged to the stop is recomputed from the two charges and
# checked against the stored saving, which is its negative. A second record repeats that share.

# %%
full_charge = json.loads(gzip.decompress((RES / "allocation/reanalysis_full_chain_charge_demerged.json.gz").read_bytes()))
assert full_charge["meta"]["cfg"]["charge"] == "full"
full_stop = full_charge["harnesses"]["information_saturation_stop"]
full_cell = full_stop["cells"]["infosat_all"]
full_row = {r["stratum"]: r for r in full_stop["grid_rows"]}["all"]
for key in (
    "solved_infosat_at_match",
    "solved_fixed_at_match",
    "solved_infosat_at_bon_budget",
    "solved_best_of_n_at_bon_budget",
    "delta_infosat_minus_fixed",
    "delta_infosat_minus_best_of_n",
):
    assert close(full_cell[key], pooled[key]) and close(full_row[key], pooled[key]), key
full_curve = {c["budget"]: c for c in full_cell["curves"]["infosat"]}
assert close(full_curve[pooled["match_budget"]]["mean_tokens"], full_cell["mean_tokens_infosat_at_match"])
assert close(full_cell["mean_tokens_fixed_at_match"], at_first["mean_tokens"])
extra_share = full_cell["mean_tokens_infosat_at_match"] / full_cell["mean_tokens_fixed_at_match"] - 1
assert close(-extra_share, full_cell["infosat_token_saving_vs_fixed_frac"])
assert close(-extra_share, full_row["infosat_token_saving_vs_fixed_frac"])

full_charge_numbers = {
    "_in": "infosat-controller-vs-fixed-length",
    "steps_charged_for_full_chains_at_a_matched_budget": {
        "stop": full_cell["mean_tokens_infosat_at_match"],
        "fixed_length": full_cell["mean_tokens_fixed_at_match"],
        "extra_share_charged_to_the_stop": extra_share,
    },
    "stop_steps_charged_for_full_chains_at_the_smallest_feasible_best_of_n_budget": full_curve[first_budget][
        "mean_tokens"
    ],
}
full_charge_numbers_in_the_main_text = {
    "_in": "infosat-controller-vs-fixed-length",
    "extra_share_of_steps_charged_to_the_stop_for_full_chains": {
        "at": "full chains whose answers",
        "value": extra_share,
    },
}
print(f"extra share charged to the stop for full chains: {extra_share:.5f}")

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "information_saturation_stop": stop_numbers,
    "information_saturation_stop_in_the_main_text": stop_numbers_in_the_main_text,
    "information_saturation_stop_charged_for_full_chains": full_charge_numbers,
    "information_saturation_stop_charged_for_full_chains_in_the_main_text": full_charge_numbers_in_the_main_text,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}, values: {sum(len(group) - 1 for group in numbers.values())}")
