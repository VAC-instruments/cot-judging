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
# # Numbers: the value of ordering by the metered rate
#
# This notebook computes, at full precision, numbers about what ordering problems by their metered information rate
# is worth to a budgeted allocator once the cost of the probe is counted.
#
# It reads the stored summary `../results/allocation/budgeting_value_under_shift_demerged.json` (on raw scores over the
# 350 problems of the cached panel, eight chains per problem), and the stored run on the same panel under the held-out
# recalibration (`../results/allocation/repaired_panel_*`). Most values are stored values. The rest is arithmetic on
# stored values: the budgets per problem at which every solvable problem is funded with and without the probe, the
# probe's share of the bill, and extremes over budgets and solve targets. It also gives the largest exploration spend
# at which the metered order still solves as many problems as an unprobed random order, computed from the stored
# per-problem table.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`) and with the words
# just before the number (`at`), so that it is compared only with the number printed after those words. The output is
# `../results/numbers_budgeting_selection_censoring.json`. It runs on a CPU in a few seconds.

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

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_budgeting_selection_censoring.json"

def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))

def read(name: str) -> dict:
    return json.loads((RES / "allocation" / name).read_text())


# %% [markdown]
# ## What ordering by the metered rate is worth once its probe is paid for
#
# The allocator walks a priority order and funds each solvable problem's full solve cost if that cost still fits in the
# remaining budget. In the stored summary the total budget per problem is swept on the 350 problems, with every arm in
# each cell (its second sweep, over the problems with eight chains, repeats the first, since every problem has eight).
# The metered order pays for a three-step probe out of the same budget. The other arms are a random order with and
# without that probe, uniform allocation and the difficulty oracle, which orders problems by their cost to solve. Each
# margin over the random order is given with a bias-corrected and accelerated interval resampled over problems.
#
# The two thresholds are the budgets per problem at which every solvable problem is funded, without and with the probe:
# the bill over the number of problems, and the bill plus the probe over the number of problems. Between them lie the
# budgets that bind only the arms paying for the probe.
#
# The paper reads the margins under the held-out recalibration (a later section). Of this run, on raw scores, the
# notebook also gives the probe's cost per problem, the largest solved fraction any budget reaches, and the range over
# the solve targets of the steps the ordering saves over a random order, against the probe's total. Those savings are
# the random order's mean spend less the metered order's spend with its probe stripped.

# %%
budgeting = read("budgeting_value_under_shift_demerged.json")["cells"]
panel = budgeting["sweep_all"]["by_probe_depth"]["3"]
n, bill, probe = panel["n_problems"], panel["bill"], panel["probe_total"]
assert close(panel["release_point_probe_free"], bill / n)
assert close(panel["release_point_metered"], (bill + probe) / n)
probe_per_problem = probe / n
assert all(close(r["break_even_probe"]["actual_per_problem"], probe_per_problem) for r in panel["grid"])

binding = [r for r in panel["grid"] if r["binding_probe_free"]]
band = [r for r in panel["grid"] if r["dead_band"]]
assert all(r["binding_metered"] and not r["binding_probe_free"] for r in band)

single = budgeting["sweep_clean"]["by_probe_depth"]["3"]
assert single["n_problems"] == n  # every problem has eight chains, so the second sweep is the first
dual = budgeting["dual_spend_to_target"]["all"]["3"]
ordering_saving = [
    dual[t]["random_order"]["mean"] - dual[t]["meter_uncharged"] for t in sorted(dual) if dual[t]["reachable"]
]
assert all(close(dual[t]["meter"] - dual[t]["meter_uncharged"], probe) for t in dual if dual[t]["reachable"])

budgeting_numbers = {
    "_in": "sec:allocator",
    "probe_steps_per_problem": {"at": "the probe deployed here costs", "value": probe_per_problem},
    "largest_reachable_solved_fraction": {
        "at": "permutations, and",
        "value": budgeting["dual_spend_to_target"]["all_max_reachable_frac"],
    },
    "ordering_saving_over_random_order_range_and_probe_total": {
        "at": ["advantage over a random order is between", "against a probe of"],
        "smallest_and_largest_saving": [min(ordering_saving), max(ordering_saving)],
        "probe_total": probe,
    },
}
print(
    f"budgets: {len(panel['grid'])} ({len(binding)} binding without the probe), "
    f"values: {len(budgeting_numbers) - 1}"
)

# %% [markdown]
# The main text's section on the allocator reads the same sweep at the three-step probe: the two budgets per problem at
# which the slack reaches zero, without and with the probe, and the solved fraction every order meets above them, which
# is the share of problems solvable at any budget. Above each zero-slack budget the orders are checked to meet that
# share exactly.

# %%
solvable_share = panel["n_solvable"] / n
above_unprobed = [r for r in panel["grid"] if r["budget_mult"] > bill / n]
above_metered = [r for r in panel["grid"] if r["budget_mult"] > (bill + probe) / n]
assert all(close(r["oracle_cost"], solvable_share) and close(r["random_order"], solvable_share) for r in above_unprobed)
assert all(close(r["meter"], solvable_share) and close(r["random_order_probed"], solvable_share) for r in above_metered)
allocator_numbers = {
    "_in": "sec:allocator",
    "zero_slack_budgets_per_problem": {
        "at": ["slack reaches zero at", "unprobed orders and at"],
        "unprobed_orders": bill / n,
        "orders_paying_for_the_probe": (bill + probe) / n,
    },
    "solved_fraction_above_zero_slack": {"at": "difficulty oracle's", "value": solvable_share},
}
print(f"zero slack at {bill / n!r} and {(bill + probe) / n!r}; solvable share {solvable_share!r}")

# %% [markdown]
# ## The value of ordering under the held-out recalibration
#
# The paper reads the same panel of 350 problems with eight chains each under the held-out recalibration at the stop
# of $\delta = 0.2$, and each committed chain is counted in full. A chain whose answer has no correctness label is
# undecided; every value is given with undecided chains read as wrong and again read as right (the stored run's
# configurations `R20lo` and `R20hi`).
#
# The stored run summary `../results/allocation/repaired_panel_allocation_summary.json` gives, for each reading, the
# bill to fund every solvable problem, the probe totals at one, two and three steps, the slack and uniform
# allocation's solved fraction at each budget, and the arms at the budgets where every order ties. It also gives the
# margins of the metered order over a random order with and without the probe (each with its interval) and the spend
# to reach four solved fractions. `repaired_panel_allocation_cells.jsonl` gives each cell's point values (the arms'
# solved fractions and the random orders' means over 10,000 permutations), and `repaired_panel_problem_tables.json`
# gives the per-problem solve cost, probe cost and confidence bound.
#
# Break-even is the largest exploration spend that leaves the metered order solving at least as many problems as an
# unprobed random order solves on average. It is computed here from the per-problem table: the greedy allocation in
# the metered order is run at every spend in whole steps, against the random order's stored mean count rounded up. A
# check first reproduces the metered arm's stored solved fraction at the deployed probe. A bound is written as the
# stored value rounded outward at one decimal: an upper bound on break-even is rounded up, and the paper's lower bound
# on the probe's cost over the steps its ordering saves ("at least") is rounded down.

# %%
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal  # noqa: E402

WRONG, RIGHT = "R20lo", "R20hi"  # the stored run's names for the two readings of undecided chains
READINGS = {"undecided_read_wrong": WRONG, "undecided_read_right": RIGHT}
BUDGETS = (4.0, 6.0, 8.0, 10.0, 12.0)  # budgets per problem at which every arm was run
HEADLINE = (4.0, 6.0, 8.0)

repaired = read("repaired_panel_allocation_summary.json")
repaired_cells = [
    json.loads(line)
    for line in (RES / "allocation" / "repaired_panel_allocation_cells.jsonl").read_text().splitlines()
]
problem_table = read("repaired_panel_problem_tables.json")
assert repaired["configs"][:2] == [WRONG, RIGHT]


def repaired_cell(config: str, group: str, mult: float, null: str, target: str | None = None) -> dict:
    key = (config, group, target, 3, mult, null)
    return next(c for c in repaired_cells if (c["cfg"], c["group"], c["target"], c["m"], c["mult"], c["null"]) == key)


def outward(value: float, places: int, up: bool) -> float:
    # Twelve decimals first, so that floating-point noise in the last digit does not move a value off the grid.
    step = Decimal(1).scaleb(-places)
    exact = Decimal(repr(round(value, 12)))
    return float(exact.quantize(step, rounding=ROUND_CEILING if up else ROUND_FLOOR))


def per_reading(fn) -> dict:
    return {reading: fn(config) for reading, config in READINGS.items()}


slack = per_reading(lambda c: repaired["slacks"][c])
size = per_reading(lambda c: repaired["tables"][c])
for reading, s in slack.items():
    count = size[reading]["n"]
    assert close(s["crossing_probe_free"], s["bill"] / count)
    assert close(s["crossing_metered"], (s["bill"] + s["probe_total"]) / count)
    assert close(s["probe_share_of_bill"], s["probe_total"] / s["bill"])
    assert s["probe_total"] == size[reading]["probe_total"]["3"]
count = size["undecided_read_wrong"]["n"]
beside = repaired["results"]["margins_against_random_orders"]["beside"]


def margin(config: str, mult: float, null: str) -> dict:
    stored = beside[f"{config}|{mult}|{null}"]
    cell = repaired_cell(config, "real", mult, null)
    assert all(close(stored[k], cell[k]) for k in ("theta", "lo", "hi"))
    return stored


ties = {(row["cfg"], row["mult"]): row for row in repaired["ties"]["rows"]}
# The first budget tested at which no arm's budget binds: there every priority order funds every solvable problem.
first_free = per_reading(
    lambda c: min(float(m) for m, row in repaired["slacks"][c]["by_mult"].items() if row["slack_metered"] >= 0)
)

columns = {name: j for j, name in enumerate(problem_table["columns"])}


def greedy_count(order: list[int], cost: list, solvable: list, budget: int) -> int:
    spent = funded = 0
    for i in order:
        if solvable[i] and spent + cost[i] <= budget:
            spent += cost[i]
            funded += 1
    return funded


def break_even_per_problem(config: str) -> dict:
    rows = list(problem_table["tables"][config].values())
    solvable = [row[columns["solvable"]] for row in rows]
    cost = [row[columns["solve_cost"]] for row in rows]
    bound = [row[columns["lcb3"]] for row in rows]
    order = sorted(range(len(rows)), key=bound.__getitem__, reverse=True)  # highest bound first, ties in table order
    assert sum(c for c, s in zip(cost, solvable, strict=True) if s) == repaired["slacks"][config]["bill"]
    assert sum(row[columns["probe3"]] for row in rows) == repaired["slacks"][config]["probe_total"]
    out = {}
    for mult in BUDGETS:
        cell = repaired_cell(config, "real", mult, "un")["point"]
        budget = cell["budget"]
        assert budget == round(mult * len(rows))
        funded = greedy_count(order, cost, solvable, budget - cell["probe_total"])
        assert funded == round(cell["arm_value"] * len(rows))  # the stored metered arm at the deployed probe
        need = math.ceil(round(cell["random_unprobed"] * len(rows), 9))
        spend = max(x for x in range(budget + 1) if greedy_count(order, cost, solvable, budget - x) >= need)
        out[mult] = spend / len(rows)
    return out


break_even_repaired = per_reading(break_even_per_problem)
other_budgets = [m for m in BUDGETS if m != 4.0]

spend = per_reading(lambda c: repaired["spend_to_reach_a_solved_fraction"][c]["3"])
solve_targets = sorted(float(t) for t in spend["undecided_read_wrong"]["targets"])
for s in spend.values():
    for row in s["targets"].values():
        assert close(row["worth"], row["random_spend"] - (row["meter_spend_paid"] - s["probe_total"]))
# The probe's cost over the steps its ordering saves, at the solved fractions where it saves any; "at least" below.
probe_over_saving = per_reading(
    lambda c: min(
        repaired["spend_to_reach_a_solved_fraction"][c]["3"]["probe_total"] / row["worth"]
        for row in repaired["spend_to_reach_a_solved_fraction"][c]["3"]["targets"].values()
        if row["worth"] > 0
    )
)


def at_twelve(config: str) -> dict:
    p = repaired_cell(config, "real", 12.0, "un")["point"]
    row = repaired["results"]["margins_at_twelve_steps_per_problem"]["rows"][config]
    assert close(row["meter_minus_random"], p["arm_value"] - p["random_unprobed"])
    assert close(margin(config, 12.0, "pb")["theta"], p["arm_value"] - p["random_probed"])
    return {"metered_order": p["arm_value"], "probed_random_order": p["random_probed"], "unprobed_random_order": p["random_unprobed"]}


repaired_numbers = {
    "_in": ["sec:allocator", "sec:supp-allocator-readings"],
    "budget_per_problem_funding_every_solvable_problem": {
        "at": ["two thresholds sit at", "lies a band", "panel's thresholds,", "thresholds of this reading,"],
        **{r: {"without_the_probe": s["crossing_probe_free"], "with_the_probe": s["crossing_metered"]} for r, s in slack.items()},
    },
    "margin_over_probed_random_order": {
        "at": ["beats a random one by", "solved fraction at"],
        **{r: [margin(c, m, "pb")["theta"] for m in HEADLINE] for r, c in READINGS.items()},
    },
    "margin_over_unprobed_random_order": {
        "at": ["spend loses by", "the same budgets ("],
        **{r: [margin(c, m, "un")["theta"] for m in HEADLINE] for r, c in READINGS.items()},
    },
    "probe_share_of_bill": {
        "at": ["steps against a bill of", "workload costs to solve ("],
        **{r: s["probe_share_of_bill"] for r, s in slack.items()},
    },
    "solvable_share": {
        "at": "every unprobed order scores",
        **{r: ties[(c, first_free[r])]["n_solvable_frac"] for r, c in READINGS.items()},
    },
    "break_even_steps_per_problem_range": {
        "at": "that cost runs between",
        **{r: [min(b.values()), max(b.values())] for r, b in break_even_repaired.items()},
    },
    "break_even_steps_per_problem_upper_bound": {
        "at": ["would have to cost under", "most favorable budget"],
        "at_four_steps_per_problem": outward(max(b[4.0] for b in break_even_repaired.values()), 1, up=True),
        "at_every_other_budget": outward(
            max(b[m] for b in break_even_repaired.values() for m in other_budgets), 1, up=True
        ),
    },
    "probe_steps_per_problem": {
        "at": ["the probe costs", "three-step probe deployed here costs"],
        "value": slack["undecided_read_wrong"]["probe_total"] / count,
    },
    "two_step_probe_steps_per_problem": {
        "at": "the two-step probe, at",
        "value": size["undecided_read_wrong"]["probe_total"]["2"] / count,
    },
    "solved_fraction_targets": {"at": ["solved fractions of", "solve targets of"], "value": solve_targets},
    "solved_fractions_at_twelve_steps_per_problem": {
        "at": ["there the metered arm scores", "the same probe", "the unprobed random order ("],
        **per_reading(at_twelve),
    },
    "margins_at_twelve_steps_per_problem": {
        "at": ["uniform allocation at that budget is", "unprobed random order reproduces"],
        **{
            r: {"over_uniform": row["meter_minus_uniform"], "unprobed_random_order_over_metered": -row["meter_minus_random"]}
            for r, row in per_reading(lambda c: repaired["results"]["margins_at_twelve_steps_per_problem"]["rows"][c]).items()
        },
    },
}
print(
    f"problems: {count}, budgets with every arm: {len(BUDGETS)}, values: {len(repaired_numbers) - 1}"
)

# %% [markdown]
# ## The same quantities where other parts of the paper restate them
#
# The summary of the real-chain findings and the appendix on allocation by the information rate repeat quantities of
# the section above. Each restatement is bound to its own part of the paper and to the words before the number. The
# margin over uniform allocation at the first budget where no arm's budget binds is the oracle's solved fraction there
# less uniform allocation's.

# %%


def loss_beyond_release(config: str, mult: float) -> float:
    row = ties[(config, mult)]
    return row["arms"]["real"] - row["random_unprobed"]


restated_summary = {
    "_in": "sec:eval-real-summary",
    "margin_over_probed_random_order": {
        "at": ["the order's mean over", "permutations, is"],
        **{r: [margin(c, m, "pb")["theta"] for m in HEADLINE] for r, c in READINGS.items()},
    },
    "margin_over_probed_random_order_at_twelve_steps_per_problem": {
        "at": "the lead is",
        **{r: margin(c, 12.0, "pb")["theta"] for r, c in READINGS.items()},
    },
    "oracle_where_no_budget_binds": {
        "at": "reaches the oracle's",
        **{r: ties[(c, first_free[r])]["arms"]["oracle"] for r, c in READINGS.items()},
    },
    "uniform_allocation_where_no_budget_binds": {
        "at": "uniform allocation reaches",
        **{r: slack[r]["by_mult"][str(first_free[r])]["uniform"] for r in READINGS},
    },
    "margin_over_unprobed_random_order": {
        "at": ["on this panel: by", "at those three ("],
        **{r: [margin(c, m, "un")["theta"] for m in HEADLINE] for r, c in READINGS.items()},
    },
    "margin_over_unprobed_random_order_at_sixteen_and_twenty_four_steps_per_problem": {
        "at": ["loses by", "read right, by"],
        "undecided_read_wrong": loss_beyond_release(WRONG, 16.0),
        "undecided_read_right": [loss_beyond_release(RIGHT, 16.0), loss_beyond_release(RIGHT, 24.0)],
    },
    "probe_over_ordering_saving_lower_bound": {
        "_in": ["sec:eval-real-summary", "sec:allocator"],
        "at": ["at solved fractions of", "probe costs at least", "reaching that fraction ("],
        "solved_fractions": solve_targets,
        **{r: outward(v, 1, up=False) for r, v in probe_over_saving.items()},
    },
}
restated_ledger = {
    "_in": "ledgeralloc-ttc-allocation",
    "margin_over_probed_random_order": {
        "at": ["the random-order null by", "$b/n = 4$, $6$ and $8$ ("],
        **{r: [margin(c, m, "pb")["theta"] for m in HEADLINE] for r, c in READINGS.items()},
    },
    "budget_per_problem_where_no_arm_binds": {
        "at": "bind for any arm",
        **{r: s["crossing_metered"] for r, s in slack.items()},
    },
    "solvable_share": {
        "at": "solvable problem and scores",
        **{r: ties[(c, first_free[r])]["n_solvable_frac"] for r, c in READINGS.items()},
    },
    "oracle_over_uniform_where_no_budget_binds": {
        "at": "the first such budget tested,",
        **{
            r: ties[(c, first_free[r])]["arms"]["oracle"] - slack[r]["by_mult"][str(first_free[r])]["uniform"]
            for r, c in READINGS.items()
        },
    },
}
print(f"break-even per problem: {break_even_repaired}")
print(f"first budget where no arm binds: {first_free}")

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "value_of_ordering_under_a_budget": budgeting_numbers,
    "zero_slack_in_the_main_text": allocator_numbers,
    "value_of_ordering_on_the_repaired_panel": repaired_numbers,
    "repaired_panel_in_the_summary_of_real_chain_findings": restated_summary,
    "repaired_panel_in_the_ledger_allocation_fragment": restated_ledger,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")
