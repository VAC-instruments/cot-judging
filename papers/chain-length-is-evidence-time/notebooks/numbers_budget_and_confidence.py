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
# # Numbers: the allocator's margin over the random order at twelve steps per problem
#
# This notebook computes, at full precision, a number about the allocator that funds problems in the
# order of their estimated information rate, compared at a fixed total budget with a random priority order that pays
# for the same exploration probe. From the budget sweep over the 350 problems of the cached panel in
# `../results/allocation/rate_to_cost_demerged.json`
# it computes, at twelve steps per problem, the allocator's margin over the random order as the difference of the two
# arms' unrounded mean solved fractions.
#
# The value is written with the label of the part of the paper that reports its analysis (`_in`) and the words just
# before the number (`at`), so that it is compared only with the number printed there. The output is
# `../results/numbers_budget_and_confidence.json`. It runs on a CPU in under a second.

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
OUT = RES / "numbers_budget_and_confidence.json"


def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


# %% [markdown]
# ## The allocator's margin over the random order at twelve steps per problem
#
# The budget sweep over the whole panel gives, at each budget, the mean solved fraction of the allocator and of the
# random priority order (a mean over permutations), and their stored difference. At twelve steps per problem the
# margin is computed here from the two unrounded arm means and checked against the stored difference. Rounding each
# mean to three decimals first, as the table prints them, would give a smaller third decimal; the value below is not
# rounded.

# %%
sweep = json.loads((RES / "allocation" / "rate_to_cost_demerged.json").read_text())["cells"]["allocation_all"]["grid"]
twelve = next(r for r in sweep if r["budget_mult"] == 12.0)
margin_at_twelve = twelve["ledger"] - twelve["random_order"]
assert close(margin_at_twelve, twelve["ledger_minus_random"])
print(f"allocator {twelve['ledger']!r}, random order {twelve['random_order']!r}, margin {margin_at_twelve!r}")

allocation = {
    "_in": "ledgeralloc-ttc-allocation",
    "margin_over_probed_random_order_at_twelve_steps_difference_of_unrounded_arm_means": {
        "at": "bca estimate",
        "value": margin_at_twelve,
    },
}

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {"allocation_at_twelve_steps_per_problem": allocation}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")
