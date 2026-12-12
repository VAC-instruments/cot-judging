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
# # Numbers: the slope of chain length on synthetic reward gaps
#
# This notebook computes, at full precision, numbers about the binary process-reward model of the synthetic checks: how
# the mean chain length to a confident stop scales with the reward gap $\Delta$. It covers the slope that the exact mean
# stopping times and the Wald prediction give on a grid of six gaps, and the slope fitted on simulated chains over the
# same grid.
#
# It reads the synthetic summaries `../results/synthetic/exact_stopping_means.json` and
# `../results/synthetic/synthetic_stages.json`.
#
# The values are stored values, and the ends of the grid are its smallest and largest stored gaps. The notebook checks
# each stored slope of the grid against the least-squares slope of the stored means.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`) and the words just
# before the number (`at`), so that it is compared only with the number printed there. The output is
# `../results/numbers_slope_identity.json`. It runs on a CPU in a few seconds.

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
from pathlib import Path  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_slope_identity.json"


def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def least_squares_slope(xs: list[float], ys: list[float]) -> float:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum((x - mx) ** 2 for x in xs)


# %% [markdown]
# ## The predicted slope on a synthetic grid of reward gaps
#
# For a binary process-reward model with gap $\Delta$, the stored summary gives the exact mean stopping time and the
# Wald closed form $A/K$ on a six-point grid of gaps, and the fitted log-log slopes of both at each confidence target.
# The least-squares slope of the stored means on the grid must equal each stored slope. The simulation stage fits the
# same slope on simulated chains over the same grid, against the gap and against the per-step relative entropy $K$.

# %%
exact = json.loads((RES / "synthetic" / "exact_stopping_means.json").read_text())
gaps = exact["grids"]["body6"]
canonical = next(r for r in exact["by_A"] if r["grid"] == "body6" and r["delta_target"] == exact["delta_star"])
grid_cells = sorted(
    (c for c in exact["cells"] if c["grid"] == "body6" and c["delta_target"] == exact["delta_star"]),
    key=lambda c: c["Delta"],
)
log_gaps = [math.log(c["Delta"]) for c in grid_cells]
assert len(grid_cells) == len(gaps)
assert all(close(c["Delta"], gap, 1e-12) for c, gap in zip(grid_cells, sorted(gaps), strict=True))
assert close(least_squares_slope(log_gaps, [math.log(c["ET_exact"]) for c in grid_cells]), canonical["slope_exact"])
assert close(
    least_squares_slope(log_gaps, [math.log(c["ET_wald"]) for c in grid_cells]), canonical["slope_wald_closed_form"]
)
simulated = json.loads((RES / "synthetic" / "synthetic_stages.json").read_text())["d1"]
assert all(close(row["Delta"], gap, 1e-12) for row, gap in zip(simulated["summary"], gaps, strict=True))
assert close(simulated["A"], canonical["A"])

# %% [markdown]
# ## The numbers

# %%
synthetic_numbers = {
    "_in": "sec:exp-d1",
    "gap_grid_ends": {"at": "six-point grid", "value": [min(gaps), max(gaps)]},
    "closed_form_slope_on_the_grid": {
        "at": ["six-point grid", "closed form"],
        "value": canonical["slope_wald_closed_form"],
    },
    "exact_mean_stopping_time_slope": {"at": "exact mean stopping times", "value": canonical["slope_exact"]},
    "simulated_slope_against_the_gap": {"at": "\\hat s_\\Delta", "value": simulated["slope_log_T_vs_log_Delta"]},
    "simulated_slope_against_the_rate": {"at": "\\hat s_K", "value": simulated["slope_log_T_vs_log_K"]},
}
print(f"values: {len(synthetic_numbers) - 1}")

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "predicted_slope_on_synthetic_gaps": synthetic_numbers,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")
