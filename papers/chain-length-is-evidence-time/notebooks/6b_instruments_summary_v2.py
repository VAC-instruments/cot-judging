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
# # The instruments at a glance
#
# This notebook draws the paper's first figure and writes it to `../figures/instruments_summary_v2.pdf`. Panel (a)
# draws real evidence walks under the smaller Skywork reward model: the summed raw step log-odds of a seeded sample of
# chains against step, each line colored by the chain's decided label, with the 95% band at `±log 19`, a dot at each
# chain's stop, and one worked chain drawn on top with the answer it is forced to give at the stop and the answer it
# reaches on its own. Panel (b) draws the meter reading with the full-rate reference line. Panel (c) draws the
# allocator. Panel (d) draws the training scorer's terminal score under each reward, with greedy accuracy on a second
# axis and the emitted tokens.
#
# Panel (a) reads `../results/shared_chains/four_scorer_chains.jsonl.gz`,
# `../results/shared_chains/four_scorer_labels.jsonl.gz` and `../results/stopping/length_dial_chains.jsonl.gz`;
# (b) `../results/allocation/metering_reliability_demerged.json`; (c)
# `../results/allocation/budgeting_value_under_shift_demerged.json`; (d) `../results/training/dense_reward_reanalysis.json`.
# It reads only stored results, samples no model and trains nothing, so it runs on a CPU in under a minute.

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
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import fig_instruments_summary  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
T0 = time.time()

# %%
print(fig_instruments_summary.draw_v2(RES, FIG).name)

# %%
print(f"done in {time.time() - T0:.1f} s")
