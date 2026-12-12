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
# # Reward models scoring the same chains
#
# This notebook draws the figures of the experiments in which several process reward models score one set of
# reasoning chains: 6,400 chains of a 1.5B generator on GSM8K, scored step by step by two Skywork reward models of
# one family and by two reward models of other families. It reads only stored results. The two-scorer figure reads
# `../results/shared_chains/`. The scorer-family and stopping-rule figures and the table read
# `../results/problem_folds/`, the evidence reading of the recalibrated-stop, stopping-rule and scorer-family analyses
# with the recalibration fitted on folds of problems (written by notebook `0_problem_fold_reading`). It samples no
# model and trains nothing, so it runs on a CPU in a few minutes.
#
# Figures are written to `../figures/` and the table to `../tables/`. Run it from this directory.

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
import fig_two_prm_evidence_transport  # noqa: E402
import tables_shared_chains  # noqa: E402
import fig_scorer_families_same_chains  # noqa: E402
import fig_stop_rules_four_scorers  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
T0 = time.time()

# %% [markdown]
# ## Two reward models of one family on the same chains
#
# The figure reads the raw step scores of the two Skywork models on the 6,400 chains at delta = 0.05, over all
# chains. Panel (a) plots evidence per step by depth, with the band of median stopping steps. The transport slope at
# the chain-average rate is drawn in panel (b), beside the exact-identity yardstick and slope 1. Panel (b) plots
# the stored slope, read across problems with the rate from the even chains and the stopping time from the odd ones.
# Panel (c) plots the residual effect of the larger model against the prefix the rate is read on, with the yardstick
# where the reading stores one: at prefixes of three, four and five steps and at the chain average. The median
# stopping steps and the error level come from `../results/shared_chains/two_scorer_analysis.json`, and every other
# value from `../results/shared_chains/two_scorer_profile.json`.

# %%
_ = fig_two_prm_evidence_transport.draw(RES, FIG)

# %% [markdown]
# ## Four reward models of three families on the same chains
#
# Evidence per step by depth for the four models; the residual second-scorer effect of each pair at the four-step
# prefix rate at delta = 0.2; and each model's verdict accuracy on stopped chains at delta = 0.05, against the stated
# confidence 1 - delta. All three panels are read from the evidence reading in
# `../results/problem_folds/scorer_families_analysis.json`.

# %%
_ = fig_scorer_families_same_chains.draw(RES, FIG)

# %% [markdown]
# ## Stopping rules under four reward models
#
# Each panel plots verdict accuracy against mean stopping step on the chains with a decided label, under one of the
# four reward models, for six stopping rules swept over their thresholds. The cumulative-evidence stop and a fixed
# length on the walk's posterior read the recalibrated walk. The last-step, running-minimum, running-product and
# fixed-length rules read the raw step scores. Filled markers show the cumulative-evidence stop at delta = 0.2, 0.1
# and 0.05, and an open marker shows the same stop on raw scores at delta = 0.05. The dotted line is the majority
# class. The swept curves are read from `../results/problem_folds/stop_rules_four_scorers_curves.json`, the stops and
# the majority class from `../results/problem_folds/stop_rules_four_scorers.json`, and the stop on raw scores from
# `../results/problem_folds/calibrate_then_stop.json`.

# %%
_ = fig_stop_rules_four_scorers.draw(RES, FIG)

# %% [markdown]
# ## The recalibrated stop: table
#
# Slopes of the three-parameter recalibration fitted on each fold of problems, and the sequential test at delta = 0.05
# on raw and recalibrated scores. The table reads `../results/problem_folds/calibrate_then_stop.json`.

# %%
for path in tables_shared_chains.write_all(RES, TAB):
    print(path.name)

# %%
print(f"done in {time.time() - T0:.1f} s")
