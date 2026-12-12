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
# # What a reward model's scores certify on real chains: the three-panel figure
#
# This notebook draws the paper's figure on what four process reward models certify when they score the same 6,400
# chains of a 1.5B generator on GSM8K. Panel (a) is the evidence per step by depth on raw scores. Panel (b) is the
# larger Skywork scorer's residual effect on log mean chain length against the prefix on which the rate is read,
# beside the exact-identity yardstick. Panel (c) is each scorer's verdict accuracy against its mean stopping step at
# $\delta = 0.05$, from raw scores to the recalibrated walk fitted on held-out folds of problems.
#
# It reads only stored results: `../results/shared_chains/scorer_families_analysis.json`,
# `../results/shared_chains/two_scorer_profile.json`, `../results/problem_folds/calibrate_then_stop.json` and
# `../results/problem_folds/stop_rules_four_scorers.json`. It samples no model and fits nothing, so it runs on a CPU
# in a few seconds. The figure is written to `../figures/scorers_certify_abc.pdf`, the name the paper includes.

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
import matplotlib  # noqa: E402

matplotlib.use("Agg")

import fig_scorers_certify_abc  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FIG = ROOT / "figures"

# %%
path = fig_scorers_certify_abc.draw(RES, FIG)
print(path.name)
