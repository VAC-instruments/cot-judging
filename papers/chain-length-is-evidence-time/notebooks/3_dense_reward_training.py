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
# # Fine-tuning on the dense reward
#
# This notebook draws the figures of the fine-tuning study: GRPO on a 1.5B generator with four training rewards (the
# dense log-odds reward, a progress reward, the outcome alone, and a terminal bonus), evaluated on held-out problems
# at five checkpoints, and the trained policies scored by reward models of other families. It reads only the stored
# analyses in `../results/training/`. It trains nothing, so it runs on a CPU in seconds.
#
# Figures are written to `../figures/` under the file names used in the paper. Run it from this directory.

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
import fig_dense_reward  # noqa: E402
import fig_dense_reward_finetune  # noqa: E402
import fig_cross_family_scoring  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
T0 = time.time()

# %% [markdown]
# ## The dense reward against the alternatives
#
# Panels (a) to (d) and (f) plot, against the GRPO step, greedy accuracy on the chains with a decided label, tokens per
# chain and the mean stopping step of the 1.5B scorer's cumulative stop at delta = 0.2. They also plot the evidence rate
# over the first four steps and accuracy per 100 tokens. The mean stopping step is taken over the chains on which the
# stop fires. Lines are seed means, and bands the seed minimum and maximum over three seeds. Panel (e) plots the change
# in the raw terminal score p_T from the first to the last checkpoint under the training scorer, its 7B sibling and two
# scorers of other families. The prefix rate of panel (d) is read from
# `../results/training/dense_reward_reanalysis_independent_port.json`, and every other value from
# `../results/training/dense_reward_reanalysis.json`.

# %%
_ = fig_dense_reward.draw(RES, FIG)

# %% [markdown]
# ## Training curves of the four rewards
#
# Five panels plot, against the GRPO step, held-out greedy accuracy, mean tokens per chain, the prefix evidence rate
# over the first four steps, the cumulative-stop time at delta = 0.2 and accuracy per 100 tokens, as seed means with
# min-max bands over three seeds. The last panel plots the change in the raw terminal score from the first to the last
# checkpoint under the training scorer and the held-out 7B scorer. The prefix rate is read from
# `../results/training/dense_reward_reanalysis_independent_port.json`, and every other value from
# `../results/training/dense_reward_reanalysis.json`.

# %%
_ = fig_dense_reward_finetune.draw(RES, FIG)

# %% [markdown]
# ## The trained policies under reward models of other families
#
# The figure plots the terminal score and the prefix evidence rate of the greedy held-out chains of the dense, progress
# and outcome arms at the first and the last checkpoint. Both are plotted under the Qwen2.5-Math and Math-Shepherd
# reward models, and the terminal score also under the two Skywork scorers of the training run. The seed range is drawn
# at the last checkpoint. The values are read from `../results/training/cross_family_scoring.json`, and the seed
# ranges of the two Skywork scorers from `../results/training/dense_reward_four_arm_analysis.json`.

# %%
_ = fig_cross_family_scoring.draw(RES, FIG)

# %%
print(f"done in {time.time() - T0:.1f} s")
