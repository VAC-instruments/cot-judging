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
# # Synthetic checks and adversarial reward models
#
# This notebook draws the appendix summary of each theorem's synthetic check, and the figure on a reward model inside
# a Wasserstein ball: a simulated adversary at a known Lipschitz constant. It reads the stored results in
# `../results/synthetic/`, `../results/theory_checks/` and `../results/adversarial/`, and the tie-rule readings
# written by `0_tie_rule_readings.py`. It runs on a CPU in seconds.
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
import fig_synthetic_summary  # noqa: E402
import tables_adversarial  # noqa: E402
import tables_synthetic  # noqa: E402
import tables_theory_checks  # noqa: E402
import fig_adversarial_wasserstein_ball  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
T0 = time.time()

# %% [markdown]
# ## Each theorem's synthetic check

# %%
_ = fig_synthetic_summary.draw(RES, FIG)

# %% [markdown]
# ## A simulated adversary in a Wasserstein ball

# %%
_ = fig_adversarial_wasserstein_ball.draw(RES, FIG)

# %% [markdown]
# ## The synthetic-check tables
#
# One table per stage, written to `../tables/` as the `tabular` the paper inputs. The population-shape table's
# column of population moments E[Delta^-2] is computed here for each clipped Beta law by numerical integration.

# %%
for path in tables_synthetic.write_all(RES, TAB):
    print(path.name)

# %% [markdown]
# ## The adversarial-reward-model table

# %%
for path in tables_adversarial.write_all(RES, TAB):
    print(path.name)

# %% [markdown]
# ## Three closed-form checks on simulated chains
#
# The symmetric anchor of the asymmetric-boundary first-passage check, the coverage of the calibration bands, and
# the rate fits of the greedy allocator's gap under heavy-tailed gap laws.

# %%
for path in tables_theory_checks.write_all(RES, TAB):
    print(path.name)

# %%
print(f"done in {time.time() - T0:.1f} s")
