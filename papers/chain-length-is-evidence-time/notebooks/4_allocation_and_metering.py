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
# # Allocation across problems, metering and the confidence target
#
# This notebook draws the figures of the experiments that spend one budget across many problems. The experiments are the
# confidence target swept on real chains, the drift split on simulated populations and a real change-point, and
# metering a problem's cost with a short probe. The notebook also writes their tables, with that of the cached real-LM
# panel they account over. It reads only the stored results in `../results/allocation/` and
# `../results/intrinsic_time/`. It samples no model, so it runs on a CPU in seconds.
#
# Figures are written to `../figures/` and tables to `../tables/`. Run it from this directory.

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
import fig_delta_sweep_real_chains  # noqa: E402
import fig_drift_split_dial  # noqa: E402
import fig_metering_allocation  # noqa: E402
import tables_allocation  # noqa: E402
import tables_real_panel  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
T0 = time.time()

# %% [markdown]
# ## The confidence target on real chains

# %%
_ = fig_delta_sweep_real_chains.draw(RES, FIG)

# %% [markdown]
# ## The drift split, and a real change-point

# %%
_ = fig_drift_split_dial.draw(RES, FIG)

# %% [markdown]
# ## Metering a problem's cost, and allocating one budget

# %%
_ = fig_metering_allocation.draw(RES, FIG)

# %% [markdown]
# ## Tables: allocation and metering, and the real-LM panel

# %%
for path in tables_allocation.write_all(RES, TAB) + tables_real_panel.write_all(RES, TAB):
    print(path.name)

# %%
print(f"done in {time.time() - T0:.1f} s")
