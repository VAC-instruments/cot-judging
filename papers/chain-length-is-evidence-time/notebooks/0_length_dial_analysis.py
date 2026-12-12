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
# # The certificate and the answer: the answer at each scorer's stop and at the chain's natural end
#
# This notebook computes, from the stored chains, the accuracy of the answer forced where each scorer's stop fires and
# of the chain's own answer at its natural end. The chains are the 6,400 chains of one generator on GSM8K, two seeds of
# 200 problems with 16 chains each, and two Skywork process reward models, at 1.5B and 7B parameters, scored every step
# of every chain. At every step $t$ of a chain of $n$ steps, for $t$ from 1 to the smaller of $n - 1$ and 16, the chain
# so far was followed by the answer marker and the generator answered greedily. No answer was generated at a later
# step.
#
# It reads `../results/stopping/length_dial_chains.jsonl.gz` through the loader `length_dial_chains.py` beside this
# notebook, which recomputes the correctness of every answer from its stored string. It writes
# `../results/stopping/length_dial_analysis.json`, which `numbers_exit_and_length_rules` reads. It runs on a CPU in
# under a minute.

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
from collections.abc import Callable  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

import length_dial_chains as C  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "stopping" / "length_dial_analysis.json"
SCORERS = ("prm_a", "prm_b")  # Skywork 1.5B and Skywork 7B

chains = C.load(RES / "stopping" / "length_dial_chains.jsonl.gz")
by_problem: dict[int, list[dict[str, Any]]] = {}
for c in chains:
    by_problem.setdefault(c["pid"], []).append(c)
pids = sorted(by_problem)
print(f"chains: {len(chains)}, problem draws: {len(pids)}")

# %% [markdown]
# ## The forced lengths
#
# The answer at length $t$ is the forced answer at the steps that have one, 1 to $\min(n-1, 16)$, and the chain's own
# answer for $t \ge n$. A stop at step $n-1$ with no forced answer takes the chain's own answer, and a stop at a step
# from 17 to $n-2$, where no answer was generated, counts as wrong. Forced answers exist at every step up to the last
# forced step and at no later step. The checks below confirm this chain by chain.

# %%
LAST_FORCED_STEP = max(t for c in chains for t in c["forced"])
# Each chain has forced answers at exactly the steps 1 to min(n - 1, LAST_FORCED_STEP).
assert all(set(c["forced"]) == set(range(1, min(c["n"] - 1, LAST_FORCED_STEP) + 1)) for c in chains)
GRID = list(range(1, LAST_FORCED_STEP + 1))
# Below the chain's end every step up to the last forced step has a forced answer.
assert all(t in c["forced"] for c in chains for t in GRID if t < c["n"])
print(f"last forced step: {LAST_FORCED_STEP}; forced steps: {GRID[0]} to {GRID[-1]}")

# %% [markdown]
# ## Intervals
#
# Every interval is a 95% BCa bootstrap interval that resamples problems. A replicate equal to the estimate counts as
# half below it in the bias correction, so that a discrete statistic keeps the correction near zero. The acceleration
# comes from the leave-one-out jackknife. The endpoints are percentiles of the finite replicates. Each statistic has
# its own number of resamples and seed, set where it is called.

# %%
def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    # Inverse standard normal CDF by Acklam's rational approximation, with relative error below 1.2e-9.
    if p <= 0.0:
        return -np.inf
    if p >= 1.0:
        return np.inf
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def bca_ci(
    n_units: int, stat_fn: Callable[[np.ndarray], float], n_boot: int, seed: int, alpha: float = 0.05
) -> tuple[float, float, float]:
    idx_all = np.arange(n_units)
    theta = float(stat_fn(idx_all))
    if not np.isfinite(theta) or n_units < 3:
        return theta, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_units, size=(n_boot, n_units))
    reps = np.array([stat_fn(boot_idx[b]) for b in range(n_boot)], dtype=float)
    reps = reps[np.isfinite(reps)]
    if reps.size < 10 or float(np.ptp(reps)) == 0.0:
        return theta, theta, theta
    n_below = float(np.sum(reps < theta))
    n_tied = float(np.sum(reps == theta))
    prop_below = (n_below + 0.5 * n_tied) / reps.size
    prop_below = min(max(prop_below, 1.0 / (2 * reps.size)), 1.0 - 1.0 / (2 * reps.size))
    z0 = norm_ppf(prop_below)
    jack = np.array([stat_fn(np.delete(idx_all, i)) for i in range(n_units)], dtype=float)
    jack = jack[np.isfinite(jack)]
    jbar = float(jack.mean())
    dev = jbar - jack
    denom = 6.0 * (float(np.sum(dev ** 2)) ** 1.5)
    accel = float(np.sum(dev ** 3) / denom) if denom > 0 else 0.0
    ends = []
    for q in (alpha / 2.0, 1.0 - alpha / 2.0):
        zq = norm_ppf(q)
        adj = z0 + (z0 + zq) / (1.0 - accel * (z0 + zq))
        ends.append(float(np.percentile(reps, 100.0 * min(max(norm_cdf(adj), 1e-6), 1 - 1e-6))))
    return theta, ends[0], ends[1]


# %% [markdown]
# ## The answer at the natural end
#
# The natural accuracy is the share of chains whose own answer is right, under the recomputed correctness and under
# the stored labels.

# %%
out: dict[str, Any] = {
    "n_chains": len(chains),
    "n_problems": len(pids),
    "natural_accuracy": float(np.mean([c["natural"] for c in chains])),
    "natural_accuracy_persisted_labels": float(np.mean([c["natural_persisted"] for c in chains])),
}

# %% [markdown]
# ## The answer at the stop
#
# A scorer's cumulative stop fires at the first step where the cumulative log-odds of its step scores reach the
# boundary $\log(0.95/0.05)$ in absolute value, or at the chain's last scored step if they never do. The policy takes
# the answer forced at the stop where one was generated, and the chain's own answer at a stop at step $n$, or at step
# $n-1$ where no answer was forced; `correct_at` scores a stop at a step from 17 to $n-2$ as wrong. The policy's
# accuracy and mean length come with intervals over problems. The natural accuracy and the mean natural length of the
# same chains are written beside them.

# %%
policy: dict[str, Any] = {}
for s in SCORERS:
    sub = [c for c in chains if s in c]
    acc = np.array([C.correct_at(c, c[s]["T"]) for c in sub], float)
    ln = np.array([min(c[s]["T"], c["n"]) for c in sub], float)
    prob = np.array([c["pid"] for c in sub])
    pu = np.unique(prob)
    cols = {p: np.nonzero(prob == p)[0] for p in pu}

    def stat_acc(idx: np.ndarray, acc: np.ndarray = acc, cols: dict = cols, pu: np.ndarray = pu) -> float:
        cc = np.concatenate([cols[pu[i]] for i in idx])
        return float(acc[cc].mean())

    def stat_len(idx: np.ndarray, ln: np.ndarray = ln, cols: dict = cols, pu: np.ndarray = pu) -> float:
        cc = np.concatenate([cols[pu[i]] for i in idx])
        return float(ln[cc].mean())

    mean_len = float(ln.mean())
    policy[s] = {
        "accuracy_bca": list(bca_ci(pu.size, stat_acc, 500, 3)),
        "mean_len_bca": list(bca_ci(pu.size, stat_len, 500, 4)),
        "natural_accuracy": float(np.mean([c["natural"] for c in sub])),
        "natural_mean_len": float(np.mean([c["n"] for c in sub])),
    }
    print(f"{s}: accuracy {np.round(policy[s]['accuracy_bca'], 4).tolist()} at mean length {mean_len:.4f}")
out["policy"] = policy

# %% [markdown]
# ## Writing the summary

# %%
OUT.write_text(json.dumps(out, indent=1, default=float))
print(f"keys: {list(out)}")
