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
# # Numbers: the four scorers pooled in one recalibration
#
# This notebook computes, at full precision, numbers about a recalibration that reads all four
# scorers at once. The single-scorer recalibration is the three-parameter map of the evidence reading,
# $\mathrm{logit}\,\pi_t = b_0 + b_1 S_t + b_2 t$, with $S_t$ the scorer's summed step log-odds through step $t$. The
# pooled map keeps the intercept and the depth term and gives each scorer's summed log-odds its own slope. Each map is
# fitted on the decided chains of one fold of problems and applied to the chains of the other fold, and the stop, the
# folds and the bootstrap over problems are the ones the evidence reading uses.
#
# The per-step separation of a recalibrated walk is its mean increment on correct chains less its mean increment on
# incorrect chains, over the decided chains, with the walk starting at the fitted intercept. Paired differences
# between the pooled walk and a single scorer's walk are read on the same chains with common bootstrap draws, and
# their intervals are percentile intervals over problems.
#
# It reads the stored four-scorer chains, `../results/shared_chains/four_scorer_chains.jsonl.gz` and
# `../results/shared_chains/four_scorer_labels.jsonl.gz`, through `evidence_reading` and `problem_folds`. Each value is
# written with the label of the part of the paper that reports its analysis (`_in`) and the words just before the
# number (`at`). The output is `../results/numbers_pooled_scorers.json`. It runs on a CPU in a few seconds.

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

import numpy as np  # noqa: E402

import evidence_reading as er  # noqa: E402
import problem_folds as pf  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_pooled_scorers.json"
B = 20000  # bootstrap draws of the problems, as in the evidence reading
SCORERS = list(er.SCORERS)
BEST = "qwen_prm"  # the single scorer with the largest per-step separation and the highest accuracy at each level
LEVELS = (0.05, 0.2)

config = json.loads((ROOT / "configs" / "evidence_reading.json").read_text())
chains = er.load_four_scorer_chains(RES, test_problems=int(config["gsm8k_test_problems"]["value"]),
                                    problems_per_seed=int(config["problems_drawn_per_seed"]["value"]))
chains = pf.with_folds(chains, pf.problem_folds(chains))
y = er.label_array(chains, "y_v3")
dec = ~np.isnan(y)
sets = {s: er.chainset(chains, s) for s in SCORERS}
cs = sets[SCORERS[0]]
for s in SCORERS[1:]:
    assert np.array_equal(sets[s].n, cs.n) and np.array_equal(sets[s].fold, cs.fold)
summed = {s: sets[s].seg_cumsum(er.safe_logit(sets[s].p)) for s in SCORERS}
depth = cs.t.astype(float)
cos = cs.chain_of_step
print(f"chains: {cs.n_chains}; decided: {int(dec.sum())}; problems: {len(set(cs.cluster.tolist()))}")

# %% [markdown]
# ## The recalibrated walks
#
# A walk is fitted on fold 0 and applied to fold 1, and the reverse. The single-scorer walk is the evidence reading's
# own, which the first check below confirms value for value.

# %%
def held_out(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    walk = np.full(features.shape[0], np.nan)
    start = np.full(cs.n_chains, np.nan)
    for train_fold in (0, 1):
        rows = ((cs.fold == train_fold) & dec)[cos]
        fit = er._fit_logistic(features[rows], y[cos][rows])
        test = cs.fold != train_fold
        walk[test[cos]] = (features @ np.asarray(fit["coef"]) + fit["intercept"])[test[cos]]
        start[test] = fit["intercept"]
    assert np.isfinite(walk).all() and np.isfinite(start).all()
    return walk, start


def walk_of(group: tuple[str, ...]) -> dict:
    walk, start = held_out(np.column_stack([summed[s] for s in group] + [depth]))
    previous = np.empty_like(walk)
    previous[1:] = walk[:-1]
    previous[cs.offsets] = start
    return {"walk": walk, "increment": walk - previous}


walks = {(s,): walk_of((s,)) for s in SCORERS}
for s in SCORERS:
    reference, _ = er.r2lr_held_out(sets[s], y)
    assert np.array_equal(walks[(s,)]["walk"], reference), s
POOLED = tuple(SCORERS)
FIRST_FAMILY = ("prm_a", "prm_b")
walks[POOLED] = walk_of(POOLED)
walks[FIRST_FAMILY] = walk_of(FIRST_FAMILY)

# %% [markdown]
# ## Separation, accuracy and steps, with common bootstrap draws over problems

# %%
boot = er.ClusterBoot(cs.cluster, B=B)
cluster_of_step = boot.inv[cos]
correct_step = (dec & (y == 1))[cos]
wrong_step = (dec & (y == 0))[cos]


def by_cluster_steps(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.bincount(cluster_of_step[mask], weights=x[mask], minlength=boot.K)


def by_cluster_chains(x: np.ndarray) -> np.ndarray:
    return np.bincount(boot.inv, weights=x, minlength=boot.K)


def separation(group: tuple[str, ...]) -> tuple[float, np.ndarray]:
    inc = walks[group]["increment"]
    sc, nc = by_cluster_steps(inc, correct_step), by_cluster_steps(np.ones_like(inc), correct_step)
    sw, nw = by_cluster_steps(inc, wrong_step), by_cluster_steps(np.ones_like(inc), wrong_step)
    point = sc.sum() / nc.sum() - sw.sum() / nw.sum()
    draws = (boot.W @ sc) / (boot.W @ nc) - (boot.W @ sw) / (boot.W @ nw)
    return float(point), draws


def stop_reading(group: tuple[str, ...], delta: float) -> tuple[np.ndarray, np.ndarray]:
    st = er.stop(cs, walks[group]["walk"], delta)
    steps = np.where(st["stopped"], st["T"], cs.n).astype(float)
    right = (st["verdict"] == np.where(dec, y, -1)).astype(float)
    return right, steps


def percentile(draws: np.ndarray) -> list[float]:
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


decided = dec.astype(float)
n_decided_draws = boot.W @ by_cluster_chains(decided)
sep = {g: separation(g) for g in ((BEST,), ("prm_b",), POOLED, FIRST_FAMILY)}
ratio_best = sep[POOLED][1] / sep[(BEST,)][1]
ratio_first_family = sep[FIRST_FAMILY][1] / sep[("prm_b",)][1]

levels = {}
for delta in LEVELS:
    right_p, steps_p = stop_reading(POOLED, delta)
    right_b, steps_b = stop_reading((BEST,), delta)
    gain = by_cluster_chains((right_p - right_b) * decided)
    step_change = by_cluster_chains((steps_p - steps_b) * decided)
    levels[delta] = {
        "pooled_accuracy": float((right_p * decided).sum() / decided.sum()),
        "best_single_accuracy": float((right_b * decided).sum() / decided.sum()),
        "gain": float(gain.sum() / decided.sum()),
        "gain_ci": percentile((boot.W @ gain) / n_decided_draws),
        "fewer_steps": float(-step_change.sum() / decided.sum()),
    }
print({g: round(v[0], 4) for g, v in sep.items()})
print({d: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for d, r in levels.items()})

# %% [markdown]
# The single-scorer accuracy at $\delta = 0.05$ is the evidence reading's published value.

# %%
published = json.loads((RES / "numbers_calibration_and_stop.json").read_text())
assert abs(levels[0.05]["best_single_accuracy"]
           - published["calibrated_stop"]["qwen_after_recalibration"]["verdict_accuracy"]) < 1e-12

# %% [markdown]
# ## Writing the numbers

# %%
lo, hi = levels[0.05], levels[0.2]
ratio = sep[POOLED][0] / sep[(BEST,)][0]
numbers = {
    "calibration_section_sentence": {
        "_in": "sec:exp-calibration",
        "separation_ratio_to_best_single": {"at": "gives the recalibrated walk", "value": ratio},
        "accuracy_gains": {"at": "verdict accuracy by", "at_delta_0_05": lo["gain"], "at_delta_0_2": hi["gain"]},
        "levels": {"at": "$\\delta =", "low": 0.05, "high": 0.2},
    },
    "scorer_families_paragraph": {
        "_in": "scorer-families-same-chains",
        "pooled_separation": {"at": "pooled walk's per-step separation is", "value": sep[POOLED][0]},
        "best_single_separation": {"at": "the Qwen scorer, reaches", "value": sep[(BEST,)][0]},
        "separation_ratio": {"at": "multiplies the separation by", "value": ratio, "ci": percentile(ratio_best)},
        "accuracies_at_0_05": {"at": "pooled stop's verdict accuracy is", "pooled": lo["pooled_accuracy"],
                               "best_single": lo["best_single_accuracy"]},
        "gains_and_steps": {"at": "a gain of", "gain_at_0_05": lo["gain"], "gain_at_0_05_ci": lo["gain_ci"],
                            "fewer_steps_at_0_05": lo["fewer_steps"], "gain_at_0_2": hi["gain"],
                            "gain_at_0_2_ci": hi["gain_ci"]},
        "accuracies_at_0_2": {"at": "the two accuracies are", "pooled": hi["pooled_accuracy"],
                              "best_single": hi["best_single_accuracy"]},
        "first_family_pooled": {"at": "their per-step separation is", "value": sep[FIRST_FAMILY][0] / sep[("prm_b",)][0],
                                "ci": percentile(ratio_first_family)},
        "levels": {"at": "$\\delta =", "low": 0.05, "high": 0.2},
    },
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(json.dumps(numbers, indent=1))
