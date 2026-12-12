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
# # The evidence reading of the four-scorer chains, refitted with folds of problems
#
# The paper reads each process reward model's step scores through a three-parameter recalibration, fitted on the
# chains of one fold and applied to the chains of the other. The stored summaries in `../results/reanalysis/` take
# the two seeds as the folds. Each seed drew its 200 problems from the 1,319 GSM8K test problems independently, and
# 29 test rows were drawn by both seeds. This notebook takes folds of problems. Fold 0 contains the rows drawn by
# seed 0 only, fold 1 the rows drawn by seed 1 only, and a row drawn by both seeds goes to fold 0 when its row index is
# even and to fold 1 when it is odd, with all 32 of its chains. The map applied to a chain is then fitted on the chains
# of other problems only. The rule and the estimators are in `problem_folds.py` beside this notebook, built on the
# reading of `evidence_reading.py`.
#
# It reads the 6,400 stored chains, `../results/shared_chains/four_scorer_chains.jsonl.gz`, with their labels,
# `../results/shared_chains/four_scorer_labels.jsonl.gz`. Two settings that the stored files do not contain, the size
# of the GSM8K test split and the number of problems drawn per seed, come from `../configs/evidence_reading.json`.
#
# First, a control: with the seed folds the estimators must reproduce the stored summaries
# `../results/reanalysis/calibrate_then_stop.json`, `stop_rules_four_scorers_curves.json`,
# `scorer_families_analysis.json` and `two_scorer_analysis.json`, leaf by leaf. Then the same estimators run with the
# folds of problems, and their summaries are written to `../results/problem_folds/` under the stored names, with the
# layout of their `new` and `majority_class_v3` blocks. The later notebooks read them from there. The notebook also
# writes the stop's crossings and censoring split by the chain's label (`calibration_denominators.json`), the fold
# assignment (`folds.json`) and the control's verdict (`seed_fold_control.json`).
#
# Every bootstrap interval uses 20,000 draws of the problems (the GSM8K test rows), as the stored summaries do, and
# the exact-identity yardstick averages six simulated worlds. The notebook runs on a CPU in several minutes.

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
import time  # noqa: E402

import numpy as np  # noqa: E402

import evidence_reading as er  # noqa: E402
import problem_folds as pf  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
STORED = RES / "reanalysis"
OUT = RES / "problem_folds"
CONFIG = ROOT / "configs" / "evidence_reading.json"
T0 = time.time()

B = 20000  # bootstrap draws of the problems, as in the stored summaries
WORLDS = 6  # simulated worlds of the exact-identity yardstick, as in the stored summaries

# %% [markdown]
# ## The chains and the two fold assignments

# %%
config = json.loads(CONFIG.read_text())
chains = er.load_four_scorer_chains(RES, test_problems=int(config["gsm8k_test_problems"]["value"]),
                                    problems_per_seed=int(config["problems_drawn_per_seed"]["value"]))
seed_folds = np.array([c["seed"] for c in chains])
by_problem = pf.problem_folds(chains)
summary_seed = pf.fold_summary(chains, seed_folds)
summary_problem = pf.fold_summary(chains, by_problem)
print(f"chains: {len(chains)}; decided: {sum(c['y_v3'] is not None for c in chains)}; "
      f"test rows drawn by both seeds: {len(summary_problem['rows_drawn_by_both_seeds'])}")
for name, summ in (("seed folds", summary_seed), ("folds of problems", summary_problem)):
    print(f"{name}: problems split across the folds {summ['problems_split_across_folds']}; "
          + "; ".join(f"fold {f}: {v['problems']} problems, {v['chains']} chains "
                      f"({v['rows_drawn_by_both_seeds']} rows drawn by both seeds)" for f, v in summ["folds"].items()))
assert summary_problem["problems_split_across_folds"] == 0


def run_all(folds: np.ndarray) -> dict:
    """Every summary on one fold assignment."""
    ch = pf.with_folds(chains, folds)
    r2 = pf.walks(ch)
    units = pf.make_units(ch)
    t = time.time()
    out = {"calibrate_then_stop": pf.calibrated_stop(ch, r2, B)}
    curves = pf.stop_rules(ch, r2, B)
    out["stop_rules_four_scorers_curves"] = curves
    out["stop_rules_four_scorers"] = pf.without_curves(curves)
    out["two_scorer_analysis"] = pf.two_scorers(ch, units, r2, B, WORLDS)
    out["scorer_families_analysis"] = pf.scorer_families(ch, units, r2, B, WORLDS)
    out["calibration_denominators"] = pf.denominators(ch, r2, B)
    print(f"  computed in {time.time() - t:.1f} s")
    return pf.jsonable(out)


# %% [markdown]
# ## The control: the seed folds reproduce the stored summaries
#
# Each stored summary is compared leaf by leaf with the same summary computed here on the seed folds: every number,
# count and label of the stored reading. A leaf matches when it is equal, or within a relative difference of
# $10^{-9}$. The control passes when no leaf differs and none is missing.

# %%
print("seed folds:")
seed_run = run_all(seed_folds)


def stored(name: str) -> dict:
    return json.loads((STORED / name).read_text())


pairs_to_check = {
    "calibrate_then_stop": (stored("calibrate_then_stop.json")["new"], seed_run["calibrate_then_stop"]["new"]),
    "stop_rules_four_scorers_curves": (
        {k: stored("stop_rules_four_scorers_curves.json")[k] for k in ("new", "majority_class_v3")},
        {k: seed_run["stop_rules_four_scorers_curves"][k] for k in ("new", "majority_class_v3")}),
    "stop_rules_four_scorers": (
        {k: stored("stop_rules_four_scorers.json")[k] for k in ("new", "majority_class_v3")},
        {k: seed_run["stop_rules_four_scorers"][k] for k in ("new", "majority_class_v3")}),
    "two_scorer_analysis": (stored("two_scorer_analysis.json")["new"], seed_run["two_scorer_analysis"]["new"]),
    "scorer_families_analysis": (stored("scorer_families_analysis.json")["new"],
                                 seed_run["scorer_families_analysis"]["new"]),
}
control = {}
for name, (old, new) in pairs_to_check.items():
    control[name] = pf.compare(old, new)
    c = control[name]
    print(f"{name}: {c['leaves']} leaves, {c['exact']} equal, largest relative difference {c['max_rel_diff']:.3g}, "
          f"{len(c['differ'])} differ, {len(c['missing'])} missing" + (f"; first: {(c['differ'] + c['missing'])[:5]}"
                                                                          if c["differ"] or c["missing"] else ""))
control_passed = all(not c["differ"] and not c["missing"] for c in control.values())
print(f"control passed: {control_passed}")
assert control_passed

# %% [markdown]
# ## The summaries on folds of problems

# %%
print("folds of problems:")
problem_run = run_all(by_problem)
OUT.mkdir(parents=True, exist_ok=True)
ABOUT = ("The summary of the same name in ../reanalysis/, with the same layout and estimators, recomputed with the "
         "recalibration fitted on folds of problems (folds.json): every chain of a GSM8K test problem is in one fold, "
         "and the map applied to a chain was fitted on the chains of the other fold's problems.")
for name, doc in problem_run.items():
    doc = {"about": ABOUT if name != "calibration_denominators" else (
        "Per reward model and error level, the recalibrated stop's outcomes on the 6,400 chains split by the chain's "
        "label, with the recalibration fitted on folds of problems (folds.json). Each rate is a ratio of counts over "
        "chains with a 95% BCa interval from 20,000 draws of the problems: the wrong verdicts among the decided chains "
        "that cross a boundary (pooled, and per boundary), the probability that a decided chain crosses the boundary "
        "of the other label (over all decided chains of its label, censored ones included), the share of decided "
        "chains that cross, and the censored chains split by whether the chain was cut at the generation cap. "
        "`bounds` contains the two levels the paper's guarantees give: delta for a verdict read from the posterior on "
        "the chain's history (the share among crossings), and delta / (1 - delta) for the class-conditional "
        "probability of the wrong boundary."), **doc}
    (OUT / f"{name}.json").write_text(json.dumps(doc, indent=1) + "\n")
(OUT / "folds.json").write_text(json.dumps({
    "rule": ("fold 0: the GSM8K test rows drawn by seed 0 only; fold 1: the rows drawn by seed 1 only; a row drawn by "
             "both seeds: fold 0 when its row index is even, fold 1 when it is odd, with every chain of both seeds"),
    "folds_of_problems": summary_problem,
    "seed_folds": summary_seed,
}, indent=1) + "\n")
(OUT / "seed_fold_control.json").write_text(json.dumps({
    "about": ("Each stored summary of ../reanalysis/ against the same summary recomputed here with the seed folds, "
              "leaf by leaf; a leaf matches when it is equal or within a relative difference of 1e-9."),
    "passed": control_passed,
    "summaries": {k: {kk: v[kk] for kk in ("leaves", "exact", "max_rel_diff")} | {"differ": len(v["differ"]),
                                                                                    "missing": len(v["missing"])}
                  for k, v in control.items()},
}, indent=1) + "\n")
print(f"wrote {len(problem_run) + 2} files to results/problem_folds/")

# %% [markdown]
# ## The seed folds beside the folds of problems
#
# The readings the paper prints most directly, on the seed folds (stored) and on the folds of problems, at the
# confidence target $\delta = 0.05$: each scorer's two fitted slopes, the stop's verdict accuracy, censored share and
# mean step, and the share of the decided chains that cross a boundary and cross the wrong one, with its interval.

# %%
for s in pf.SCORERS:
    a, b = seed_run["calibrate_then_stop"]["new"][s], problem_run["calibrate_then_stop"]["new"][s]
    for name, blk in (("seed folds", a), ("problem folds", b)):
        q = blk["r2lr_0.05"]
        e = q["error_at_stop"]
        print(f"{s:9s} {name:13s}: slopes {blk['fits']['fit_fold0']['b1']:.4f} {blk['fits']['fit_fold1']['b1']:.4f}; "
              f"accuracy {q['acc_all']['decided']:.4f}; censored {q['censored']:.4f}; mean step {q['mean_T']:.3f}; "
              f"wrong-boundary share {e['est']:.4f} [{e['ci95'][0]:.4f}, {e['ci95'][1]:.4f}]")
print(f"done in {time.time() - T0:.1f} s")
