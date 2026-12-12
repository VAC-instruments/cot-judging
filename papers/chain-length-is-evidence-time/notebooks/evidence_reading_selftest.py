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
# # The evidence reading on the four-scorer chains: a self-test
#
# The evidence reading turns a process reward model's step scores into a recalibrated log-odds path, stops each chain
# when the path first leaves a confidence band, and bounds the error of the stopped verdicts with a bootstrap over
# problems. Its code is the module `evidence_reading.py` beside this notebook, imported by every notebook that reads
# stored chains this way.
#
# This notebook checks the module against the values that the paper's analysis computed with the same reading. It
# reads the 6,400 stored chains of one generator on GSM8K, two seeds of 200 problems with 16 chains each, scored step
# by step by four process reward models (`../results/shared_chains/four_scorer_chains.jsonl.gz`), and their labels
# (`../results/shared_chains/four_scorer_labels.jsonl.gz`). For the two Skywork reward models, 1.5B and 7B, it fits
# the recalibration on one seed and applies it to the other. At the error levels 0.2, 0.1 and 0.05 it then computes
# the verdict error at the stop, the number of stopped chains, the error's upper bound, the status and the share of
# censored chains. Two settings that the stored files do not contain, the size of the GSM8K test split and the number of
# problems drawn per seed, come from `../configs/evidence_reading.json`.
#
# The paper fits the recalibration on folds of problems, so that every chain of a GSM8K test problem is in one
# fold, and notebook `0_problem_fold_reading` writes that reading to `../results/problem_folds/`. A second check
# recomputes it here: the folds are assigned again by the rule (a row drawn by one seed keeps that seed's fold, and a
# row drawn by both seeds goes to the fold of its row index's parity), and the same six rows are computed with this
# module alone and compared with `../results/problem_folds/calibrate_then_stop.json`.
#
# The output is `../results/shared_chains/evidence_reading_selftest.json`: one row per reward model and error level,
# with the values computed here, the values of the paper's analysis beside them and a verdict, and the same for the
# reading with folds of problems. It runs on a CPU in under a minute.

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
import inspect  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import evidence_reading as er  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "shared_chains" / "evidence_reading_selftest.json"
CONFIG = ROOT / "configs" / "evidence_reading.json"

# %% [markdown]
# ## Settings
#
# The two settings that the stored files do not contain come first. The constants of the method follow, as the module
# states them: the score clip, the boundary tolerance and the error levels, the resamples, seed and one-sided level
# of the bootstrap, and the fewest stopped chains on which the status rule reads an error.

# %%
config = json.loads(CONFIG.read_text())
for key, entry in config.items():
    print(f"{key} = {entry['value']}  ({entry['about']})")
TEST_PROBLEMS = int(config["gsm8k_test_problems"]["value"])
PER_SEED = int(config["problems_drawn_per_seed"]["value"])

boot = inspect.signature(er.ClusterBoot).parameters
level = inspect.signature(er.ClusterBoot.ratio).parameters["alpha_one"].default
fewest = inspect.signature(er.status).parameters["min_stops"].default
print(f"score clip = {er.P_CLIP}, boundary tolerance = {er.TOL}, error levels = {er.DELTAS}")
print(f"bootstrap: {boot['B'].default} resamples of the problems, seed {boot['seed'].default}, one-sided level "
      f"{level}; the status rule needs at least {fewest} stopped chains")

# %% [markdown]
# ## The chains
#
# One record per chain: its seed, problem and chain index, the step scores of the four reward models, and the labels
# of its final answer. A chain's fold is its seed, and its cluster in the bootstrap is the GSM8K test row of its
# problem. The reading uses the labels of the third version of the answer checker; a chain that the checker could
# not decide enters no fit and no error.

# %%
chains = er.load_four_scorer_chains(RES, test_problems=TEST_PROBLEMS, problems_per_seed=PER_SEED)
print(f"chains: {len(chains)}; decided by the answer checker: {sum(c['y_v3'] is not None for c in chains)}")
seeds = sorted({c["seed"] for c in chains})
rows_of_seed = {s: {c["gsm_row"] for c in chains if c["seed"] == s} for s in seeds}
for s in seeds:
    print(f"seed {s}: {sum(c['seed'] == s for c in chains)} chains on {len(rows_of_seed[s])} test problems")
print(f"test problems drawn by both seeds: {len(set.intersection(*rows_of_seed.values()))}; "
      f"clusters: {len({c['cluster'] for c in chains})}")
print(f"steps per chain: {min(c['n'] for c in chains)} to {max(c['n'] for c in chains)}, "
      f"{sum(c['n'] for c in chains)} in all")

# %% [markdown]
# ## The reading
#
# For each Skywork reward model the recalibration is fitted on the decided chains of one seed and applied to the
# chains of the other, and the reverse, so every step gets a held-out log-odds. At each error level a chain stops at
# its first step outside the band. The verdict error is the share of wrong verdicts among the decided chains that
# stop, and the censored share is the share of decided chains that end inside the band. Both are bounded with one
# set of bootstrap draws over problems.

# %%
def reading_rows(chains: list[dict], scorer: str) -> list[dict]:
    cs = er.chainset(chains, scorer)
    y = er.label_array(chains, "y_v3")
    L, fits = er.r2lr_held_out(cs, y)
    cb = er.ClusterBoot(cs.cluster)
    dec = ~np.isnan(y)
    yy = np.where(dec, y, 0.0)
    rows = []
    for delta in er.DELTAS:
        st = er.stop(cs, L, delta)
        stopped = st["stopped"] & dec
        wrong = (st["verdict"] != yy) & dec
        err = cb.ratio((stopped & wrong).astype(float), stopped.astype(float))
        cens = cb.ratio((dec & ~st["stopped"]).astype(float), dec.astype(float))
        rows.append({"scorer": scorer, "delta": delta, "err_est": err["est"], "err_den": err["den"],
                     "err_upper": err["upper"], "status": er.status(err, er.bound_of(delta)),
                     "censored_share": cens["est"], "fits": fits})
    return rows


rows = [r for scorer in er.SKYWORK for r in reading_rows(chains, scorer)]
NAMES = {"prm_a": "Skywork 1.5B", "prm_b": "Skywork 7B"}
for r in rows:
    print(f"{NAMES[r['scorer']]}, delta {r['delta']}: verdict error {r['err_est']:.6f} on {int(r['err_den'])} "
          f"stopped chains, upper bound {r['err_upper']:.6f}, {r['status']}, censored share "
          f"{r['censored_share']:.4f}")

# %% [markdown]
# ## The values of the paper's analysis
#
# The paper's analysis checked six pairs, each a verdict error at six decimals and its number of stopped chains, and
# recorded its rows at full precision. Both are copied here as recorded. The notebook uses them for nothing but the
# comparison below.

# %%
REFERENCE = {
    ("prm_a", 0.2): (0.135421, 2363), ("prm_a", 0.1): (0.09657, 1108), ("prm_a", 0.05): (0.090385, 520),
    ("prm_b", 0.2): (0.111036, 2954), ("prm_b", 0.1): (0.081403, 1511), ("prm_b", 0.05): (0.067583, 873),
}
RECORDED = {
    ("prm_a", 0.2): {"err_est": 0.13542107490478206, "err_den": 2363.0, "err_upper": 0.15599453984648948,
                     "status": "PASS", "censored_share": 0.6231860947217349},
    ("prm_a", 0.1): {"err_est": 0.09657039711191336, "err_den": 1108.0, "err_upper": 0.12121212121212122,
                     "status": "CONSISTENT", "censored_share": 0.8233136660819645},
    ("prm_a", 0.05): {"err_est": 0.09038461538461538, "err_den": 520.0, "err_upper": 0.1203883495145631,
                      "status": "REJECT", "censored_share": 0.9170786158507415},
    ("prm_b", 0.2): {"err_est": 0.11103588354773189, "err_den": 2954.0, "err_upper": 0.1261808367071525,
                     "status": "PASS", "censored_share": 0.528942752352097},
    ("prm_b", 0.1): {"err_est": 0.0814030443414957, "err_den": 1511.0, "err_upper": 0.09796830335068221,
                     "status": "PASS", "censored_share": 0.7590495933662893},
    ("prm_b", 0.05): {"err_est": 0.06758304696449026, "err_den": 873.0, "err_upper": 0.08628841607565012,
                      "status": "REJECT", "censored_share": 0.8607877531494179},
}
RECORDED_FITS = {
    "prm_a": {"fit_fold0": {"coef": [0.16165127947075156, -0.011127242451071826], "intercept": 0.2989396256556705,
                            "n_rows": 34226, "n_iter": 10, "prior": 0.5724313975749841},
              "fit_fold1": {"coef": [0.13305119670724946, -0.009801879134222839], "intercept": 0.3654487752573554,
                            "n_rows": 35001, "n_iter": 9, "prior": 0.5929231750079694}},
    "prm_b": {"fit_fold0": {"coef": [0.18348453446601443, 0.12244331211263602], "intercept": 0.23608337107724314,
                            "n_rows": 34226, "n_iter": 11, "prior": 0.5724313975749841},
              "fit_fold1": {"coef": [0.15503813930348645, 0.10119814944819108], "intercept": 0.3223199554627534,
                            "n_rows": 35001, "n_iter": 10, "prior": 0.5929231750079694}},
}

# %% [markdown]
# ## Comparison
#
# A row is reproduced when its number of stopped chains equals the recorded number and its verdict error is the same
# double as the recorded one; a difference is counted in units in the last place of the recorded value. The floor is
# the check that the paper's analysis made: the same number of stopped chains, and the verdict error equal at six
# decimals. The upper bound, the status, the censored share and the two fits are compared with the recorded row too.
# For the fits, the largest difference over their coefficients, intercepts and label shares is given in units in the
# last place, and their row and iteration counts are compared.

# %%
def ulps(a: float, b: float) -> float:
    return (a - b) / math.ulp(b)


def fit_values(fits: dict) -> list[float]:
    return [v for name in sorted(fits) for v in (*fits[name]["coef"], fits[name]["intercept"], fits[name]["prior"])]


def fit_counts(fits: dict) -> list[int]:
    return [fits[name][k] for name in sorted(fits) for k in ("n_rows", "n_iter")]


CHECKS = ("reproduced", "count_equal", "estimate_bit_for_bit", "estimate_equal_at_six_decimals", "upper_bit_for_bit",
          "status_equal", "censored_share_bit_for_bit", "fits_bit_for_bit", "fit_counts_equal")
out_rows = []
for r in rows:
    key = (r["scorer"], r["delta"])
    est6, den = REFERENCE[key]
    rec = {**RECORDED[key], "fits": RECORDED_FITS[r["scorer"]]}
    verdict = {
        "count_equal": int(r["err_den"]) == den and r["err_den"] == rec["err_den"],
        "estimate_bit_for_bit": r["err_est"] == rec["err_est"],
        "estimate_difference_in_ulps": ulps(r["err_est"], rec["err_est"]),
        "estimate_equal_at_six_decimals": round(r["err_est"], 6) == est6,
        "upper_bit_for_bit": r["err_upper"] == rec["err_upper"],
        "status_equal": r["status"] == rec["status"],
        "censored_share_bit_for_bit": r["censored_share"] == rec["censored_share"],
        "fits_bit_for_bit": r["fits"] == rec["fits"],
        "fits_max_difference_in_ulps": max(abs(ulps(a, b)) for a, b in zip(fit_values(r["fits"]),
                                                                            fit_values(rec["fits"]), strict=True)),
        "fit_counts_equal": fit_counts(r["fits"]) == fit_counts(rec["fits"]),
    }
    verdict = {"reproduced": verdict["count_equal"] and verdict["estimate_bit_for_bit"], **verdict}
    out_rows.append({**r, "reference": {"err_est_six_decimals": est6, "err_den": den}, "recorded": rec,
                     "verdict": verdict})
    print(f"{NAMES[r['scorer']]}, delta {r['delta']}: computed {r['err_est']!r} on {int(r['err_den'])}, recorded "
          f"{rec['err_est']!r} on {int(rec['err_den'])}; " + ", ".join(f"{k} {verdict[k]}" for k in CHECKS)
          + f"; largest difference of the fits in units in the last place: {verdict['fits_max_difference_in_ulps']:g}")
summary = {"rows": len(out_rows), **{k: sum(row["verdict"][k] for row in out_rows) for k in CHECKS},
           "fits_max_difference_in_ulps": max(row["verdict"]["fits_max_difference_in_ulps"] for row in out_rows)}
print(", ".join(f"{k}: {v}" for k, v in summary.items()))

# %% [markdown]
# ## The reading with folds of problems
#
# A chain's fold becomes its seed when only that seed drew its problem's row, and the parity of the row index when
# both seeds drew it, so that every chain of a problem is in one fold. The same six rows are computed on these folds.
# Each is compared with the summary that notebook `0_problem_fold_reading` wrote with its own code: the number of
# stopped decided chains, the verdict error and its upper bound, the status, and the two fits. A row is reproduced when
# every one of these equals the summary's value as a double.

# %%
drawn_by_both = set.intersection(*rows_of_seed.values())
by_problem = [{**c, "fold": c["gsm_row"] % 2 if c["gsm_row"] in drawn_by_both else c["seed"]} for c in chains]
for f in (0, 1):
    members = [c for c in by_problem if c["fold"] == f]
    print(f"fold {f}: {len({c['gsm_row'] for c in members})} problems, {len(members)} chains")
written = json.loads((RES / "problem_folds" / "calibrate_then_stop.json").read_text())["new"]
PROBLEM_CHECKS = ("reproduced", "count_equal", "estimate_bit_for_bit", "upper_bit_for_bit", "status_equal",
                  "fits_bit_for_bit")
problem_rows = []
for r in (r for scorer in er.SKYWORK for r in reading_rows(by_problem, scorer)):
    cell = written[r["scorer"]][f"r2lr_{r['delta']}"]
    fits = written[r["scorer"]]["fits"]
    verdict = {
        "count_equal": int(r["err_den"]) == cell["acc_stopped"]["n_decided"],
        "estimate_bit_for_bit": r["err_est"] == cell["error_at_stop"]["est"],
        "upper_bit_for_bit": r["err_upper"] == cell["error_at_stop"]["upper_one_sided"],
        "status_equal": r["status"] == cell["error_at_stop"]["status"],
        "fits_bit_for_bit": all(r["fits"][k]["intercept"] == fits[k]["b0"]
                                and r["fits"][k]["coef"] == [fits[k]["b1"], fits[k]["b2"]]
                                and r["fits"][k]["n_rows"] == fits[k]["n_rows"] for k in ("fit_fold0", "fit_fold1")),
    }
    verdict = {"reproduced": all(verdict.values()), **verdict}
    written_fits = {k: {"coef": [fits[k]["b1"], fits[k]["b2"]], "intercept": fits[k]["b0"],
                        "prior": r["fits"][k]["prior"]} for k in ("fit_fold0", "fit_fold1")}
    verdict["fits_max_difference_in_ulps"] = max(abs(ulps(a, b)) for a, b in zip(
        fit_values(r["fits"]), fit_values(written_fits), strict=True))
    problem_rows.append({**r, "written": {"err_est": cell["error_at_stop"]["est"],
                                          "err_den": cell["acc_stopped"]["n_decided"],
                                          "err_upper": cell["error_at_stop"]["upper_one_sided"],
                                          "status": cell["error_at_stop"]["status"], "fits": fits},
                         "verdict": verdict})
    print(f"{NAMES[r['scorer']]}, delta {r['delta']}, folds of problems: verdict error {r['err_est']:.6f} on "
          f"{int(r['err_den'])} stopped chains, upper bound {r['err_upper']:.6f}, {r['status']}, censored share "
          f"{r['censored_share']:.4f}; " + ", ".join(f"{k} {verdict[k]}" for k in PROBLEM_CHECKS))
problem_summary = {"rows": len(problem_rows), **{k: sum(row["verdict"][k] for row in problem_rows)
                                                 for k in PROBLEM_CHECKS}}
print(", ".join(f"{k}: {v}" for k, v in problem_summary.items()))

# %% [markdown]
# ## Writing the rows

# %%
OUT.write_text(json.dumps({"rows": out_rows, "summary": summary, "problem_fold_rows": problem_rows,
                           "problem_fold_summary": problem_summary}, indent=1) + "\n")
print(f"rows written: {len(out_rows)} on the seed folds, {len(problem_rows)} on the folds of problems")
