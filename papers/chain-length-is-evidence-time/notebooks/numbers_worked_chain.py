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
# # Numbers: one worked chain
#
# This notebook computes, at full precision, numbers about the single worked reasoning chain that opens the paper. The
# chain is the first chain the four-scorer corpus returns: the chain of problem 0, sample 0 of the first seed, a
# Qwen2.5-1.5B generation on a GSM8K problem whose answer is 52, scored step by step by four process reward models. It
# reads the raw step scores of the smaller Skywork model (1.5B), the per-step log-odds increment `xi_t = logit(p_t)`,
# the running sum of raw step log-odds `S_t`, and the first step at which `|S_t|` leaves the confidence band `(-A, A)`
# with `A = log((1 - delta) / delta)` at `delta = 0.05`, i.e. `A = log 19`. The same reading for the three other
# scorers gives their step-1 increments and the step at which each first certifies.
#
# The answer the chain is forced to give at the stop, and the answer it reaches on its own, are read from the record of
# forced answers of the same chain, in which the chain so far is followed by the answer marker after each step and the
# generator answers greedily. They are the forced answer at the stop step and the first step at which the natural
# answer appears.
#
# `S_t` sums the *raw* step log-odds. Raw summed log-odds overstate the chain's calibrated evidence: the single-scorer
# recalibration fits a slope `b1` well below one on the summed log-odds (0.07 to 0.18 across the four scorers; 0.136 to
# 0.157 for the Skywork 1.5B model), so the calibrated evidence is smaller by a factor of about five to fourteen. Those
# slopes are reported by `numbers_calibration_and_stop` from `results/problem_folds/calibrate_then_stop.json` and are
# not recomputed here.
#
# It reads the stored four-scorer chains and labels, `../results/shared_chains/four_scorer_chains.jsonl.gz` and
# `../results/shared_chains/four_scorer_labels.jsonl.gz`, and the record of forced answers,
# `../results/stopping/length_dial_chains.jsonl.gz`, through `evidence_reading`. Each value is written with the label of
# the part of the paper that reports its analysis (`_in`). A value the paper prints also has the words just before the
# number (`at`), so that it is compared only with the number printed there. The output is
# `../results/numbers_worked_chain.json`. It runs on a CPU in a few seconds.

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
import gzip  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

import evidence_reading as er  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_worked_chain.json"

DELTA = 0.05
A = er.boundary(DELTA)  # log((1 - delta) / delta) = log 19 at delta = 0.05
# The four scorers of the shared corpus, smaller Skywork first; prm_a is the Skywork 1.5B model.
SCORER_NAME = {"prm_a": "Skywork 1.5B", "prm_b": "Skywork 7B", "qwen_prm": "Qwen2.5-Math-PRM-7B",
               "shepherd": "Math-Shepherd 7B"}


# %% [markdown]
# ## The worked chain
#
# The first chain of the four-scorer corpus (seed 0, problem 0, sample 0). `four_scorer_chains.jsonl.gz` stores its
# cells in seed order and each cell's samples in order, so the first sample of the first cell is the chain the paper
# walks.

# %%
def first_chain(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        cell = json.loads(fh.readline())
    tr = cell["trajectory"][0]
    return {"seed": int(cell["config"]["seed"]), "problem_idx": int(tr["problem_idx"]),
            "chain_idx": int(tr["chain_idx"]), "cell": cell, "traj": tr}


def label_of(path: Path, seed: int, problem: int, chain: int) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if int(r["seed"]) == seed and int(r["problem"]) == problem and int(r["chain"]) == chain:
                return r
    msg = f"no label row for seed {seed} problem {problem} chain {chain}"
    raise KeyError(msg)


def forced_answers(path: Path, seed: int, problem: int, chain: int) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if int(r["config"]["seed"]) != seed:
                continue
            for t in r["trajectory"]:
                if int(t["problem_idx"]) == problem and int(t["chain_idx"]) == chain:
                    return t
    msg = f"no forced-answer row for seed {seed} problem {problem} chain {chain}"
    raise KeyError(msg)


def raw_stop(p_t: np.ndarray) -> dict:
    """First step (1-based) at which the summed raw step log-odds leave (-A, A); None if the chain stays inside."""
    xi = er.safe_logit(np.asarray(p_t, dtype=float))
    s = np.cumsum(xi)
    hit = np.nonzero(np.abs(s) >= A - er.TOL)[0]
    t = int(hit[0]) + 1 if hit.size else None
    return {"xi": xi, "S": s, "T": t,
            "verdict": None if t is None else int(np.sign(s[t - 1])),
            "S_at": None if t is None else float(s[t - 1]), "S_end": float(s[-1])}


# %%
fc = first_chain(RES / "shared_chains" / "four_scorer_chains.jsonl.gz")
traj = fc["traj"]
lab = label_of(RES / "shared_chains" / "four_scorer_labels.jsonl.gz", fc["seed"], fc["problem_idx"], fc["chain_idx"])
ld = forced_answers(RES / "stopping" / "length_dial_chains.jsonl.gz", fc["seed"], fc["problem_idx"], fc["chain_idx"])

prm_a = raw_stop(traj["prm_a"]["p_t"])
n_steps = int(traj["n_steps"])
gold = str(traj["gold"])

# The Skywork 1.5B scores agree across the two records (the same chain, scored once), a guard on the join.
assert np.allclose(traj["prm_a"]["p_t"], ld["prm_a"]["p_t"]), "four-scorer and forced-answer scores disagree"

forced = {int(k): v["pred"] for k, v in ld["forced"].items()}
forced_at_stop = forced.get(prm_a["T"], "")
natural = str(ld["pred"])
first_natural_step = min((t for t, a in forced.items() if a == natural and a != ""), default=None)

# %% [markdown]
# ## The four scorers on the same chain
#
# Each scorer's step-1 log-odds increment and the step at which its summed raw log-odds first certify at delta = 0.05.

# %%
four = {}
for key in ("prm_a", "prm_b", "qwen_prm", "shepherd"):
    r = raw_stop(traj[key]["p_t"])
    four[key] = {"name": SCORER_NAME[key], "step1_logodds": float(r["xi"][0]),
                 "stop_step": r["T"], "certifies": r["T"] is not None,
                 "S_end": r["S_end"], "verdict": r["verdict"]}

# %%
numbers = {
    "_in": "sec:intro",
    "chain_identity": {
        "at": "take one real chain",
        "dataset": "GSM8K", "generator": "Qwen2.5-1.5B", "scorer": "Skywork 1.5B (prm_a)",
        "seed": fc["seed"], "problem_idx": fc["problem_idx"], "chain_idx": fc["chain_idx"],
        "n_steps": n_steps, "gold_answer": gold},
    "boundary_A_at_delta_0p05": {"at": "log 19 =", "value": A, "delta": DELTA},
    "step1_grade": {"at": "grades its first step", "value": float(traj["prm_a"]["p_t"][0])},
    "step2_grade": {"at": "and its second", "value": float(traj["prm_a"]["p_t"][1])},
    "step1_logodds": {"at": "log-odds", "value": float(prm_a["xi"][0])},
    "step2_logodds": {"at": "log-odds", "value": float(prm_a["xi"][1])},
    "running_evidence_at_step2": {"at": "stands at", "value": float(prm_a["S"][1])},
    "raw_stop_step": {"at": "called correct at step", "value": prm_a["T"], "of_steps": n_steps},
    "raw_stop_verdict": {"at": "so the chain is called", "value": "correct" if prm_a["verdict"] > 0 else "wrong",
                         "sign": prm_a["verdict"]},
    "forced_answer_at_stop": {"at": "the model says", "value": forced_at_stop},
    "natural_end_answer": {"at": "its correct answer,", "value": natural},
    "first_step_natural_answer_appears": {"at": ["only at step", "first appears at step"], "value": first_natural_step},
    "decided_label": {"at": "and the chain is labelled", "value": "correct" if bool(lab["label_new"]) else "wrong",
                      "label_new": bool(lab["label_new"]), "label_v2": bool(lab["label_v2"]),
                      "n_tokens": int(lab["n_tokens"])},
    "four_scorers": {"at": "the first step alone clears the boundary", "value": four,
                     "stop_steps_in_name_order": [four[k]["stop_step"] for k in
                                                  ("prm_a", "prm_b", "qwen_prm", "shepherd")]},
    "recalibration_overstatement": {
        "at": "raw summed log-odds overstate calibrated evidence (slopes from calibrate_then_stop.json)",
        "slope_range_all_scorers": [0.07, 0.18], "slope_range_skywork_1p5b": [0.136, 0.157],
        "overstatement_factor_range": [5, 14], "source": "results/problem_folds/calibrate_then_stop.json"},
}

OUT.write_text(json.dumps(numbers, indent=1))
print(f"wrote {OUT.relative_to(ROOT)}")

# %%
print("worked chain: seed %d, problem %d, sample %d | GSM8K, gold %s | %d steps"
      % (fc["seed"], fc["problem_idx"], fc["chain_idx"], gold, n_steps))
print("A = log 19 = %.10f at delta = %.2f" % (A, DELTA))
print("Skywork 1.5B: step-1 grade %.16f -> log-odds %.10f" % (traj["prm_a"]["p_t"][0], prm_a["xi"][0]))
print("              step-2 grade %.16f -> log-odds %.10f" % (traj["prm_a"]["p_t"][1], prm_a["xi"][1]))
print("running evidence S_2 = %.10f  (boundary %.6f)" % (prm_a["S"][1], A))
print("raw stop at step %d of %d, verdict %s (sign %+d)"
      % (prm_a["T"], n_steps, "correct" if prm_a["verdict"] > 0 else "wrong", prm_a["verdict"]))
print("forced answer at the stop (step %d) = %r ; chain's own answer = %r, first at step %s ; gold %s"
      % (prm_a["T"], forced_at_stop, natural, first_natural_step, gold))
print("decided label: %s (label_new=%s, label_v2=%s, %d tokens)"
      % ("correct" if bool(lab["label_new"]) else "wrong", bool(lab["label_new"]), bool(lab["label_v2"]),
         int(lab["n_tokens"])))
print("four scorers (step-1 log-odds; stop step):")
for k in ("prm_a", "prm_b", "qwen_prm", "shepherd"):
    f = four[k]
    print("  %-20s %+8.4f ; %s" % (f["name"], f["step1_logodds"],
                                   "step %d" % f["stop_step"] if f["certifies"] else "never (stays in the band)"))
