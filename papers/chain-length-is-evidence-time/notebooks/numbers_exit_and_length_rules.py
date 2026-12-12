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
# # Numbers: the certificate and the answer
#
# This notebook computes, at full precision, numbers about the answer at the stop. On the chains scored by the two
# Skywork process reward models, the generator is asked for its answer where a scorer's stop fires, and that answer is
# set against the chain's own answer at its natural end.
#
# It reads the summary `../results/stopping/length_dial_analysis.json` written by `0_length_dial_analysis`, the stored
# correctness labels of the same chains `../results/shared_chains/four_scorer_labels.jsonl.gz`, and the stop-rule
# summary `../results/reanalysis/stop_rules_four_scorers.json`. The values are stored values, except one share, which is
# counted from the stored labels.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`) and, where several
# values print close together, with the words just before the number (`at`), so that it is compared only with the
# number printed after those words. The output is `../results/numbers_exit_and_length_rules.json`. It runs on a CPU in
# a second.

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

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_exit_and_length_rules.json"

def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))

def load(name: str) -> dict:
    return json.loads((RES / "stopping" / name).read_text())


# %% [markdown]
# ## The answer at the stop
#
# For each of the two scorers, the answer is forced where the scorer's stop fires on raw scores: the chain so far is
# followed by the answer marker and the generator answers. The stored summary gives the accuracy of that answer, with
# its interval over problems, and the mean number of steps at the stop. It also gives the accuracy and the mean number
# of steps of the chain's own answer at its natural end; the check below confirms that the natural-end accuracy is the
# same under both scorers.
#
# The main text's paragraph on the certificate and the answer prints three of these values, and they are written a
# second time as it prints them. The appendix on two scorers on the same chains prints the mean numbers of steps at the
# stop.

# %%
summary = load("length_dial_analysis.json")
policy = summary["policy"]
assert all(close(policy[s]["natural_accuracy"], summary["natural_accuracy"]) for s in ("prm_a", "prm_b"))


def bracket(values: list[float]) -> dict:
    return {"value": values[0], "ci": values[1:]}


answer_at_stop_numbers = {
    "_in": "sec:exp-certificate",
    "evidence_stop_policy_smaller_scorer": {
        "accuracy": bracket(policy["prm_a"]["accuracy_bca"]),
        "mean_steps": {
            "_in": ["sec:exp-certificate", "two-prm-paired-sufficiency"],
            "value": policy["prm_a"]["mean_len_bca"][0],
        },
    },
    "evidence_stop_policy_larger_scorer": {
        "accuracy": bracket(policy["prm_b"]["accuracy_bca"]),
        "mean_steps": {
            "_in": ["sec:exp-certificate", "two-prm-paired-sufficiency"],
            "value": policy["prm_b"]["mean_len_bca"][0],
        },
    },
    "natural_end": {"accuracy": summary["natural_accuracy"], "mean_steps": policy["prm_a"]["natural_mean_len"]},
}

certificate_numbers = {
    "_in": "sec:exp-certificate",
    "evidence_stop_policy_accuracy_smaller_and_larger_scorer": [
        policy["prm_a"]["accuracy_bca"][0],
        policy["prm_b"]["accuracy_bca"][0],
    ],
    "natural_end_accuracy": summary["natural_accuracy"],
}
smaller, larger = policy["prm_a"], policy["prm_b"]
print(f"answer at the stop: accuracy {smaller['accuracy_bca'][0]:.4f} and {larger['accuracy_bca'][0]:.4f}"
      f" at {smaller['mean_len_bca'][0]:.4f} and {larger['mean_len_bca'][0]:.4f} steps;"
      f" natural end {summary['natural_accuracy']:.4f} at {smaller['natural_mean_len']:.4f} steps")

# %% [markdown]
# ## The natural end under the decided correctness label
#
# The paper's readings of stop rules score the same chains by a second label, the decided correctness label: whether
# the chain's final answer is right as the answer checker decides it, stored for each chain in
# `../results/shared_chains/four_scorer_labels.jsonl.gz`, with no label where the checker cannot decide. The share of
# the decided chains whose answer at the natural end is right under that label is counted from the stored labels and
# checked against the stop-rule summary `../results/reanalysis/stop_rules_four_scorers.json`, which stores the same
# count and share. The appendix prints it in its readings of the certificate and the answer.

# %%
import gzip  # noqa: E402

decided_chains, right_at_natural_end = 0, 0
with gzip.open(RES / "shared_chains" / "four_scorer_labels.jsonl.gz", "rt") as fh:
    for line in fh:
        if line.strip():
            decided_label = json.loads(line)["label_new"]
            if decided_label is not None:
                decided_chains += 1
                right_at_natural_end += int(bool(decided_label))
natural_end_right_share = right_at_natural_end / decided_chains
stored_base_rate = json.loads((RES / "reanalysis" / "stop_rules_four_scorers.json").read_text())["majority_class_v3"]
stored_base_rate = stored_base_rate["base_rate"]
assert stored_base_rate["n_decided"] == decided_chains and stored_base_rate["n_true"] == right_at_natural_end
assert close(stored_base_rate["decided"], natural_end_right_share)
print(f"decided chains: {decided_chains}, right at the natural end: {right_at_natural_end}, "
      f"share {natural_end_right_share:.6f}")

decided_label_numbers = {
    "_in": "sec:supp-stop-readings",
    "natural_end_right_share_under_the_decided_label": {
        "at": "natural end",
        "value": natural_end_right_share,
    },
}

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "answer_at_the_stop": answer_at_stop_numbers,
    "certificate_and_answer": certificate_numbers,
    "natural_end_under_the_decided_label": decided_label_numbers,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")
