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

# %%
# One OpenBLAS kernel on every x86 host with AVX2 and FMA fixes the numeric path, so that records repeat bit for bit.
from __future__ import annotations

import os
from pathlib import Path

cpuinfo = Path("/proc/cpuinfo")
if cpuinfo.exists() and {"avx2", "fma"} <= set(cpuinfo.read_text().split()):
    os.environ["OPENBLAS_CORETYPE"] = "Haswell"

# %% [markdown]
# # Numbers: ranking problems by cost within the groups that share one recalibration fit
#
# This notebook gives, at full precision, numbers about ranking problems by cost under the held-out recalibration at a
# confidence target of 0.2, with each committed chain counted in full. The recalibration is fitted separately for each
# pair of generator and dataset, on one half of its problems, and applied to the other half. The problems therefore
# fall into six groups, each read through one applied fit.
#
# For each way of counting undecided chains, the notebook reads the rank correlation of a predictor with cost pooled
# over all problems, and the same correlation within the groups, averaged with weights equal to the group sizes. The
# predictors are the rate over all of a problem's chains and a 10-step probe. For the probe, the within-group value is
# also read without the odd half of the 7B generator's GSM8K problems. Groups with fewer problems than the stored
# minimum size are left out of the within-group average.
#
# It reads `../results/allocation/heldout_ranking_within_calibration_groups.json`. Every value written is a stored
# value. The weighted averages are recomputed from the stored group sizes and group correlations as a check, and the
# check also confirms which intervals cover zero.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`) and with the words
# just before the number (`at`), so that it is compared only with the number printed after those words. The output is
# `../results/numbers_heldout_ranking_within_groups.json`. It runs on a CPU in a few seconds.

# %%
import json  # noqa: E402
import math  # noqa: E402

stored = json.loads(
    Path("../results/allocation/heldout_ranking_within_calibration_groups.json").read_text(encoding="utf-8")
)
LABELINGS = ("undecided_counted_wrong", "undecided_counted_right")
min_size = stored["minimum_group_size"]


def weighted_mean(sizes: dict, correlations: dict, groups: list) -> float:
    total = sum(sizes[g] for g in groups)
    return sum(sizes[g] * correlations[g] for g in groups) / total


def covers_zero(interval: list) -> bool:
    return interval[0] <= 0.0 <= interval[1]


# %% [markdown]
# The within-group value of each cell is the size-weighted average of the group correlations over the groups that have
# at least the minimum number of problems. The value without one group drops that group from the same average.

# %%
for labeling in LABELINGS:
    part = stored[labeling]
    cells = [part["all_solvable_problems"][p] for p in ("rate_over_all_chains", "probe_10_steps")]
    for cell in cells:
        within = cell["within_fit_groups"]
        sizes, groups = within["group_sizes"], within["groups_included"]
        assert all(sizes[g] >= min_size for g in groups)
        assert all(sizes[g] < min_size for g in within["groups_left_out_below_minimum_size"])
        again = weighted_mean(sizes, within["group_rank_correlations"], groups)
        assert math.isclose(again, within["weighted_rank_correlation"], rel_tol=0.0, abs_tol=1e-12)
    probe = part["all_solvable_problems"]["probe_10_steps"]
    dropped = probe["within_fit_groups_without_7b_gsm8k_odd_half"]
    within = probe["within_fit_groups"]
    assert "7b_gsm8k_odd_half" not in dropped["groups_included"]
    again = weighted_mean(within["group_sizes"], within["group_rank_correlations"], dropped["groups_included"])
    assert math.isclose(again, dropped["weighted_rank_correlation"], rel_tol=0.0, abs_tol=1e-12)

# %% [markdown]
# The checks below confirm the intervals that the paper describes in words. On all solvable problems the within-group
# intervals of the rate and of the probe exclude zero, and the probe's interval without the odd half of the 7B GSM8K
# problems covers zero.

# %%
for labeling in LABELINGS:
    full = stored[labeling]["all_solvable_problems"]
    for predictor in ("rate_over_all_chains", "probe_10_steps"):
        assert not covers_zero(full[predictor]["within_fit_groups"]["bca_interval"])
    assert covers_zero(full["probe_10_steps"]["within_fit_groups_without_7b_gsm8k_odd_half"]["percentile_interval"])


# %%
def by_labeling(read) -> dict:
    return {labeling: read(stored[labeling]) for labeling in LABELINGS}


numbers = {
    "pooled_rate_over_all_chains": {
        "_in": ["sec:metering-reliability", "sec:supp-meter-readings"],
        "at": "problem's chains",
        **by_labeling(lambda p: p["all_solvable_problems"]["rate_over_all_chains"]["pooled_rank_correlation"]),
    },
    "rate_over_all_chains_within_fit_groups": {
        "_in": ["sec:metering-reliability", "sec:supp-meter-readings"],
        "at": "correlation with cost",
        **by_labeling(
            lambda p: p["all_solvable_problems"]["rate_over_all_chains"]["within_fit_groups"]["weighted_rank_correlation"]
        ),
    },
    "probe_10_steps_within_fit_groups": {
        "_in": ["sec:metering-reliability", "sec:supp-meter-readings"],
        "at": "step probe",
        **by_labeling(
            lambda p: p["all_solvable_problems"]["probe_10_steps"]["within_fit_groups"]["weighted_rank_correlation"]
        ),
    },
    "probe_10_steps_within_fit_groups_without_7b_gsm8k_odd_half": {
        "_in": ["sec:metering-reliability", "sec:supp-meter-readings"],
        "at": "the probe",
        **by_labeling(
            lambda p: p["all_solvable_problems"]["probe_10_steps"]["within_fit_groups_without_7b_gsm8k_odd_half"][
                "weighted_rank_correlation"
            ]
        ),
    },
}

# %%
out = Path("../results/numbers_heldout_ranking_within_groups.json")
out.write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")
print("wrote", out.name, "with", sum(len(v) - 2 for v in numbers.values()), "values")
