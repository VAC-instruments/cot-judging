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
# # Numbers: the run settings
#
# This notebook writes, at full precision, the settings of the runs reported in the paper. They are the levels of its
# bootstrap intervals, the sampling settings of the cached panel's generation run at two model scales, the confidence
# targets at which a reading is taken and the confidence target of a stop. The stored summaries do not contain most of
# these settings. They are read from `../configs/reported_settings.json`, whose entries describe each setting in plain
# words.
#
# Most values are settings as the runs set them. The rest is arithmetic on settings: the level of an interval is
# computed from the quantiles, percentiles or tail levels that bound it.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`) and, where that part
# prints other numbers, the words just before the number (`at`), so that it is compared only with the number printed
# there. The output is `../results/numbers_reported_settings.json`. It runs on a CPU in under a second.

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
OUT = ROOT / "results" / "numbers_reported_settings.json"
CONFIG = ROOT / "configs" / "reported_settings.json"


def central_level(bounds: list[float], scale: float = 1.0) -> float:
    # The level of a two-sided interval cut at a lower and an upper quantile (or percentile, with scale 100).
    lower, upper = (b / scale for b in bounds)
    assert 0.0 < lower < upper < 1.0
    assert abs(lower - (1.0 - upper)) < 1e-12  # the two tails are equal
    return upper - lower


# %% [markdown]
# ## The settings
#
# Each entry of the configuration file, with its description.

# %%
config = json.loads(CONFIG.read_text())
setting = {key: entry["value"] for key, entry in config.items()}
for key, entry in config.items():
    print(f"{key} = {entry['value']}  ({entry['about']})")

# %% [markdown]
# ## Interval levels
#
# The tie-order readings bound their bootstrap interval over population draws at two quantiles of the resampled seed
# means. The InfoSat comparisons take two percentiles of the resampled paired differences. The reading
# of two scorers on the same chains takes two tail levels of its bias-corrected and accelerated intervals.

# %%
levels = {
    "tie_order_readings": central_level(setting["seed_bootstrap_quantiles_of_tie_order_readings"]),
    "saturation_stop": central_level(setting["saturation_stop_bootstrap_percentiles"], scale=100.0),
    "two_scorers": central_level(setting["two_scorer_bca_tail_levels"]),
}
for name, level in levels.items():
    print(f"{name}: {level!r}")

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "tie_order_reading_interval_level": {"_in": "fig:drift-split-dial", "value": levels["tie_order_readings"]},
    "saturation_stop_interval_level": {
        "_in": "infosat-controller-vs-fixed-length",
        "at": "percentile bootstrap",
        "value": levels["saturation_stop"],
    },
    "two_scorer_interval_level": {
        "_in": "two-prm-paired-sufficiency",
        "at": "transport slope is",
        "value": levels["two_scorers"],
    },
    "two_scale_sampling": {
        "_in": ["sec:ledger", "intrinsic-time-ledger-real-reasoning-at-scale"],
        "temperature": {"at": "temperature", "value": setting["two_scale_sampling_temperature"]},
        "top_p": {"at": "top-$p$", "value": setting["two_scale_sampling_top_p"]},
    },
    # The larger generator's default repetition penalty, printed with the decoding settings of the cached panel's
    # generation run.
    "two_scale_larger_generator_repetition_penalty": {
        "_in": "intrinsic-time-ledger-real-reasoning-at-scale",
        "at": "repetition penalty",
        "value": setting["two_scale_larger_generator_repetition_penalty"],
    },
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"records: {len(numbers)}")

# %% [markdown]
# ## The confidence targets on real chains
#
# The stop on real chains is read at three confidence targets, from the loosest to the tightest. Each value is written
# for the places where it prints right after the symbol of the target and an equals sign, alone or as the first of a
# list of targets. Where a part of the paper prints other numbers in such a list, only the loosest and the tightest
# target are written for it, with anchors that also name the words before the symbol. The figure of the sweep of the
# target on real chains starts its range at the tightest.

# %%
confidence = setting["confidence_targets_on_real_chains"]
assert confidence == sorted(confidence, reverse=True) and len(confidence) == 3
loosest, middle, tightest = confidence
assert 0.0 < tightest < middle < loosest < 0.5

numbers["confidence_targets_on_real_chains"] = {
    "at": "\\delta =",
    "all_three": {
        "_in": ["changepoint-allocation-real-workload", "dense-reward-finetune", "sec:supp-allocator-readings"],
        "value": confidence,
    },
    # Where these parts print a margin right after a target, the plain anchor would be nearer to the margin than the
    # margin's own anchor, so the anchors here also name the words before the symbol.
    "loosest_and_tightest": {
        "_in": ["sec:exp-calibration", "sec:eval-real-summary", "sec:supp-calibration-readings"],
        "at": [
            "raw scores at $\\delta =",
            "recalibrated scores at $\\delta =",
            ". at $\\delta =",
            "$0.0228$ at $\\delta =",
        ],
        "value": [loosest, tightest],
    },
    "start_of_the_sweep": {"_in": "fig:delta-sweep", "at": "\\delta$ from", "value": tightest},
}
print(f"confidence targets: {confidence}")

# %% [markdown]
# ## Writing the numbers, with the targets

# %%
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"records: {len(numbers)}")

# %% [markdown]
# ## The target of the raw-score stop that orders four scorers
#
# The section on the rate that sets the stop compares the mean stopping times of four scorers on the same chains, each
# stopped on its raw scores at the tightest of the targets at which the paper reads its stop on real chains. The target
# is written for that section, where it prints right after its symbol and an equals sign.

# %%
numbers["confidence_target_of_the_four_scorer_raw_stop"] = {
    "_in": "sec:exp-rate",
    "at": "\\delta =",
    "value": tightest,
}

# %% [markdown]
# ## The ends of the sweep of the confidence target on real chains
#
# The sweep of the confidence target on real chains reads the stop at four targets. The grid in the configuration is
# checked against the grid that the stored summary of the sweep records, and its loosest target against the tightest of
# the targets at which the paper reads its stop on real chains. The paper prints the range of the sweep by its two ends.
# The loosest end is written for the places where it prints right after the symbol of the target (the section of the
# sweep and the detailed readings of the stop) or right after the name of the target (the synthetic checks). The
# tightest end prints as a power of ten, which the comparison with the paper does not read as a number, so it is shown
# here and not written.

# %%
sweep = setting["confidence_target_sweep_grid"]
assert sweep == sorted(sweep, reverse=True) and len(set(sweep)) == len(sweep)
stored_sweep = json.loads((ROOT / "results" / "allocation" / "confidence_target_sweep.json").read_text())
assert [float(target) for target in stored_sweep["deltas"]] == sweep
sweep_loosest, sweep_tightest = sweep[0], sweep[-1]
assert sweep_loosest == tightest
print(f"sweep of the target: {len(sweep)} targets, from {sweep_loosest!r} to {sweep_tightest!r}")

numbers["confidence_target_sweep_on_real_chains"] = {
    "loosest_end": {
        "_in": ["confidence-target-sweep-real-chains", "sec:supp-stop-readings"],
        "at": "\\delta$",
        "value": sweep_loosest,
    },
    "loosest_end_in_the_synthetic_checks": {
        "_in": "sec:exp-d1",
        "at": "confidence target",
        "value": sweep_loosest,
    },
}

# %% [markdown]
# ## Writing the numbers, with the target of the raw-score stop and the ends of the sweep

# %%
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"records: {len(numbers)}")

# %% [markdown]
# ## The confidence targets of the allocation studies
#
# The allocation studies on the cached panel read the stop on raw scores at one confidence target, and through the
# held-out recalibration of the step log-odds at a looser one. The recalibrated target is checked here against the
# evidence boundary that the stored censoring summary of its reading records: the log of one minus the target over the
# target. The next section checks the raw-score target against the cards of the metering study. Each target is written
# for the sections of those studies, where it prints right after the symbol of the target and an equals sign. The
# opening paragraph of the experiments prints both targets and other targets follow in its section, so there the
# anchors also name the words before the symbol.

# %%
import math  # noqa: E402

raw_target = setting["allocation_raw_score_confidence_target"]
recalibrated_target = setting["allocation_recalibrated_confidence_target"]
assert 0.0 < raw_target < recalibrated_target < 0.5


def evidence_boundary(target: float) -> float:
    # The boundary on the summed step evidence at which the stop fires, at a confidence target.
    return math.log((1.0 - target) / target)


recalibrated_censoring = json.loads(
    (ROOT / "results" / "allocation" / "recalibrated_stop_censoring.json").read_text()
)
assert abs(recalibrated_censoring["boundary_A"] - evidence_boundary(recalibrated_target)) < 1e-12
print(f"raw scores: target {raw_target!r}, boundary {evidence_boundary(raw_target)!r}")
print(f"held-out recalibration: target {recalibrated_target!r}, boundary {evidence_boundary(recalibrated_target)!r}")

numbers["confidence_targets_of_the_allocation_studies"] = {
    "at": "\\delta =",
    "raw_scores": {
        "_in": [
            "ledgeralloc-ttc-allocation",
            "levelcross-vs-meanrate-meter",
            "metering-reliability-and-attenuation-ceiling",
            "sec:metering-reliability",
            "sec:allocator",
            "sec:supp-meter-readings",
            "sec:metering-limits",
            "sec:supp-allocator-readings",
        ],
        "value": raw_target,
    },
    "held_out_recalibration": {
        "_in": ["sec:metering-reliability", "sec:allocator", "sec:supp-meter-readings", "sec:supp-allocator-readings"],
        "value": recalibrated_target,
    },
    "opening_of_the_experiments": {
        "_in": "sec:experiments",
        "raw_scores": {"at": "raw scores at $\\delta =", "value": raw_target},
        "held_out_recalibration": {"at": "calibration} at $\\delta =", "value": recalibrated_target},
    },
}

# %% [markdown]
# ## Writing the numbers, with the targets of the allocation studies

# %%
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"records: {len(numbers)}")

# %% [markdown]
# ## The confidence targets of the metering figure and of the level-crossing comparison
#
# Every panel of the metering figure reads the stop on raw scores at the target of the allocation studies. The stored
# reading behind its first panel, on the cached panel's 350 problems, records that target and its evidence boundary in
# every card, and both are checked against the configuration. The comparison of the level-crossing meter with the
# mean-rate meter on the same 350 problems reads the stop on raw scores and through the held-out recalibration. Its
# stored summary names each reading by its scores and its target, and each name is checked against the two targets of
# the configuration. The raw-score target is written for the parts of the paper that report the metering study, and the
# recalibrated target for the section of the comparison, where each prints right after the symbol of the target and an
# equals sign.

# %%
demerged_cards = json.loads((ROOT / "results" / "allocation" / "metering_reliability_demerged.json").read_text())[
    "cells"
]["preflight_card"]["cards"]
assert demerged_cards
assert all(card["delta"] == raw_target for card in demerged_cards.values())
assert all(abs(card["A"] - evidence_boundary(raw_target)) < 1e-12 for card in demerged_cards.values())

level_crossing = json.loads((ROOT / "results" / "allocation" / "levelcross_meter_separated_problems.json").read_text())
# A reading's name opens with its scores and its target, as in raw_delta_0.05_undecided_right.
reading_targets: dict[str, set[float]] = {}
for readings in level_crossing.values():
    for name in readings:
        scores, _, rest = name.partition("_delta_")
        reading_targets.setdefault(scores, set()).add(float(rest.split("_")[0]))
assert reading_targets == {"raw": {raw_target}, "recalibrated": {recalibrated_target}}
print(f"metering figure: {len(demerged_cards)} cards at the target {raw_target!r}")
print(f"level-crossing comparison: {sum(len(readings) for readings in level_crossing.values())} readings")
for scores, targets_of_the_readings in reading_targets.items():
    print(f"  {scores} scores: target {sorted(targets_of_the_readings)}")

numbers["confidence_target_of_the_metering_figure"] = {
    "_in": ["sec:metering-reliability", "metering-reliability-and-attenuation-ceiling"],
    "at": "\\delta =",
    "value": raw_target,
}
numbers["recalibrated_target_of_the_level_crossing_comparison"] = {
    "_in": "levelcross-vs-meanrate-meter",
    "at": "\\delta =",
    "value": recalibrated_target,
}

# %% [markdown]
# ## Writing the numbers, with the targets of the metering figure and of the level-crossing comparison

# %%
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"records: {len(numbers)}")
