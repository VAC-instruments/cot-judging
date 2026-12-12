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
# # Numbers: the stop on recalibrated scores
#
# This notebook computes, at full precision, numbers about the stop on recalibrated scores. The analysis recalibrates
# each of four process reward models with a three-parameter logistic map of the summed step log-odds and the step
# index, fitted on the chains of one fold of problems and applied to the chains of the other, so that every chain of a
# problem is in one fold. It then reads the sequential stop on the raw and on the recalibrated scores.
#
# It reads the summaries that notebook `0_problem_fold_reading` writes with the folds of problems:
# `../results/problem_folds/calibrate_then_stop.json`, `../results/problem_folds/stop_rules_four_scorers.json` and
# `../results/problem_folds/calibration_denominators.json`, the stop's crossings and censoring split by the chain's
# label. From the first two it reads the values stored under `new`, in which a verdict is scored on the chains whose
# label the answer checker could decide. Most values are stored values. The rest is arithmetic on stored values: the
# change in verdict accuracy under the recalibration and the bound on it that the paper states, and the gap between the
# recalibrated stop and the best rejection rule on raw scores. It also gives the raw stop's accuracy above the majority
# class, ranges over the four reward models, and the placement of each interval against the level that the paper's
# guarantee gives the quantity it bounds.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`) and, where several
# values print there, the words just before the number (`at`), so that it is compared only with the number printed
# after those words. The output is `../results/numbers_calibration_and_stop.json`. It runs on a CPU in a few seconds.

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
from pathlib import Path  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FOLDS = RES / "problem_folds"
OUT = RES / "numbers_calibration_and_stop.json"

SCORERS = ("prm_a", "prm_b", "qwen_prm", "shepherd")
SATURATED = ("qwen_prm", "shepherd")
LEVEL = "0.05"


def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def by_problem(name: str) -> dict:
    return json.loads((FOLDS / name).read_text())


def estimate(entry: dict) -> dict:
    return {"value": entry["est"], "ci": list(entry["ci95"])}


# %% [markdown]
# ## The confidence target
#
# The stop halts a chain once its evidence reaches $\pm A_\delta$, with $A_\delta = \log((1-\delta)/\delta)$. The
# stored summary has the level $\delta$ and the boundary, and the check below confirms that the two agree. A verdict
# issued at the stop is read from the posterior on the chain's history, so it is wrong with stated probability at most
# $\delta$ at either boundary, and correct with stated probability at least $1 - \delta$.

# %%
stop_summary = by_problem("calibrate_then_stop.json")
rule_summary = by_problem("stop_rules_four_scorers.json")
denominators = by_problem("calibration_denominators.json")
stop = stop_summary["new"]
swept = rule_summary["new"]

arms = ("raw_r2", "r2lr")
delta = stop["qwen_prm"][f"r2lr_{LEVEL}"]["delta"]
boundary = math.log((1.0 - delta) / delta)
assert all(close(stop[s][f"{a}_{LEVEL}"]["delta"], delta) for s in SCORERS for a in arms)
assert all(close(stop[s][f"{a}_{LEVEL}"]["A"], boundary) for s in SCORERS for a in arms)
stated_confidence = 1.0 - delta
print(f"delta = {delta}, boundary = {boundary:.6f}, stated probability of a correct verdict >= {stated_confidence:.6f}")

# %% [markdown]
# ## The stop on recalibrated scores
#
# For each reward model the map $\mathrm{logit}\,\pi_t = b_0 + b_1 \sum_{s \le t} \mathrm{logit}(p_s) + b_2\,t$ is fitted
# on the chains of one fold of problems and applied to the chains of the other. The stored summary has the two fits,
# and the stop's mean stopping step, verdict accuracy and censored share on the raw and on the recalibrated scores,
# with intervals over problems. Verdict accuracy counts the chains with a decided label; the mean stopping step and the
# censored share count every chain.
#
# Three kinds of reading are arithmetic on stored values. For the two reward models of the first family: the change in
# verdict accuracy under the recalibration. For the two saturated reward models: the gap between the recalibrated stop
# and the best rejection rule on raw scores, and the higher of the peak accuracies of the running minimum and the
# running product in the stop-rule summary. For the same two models: the raw stop's accuracy above the majority class of
# the decided chains. Over the four reward models: the range of the censored share after the recalibration, and the
# range of the verdict accuracy before and after the recalibration.

# %%
raw = {s: stop[s][f"raw_r2_{LEVEL}"] for s in SCORERS}
cal = {s: stop[s][f"r2lr_{LEVEL}"] for s in SCORERS}
slope = {s: [stop[s]["fits"][f"fit_fold{k}"]["b1"] for k in (0, 1)] for s in SCORERS}
offset = {s: [stop[s]["fits"][f"fit_fold{k}"]["b2"] for k in (0, 1)] for s in SCORERS}
# The per-step offset is negative for every reward model but the larger of the first family.
assert all(b < 0 for s in SCORERS if s != "prm_b" for b in offset[s]) and all(b > 0 for b in offset["prm_b"])

accuracy_raw = {s: raw[s]["acc_all"]["decided"] for s in SCORERS}
accuracy_cal = {s: cal[s]["acc_all"]["decided"] for s in SCORERS}
assert all(close(cal[s]["acc_all_ci"]["est"], accuracy_cal[s]) for s in SCORERS)
assert all(close(cal[s]["mean_T_ci"]["est"], cal[s]["mean_T"]) for s in SCORERS)
change = {s: accuracy_cal[s] - accuracy_raw[s] for s in ("prm_a", "prm_b")}

for s in SATURATED:
    assert close(swept[s][LEVEL]["ref"]["accuracy"], accuracy_cal[s])
best_rejection = {s: max(swept[s][LEVEL]["min_max_accuracy"], swept[s][LEVEL]["prod_max_accuracy"]) for s in SATURATED}
gap_to_best_rejection = {s: best_rejection[s] - accuracy_cal[s] for s in SATURATED}

decided_share_correct = rule_summary["majority_class_v3"]["base_rate"]["decided"]
assert rule_summary["majority_class_v3"]["base_rate"]["n_decided"] == raw["qwen_prm"]["acc_all"]["n_decided"]
majority = max(decided_share_correct, 1.0 - decided_share_correct)
above_majority = {s: accuracy_raw[s] - majority for s in SATURATED}

censored_after = [cal[s]["censored"] for s in SCORERS]
for s in SCORERS:
    print(
        f"{s}: slopes {slope[s][0]:.4f} and {slope[s][1]:.4f}; mean step {raw[s]['mean_T']:.4f} -> {cal[s]['mean_T']:.4f};"
        f" verdict accuracy {accuracy_raw[s]:.4f} -> {accuracy_cal[s]:.4f};"
        f" censored {raw[s]['censored']:.4f} -> {cal[s]['censored']:.4f}"
    )
for s in SATURATED:
    print(f"{s}: best rejection rule {best_rejection[s]:.4f}, gap {gap_to_best_rejection[s]:.4f};"
          f" raw stop above the majority class {above_majority[s]:.4f}")


def pair(values: dict) -> dict:
    return {"qwen": values["qwen_prm"], "math_shepherd": values["shepherd"]}


calibrated_stop_numbers = {
    "_in": "calibrated-stop",
    "slopes_smaller_first_family_scorer": {
        "at": "summed log-odds are",
        "fit_fold_0": slope["prm_a"][0],
        "fit_fold_1": slope["prm_a"][1],
    },
    "slopes_larger_first_family_scorer": {
        "at": "smaller first-family scorer",
        "fit_fold_0": slope["prm_b"][0],
        "fit_fold_1": slope["prm_b"][1],
    },
    "slopes_saturated_scorers": {"qwen": slope["qwen_prm"], "math_shepherd": slope["shepherd"]},
    "first_family_accuracy_change": {
        "at": ["smaller scorer's verdict accuracy", "the larger's"],
        "smaller": change["prm_a"],
        "larger": change["prm_b"],
    },
    "qwen_mean_stopping_step": {
        "at": "qwen scorer's stopping time",
        "raw": raw["qwen_prm"]["mean_T"],
        "recalibrated": cal["qwen_prm"]["mean_T"],
    },
    "qwen_after_recalibration": {
        "at": "verdict accuracy reaches",
        "verdict_accuracy": accuracy_cal["qwen_prm"],
        "censored_share": cal["qwen_prm"]["censored"],
    },
    "math_shepherd_mean_stopping_step": {
        "at": "math-shepherd's stopping time",
        "raw": raw["shepherd"]["mean_T"],
        "recalibrated": cal["shepherd"]["mean_T"],
    },
    "math_shepherd_after_recalibration": {
        "at": "its accuracy reaches",
        "verdict_accuracy": accuracy_cal["shepherd"],
        "censored_share": cal["shepherd"]["censored"],
    },
    "gap_below_best_rejection_rule": pair(gap_to_best_rejection),
    "censored_share_after_recalibration_range": {
        "at": "after the recalibration",
        "value": [min(censored_after), max(censored_after)],
    },
    "censored_share_raw_saturated_scorers": {
        "at": "chains are censored",
        **pair({s: raw[s]["censored"] for s in SATURATED}),
    },
    "table_confidence_level": {"_in": "tab:calibrated-stop", "at": "\\delta =", "value": delta},
}

# %% [markdown]
# ## The readings where the paper restates them
#
# These readings are restated in the main text's section on calibrating the scorer, in the appendix's detailed readings
# of the calibration, in the caption of the figure on what the scores certify, and in the summary of the real-chain
# findings. Each value there is written with the words before its number. The majority class is the more frequent label
# among the chains with a decided label, read from the stop-rule summary.

# %%
range_raw = [min(accuracy_raw.values()), max(accuracy_raw.values())]
range_cal = [min(accuracy_cal.values()), max(accuracy_cal.values())]
main_text_numbers = {
    "_in": ["sec:exp-calibration", "sec:supp-calibration-readings"],
    "raw_stop_above_majority_class": {"at": "one to two steps,", **pair(above_majority)},
    "raw_censored_share": {"at": "of their chains,", **pair({s: raw[s]["censored"] for s in SATURATED})},
    "confidence_level_of_the_recalibrated_stop": {"at": "two families at $\\delta =", "value": delta},
    "recalibrated_verdict_accuracy": {"at": "they reach", **pair(accuracy_cal)},
    "recalibrated_mean_step_and_censored_share": {
        "at": "of verdict accuracy at",
        "mean_stopping_step": pair({s: cal[s]["mean_T"] for s in SATURATED}),
        "censored_share": pair({s: cal[s]["censored"] for s in SATURATED}),
    },
    "confidence_level_stated": {"at": "stated confidence", "value": delta},
    "verdict_accuracy_range_raw": {"at": "stop's verdict accuracy is", "value": range_raw},
    "verdict_accuracy_range_recalibrated": {"at": "on raw scores and", "value": range_cal},
}
figure_numbers = {"_in": "fig:scorers-certify", "confidence_level": {"at": "\\delta =", "value": delta}}
summary_numbers = {
    "_in": "sec:eval-real-summary",
    "raw_stop_above_majority_class": {"at": "one to two steps,", **pair(above_majority)},
    "raw_censored_share": {"at": "above the majority class, with", **pair({s: raw[s]["censored"] for s in SATURATED})},
}
print(f"raw verdict accuracy {range_raw[0]:.4f} to {range_raw[1]:.4f}; recalibrated {range_cal[0]:.4f} to {range_cal[1]:.4f}")

# %% [markdown]
# ## The bound on the smaller first-family scorer's change in verdict accuracy
#
# The paper states that the recalibration leaves the smaller first-family scorer's verdict accuracy within a bound of
# its raw value. A bound the paper states is computed from the stored change: its magnitude rounded up, that is
# outward, at the printed precision of three decimals.

# %%
smaller_change = change["prm_a"]
smaller_change_bound = math.ceil(round(abs(smaller_change) * 1000, 9)) / 1000
assert abs(smaller_change) <= smaller_change_bound
print(f"smaller first-family scorer: change in verdict accuracy {smaller_change:+.6f}, within {smaller_change_bound:.3f}")
accuracy_change_bound_numbers = {
    "_in": "calibrated-stop",
    "smaller_first_family_scorer_accuracy_change_bound": {
        "at": "smaller scorer's verdict accuracy",
        "value": smaller_change_bound,
    },
}

# %% [markdown]
# ## The share of stopping chains that stop at the wrong boundary
#
# A verdict issued at the stop is wrong when the chain's evidence reaches the boundary of the other answer. For each
# reward model on the recalibrated scores at the confidence target, the stored summary gives the share of the decided
# chains that stop and stop at the wrong boundary, with its interval over problems. Its denominator is the decided
# chains that cross a boundary, both boundaries pooled. The guarantee whose denominator matches it is that of a
# verdict read from the posterior on the chain's history: such a verdict is wrong with probability at most $\delta$ at
# either boundary, so the share is set against $\delta$. The main text prints the four shares in its section on
# calibrating the scorer, and the appendix in its detailed readings of the calibration.

# %%
wrong_boundary = {s: cal[s]["error_at_stop"] for s in SCORERS}
# The stored summary also keeps the class-conditional bound delta / (1 - delta) beside each share; it is not the
# benchmark of a share among crossings, and only its value is checked here.
assert all(close(wrong_boundary[s]["bound"], delta / (1.0 - delta)) for s in SCORERS)
for s in SCORERS:
    low, high = wrong_boundary[s]["ci95"]
    print(f"{s}: wrong-boundary share {wrong_boundary[s]['est']:.6f} [{low:.6f}, {high:.6f}], against delta = {delta}")
wrong_boundary_numbers = {
    "_in": ["sec:exp-calibration", "sec:supp-calibration-readings"],
    "wrong_boundary_share_first_family": {
        "at": ["skywork scorers,", "the share is"],
        "smaller": wrong_boundary["prm_a"]["est"],
        "larger": wrong_boundary["prm_b"]["est"],
    },
    "wrong_boundary_share_further_families": {
        "at": "further families the shares",
        **pair({s: wrong_boundary[s]["est"] for s in SATURATED}),
    },
}

# %% [markdown]
# ## The wrong-boundary share against $\delta$ at the three confidence targets
#
# The main text reads intervals of the wrong-boundary share in words: whether an excess over $\delta$ is resolved,
# whether an interval contains $\delta$, and under how many reward models the stop meets its stated confidence. For
# each reward model on the recalibrated scores and each confidence target, the stored summary gives the share of the
# decided chains that stop at the wrong boundary and its interval over problems. Each interval is placed against the
# level $\delta$: wholly above, containing or wholly below.
#
# The stop states that a verdict at either boundary is wrong with probability at most $\delta$, and the paper judges
# whether the stop reaches that confidence by the share itself. A reward model therefore meets the stated confidence
# when its share is at most $\delta$. A second count takes the stricter reading, under which the interval lies wholly
# below $\delta$. These readings print no digit, and their anchor occurs nowhere in the paper, so they count at no
# printed number.

# %%
TARGETS = ("0.05", "0.1", "0.2")  # the three confidence targets, as the stored summary keys them
NAMES = {
    "prm_a": "smaller_first_family",
    "prm_b": "larger_first_family",
    "qwen_prm": "qwen",
    "shepherd": "math_shepherd",
}


def against_bound(interval: list[float], bound: float) -> str:
    lower, upper = interval
    if lower > bound:
        return "wholly above"
    if upper < bound:
        return "wholly below"
    return "containing"


by_target, meeting_by_share, meeting_wholly_below, containing, wholly_above = {}, {}, {}, {}, {}
for target in TARGETS:
    level = stop["qwen_prm"][f"r2lr_{target}"]["delta"]
    assert close(level, float(target)) and all(close(stop[s][f"r2lr_{target}"]["delta"], level) for s in SCORERS)
    shares = {s: stop[s][f"r2lr_{target}"]["error_at_stop"] for s in SCORERS}
    assert all(close(shares[s]["bound"], level / (1.0 - level)) for s in SCORERS)
    placed = {s: against_bound(shares[s]["ci95"], level) for s in SCORERS}
    by_target[target] = {"benchmark": level}
    for s in SCORERS:
        by_target[target][NAMES[s]] = {**estimate(shares[s]), "interval_against_delta": placed[s]}
        lower, upper = shares[s]["ci95"]
        print(f"delta {target}, {NAMES[s]}: share {shares[s]['est']:.6f} [{lower:.6f}, {upper:.6f}],"
              f" against delta {level}: interval {placed[s]}")
    meeting_by_share[target] = sum(shares[s]["est"] <= level for s in SCORERS)
    meeting_wholly_below[target] = sum(placed[s] == "wholly below" for s in SCORERS)
    containing[target] = sum(placed[s] == "containing" for s in SCORERS)
    wholly_above[target] = sum(placed[s] == "wholly above" for s in SCORERS)
    print(f"delta {target}: {meeting_by_share[target]} of {len(SCORERS)} meet the stated confidence by the share; "
          f"intervals against delta: {meeting_wholly_below[target]} wholly below, {containing[target]} containing, "
          f"{wholly_above[target]} wholly above")

interval_reading_numbers = {
    "_in": "sec:exp-calibration",
    "at": "share contains $\\delta$",
    "by_confidence_target": by_target,
    "scorers_meeting_the_stated_confidence_by_the_share": {t: meeting_by_share[t] for t in ("0.2", "0.1")},
    "scorers_with_the_interval_wholly_below_delta": {t: meeting_wholly_below[t] for t in ("0.2", "0.1")},
    "scorers_with_the_interval_containing_delta": {t: containing[t] for t in TARGETS},
    "scorers_with_the_interval_wholly_above_delta": {t: wholly_above[t] for t in TARGETS},
}

# %% [markdown]
# ## Each quantity against the guarantee whose denominator it shares
#
# The paper's two guarantees bound two different quantities. A verdict read from the posterior on the chain's history
# is wrong with probability at most $\delta$, at either boundary: the denominator is the chains that cross that
# boundary (above). In the binary model with independent increments, a chain of one label reaches the other label's
# boundary with probability at most $\delta/(1-\delta)$: the denominator is every chain of the label, censored ones
# included. On the recalibrated walk most chains end before they cross, so the second probability can sit far below its
# bound while the first exceeds its own.
#
# For each reward model and confidence target the summary of the crossings by label gives: the wrong share among the
# chains that cross each boundary; the probability that a decided chain of one label crosses the other label's
# boundary (lower given correct, upper given wrong); the share of the decided chains that cross a boundary at all; and
# the censored chains, split by whether the chain was cut at the generation cap or ended on its own. The check below
# confirms that its pooled share among crossings equals the stored wrong-boundary share. Each interval is placed against
# the level its guarantee gives.

# %%
CLASS_KEYS = ("lower_crossing_given_correct", "upper_crossing_given_wrong")
BOUNDARY_KEYS = ("wrong_share_of_upper_crossings", "wrong_share_of_lower_crossings")
matched, class_range, crossing_range, capped_share_range = {}, {}, {}, {}
for target in TARGETS:
    level = float(target)
    class_bound = level / (1.0 - level)
    matched[target] = {"class_conditional_bound": class_bound, "history_posterior_bound": level}
    for s in SCORERS:
        d = denominators[s][target]
        assert close(d["delta"], level)
        assert close(d["wrong_boundary_share_of_crossings"]["est"], stop[s][f"r2lr_{target}"]["error_at_stop"]["est"])
        assert d["bounds"] == {"history_posterior": level, "class_conditional": d["bounds"]["class_conditional"]}
        assert close(d["bounds"]["class_conditional"], class_bound)
        cens = d["censored"]
        matched[target][NAMES[s]] = {
            **{k: {**estimate(d[k]), "num": d[k]["num"], "den": d[k]["den"],
                   "interval_against_the_class_conditional_bound": against_bound(d[k]["ci95"], class_bound)}
               for k in CLASS_KEYS},
            **{k: {**estimate(d[k]), "num": d[k]["num"], "den": d[k]["den"],
                   "interval_against_delta": against_bound(d[k]["ci95"], level)} for k in BOUNDARY_KEYS},
            "crossing_share_of_decided": estimate(d["crossing_share_of_decided"]),
            "crossing_share_of_correct": estimate(d["crossing_share_of_correct"]),
            "crossing_share_of_wrong": estimate(d["crossing_share_of_wrong"]),
            "censored_chains": cens["all_chains"],
            "censored_at_the_generation_cap": cens["all_chains_at_the_cap"],
            "censored_at_their_natural_end": cens["all_chains_at_their_natural_end"],
            "share_of_censored_chains_cut_at_the_cap": cens["all_chains_at_the_cap"] / cens["all_chains"],
        }
        row = matched[target][NAMES[s]]
        print(f"delta {target}, {NAMES[s]}: P(lower | correct) {row[CLASS_KEYS[0]]['value']:.6f} "
              f"[{row[CLASS_KEYS[0]]['ci'][0]:.6f}, {row[CLASS_KEYS[0]]['ci'][1]:.6f}], P(upper | wrong) "
              f"{row[CLASS_KEYS[1]]['value']:.6f} [{row[CLASS_KEYS[1]]['ci'][0]:.6f}, {row[CLASS_KEYS[1]]['ci'][1]:.6f}]"
              f" against {class_bound:.6f}; wrong among upper crossings {row[BOUNDARY_KEYS[0]]['value']:.6f}, among "
              f"lower crossings {row[BOUNDARY_KEYS[1]]['value']:.6f} against {level}; crossing share of decided "
              f"{row['crossing_share_of_decided']['value']:.6f}; censored {cens['all_chains']}, at the cap "
              f"{cens['all_chains_at_the_cap']}, at their natural end {cens['all_chains_at_their_natural_end']}")
    class_values = [matched[target][NAMES[s]][k]["value"] for s in SCORERS for k in CLASS_KEYS]
    class_range[target] = [min(class_values), max(class_values)]
    crossing_range[target] = [min(matched[target][NAMES[s]]["crossing_share_of_decided"]["value"] for s in SCORERS),
                              max(matched[target][NAMES[s]]["crossing_share_of_decided"]["value"] for s in SCORERS)]
    capped_share_range[target] = [
        min(matched[target][NAMES[s]]["share_of_censored_chains_cut_at_the_cap"] for s in SCORERS),
        max(matched[target][NAMES[s]]["share_of_censored_chains_cut_at_the_cap"] for s in SCORERS)]
    above = [k for s in SCORERS for k in CLASS_KEYS
             if matched[target][NAMES[s]][k]["interval_against_the_class_conditional_bound"] != "wholly below"]
    print(f"delta {target}: class-conditional probabilities {class_range[target][0]:.6f} to "
          f"{class_range[target][1]:.6f} against {class_bound:.6f} ({len(above)} intervals not wholly below); "
          f"crossing share of decided {crossing_range[target][0]:.6f} to {crossing_range[target][1]:.6f}; share of "
          f"censored chains cut at the cap {capped_share_range[target][0]:.6f} to {capped_share_range[target][1]:.6f}")


def denominator_readings(anchor_class: list[str], anchor_bound: list[str], anchor_crossing: list[str],
                         anchor_capped: list[str]) -> dict:
    return {
        "class_conditional_wrong_boundary_probability_range": {"at": anchor_class, "value": class_range[LEVEL]},
        "class_conditional_bound": {"at": anchor_bound, "value": LEVEL_FLOAT / (1.0 - LEVEL_FLOAT)},
        "crossing_share_of_decided_chains_range": {"at": anchor_crossing, "value": crossing_range[LEVEL]},
        "share_of_censored_chains_cut_at_the_cap_range": {"at": anchor_capped, "value": capped_share_range[LEVEL]},
    }


LEVEL_FLOAT = float(LEVEL)
matched_denominator_numbers = {
    "_in": "sec:exp-calibration",
    # The full tables print no digit; their anchor occurs nowhere, so they count at no printed number.
    "by_confidence_target": {"at": "per label and per boundary", **matched},
    **denominator_readings(["other label's boundary is"], ["bound $\\delta/(1-\\delta) \\approx"],
                           ["a boundary on only"], ["without crossing,"]),
}
matched_denominator_supplement_numbers = {
    "_in": ["sec:supp-calibration-readings", "sec:exp-calibration"],
    **denominator_readings(["boundary with probability"], ["bound $\\delta/(1-\\delta) \\approx"],
                           ["crosses a boundary on"], ["without crossing,"]),
}
matched_denominator_appendix_numbers = {
    "_in": "calibrated-stop",
    "crossing_share_of_decided_chains_range": {"at": "crosses a boundary on", "value": crossing_range[LEVEL]},
    "share_of_censored_chains_cut_at_the_cap_range": {"at": "without crossing,", "value": capped_share_range[LEVEL]},
}

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "calibrated_stop": calibrated_stop_numbers,
    "calibration_hypothesis_main_text": main_text_numbers,
    "scores_certify_figure": figure_numbers,
    "real_chain_findings_summary": summary_numbers,
    "calibrated_stop_accuracy_change_bound": accuracy_change_bound_numbers,
    "recalibrated_stop_wrong_boundary_share": wrong_boundary_numbers,
    "recalibrated_stop_wrong_boundary_share_against_delta": interval_reading_numbers,
    "recalibrated_stop_against_the_matched_guarantees": matched_denominator_numbers,
    "recalibrated_stop_against_the_matched_guarantees_in_the_supplement": matched_denominator_supplement_numbers,
    "recalibrated_stop_crossings_and_censoring_in_the_appendix": matched_denominator_appendix_numbers,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}, values: {sum(len(g) - 1 for g in numbers.values())}")
