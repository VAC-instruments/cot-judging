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
# # Numbers: stop rules on shared chains
#
# This notebook computes, at full precision, numbers about stop rules on 6,400 scored reasoning chains (two seeds, 200
# grade-school problems, 16 chains each). It sets the cumulative-evidence stop, read on a recalibrated walk, against the
# aggregations of step scores used as stopping rules in practice: the last step's score, the running minimum, the
# running product and a fixed length.
#
# The recalibration is fitted on the chains of one fold of problems and applied to the chains of the other. Each seed
# drew its 200 problems from the GSM8K test split independently, and 29 test rows were drawn by both seeds; a row drawn
# by one seed only keeps that seed's fold, and a row drawn by both goes, with all of its chains, to the fold of its row
# index's parity. Every chain of a problem is then in one fold.
#
# It reads the stored chains and their labels, `../results/shared_chains/four_scorer_chains.jsonl.gz` and
# `../results/shared_chains/four_scorer_labels.jsonl.gz`, and the summaries that notebook `0_problem_fold_reading`
# writes with the folds of problems: `../results/problem_folds/stop_rules_four_scorers.json`,
# `../results/problem_folds/stop_rules_four_scorers_curves.json` and
# `../results/problem_folds/calibrate_then_stop.json`. The readings on raw scores do not involve the recalibration and
# are read from the stored summary `../results/reanalysis/stop_rules_four_scorers.json`. From the chains it rebuilds
# each scorer's recalibrated walk with its own fit and its own fold assignment, checks the rebuild against the
# summaries, and computes the values missing from the summaries. It computes the share of chains censored, and the
# accuracy of a fixed length on the stop's own posterior at the stop's mean step and at its best length, with the
# threshold $1/2$ and with a threshold fitted on the other fold. It also computes the slopes of the recalibration, the
# stop on raw scores read from each chain's stored record, and problem-cluster bootstrap intervals for the comparisons
# at equal mean steps. The rest are stored values, or differences, ranges and complements of stored values.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`) and the words just
# before the number (`at`), so that it is compared only with the number printed there. The output is
# `../results/numbers_stop_rules.json`. It runs on a CPU in under a minute.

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
import math  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import ndtri  # noqa: E402
from scipy.stats import norm  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FOLDS = RES / "problem_folds"
OUT = RES / "numbers_stop_rules.json"

STOP_RULES = "stop-rules-same-chains"

def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))

def span(values: list[float]) -> list[float]:
    return [float(min(values)), float(max(values))]

summary = json.loads((FOLDS / "stop_rules_four_scorers.json").read_text())
curves = json.loads((FOLDS / "stop_rules_four_scorers_curves.json").read_text())
raw_summary_stored = json.loads((RES / "reanalysis" / "stop_rules_four_scorers.json").read_text())

# %% [markdown]
# ## The chains and their labels
#
# Each chain has, for each of four step scorers, the probability $p_t$ the scorer gives each step. The scorers are the
# smaller and larger model of one reward-model family, the Qwen process reward model and Math-Shepherd. A chain's label
# is the correctness of its final answer under the answer checker; chains whose answer the checker cannot decide are
# left out of every accuracy and mean step below, as in the stored summaries. The share of decided chains whose answer
# is correct is the accuracy of the majority class, the rule that accepts every chain.
#
# Each chain also stores the outcome of the cumulative stop on its raw scores at the run's confidence target: the step
# it stopped at, whether it was censored, and its verdict.

# %%
SCORERS = ("prm_a", "prm_b", "qwen_prm", "shepherd")
SATURATED = ("qwen_prm", "shepherd")  # the two families whose step scores sit near zero or one

labels = {}
with gzip.open(RES / "shared_chains" / "four_scorer_labels.jsonl.gz", "rt") as f:
    for line in f:
        if line.strip():
            row = json.loads(line)
            labels[(int(row["seed"]), int(row["problem"]), int(row["chain"]))] = row["label_new"]

seed, length, label = [], [], []
problem, gold = [], []
scores = {s: [] for s in SCORERS}
raw_record = {s: {"steps": [], "censored": [], "verdict": []} for s in SCORERS}
with gzip.open(RES / "shared_chains" / "four_scorer_chains.jsonl.gz", "rt") as f:
    for line in f:
        if not line.strip():
            continue
        cell = json.loads(line)
        k = int(cell["config"]["seed"])
        for t in cell["trajectory"]:
            n = int(t["n_steps"])
            for s in SCORERS:
                p = np.asarray(t[s]["p_t"], dtype=float)
                assert p.size == n
                scores[s].append(p)
                raw_record[s]["steps"].append(float(t[s]["T"]))
                raw_record[s]["censored"].append(bool(t[s]["censored"]))
                raw_record[s]["verdict"].append(float(t[s]["verdict"]))
            v = labels[(k, int(t["problem_idx"]), int(t["chain_idx"]))]
            seed.append(k)
            length.append(n)
            label.append(math.nan if v is None else float(bool(v)))
            problem.append(int(t["problem_idx"]))
            gold.append(str(t["gold"]))

seed = np.array(seed)
problem = np.array(problem)
length = np.array(length)
label = np.array(label)
decided = np.isfinite(label)
target = np.where(decided, label, -1.0)

base = summary["majority_class_v3"]["base_rate"]
assert int(decided.sum()) == base["n_decided"] and int(label[decided].sum()) == base["n_true"]
majority = float(label[decided].mean())
assert close(majority, summary["majority_class_v3"]["decided"])
print(f"chains: {len(length)}, decided: {int(decided.sum())}, majority class: {majority:.6f}")

# %% [markdown]
# Each seed's 200 problems are rows of the GSM8K test set (1,319 rows), drawn by numpy's
# `default_rng(seed).choice(1319, 200, replace=False)`. A chain's fold is its seed when its row was drawn by that seed
# only, and the parity of its row index when both seeds drew the row, so that every chain of a problem is in one fold.

# %%
GSM8K_TEST_ROWS = 1319
PROBLEMS_PER_SEED = 200
rows = {k: np.random.default_rng(k).choice(GSM8K_TEST_ROWS, size=PROBLEMS_PER_SEED, replace=False) for k in (0, 1)}
row = np.array([rows[k][i] for k, i in zip(seed, problem, strict=True)])
drawn_by_both = np.intersect1d(rows[0], rows[1])
fold = np.where(np.isin(row, drawn_by_both), row % 2, seed)
for k in (0, 1):
    print(f"fold {k}: {len(set(row[fold == k].tolist()))} problems, {int((fold == k).sum())} chains")
assert all(len(set(fold[row == r].tolist())) == 1 for r in drawn_by_both)

# %% [markdown]
# ## The recalibrated walk and the cumulative-evidence stop
#
# A scorer's step log-odds are summed along the chain, with each probability clipped to $[10^{-6}, 1 - 10^{-6}]$. The
# recalibration is a logistic map from that running sum and the step's position to the chain's label, $\mathrm{logit}\,
# \pi_t = b_0 + b_1 \sum_{s \le t} \mathrm{logit}\, p_s + b_2 t$, fitted without a penalty on every step of one fold's
# decided chains and applied to the other fold's chains. The stop at confidence target $\delta$ ends a chain at the
# first step where $|\mathrm{logit}\, \pi_t| \ge \log((1 - \delta) / \delta)$, with the side it crossed as its verdict;
# a chain that never crosses is censored, counts at its length and takes the sign of its final $\mathrm{logit}\,
# \pi_t$ as its verdict. The rebuild must reproduce the stored stop at every scorer and target, over the decided chains
# and over all chains.

# %%
WALK_CLIP = 1e-6
start = np.concatenate([[0], np.cumsum(length)[:-1]])
last = start + length - 1
owner = np.repeat(np.arange(len(length)), length)
position = np.arange(int(length.sum())) - start[owner] + 1
LONGEST = int(length.max())
DELTAS = tuple(sorted((float(d) for d in summary["new"]["prm_a"]), reverse=True))
LEVEL = min(DELTAS)


def log_odds(p: np.ndarray, clip: float) -> np.ndarray:
    p = np.clip(p, clip, 1.0 - clip)
    return np.log(p) - np.log1p(-p)


def running_sum(x: np.ndarray) -> np.ndarray:
    c = np.cumsum(x)
    return c - (c[start] - x[start])[owner]


def fit_logistic(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    mean, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1.0
    z = np.column_stack([np.ones(len(x)), (x - mean) / sd])
    b = np.zeros(z.shape[1])
    for _ in range(200):
        prob = 1.0 / (1.0 + np.exp(-(z @ b)))
        move = np.linalg.solve((z * (prob * (1.0 - prob))[:, None]).T @ z, z.T @ (y - prob))
        b = b + move
        if np.max(np.abs(move)) < 1e-14:
            break
    slope = b[1:] / sd
    return float(b[0] - np.sum(slope * mean)), slope


def cumulative_stop(walk: np.ndarray, delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    boundary = math.log((1.0 - delta) / delta)
    never = np.iinfo(np.int64).max
    first = np.minimum.reduceat(np.where(np.abs(walk) >= boundary - 1e-12, position, never), start)
    fired = first != never
    steps = np.where(fired, first, length)
    crossed = walk[np.where(fired, start + steps - 1, last)]
    verdict = np.where(fired, crossed >= boundary - 1e-12, walk[last] >= 0).astype(float)
    return steps.astype(float), verdict, fired


walks, slopes, own_fit_walks = {}, {}, {}
for s in SCORERS:
    p = np.concatenate(scores[s])
    x = np.column_stack([running_sum(log_odds(p, WALK_CLIP)), position.astype(float)])
    walk = np.full(len(p), np.nan)
    own_fit_walk = np.full(len(p), np.nan)  # each fold's chains read by the map fitted to that fold
    slopes[s] = []
    for k in (0, 1):
        train = (decided & (fold == k))[owner]
        intercept, slope = fit_logistic(x[train], label[owner][train])
        slopes[s].append(float(slope[0]))
        apply = (fold != k)[owner]
        walk[apply] = (x @ slope + intercept)[apply]
        own_fit_walk[~apply] = (x @ slope + intercept)[~apply]
    walks[s] = walk
    own_fit_walks[s] = own_fit_walk

stops = {}
for s in SCORERS:
    for d in DELTAS:
        steps, verdict, fired = cumulative_stop(walks[s], d)
        right = verdict == target
        ref = summary["new"][s][str(d)]["ref"]
        accuracy, mean_steps = float(right[decided].mean()), float(steps[decided].mean())
        assert close(accuracy, ref["accuracy"]) and close(mean_steps, ref["mean_T"])
        assert close(float(steps.mean()), ref["mean_T_all"])
        stops[(s, d)] = {
            "accuracy": accuracy,
            "mean_steps": mean_steps,
            "censored_share": 1.0 - float(fired[decided].mean()),
            "steps": steps,
            "right": right,
        }
for s in SCORERS:
    shares = ", ".join(f"{d:g}: {stops[(s, d)]['censored_share']:.4f}" for d in DELTAS)
    print(f"{s}: recalibration slopes {slopes[s][0]:.4f} and {slopes[s][1]:.4f}; censored share of decided chains {shares}")

# %% [markdown]
# ## A fixed length on the stop's own posterior
#
# A fixed length $m$ reads the same recalibrated walk and gives the verdict of its side of $1/2$ at step $\min(n, m)$
# of a chain of $n$ steps, which is also the cost it is charged. Its curve of accuracy against mean step over the
# decided chains runs over every length up to the longest chain; the stored curve, on a grid of 24 lengths, must equal
# its first 24 points. The fixed length is compared with the stop at equal mean steps by mixing the two integer lengths
# whose mean steps bracket the stop's mean step (linear interpolation of the curve), and its peak is the best accuracy
# over all lengths.

# %%
lengths = np.arange(1, LONGEST + 1)
charged = np.minimum(length[None, :], lengths[:, None])


def fixed_length_curve(walk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    verdict = (walk[start[None, :] + charged - 1] >= 0).astype(float)
    right = verdict == target[None, :]
    return charged[:, decided].mean(1), right[:, decided].mean(1)


def at_mean_steps(mean_steps: np.ndarray, accuracy: np.ndarray, steps: float) -> float:
    lo = int(np.nonzero(mean_steps <= steps + 1e-9)[0].max())
    above = np.nonzero(mean_steps > steps + 1e-9)[0]
    hi = int(above.min()) if above.size else lo
    if hi == lo:
        return float(accuracy[lo])
    w = (steps - mean_steps[lo]) / (mean_steps[hi] - mean_steps[lo])
    return float((1.0 - w) * accuracy[lo] + w * accuracy[hi])


stop_minus_fixed, fixed_peak = {}, {}
for s in SCORERS:
    mean_steps, accuracy = fixed_length_curve(walks[s])
    stored = sorted(curves["new"][s]["curves"]["pfixed"], key=lambda r: r["thr"])
    assert all(close(mean_steps[i], r["mean_T"]) and close(accuracy[i], r["accuracy"]) for i, r in enumerate(stored))
    for d in DELTAS:
        cell = stops[(s, d)]
        stop_minus_fixed[(s, d)] = cell["accuracy"] - at_mean_steps(mean_steps, accuracy, cell["mean_steps"])
    fixed_peak[s] = float(accuracy.max())
    print(f"{s}: fixed-length peak {fixed_peak[s]:.6f} at length {int(np.argmax(accuracy)) + 1}; stop minus fixed "
          + ", ".join(f"{d:g}: {stop_minus_fixed[(s, d)]:+.7f}" for d in DELTAS))

# %% [markdown]
# ## The running minimum at the stop's own mean step
#
# At the loosest target the running minimum on raw scores is compared with the stop at the stop's own mean step. The
# running minimum calls a chain wrong at the first step whose score falls to the threshold or below, and right if no
# step does; its mean step rises as the threshold falls through the chains' running minima. Within each fold its
# threshold is set without labels so that its mean step over that fold's decided chains equals the stop's (mixing the
# two neighboring thresholds when no single one does), with the stop's two held-out fits as above. The value is the
# running minimum's accuracy minus the stop's, over the decided chains of both folds.

# %%
MATCHED = max(DELTAS)
first_family = ("prm_a", "prm_b")


def minimum_records(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values, steps, low = [], [], math.inf
    for t, v in enumerate(q, 1):
        if v < low:
            low = v
            values.append(v)
            steps.append(t)
    return np.array(values), np.array(steps)


running_minimum_margin = {}
for s in first_family:
    records = [minimum_records(q) for q in scores[s]]
    lowest = np.array([r[0][-1] for r in records])
    cell = stops[(s, MATCHED)]
    correct = 0.0
    for k in (0, 1):
        chains = np.nonzero(decided & (fold == k))[0]
        target_steps = float(cell["steps"][chains].mean())
        values = np.concatenate([records[i][0] for i in chains])
        gains = np.concatenate([np.append(records[i][1][1:], length[i]) - records[i][1] for i in chains])
        order = np.argsort(-values, kind="mergesort")
        values = values[order]
        mean_steps = (len(chains) + np.cumsum(gains[order])) / len(chains)
        b = int(np.nonzero(mean_steps >= target_steps)[0].min())
        a = b - 1
        steps_a = mean_steps[a] if a >= 0 else 1.0
        w = 0.0 if mean_steps[b] == steps_a else (target_steps - steps_a) / (mean_steps[b] - steps_a)
        called_wrong_a = lowest[chains] <= (values[a] - 1e-15 if a >= 0 else 2.0)
        called_wrong_b = lowest[chains] <= values[b] - 1e-15
        wrong = label[chains] == 0
        correct += (1.0 - w) * float(np.sum(called_wrong_a == wrong)) + w * float(np.sum(called_wrong_b == wrong))
        print(f"{s}, fold {k}: stop's mean step {target_steps:.6f}, matched mean steps {steps_a:.6f} and "
              f"{mean_steps[b]:.6f}, weight {w:.4f}")
    running_minimum_margin[s] = correct / float(decided.sum()) - cell["accuracy"]
    print(f"{s}: running minimum minus stop at matched steps {running_minimum_margin[s]:+.7f}")

# %% [markdown]
# ## The stop on raw scores
#
# On raw step log-odds the same stop at the run's confidence target is stored chain by chain. The record must
# reproduce the stored summary: the mean step over all chains and over the decided chains, and the accuracy over the
# decided chains. A verdict is right when its sign agrees with the label. The share of decided chains on which the stop
# fires by step two leaves out censored chains, which end at their own length without reaching the boundary; the share
# of decided chains that end by step two, censored or not, is printed beside the stop's share.

# %%
raw = {}
for s in SCORERS:
    steps = np.array(raw_record[s]["steps"])
    censored = np.array(raw_record[s]["censored"])
    right = (np.array(raw_record[s]["verdict"]) > 0).astype(float) == target
    assert close(float(steps.mean()), raw_summary_stored["old"][s]["ref_mean_T"])
    assert close(float(steps[decided].mean()), raw_summary_stored["old_method_v3"][s]["ref_mean_T"])
    assert close(float(right[decided].mean()), raw_summary_stored["old_method_v3"][s]["ref_accuracy"])
    raw[s] = {
        "mean_steps": float(steps[decided].mean()),
        "accuracy": float(right[decided].mean()),
        "share_fired_by_step_two": float(((steps <= 2) & ~censored)[decided].mean()),
        "share_ended_by_step_two": float((steps[decided] <= 2).mean()),
        "censored_share": float(censored[decided].mean()),
        "censored_share_all_chains": float(censored.mean()),
    }
for s in SATURATED:
    print(s, {k: round(v, 6) for k, v in raw[s].items()})

# %% [markdown]
# The summary of the recalibration analysis keeps the same stop on raw scores at the run's target, with its accuracy
# over the decided chains and its count of decided chains that stopped. The censored share of the decided chains is
# one minus the stopped count over the decided count.

# %%
recalibration = json.loads((FOLDS / "calibrate_then_stop.json").read_text())
raw_summary = {}
for s in SATURATED:
    cell = recalibration["new"][s][f"raw_r2_{LEVEL}"]
    raw_summary[s] = {
        "accuracy": cell["acc_all"]["decided"],
        "censored_share": 1.0 - cell["acc_stopped"]["n_decided"] / cell["acc_all"]["n_decided"],
    }
    print(s, raw_summary[s])

# %% [markdown]
# ## A fixed length with its threshold fitted on the other fold
#
# The same fixed length can call a chain right when its posterior at step $\min(n, m)$ clears a threshold fitted for
# that length, instead of $1/2$. For the chains of one fold, the map and the threshold both come from the other fold.
# The threshold is the cut that maximizes verdict accuracy on the other fold's decided chains, read on the walk of the
# map fitted to those chains. It sits at the lower edge of the best gap, so a chain is called right when its walk lies
# above the highest walk value called wrong. The labels of the fold being scored do not enter the map or the threshold.
# Its accuracy is compared with the stop at equal mean steps as above, and its peak is the best accuracy over all
# lengths.

# %%
def fitted_threshold(x: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    n = len(xs)
    wrong_below = np.concatenate([[0.0], np.cumsum(ys == 0)])
    right_below = np.concatenate([[0.0], np.cumsum(ys == 1)])
    accuracy = (wrong_below + (right_below[-1] - right_below)) / n  # the lowest j chains called wrong
    allowed = np.ones(n + 1, dtype=bool)
    allowed[1:n] = xs[1:] > xs[:-1]  # no cut between equal values
    accuracy = np.where(allowed, accuracy, -1.0)
    j = int(np.nonzero(accuracy >= accuracy.max() - 1e-15)[0][0])
    if j == 0:
        return -math.inf
    if j == n:
        return math.inf
    return float(xs[j - 1])


fitted_right, fitted_lead, fitted_peak = {}, {}, {}
for s in SCORERS:
    right = np.zeros((len(lengths), len(length)))
    for k in (0, 1):
        applied, fitted_on = fold == k, decided & (fold != k)
        for i in range(len(lengths)):
            at_step = start + charged[i] - 1
            cut = fitted_threshold(own_fit_walks[s][at_step][fitted_on], label[fitted_on])
            verdict = (walks[s][at_step] > cut).astype(float)
            right[i, applied] = (verdict == target)[applied]
    fitted_right[s] = right
    mean_steps, accuracy = charged[:, decided].mean(1), right[:, decided].mean(1)
    for d in DELTAS:
        cell = stops[(s, d)]
        fitted_lead[(s, d)] = at_mean_steps(mean_steps, accuracy, cell["mean_steps"]) - cell["accuracy"]
    fitted_peak[s] = float(accuracy.max())
    print(f"{s}: fitted-threshold peak {fitted_peak[s]:.6f} at length {int(np.argmax(accuracy)) + 1}; fixed minus stop "
          + ", ".join(f"{d:g}: {fitted_lead[(s, d)]:+.7f}" for d in DELTAS))

# %% [markdown]
# ## Problem clusters and intervals
#
# Intervals resample problems, the GSM8K test rows drawn above. The two seeds share 29 rows, and the chains of a shared
# row form one cluster, so there are 371 clusters; the gold answers of a shared row agree across seeds. Every interval
# below uses one set of 20,000 bootstrap draws of the clusters (multinomial counts from `default_rng(20261005)`,
# clusters in the sorted order of their names) and is a BCa interval: bias correction from the mid-p share of draws
# below the estimate, acceleration from the leave-one-cluster-out jackknife. The statistic is recomputed from the
# cluster sums in every draw and every leave-out, the matching to the stop's mean step included; the maps and the
# thresholds stay at their fits on all the chains.

# %%
BOOTSTRAP_SEED = 20261005
BOOTSTRAP_DRAWS = 20000

assert len(drawn_by_both) == 29
gold_of_row = {}
for r, g in zip(row.tolist(), gold, strict=True):
    assert gold_of_row.setdefault(r, g) == g
cluster_names, cluster = np.unique(np.array([f"gsm8k_row{r}" for r in row]), return_inverse=True)
CLUSTERS = len(cluster_names)
assert CLUSTERS == 371
draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
    CLUSTERS, np.full(CLUSTERS, 1.0 / CLUSTERS), size=BOOTSTRAP_DRAWS).astype(np.float64)


def cluster_sums(x: np.ndarray) -> np.ndarray:
    return np.bincount(cluster, weights=x, minlength=CLUSTERS)


def bca(stats: np.ndarray, statistic) -> dict:
    total = stats.sum(axis=0)
    estimate = float(statistic(total[None, :])[0])
    boot = np.column_stack([draws @ stats[:, j] for j in range(stats.shape[1])])
    replicates = statistic(boot)
    replicates = replicates[np.isfinite(replicates)]
    jack = statistic(total[None, :] - stats[np.any(stats != 0, axis=1)])
    jack = jack[np.isfinite(jack)]
    d = jack.mean() - jack
    spread = (d ** 2).sum()
    accel = (d ** 3).sum() / (6.0 * spread ** 1.5) if spread > 0 else 0.0
    share = 0.5 * (np.mean(replicates < estimate) + np.mean(replicates <= estimate))
    z0 = ndtri(np.clip(share, 1.0 / (len(replicates) + 1), 1.0 - 1.0 / (len(replicates) + 1)))
    ends = []
    for level in (0.025, 0.975):
        z = ndtri(level)
        ends.append(float(np.quantile(replicates, norm.cdf(z0 + (z0 + z) / (1.0 - accel * (z0 + z))))))
    print(f"BCa: {len(replicates)} of {BOOTSTRAP_DRAWS} draws with a value; z0 {z0:+.6f}, acceleration {accel:+.6f}")
    return {"value": estimate, "ci": ends}


# %% [markdown]
# ### A fixed length against the stop at equal mean steps, with intervals
#
# The cluster sums are the decided count, the stop's steps and right verdicts, and each fixed length's steps and right
# verdicts. In each draw the fixed length's curve is read at the stop's mean step of that draw by the same linear mix of
# the two bracketing lengths. With the threshold $1/2$ the value is the stop's accuracy minus the fixed length's; with
# the fitted threshold it is the fixed length's minus the stop's.

# %%
def equal_steps_sums(rule_right: np.ndarray, s: str, d: float) -> np.ndarray:
    cell = stops[(s, d)]
    keep = decided.astype(float)
    cols = [cluster_sums(keep), cluster_sums(keep * cell["steps"]), cluster_sums(keep * cell["right"])]
    cols += [cluster_sums(keep * charged[i]) for i in range(len(lengths))]
    cols += [cluster_sums(keep * rule_right[i]) for i in range(len(lengths))]
    return np.column_stack(cols)


def equal_steps_statistic(sign: float):
    m = len(lengths)

    def statistic(t: np.ndarray) -> np.ndarray:
        n = t[:, 0]
        stop_steps, stop_accuracy = t[:, 1] / n, t[:, 2] / n
        mean_steps, accuracy = t[:, 3:3 + m] / n[:, None], t[:, 3 + m:] / n[:, None]
        r = np.arange(t.shape[0])
        lo = (mean_steps <= stop_steps[:, None] + 1e-9).sum(1) - 1
        hi = np.minimum(lo + 1, m - 1)
        width = mean_steps[r, hi] - mean_steps[r, lo]
        w = np.where(hi > lo, (stop_steps - mean_steps[r, lo]) / np.where(hi > lo, width, 1.0), 0.0)
        fixed = (1.0 - w) * accuracy[r, lo] + w * accuracy[r, hi]
        return sign * (stop_accuracy - fixed)

    return statistic


half_right = {}
for s in SCORERS:
    verdict = (walks[s][start[None, :] + charged - 1] >= 0).astype(float)
    half_right[s] = (verdict == target[None, :]).astype(float)
QWEN = "qwen_prm"
equal_steps_intervals = {
    "half_threshold_trails_stop": bca(equal_steps_sums(half_right[QWEN], QWEN, LEVEL), equal_steps_statistic(1.0)),
    "fitted_threshold_leads_stop": bca(equal_steps_sums(fitted_right[QWEN], QWEN, LEVEL), equal_steps_statistic(-1.0)),
}
assert close(equal_steps_intervals["half_threshold_trails_stop"]["value"], stop_minus_fixed[(QWEN, LEVEL)])
assert close(equal_steps_intervals["fitted_threshold_leads_stop"]["value"], fitted_lead[(QWEN, LEVEL)])
print(equal_steps_intervals)

# %% [markdown]
# The same interval of the stop's margin over the threshold-$1/2$ fixed length is computed for every scorer at the
# tightest target, so that the text can say which of the four intervals include zero.

# %%
margin_intervals = {s: bca(equal_steps_sums(half_right[s], s, LEVEL), equal_steps_statistic(1.0)) for s in SCORERS}
for s, v in margin_intervals.items():
    assert close(v["value"], stop_minus_fixed[(s, LEVEL)])
    print(f"{s}: stop minus threshold-1/2 fixed length at delta {LEVEL}: {v['value']:+.6f} "
          f"[{v['ci'][0]:+.6f}, {v['ci'][1]:+.6f}], includes zero: {v['ci'][0] <= 0.0 <= v['ci'][1]}")

# %% [markdown]
# ### The running minimum at the stop's mean step, with intervals
#
# For the interval the running minimum is read on a fixed sweep of thresholds: 60 and 241 geometric points from
# $10^{-4}$ to $0.49$, joined and ordered from the largest (cheapest) down, on step scores clipped to $[10^{-4},
# 1 - 10^{-4}]$. Within each fold and each draw, the two neighboring thresholds whose mean steps bracket the stop's
# mean step at the loosest target are mixed so that the mean step equals the stop's; the value is the mixed accuracy
# minus the stop's, pooled over the folds by their decided counts. A draw in which the stop's mean step falls outside the
# sweep's range on either fold has no value.

# %%
MINIMUM_CLIP = 1e-4
SWEEP = sorted(set(np.geomspace(1e-4, 0.49, 60).tolist()) | set(np.geomspace(1e-4, 0.49, 241).tolist()), reverse=True)
sweep = np.array(SWEEP)


def running_minimum_tables(s: str) -> tuple[np.ndarray, np.ndarray]:
    steps = np.empty((len(sweep), len(length)))
    verdict = np.empty((len(sweep), len(length)))
    for i, q in enumerate(scores[s]):
        low = np.minimum.accumulate(np.clip(q, MINIMUM_CLIP, 1.0 - MINIMUM_CLIP))
        first = np.searchsorted(-low, -sweep, side="left")
        fired = first < len(q)
        steps[:, i] = np.where(fired, first + 1, len(q))
        verdict[:, i] = np.where(fired, 0.0, 1.0)
    return steps, verdict


def matched_steps_statistic(k: int):
    width = 3 + 2 * k

    def statistic(t: np.ndarray) -> np.ndarray:
        r = np.arange(t.shape[0])
        num, den = np.zeros(t.shape[0]), np.zeros(t.shape[0])
        for g in (0, 1):
            b = t[:, g * width:(g + 1) * width]
            n = b[:, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                stop_steps, stop_accuracy = b[:, 1] / n, b[:, 2] / n
                mean_steps, accuracy = b[:, 3:3 + k] / n[:, None], b[:, 3 + k:] / n[:, None]
                reached = mean_steps >= stop_steps[:, None] - 1e-12
                inside = reached.any(axis=1) & (mean_steps[:, 0] <= stop_steps + 1e-12)
                j = np.argmax(reached, axis=1)
                jm = np.maximum(j - 1, 0)
                w = np.where(j > 0, np.clip((stop_steps - mean_steps[r, jm]) / (mean_steps[r, j] - mean_steps[r, jm]),
                                            0.0, 1.0), 1.0)
            value = (1.0 - w) * accuracy[r, jm] + w * accuracy[r, j] - stop_accuracy
            num = num + np.where(inside, n * value, np.nan)
            den = den + n
        with np.errstate(divide="ignore", invalid="ignore"):
            return num / den

    return statistic


def matched_steps_interval(s: str, group: np.ndarray) -> dict:
    steps, verdict = running_minimum_tables(s)
    right = (verdict == target[None, :]).astype(float)
    cell = stops[(s, MATCHED)]
    cols = []
    for g in (0, 1):
        keep = (decided & (group == g)).astype(float)
        cols += [cluster_sums(keep), cluster_sums(keep * cell["steps"]), cluster_sums(keep * cell["right"])]
        cols += [cluster_sums(keep * steps[i]) for i in range(len(sweep))]
        cols += [cluster_sums(keep * right[i]) for i in range(len(sweep))]
    return bca(np.column_stack(cols), matched_steps_statistic(len(sweep)))


matched_steps_intervals = {}
for s in first_family:
    matched_steps_intervals[s] = matched_steps_interval(s, fold)
    print(s, matched_steps_intervals[s])

# %% [markdown]
# A diagnostic, written to no number: the same interval with the threshold matched within each seed instead of each
# fold, on the same walk. It shows how much of a change in the interval comes from the groups of the matching rather
# than from the walk.

# %%
for s in first_family:
    by_seed = matched_steps_interval(s, seed)
    print(f"{s}, matched within each seed: {by_seed['value']:+.6f} [{by_seed['ci'][0]:+.6f}, {by_seed['ci'][1]:+.6f}]; "
          f"within each fold: {matched_steps_intervals[s]['value']:+.6f} [{matched_steps_intervals[s]['ci'][0]:+.6f}, "
          f"{matched_steps_intervals[s]['ci'][1]:+.6f}]")

# %% [markdown]
# ## Stop rules on the same chains
#
# The cumulative-evidence stop at each target, the raw-score rules' peaks stored with the swept curves, and the values
# computed above. The confidence targets are printed as parameters. Peaks of the last-step, running-minimum,
# running-product and fixed-length rules on raw scores are the stored maxima of their swept curves; they do not depend
# on the target.

# %%
peaks = {s: summary["new"][s][str(LEVEL)] for s in SCORERS}


def stop_record(anchor: list[str], s: str) -> dict:
    return {
        "at": anchor,
        "accuracy": stops[(s, LEVEL)]["accuracy"],
        "mean_steps": stops[(s, LEVEL)]["mean_steps"],
        "censored_share": stops[(s, LEVEL)]["censored_share"],
        "mean_steps_at_loosest_target": stops[(s, max(DELTAS))]["mean_steps"],
    }


def raw_peaks(s: str) -> dict:
    return {
        "at": ["last-step rule", "fixed length", "product rule"],
        "last_step": peaks[s]["last_max_accuracy"],
        "fixed_length": peaks[s]["fixed_max_accuracy"],
        "running_product": peaks[s]["prod_max_accuracy"],
    }


stop_rule_numbers = {
    "_in": STOP_RULES,
    "confidence_targets": {"at": "\\delta =", "value": list(DELTAS)},
    "majority_class": {"at": "majority class", "value": majority},
    "figure_caption": {"_in": "fig:stop-rules", "confidence_targets": list(DELTAS), "majority_class": majority},
    "smaller_scorer_stop": stop_record(["smaller scorer", "decided correctness label"], "prm_a"),
    "larger_scorer_stop": stop_record(["larger scorer"], "prm_b"),
    "smaller_scorer_raw_score_peaks": raw_peaks("prm_a"),
    "larger_scorer_raw_score_peaks": raw_peaks("prm_b"),
    "running_minimum_minus_stop_at_matched_steps": {
        "at": ["running minimum", "per-fold matching"],
        "value": [running_minimum_margin[s] for s in first_family],
    },
    "fixed_length_half_threshold_trails_stop_at_equal_mean_steps": {
        "at": "equal mean steps by",
        "value": [stop_minus_fixed[(s, LEVEL)] for s in first_family],
    },
    "fixed_length_half_threshold_peak": {"at": "its accuracy peaks", "value": [fixed_peak[s] for s in first_family]},
    "running_minimum_minus_stop_at_matched_steps_on_threshold_sweep": {
        "smaller_scorer": {"at": "running minimum", **matched_steps_intervals["prm_a"]},
        "larger_scorer": {"at": "per-fold matching", **matched_steps_intervals["prm_b"]},
    },
    "fixed_length_fitted_threshold_leads_stop_at_equal_mean_steps": {
        "at": "equal mean steps by",
        "value": [fitted_lead[(s, LEVEL)] for s in first_family],
    },
    "fixed_length_fitted_threshold_peak": {
        "at": "with the threshold $1/2$",
        "value": [fitted_peak[s] for s in first_family],
    },
    "stop_margin_over_fixed_length_all_scorers_and_targets": {
        "at": "margin is",
        "value": span([stop_minus_fixed[(s, d)] for s in SCORERS for d in DELTAS]),
    },
    "stop_margin_over_fixed_length_intervals_at_the_tightest_target": {
        "at": "margins include zero",
        **{s: margin_intervals[s] for s in SCORERS},
        "scorers_whose_interval_includes_zero": [s for s in SCORERS
                                                 if margin_intervals[s]["ci"][0] <= 0.0 <= margin_intervals[s]["ci"][1]],
    },
    "saturated_families_raw_score_stop": {
        "at": "a mean of",
        "mean_steps": [raw[s]["mean_steps"] for s in SATURATED],
        "share_fired_by_step_two": [raw[s]["share_fired_by_step_two"] for s in SATURATED],
    },
    "saturated_families_raw_score_stop_accuracy": {
        "at": "verdict accuracies are",
        "accuracy": [raw_summary[s]["accuracy"] for s in SATURATED],
        "censored_share": [raw_summary[s]["censored_share"] for s in SATURATED],
    },
    "saturated_families_recalibration_slopes": {
        "at": "slopes",
        "value": span([b for s in SATURATED for b in slopes[s]]),
    },
    "saturated_families_recalibrated_stop": {
        "at": "recalibrated walk",
        "accuracy": [stops[(s, LEVEL)]["accuracy"] for s in SATURATED],
        "mean_steps": [stops[(s, LEVEL)]["mean_steps"] for s in SATURATED],
    },
    "saturated_families_recalibrated_censored_share": {
        "at": "that walk",
        "value": [stops[(s, LEVEL)]["censored_share"] for s in SATURATED],
    },
    "saturated_families_raw_score_peaks": {
        "at": ["running-minimum rule", "running product"],
        "running_minimum": [peaks[s]["min_max_accuracy"] for s in SATURATED],
        "running_product": [peaks[s]["prod_max_accuracy"] for s in SATURATED],
    },
}
print(f"values: {len(stop_rule_numbers) - 1}")

# %% [markdown]
# ## The same results in the calibration readings
#
# The section on calibrating the scorer and its detailed readings restate the stop on raw scores of the two saturated
# families, as margins over the majority class and as the share of all chains censored. They also restate the margins
# of the fixed length and of the running minimum against the stop at equal mean steps.

# %%
calibration_summary_numbers = {
    "_in": ["sec:exp-calibration", "sec:supp-calibration-readings"],
    "raw_score_stop_above_majority_class": {
        "at": "one to two steps",
        "value": [raw[s]["accuracy"] - majority for s in SATURATED],
    },
    "raw_score_stop_censored_share_all_chains": {
        "at": "of their chains,",
        "value": [raw[s]["censored_share_all_chains"] for s in SATURATED],
    },
    "fixed_length_half_threshold_trails_stop": {
        "at": "the stop by",
        "value": [stop_minus_fixed[(s, LEVEL)] for s in first_family],
    },
    "fixed_length_comparison_confidence_target": {"at": "calibrated-stop}). at $\\delta =", "value": LEVEL},
    "fixed_length_fitted_threshold_leads_stop": {
        "at": "the stop by",
        "value": [fitted_lead[(s, LEVEL)] for s in first_family],
        "running_minimum_comparison_confidence_target": MATCHED,
    },
    "running_minimum_minus_stop_at_matched_steps": {
        "smaller_scorer": {"at": ["the stop by", "running minimum"], **matched_steps_intervals["prm_a"]},
        "larger_scorer": {"at": "per-fold matching", **matched_steps_intervals["prm_b"]},
    },
}
calibrated_stop_numbers = {
    "_in": "calibrated-stop",
    "qwen_scorer_fixed_length_half_threshold_trails_stop": {
        "at": "trails the stop by",
        **equal_steps_intervals["half_threshold_trails_stop"],
    },
    "qwen_scorer_fixed_length_fitted_threshold_leads_stop": {
        "at": "leads the stop by",
        **equal_steps_intervals["fitted_threshold_leads_stop"],
    },
}

# %% [markdown]
# ## The running product's peak on the Qwen scorer, against the stop
#
# On the Qwen scorer the running product has the highest peak of the rules that wait for a confident negative. It calls
# a chain wrong at the first step where the product of its step scores, each clipped to $[10^{-4}, 1 - 10^{-4}]$, falls
# to the threshold or below, and right if no step does. At the threshold of the stored curve's peak the rule is rebuilt
# chain by chain, and its accuracy over the decided chains must equal the stored peak. Its margin over the
# cumulative-evidence stop at the tightest target, the stored peak minus the stop's accuracy, is split between the
# stop's censored chains and its stopped chains. Each part sums, over the decided chains of that group, the rule's right
# verdicts minus the stop's, and divides by the number of decided chains. The share of decided chains the stop censors
# is printed beside the part from those chains.

# %%
PRODUCT_CLIP = 1e-4
product_peak = max(curves["new"][QWEN]["curves"]["prod"], key=lambda r: r["accuracy"])
assert close(product_peak["accuracy"], peaks[QWEN]["prod_max_accuracy"])
product_right = np.zeros(len(length))
for i, q in enumerate(scores[QWEN]):
    product = np.cumprod(np.clip(q, PRODUCT_CLIP, 1.0 - PRODUCT_CLIP))
    product_verdict = 0.0 if bool(np.any(product <= product_peak["thr"])) else 1.0
    product_right[i] = float(product_verdict == target[i])
assert close(float(product_right[decided].mean()), peaks[QWEN]["prod_max_accuracy"])

_, _, qwen_fired = cumulative_stop(walks[QWEN], LEVEL)
qwen_stop = stops[(QWEN, LEVEL)]
assert close(1.0 - float(qwen_fired[decided].mean()), qwen_stop["censored_share"])
gain_over_stop = product_right - qwen_stop["right"].astype(float)
decided_count = float(decided.sum())
margin_from_censored = float(gain_over_stop[decided & ~qwen_fired].sum()) / decided_count
margin_from_stopped = float(gain_over_stop[decided & qwen_fired].sum()) / decided_count
product_margin = peaks[QWEN]["prod_max_accuracy"] - qwen_stop["accuracy"]
assert close(margin_from_censored + margin_from_stopped, product_margin)
print(f"running product on the Qwen scorer: threshold {product_peak['thr']:.10f}, peak {product_peak['accuracy']:.6f}, "
      f"stop {qwen_stop['accuracy']:.6f}, margin {product_margin:+.7f} = {margin_from_censored:+.7f} on the "
      f"{qwen_stop['censored_share']:.4%} of decided chains the stop censors + {margin_from_stopped:+.7f} on the rest")

product_peak_numbers = {
    "_in": STOP_RULES,
    "qwen_scorer_running_product_peak_over_stop": {
        "at": "its peak,",
        "value": peaks[QWEN]["prod_max_accuracy"],
        "margin_over_stop": product_margin,
    },
    "qwen_scorer_margin_from_chains_the_stop_censors": {
        "at": ["the stop at $\\delta =", "that margin"],
        "value": margin_from_censored,
        "censored_share": qwen_stop["censored_share"],
    },
}

# %% [markdown]
# ## The recalibrated stop on the chains it stops, against its stated confidence
#
# At the tightest target, on the first family's two scorers, the chains the stop stops are the chains that cross a
# boundary. Of the decided ones, the share whose verdict is the side of their label is the share that cross the correct
# boundary. The summary of the recalibration analysis keeps this share for each scorer and target over the decided
# chains (`acc_stopped`), with the count of decided chains stopped. The value read here is the stored share, and the
# stop rebuilt above must reproduce both the share and the count.
#
# The confidence the stop states at target $\delta$ is $1 - \delta$: its verdict is read from the posterior on the
# chain's history, and such a verdict is wrong with probability at most $\delta$ at either boundary, so the share of
# the chains that cross the correct boundary among the chains that cross one is stated to be at least $1 - \delta$. It
# is computed here from the target, a stated level and not a measured one. The bound stored beside each scorer's share,
# $\delta / (1 - \delta)$, bounds a different quantity, the probability that a chain of one label crosses the other
# label's boundary, over all chains of that label; only its value is checked here.

# %%
stated_confidence = 1.0 - LEVEL
correct_boundary_share = {}
for s in first_family:
    cell = recalibration["new"][s][f"r2lr_{LEVEL}"]
    assert close(float(cell["delta"]), LEVEL)
    assert close(cell["error_at_stop"]["bound"], LEVEL / (1.0 - LEVEL))
    _, _, fired = cumulative_stop(walks[s], LEVEL)
    stopped = decided & fired
    right = stops[(s, LEVEL)]["right"]
    assert int(stopped.sum()) == int(cell["acc_stopped"]["n_decided"])
    assert close(float(right[stopped].mean()), cell["acc_stopped"]["decided"])
    correct_boundary_share[s] = float(cell["acc_stopped"]["decided"])
    print(f"{s}: {int(stopped.sum())} decided chains stopped, {int(right[stopped].sum())} at the correct boundary, "
          f"share {correct_boundary_share[s]:.10f}, below the stated {stated_confidence:.10f}")
    assert correct_boundary_share[s] < stated_confidence

stated_confidence_numbers = {
    "_in": STOP_RULES,
    "correct_boundary_share_of_stopped_decided_chains": {
        "at": "a boundary",
        "value": [correct_boundary_share[s] for s in first_family],
    },
    "stated_confidence_at_the_tightest_target": {"at": "the stated", "value": stated_confidence},
}

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "stop_rules_on_shared_chains": stop_rule_numbers,
    "calibration_hypothesis_summary": calibration_summary_numbers,
    "fixed_length_on_the_recalibrated_walk": calibrated_stop_numbers,
    "running_product_peak_on_the_qwen_scorer": product_peak_numbers,
    "recalibrated_stop_against_its_stated_confidence": stated_confidence_numbers,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")
