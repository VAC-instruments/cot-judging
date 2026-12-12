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
# # Numbers: the Bernoulli instance of the adversarial reward model, computed exactly
#
# The paper reads its adversarial theorem and the proposition beside it on one Bernoulli instance. A binary process
# reward model emits a correct label with probability $p_c$ on a correct chain and $p_w$ on a wrong one; a sequential
# probability ratio test runs at the error level $\delta$ with the boundary $A_\delta = \log((1-\delta)/\delta)$; an
# adversary moves each emission probability by at most a radius $\varepsilon$. This notebook computes, at full
# precision, numbers about that instance for the paper's section on adversarial process rewards.
#
# It reads the instance from the stored summary `../results/adversarial/wasserstein_ball_summary.json`: the two
# nominal emission probabilities, the confidence target and its boundary, the six swept radii and the Lipschitz constant
# of the run. The positive control reads the stored exact mean stopping step of the nominal test from
# `../results/synthetic/exact_stopping_means.json`. Three radii past the sweep are constants of this notebook: the paper
# picks them to illustrate the theorem and the proposition, and they are not settings of the run.
#
# Every probability and mean comes from an exact forward recursion over the lattice of values the log-likelihood ratio
# can take, with no simulation. The rest is closed-form arithmetic on the stored parameters. It gives the error bound
# $\delta/(1-\delta)$, the relative entropy of the two emissions, the smallest Lipschitz constant the theorem's two
# sensitivity hypotheses admit, and the radius where the theorem's bound diverges. It also gives the proposition's bound
# on the mean length and the first-order loss of drift under the two-sided translation.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`). A value the paper
# prints also has the words just before the number (`at`), so that it is compared only with the number printed there.
# The output is `../results/numbers_adversarial_bernoulli_instance.json`. It runs on a CPU in about a minute; the
# longest recursion takes about 300,000 steps.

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

import numpy as np  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_adversarial_bernoulli_instance.json"

# The radius at which the paper reads the proposition's stop side by side with the nominal-ratio stop.
ILLUSTRATION_RADIUS = 0.03
# The two radii past the theorem's detector radius at which the paper reads the walk of the theorem.
WALK_RADII = (0.04, 0.07)
# The recursion ends when the probability that the walk is still running falls below this value.
TOL = 1e-14
# A limit on the number of steps of one recursion, far above the longest one here; no walk reaches the limit.
STEP_LIMIT = 10_000_000


def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def kl_bern(p: float, q: float) -> float:
    # The relative entropy of Bern(p) from Bern(q).
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


# %% [markdown]
# ## The instance
#
# The stored summary gives the nominal emission probabilities, the confidence target $1 - \delta$ (stored under the name
# `delta_target`) with its boundary $A_\delta$, the six swept radii, the nominal relative entropy $K^\circ$ and the
# Lipschitz constant $1/(p_c(1-p_c))$ used in the run. The notebook recomputes the boundary, the relative entropy and
# the Lipschitz constant from the emission probabilities and checks them against the stored values.

# %%
ball = json.loads((RES / "adversarial" / "wasserstein_ball_summary.json").read_text())
params = ball["result"]["params"]
swept = [cell["eps"] for cell in ball["result"]["per_eps"]]

p_c = params["p_correct_nom"]
p_w = params["p_wrong_nom"]
delta = 1.0 - params["delta_target"]
boundary = params["A_delta"]
assert close(boundary, math.log((1.0 - delta) / delta))
nominal_drift = kl_bern(p_c, p_w)
assert close(nominal_drift, params["K_nom"])
sigmoid_l = params["L_lipschitz"]
assert close(sigmoid_l, 1.0 / (p_c * (1.0 - p_c)))
assert swept == sorted(swept) and swept[0] == 0.0
largest_swept = swept[-1]
assert largest_swept < ILLUSTRATION_RADIUS < WALK_RADII[0] < WALK_RADII[1]
print(f"p_c = {p_c!r}, p_w = {p_w!r}, delta = {delta!r}, boundary = {boundary!r}")
print(f"swept radii: {swept}, nominal relative entropy {nominal_drift!r}, run's Lipschitz constant {sigmoid_l!r}")

# %% [markdown]
# ## The exact law of the stopping step
#
# Each step draws one binary label, correct with probability $q$, and adds $u > 0$ (a correct label) or $v < 0$ (a
# wrong one) to the log-likelihood ratio $\Lambda$; the test stops at the first step $n \ge 1$ with
# $|\Lambda_n| \ge A_\delta$. After $n$ steps with $k$ correct labels $\Lambda_n = k u + (n - k) v$, so the walk's state
# is $k$. Moving the probability of every running state forward one step at a time gives the law of the stopping step
# $T$ exactly, up to the probability still running when the recursion ends (below `TOL`). The mean is the sum of the
# probabilities $P(T > n)$; the part of that sum past the last step is estimated from the rate of decay over the last
# steps and checked to be negligible. The recursion also returns the probability of each exit, the mean of $\Lambda$ at
# the stop (for Wald's identity) and the smallest distance from either boundary of a lattice value the walk reaches with
# probability above $10^{-30}$. That distance is far above rounding error, so the floating-point comparison stops the
# walk in the same states as exact arithmetic would.
#
# A second recursion over a dictionary of states checks the first on every walk shorter than 1,000 steps on average.


# %%
def stopping_law(q: float, u: float, v: float, a_boundary: float, max_steps: int, tol: float) -> dict:
    base = 0  # the smallest number of correct labels among the running states
    mass = np.array([1.0])
    survival = 1.0
    history = [1.0]
    mean = upper = lower = at_stop = 0.0
    margin = math.inf
    n = 0
    while n < max_steps:
        mean += survival
        n += 1
        new = np.empty(mass.size + 1)
        new[:-1] = (1.0 - q) * mass
        new[-1] = 0.0
        new[1:] += q * mass
        k = base + np.arange(new.size)
        walk = k * u + (n - k) * v
        live = new > 1e-30
        if live.any():
            margin = min(
                margin,
                float(np.min(np.abs(walk[live] - a_boundary))),
                float(np.min(np.abs(walk[live] + a_boundary))),
            )
        hit_up = walk >= a_boundary
        hit_down = walk <= -a_boundary
        upper += float(new[hit_up].sum())
        lower += float(new[hit_down].sum())
        stopped = hit_up | hit_down
        at_stop += float((walk[stopped] * new[stopped]).sum())
        keep = np.nonzero(~stopped)[0]
        if keep.size == 0:
            survival = 0.0
            history.append(survival)
            break
        mass = new[keep[0] : keep[-1] + 1]
        base += int(keep[0])
        survival = float(mass.sum())
        history.append(survival)
        if survival < tol:
            break
    # The probability still running decays geometrically at the end; its rate per step over the last steps (up to
    # 1,000) estimates the part of the mean past the last step.
    span_steps = min(1000, len(history) - 1)
    decay = (history[-1] / history[-1 - span_steps]) ** (1.0 / span_steps) if survival > 0 else 0.0
    tail = survival / (1.0 - decay) if decay < 1.0 else math.inf
    return {
        "mean": mean,
        "upper": upper,
        "lower": lower,
        "at_stop": at_stop,
        "running": survival,
        "tail": tail,
        "margin": margin,
        "steps": n,
    }


def stopping_law_by_states(q: float, u: float, v: float, a_boundary: float, max_steps: int, tol: float) -> dict:
    mass = {0: 1.0}
    survival = 1.0
    mean = upper = lower = 0.0
    n = 0
    while n < max_steps:
        mean += survival
        n += 1
        step: dict[int, float] = {}
        for k, m in mass.items():
            step[k + 1] = step.get(k + 1, 0.0) + q * m
            step[k] = step.get(k, 0.0) + (1.0 - q) * m
        mass = {}
        for k, m in step.items():
            walk = k * u + (n - k) * v
            if walk >= a_boundary:
                upper += m
            elif walk <= -a_boundary:
                lower += m
            else:
                mass[k] = m
        survival = sum(mass.values())
        if survival < tol:
            break
    return {"mean": mean, "upper": upper, "lower": lower, "running": survival}


def scores(a: float, b: float) -> tuple[float, float]:
    # The log-likelihood ratio of a correct and of a wrong label under the pair Bern(a) against Bern(b).
    return math.log(a / b), math.log((1.0 - a) / (1.0 - b))


def law(q: float, pair: tuple[float, float], max_steps: int = STEP_LIMIT) -> dict:
    u, v = scores(*pair)
    result = stopping_law(q, u, v, boundary, max_steps, TOL)
    # The walk ended by the tolerance, not by the step limit, and the comparisons with the boundary are exact.
    assert result["running"] < TOL and result["steps"] < max_steps
    assert result["margin"] > 1e-9
    assert result["tail"] < 1e-6
    assert close(result["upper"] + result["lower"] + result["running"], 1.0, 1e-9)
    # Wald's identity: the mean of the ratio at the stop is the drift under Bern(q) times the mean stopping step.
    drift = q * u + (1.0 - q) * v
    assert close(result["at_stop"], drift * result["mean"], 1e-9)
    if result["mean"] < 1000.0:
        check = stopping_law_by_states(q, u, v, boundary, max_steps, TOL)
        assert close(check["mean"], result["mean"], 1e-12)
        assert close(check["lower"], result["lower"], 1e-12) and close(check["upper"], result["upper"], 1e-12)
    return result


# %% [markdown]
# ## Positive control: the nominal test
#
# Without an adversary the labels of a correct chain are drawn from $\mathrm{Bern}(p_c)$ and scored with the nominal
# pair. The stored exact mean stopping step of this test, at the same boundary and nominal relative entropy, is the
# reference.

# %%
stored_means = json.loads((RES / "synthetic" / "exact_stopping_means.json").read_text())["cells"]
reference = [
    cell["ET_exact"]
    for cell in stored_means
    if close(cell["A"], boundary) and close(cell["K_nats"], nominal_drift) and close(cell["Delta"], p_c - p_w)
]
assert reference and all(close(x, reference[0], 1e-14) for x in reference)
nominal_pair = (p_c, p_w)
nominal = law(p_c, nominal_pair)
assert close(nominal["mean"], reference[0], 1e-12)
print(f"nominal test: exact mean {nominal['mean']!r} against the stored {reference[0]!r}")
print(f"  wrong stop {nominal['lower']!r}, recursion steps {nominal['steps']}")

# %% [markdown]
# ## The nominal-ratio stop inside the radius
#
# The adversary translates the correct-class emission to $\mathrm{Bern}(p_c - \varepsilon)$ while the stop keeps scoring
# the labels with the nominal pair. On a correct chain a wrong stop is an exit at the lower boundary. The paper reads it
# at the largest swept radius and at the illustration radius, against the theorem's error bound $\delta/(1-\delta)$. The
# smallest Lipschitz constant $L$ the theorem's two sensitivity hypotheses admit is the larger of two slopes in the
# emission probability $q$, over the laws of the ball. The first is the slope of
# $\mathrm{E}_{\mathrm{Bern}(q)}\ell^\circ$, which is the span $\ell^\circ(1) - \ell^\circ(0)$ of the nominal
# log-likelihood ratio. The second is the largest slope of $\log \mathrm{E}_{\mathrm{Bern}(q)} e^{\ell^\circ}$, reached
# at the smallest $q$ of the ball, $p_w - \varepsilon$. The notebook checks that the span is the larger at each radius
# at which the paper reads the nominal-ratio stop, so that the smallest admissible $L$ is the span, which equals
# $\log(p_c/(1-p_c))$ when $p_w = 1/2$. With it, $K^\circ/(2L)$ is the radius where the theorem's bound diverges.

# %%
one_sided = {radius: law(p_c - radius, nominal_pair) for radius in (largest_swept, ILLUSTRATION_RADIUS)}
error_bound = delta / (1.0 - delta)

span = abs(math.log(p_c / p_w) - math.log((1.0 - p_c) / (1.0 - p_w)))


def moment_slope(radius: float) -> float:
    # The largest slope in q of log E_{Bern(q)} exp(l) over the laws of the ball, reached at the smallest q.
    up, down = p_c / p_w, (1.0 - p_c) / (1.0 - p_w)
    lowest = p_w - radius
    return abs(up - down) / (lowest * up + (1.0 - lowest) * down)


assert all(moment_slope(radius) <= span for radius in [*swept, ILLUSTRATION_RADIUS])
smallest_l = span
if close(p_w, 0.5, 1e-15):
    assert close(smallest_l, math.log(p_c / (1.0 - p_c)))
diverging_radius = nominal_drift / (2.0 * smallest_l)
for radius, result in one_sided.items():
    assert result["lower"] > error_bound
    assert radius < diverging_radius
    print(f"radius {radius}: wrong stop {result['lower']!r}, mean {result['mean']!r}, steps {result['steps']}")
print(f"error bound {error_bound!r}; smallest admissible L {smallest_l!r}; diverging radius {diverging_radius!r}")
print(f"moment slopes at the radii read: {[moment_slope(r) for r in [*swept, ILLUSTRATION_RADIUS]]}")

# %% [markdown]
# ## The stop that keeps its guarantee on the ball
#
# The proposition scores the labels with the least-favorable pair $(a, b) = (p_c - \varepsilon, p_w + \varepsilon)$,
# which needs $\varepsilon < (p_c - p_w)/2$. At the illustration radius the paper reads its wrong-stop probability under
# the edge law $\mathrm{Bern}(a)$, its mean length under the nominal law $\mathrm{Bern}(p_c)$ against the nominal
# test's, and the proposition's bound $(A_\delta + \log(a/b))/\mathrm{KL}(\mathrm{Bern}(a)\,\|\,\mathrm{Bern}(b))$ on
# the mean length at every correct-class law of the ball. The notebook checks the bound at the slowest such law,
# $\mathrm{Bern}(a)$, and at the nominal law, and the error guarantee at the edge law.

# %%
largest_radius_of_the_proposition = (p_c - p_w) / 2.0
assert ILLUSTRATION_RADIUS < largest_radius_of_the_proposition
edge_pair = (p_c - ILLUSTRATION_RADIUS, p_w + ILLUSTRATION_RADIUS)
at_edge = law(edge_pair[0], edge_pair)
at_nominal = law(p_c, edge_pair)
mean_bound = (boundary + math.log(edge_pair[0] / edge_pair[1])) / kl_bern(*edge_pair)
assert at_edge["mean"] <= mean_bound and at_nominal["mean"] <= mean_bound
assert at_edge["lower"] <= error_bound
print(f"pair {edge_pair}: wrong stop under the edge law {at_edge['lower']!r}")
print(f"  mean under the nominal law {at_nominal['mean']!r} against the nominal test's {nominal['mean']!r}")
print(f"  mean under the edge law {at_edge['mean']!r}; bound {mean_bound!r}")
print(f"largest radius of the proposition {largest_radius_of_the_proposition!r}")

# %% [markdown]
# ## The walk of the theorem past the detector radius
#
# Under the two-sided translation the realized emissions are $\mathrm{Bern}(p_c - \varepsilon)$ and
# $\mathrm{Bern}(p_w + \varepsilon)$, and the walk of the theorem scores each label with that realized pair. At the two
# radii past $K^\circ/(2L)$ and below $(p_c - p_w)/2$, where its drift is still positive, the paper reads its wrong-stop
# probability on a correct chain and its mean length. The notebook checks that the wrong-stop probability stays within
# the theorem's error bound.


# %%
def two_sided(radius: float, max_steps: int = STEP_LIMIT) -> dict:
    pair = (p_c - radius, p_w + radius)
    return law(pair[0], pair, max_steps)


walks = {radius: two_sided(radius) for radius in WALK_RADII}
for radius, result in walks.items():
    assert diverging_radius < radius < largest_radius_of_the_proposition
    assert result["lower"] <= error_bound
    print(
        f"radius {radius}: wrong stop {result['lower']!r}, mean {result['mean']!r}, "
        f"steps {result['steps']}, tail estimate {result['tail']:.3e}"
    )

# %% [markdown]
# ## The two-sided translation against the bound
#
# To first order in $\varepsilon$ the two-sided translation lowers the drift $\mathrm{KL}(\mathrm{Bern}(p_c -
# \varepsilon)\,\|\,\mathrm{Bern}(p_w + \varepsilon))$ at the rate $|\partial_{p_w}K - \partial_{p_c}K|$, from the two
# partial derivatives of the Bernoulli relative entropy; the bound allows a loss of $2L\varepsilon$. The paper reads the
# share of that loss the translation realizes with the smallest admissible $L$ and with the run's $L = 1/(p_c(1-p_c))$.
# At each swept radius it also reads the exact mean length of the theorem's walk under the translation against the
# bound's leading term $A_\delta/(K^\circ - 2L\varepsilon)$ with the smallest admissible $L$; the step cap of the run
# is the walk's limit there. At radius zero the walk is the nominal test.

# %%
d_kl_d_pc = math.log(p_c / p_w) - math.log((1.0 - p_c) / (1.0 - p_w))
d_kl_d_pw = -p_c / p_w + (1.0 - p_c) / (1.0 - p_w)
first_order_loss = abs(-d_kl_d_pc + d_kl_d_pw)
h = 1e-6
assert close((nominal_drift - kl_bern(p_c - h, p_w + h)) / h, first_order_loss, 1e-4)
share_at_smallest_l = first_order_loss / (2.0 * smallest_l)
share_at_sigmoid_l = first_order_loss / (2.0 * sigmoid_l)
print(f"first-order loss of drift {first_order_loss!r}")
print(f"share of 2L: {share_at_smallest_l!r} at the smallest admissible L, {share_at_sigmoid_l!r} at the run's L")

swept_walks = [two_sided(radius, params["max_T"]) for radius in swept]
assert close(swept_walks[0]["mean"], nominal["mean"], 1e-15)
leading = [boundary / (nominal_drift - 2.0 * smallest_l * radius) for radius in swept]
mean_over_leading = [w["mean"] / lead for w, lead in zip(swept_walks, leading, strict=True)]
for radius, w, lead, r in zip(swept, swept_walks, leading, mean_over_leading, strict=True):
    print(f"radius {radius}: exact mean {w['mean']!r}, leading term {lead!r}, ratio {r!r}")

# %% [markdown]
# ## Writing the numbers

# %%
inside_the_radius = {
    "_in": "sec:adversarial",
    "nominal_ratio_stop_wrong_stop_probability": {
        "at": "probability",
        "largest_swept_radius": one_sided[largest_swept]["lower"],
        "illustration_radius": one_sided[ILLUSTRATION_RADIUS]["lower"],
    },
    "error_bound_of_the_theorem": {"at": "\\delta/(1-\\delta) =", "value": error_bound},
    "radius_where_the_bound_diverges_at_the_smallest_admissible_l": {"at": "K^\\circ/(2L)", "value": diverging_radius},
    "smallest_admissible_lipschitz_constant": {"at": ["$L =", "\\log(0.65/0.35) ="], "value": smallest_l},
}
stop_that_keeps_its_guarantee = {
    "_in": "sec:adversarial",
    "least_favorable_pair_at_the_illustration_radius": {
        "at": ["the pair", "\\mathrm{Bern}("],
        "correct_class": edge_pair[0],
        "wrong_class": edge_pair[1],
    },
    "wrong_stop_probability_under_the_edge_law": {"at": "probability", "value": at_edge["lower"]},
    "mean_length_under_the_nominal_law": {
        "at": "mean length",
        "least_favorable_stop": at_nominal["mean"],
        "nominal_test": nominal["mean"],
    },
    "bound_on_the_mean_length": {"at": "that mean", "value": mean_bound},
    "largest_radius_of_the_proposition": {"at": "\\varepsilon <", "value": largest_radius_of_the_proposition},
}
walk_past_the_detector_radius = {
    "_in": "sec:adversarial",
    "at": ["probability", "mean length"],
    "smaller_radius": {
        "wrong_stop_probability": walks[WALK_RADII[0]]["lower"],
        "mean_length": walks[WALK_RADII[0]]["mean"],
    },
    "larger_radius": {
        "wrong_stop_probability": walks[WALK_RADII[1]]["lower"],
        "mean_length": walks[WALK_RADII[1]]["mean"],
    },
}
two_sided_translation_against_the_bound = {
    "_in": "sec:adversarial",
    "share_of_the_loss_at_the_smallest_admissible_l": {"_in": ["sec:adversarial", "sec:eval-adversarial-prm-wasserstein-ball", "sec:synthetic-negatives"], "at": ["two-sided translation realizes", "worst case realizes"], "value": share_at_smallest_l},
    "lipschitz_constant_of_the_run": {"at": "1/(p^\\circ_c(1-p^\\circ_c)) =", "value": sigmoid_l},
    "share_of_the_loss_at_the_run_l": {"at": "sec:eval-adversarial-prm-wasserstein-ball", "value": share_at_sigmoid_l},
    "exact_mean_over_leading_term_range": {
        "at": "exact mean length",
        "value": [min(mean_over_leading), max(mean_over_leading)],
    },
}
numbers = {
    "nominal_ratio_stop_inside_the_radius": inside_the_radius,
    "stop_that_keeps_its_guarantee": stop_that_keeps_its_guarantee,
    "walk_of_the_theorem_past_the_detector_radius": walk_past_the_detector_radius,
    "two_sided_translation_against_the_bound": two_sided_translation_against_the_bound,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")
