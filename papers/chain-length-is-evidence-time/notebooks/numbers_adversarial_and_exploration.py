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
# # Numbers: the adversarial reward model
#
# This notebook computes, at full precision, numbers about a simulated adversary that moves a binary process reward
# model inside a Wasserstein ball. It reads the stored summary `../results/adversarial/wasserstein_ball_summary.json`.
# One value is a constant of this notebook: the radius past the sweep at which the paper reads the two-sided
# translation, chosen in the paper and not a setting of the run. Most values are stored values, parameters of the run,
# or arithmetic on stored values (a ratio, a difference, a share, a closed-form derivative of the stored emission
# probabilities, or the standard error of the stored slope fit).
#
# The exact mean stopping step of the adversary's sequential test at each radius, and the mean value of its
# log-likelihood ratio at the stop, come from a forward recursion over the lattice of the ratio's possible values. The
# exact slope of the inverse mean against the radius, and its comparison with the bound's leading term, follow from
# them. The same recursion gives the exact law of the stopping step under the two-sided translation, scored with the
# realized model.
#
# Each value is written with the label of the part of the paper that reports its analysis (`_in`). A value the paper
# prints also has the words just before the number (`at`), so that it is compared only with the number printed there.
# The output is `../results/numbers_adversarial_and_exploration.json`. It runs on a CPU in a few seconds.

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

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook, from notebooks/
    ROOT = Path.cwd().parent
RES = ROOT / "results"
OUT = RES / "numbers_adversarial_and_exploration.json"

def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


# %% [markdown]
# ## The exact law of the sequential test's stopping step
#
# Each step draws one binary label, correct with probability $p$, and adds $a$ (a correct label) or $b$ (a wrong one)
# to the log-likelihood ratio $S$; the test stops when $|S| \ge A$. After $n$ steps with $i$ correct labels
# $S = i a + (n - i) b$, so the walk's state is $i$. Propagating the probability of every state one step at a time
# gives the law of the stopping step exactly, up to the mass still running when the recursion stops (below `tol`).


# %%
def kl_bern(p: float, q: float) -> float:
    # The relative entropy of Bern(p) from Bern(q), computed as in the run.
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    q = min(max(q, 1e-9), 1.0 - 1e-9)
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def stopping_law(p: float, a: float, b: float, boundary: float, max_steps: int, tol: float) -> dict:
    # The mean of min(T, max_steps) as the sum of the survival probabilities P(T > n), the second moment of T, the
    # probability of each exit, the mean of S at the stop, and the smallest distance from either boundary of a lattice
    # value the walk reaches with mass above 1e-30. That distance is far above rounding error, so the floating-point
    # comparison stops the walk in the same states as exact arithmetic would.
    mass = {0: 1.0}
    survival = 1.0
    mean = second = upper = lower = s_at_stop = 0.0
    margin = math.inf
    n = 0
    while n < max_steps:
        mean += survival
        n += 1
        step = {}
        for i, m in mass.items():
            step[i + 1] = step.get(i + 1, 0.0) + p * m
            step[i] = step.get(i, 0.0) + (1 - p) * m
        mass = {}
        stopped = 0.0
        for i, m in step.items():
            s = i * a + (n - i) * b
            if m > 1e-30:
                margin = min(margin, abs(s - boundary), abs(s + boundary))
            if s >= boundary:
                upper += m
                stopped += m
                s_at_stop += s * m
            elif s <= -boundary:
                lower += m
                stopped += m
                s_at_stop += s * m
            else:
                mass[i] = m
        second += n * n * stopped
        survival = sum(mass.values())
        if survival < tol:
            break
    return {
        "mean": mean,
        "second": second,
        "upper": upper,
        "lower": lower,
        "s_at_stop": s_at_stop,
        "margin": margin,
        "steps": n,
        "running": survival,
    }


# %% [markdown]
# ## A simulated adversary inside a Wasserstein ball
#
# The nominal reward model emits a correct label with probability $p_c$ on a correct step and $p_w$ on a wrong one.
# The adversary translates $p_c$ down by the radius $\varepsilon$ while the sequential test keeps scoring with the
# nominal pair. The stored summary contains the parameters, the six radii, the mean stopping step with its standard
# error at each radius, and the linear fit of the inverse mean against the radius.

# %%
ball = json.loads((RES / "adversarial" / "wasserstein_ball_summary.json").read_text())
params = ball["result"]["params"]
cells = ball["result"]["per_eps"]
fit = ball["result"]["fit"]

p_c = params["p_correct_nom"]
p_w = params["p_wrong_nom"]
L = params["L_lipschitz"]
crit = params["critical_radius"]
boundary = params["A_delta"]
assert close(crit, params["K_nom"] / (2 * L))
assert close(boundary, math.log(params["delta_target"] / (1 - params["delta_target"])))

eps = [c["eps"] for c in cells]
eps_over_crit = [c["eps_over_crit"] for c in cells]
assert all(close(r, e / crit) for r, e in zip(eps_over_crit, eps))
t_mean = [c["T_mean"] for c in cells]
t_se = [c["T_se"] for c in cells]
err = [c["err_rate"] for c in cells]

# The unweighted least-squares slope of 1 / mean against the radius, recomputed, and its standard error with each
# cell's stored standard error propagated to 1 / mean to first order (Var(1 / m) = se^2 / m^4).
inv = [1.0 / m for m in t_mean]
x_bar = sum(eps) / len(eps)
y_bar = sum(inv) / len(inv)
sxx = sum((e - x_bar) ** 2 for e in eps)
slope = sum((e - x_bar) * (y - y_bar) for e, y in zip(eps, inv)) / sxx
assert close(slope, fit["slope_inv_T_vs_eps"], 1e-7)
slope_se = math.sqrt(sum(((e - x_bar) / sxx) ** 2 * (s**2 / m**4) for e, s, m in zip(eps, t_se, t_mean)))

# The span of the nominal log-likelihood ratio on {0, 1}: the slope magnitude of the realized drift under this
# one-sided translation, and the exact Wasserstein-1 sensitivity of the ratio.
d_kl_d_pc = math.log(p_c / p_w) - math.log((1 - p_c) / (1 - p_w))
llr_span = abs(d_kl_d_pc)
k_realised = [c["K_realised"] for c in cells]
assert close((k_realised[-1] - k_realised[0]) / (eps[-1] - eps[0]), -llr_span, 1e-7)
# The two-sided translation (p_c down and p_w up by the radius) under the realized model: the first-order slope of
# KL(Bern(p_c - eps) || Bern(p_w + eps)) at eps = 0, from the two partial derivatives of the Bernoulli KL.
d_kl_d_pw = -p_c / p_w + (1 - p_c) / (1 - p_w)
two_sided = abs(-d_kl_d_pc + d_kl_d_pw)
twice_l = 2 * L
zero = cells[0]
assert zero["eps"] == 0.0

adversarial = {
    "_in": "adversarial-prm-wasserstein-ball",
    "nominal_correct_emission_probability": p_c,
    "nominal_wrong_emission_probability": p_w,
    "nominal_drift": params["K_nom"],
    "lipschitz_constant": L,
    "critical_radius": crit,
    "radius_grid": {"at": "\\varepsilon \\in \\{", "value": eps},
    "radius_over_critical_radius": {"at": "/(2l)) \\in \\{", "value": eps_over_crit},
    "error_target": 1 - params["delta_target"],
    "step_cap": params["max_T"],
    "runtime_seconds": ball["elapsed_s"],
    "mean_stopping_step_range": [min(t_mean), max(t_mean)],
    "fitted_slope_of_inverse_mean": fit["slope_inv_T_vs_eps"],
    "fitted_slope_standard_error": slope_se,
    "leading_term_slope": fit["predicted_slope_inv_T_vs_eps"],
    "twice_lipschitz_constant": twice_l,
    "log_likelihood_ratio_span": llr_span,
    "sensitivity_gap": twice_l / llr_span,
    "boundary": boundary,
    "mean_stopping_step_at_zero_radius": zero["T_mean"],
    "standard_error_at_zero_radius": zero["T_se"],
    "leading_term_at_zero_radius": zero["T_bound_first_order"],
    "standard_errors_below_leading_term_at_zero_radius": (zero["T_bound_first_order"] - zero["T_mean"]) / zero["T_se"],
    "one_sided_slope_share_of_twice_lipschitz": llr_span / twice_l,
    "lipschitz_constant_over_ratio_span": L / llr_span,
    "two_sided_first_order_slope": two_sided,
    "two_sided_slope_share_of_twice_lipschitz": two_sided / twice_l,
    "wrong_decision_rate_range": [min(err), max(err)],
}
print(f"radii: {len(eps)}")

# %% [markdown]
# ### The exact mean stopping step under the adversary
#
# At each stored radius the labels are drawn with probability $p_c - \varepsilon$ while the test adds the nominal
# log-likelihood ratio, with the stored boundary $A_\delta$ and step cap. By Wald's identity the mean value of the
# ratio at the stop equals the realized drift times the mean stopping step; the recursion meets it to rounding error.
# The exact slope of $1/\mathrm{E}[T]$ is the same least-squares fit over the six radii, and its distance from the
# leading term's slope splits into the sensitivity gap and the factor left over.

# %%
a_nominal = math.log(p_c / p_w)
b_nominal = math.log((1.0 - p_c) / (1.0 - p_w))
laws = [stopping_law(p_c - e, a_nominal, b_nominal, boundary, params["max_T"], 1e-300) for e in eps]
exact_mean = [law["mean"] for law in laws]
walk_at_stop = [law["s_at_stop"] for law in laws]
assert all(law["running"] < 1e-300 and law["margin"] > 1e-6 for law in laws)
assert all(close(s / m, k) for s, m, k in zip(walk_at_stop, exact_mean, k_realised))
assert all(x > y for x, y in zip(walk_at_stop, walk_at_stop[1:]))

inv_exact = [1.0 / m for m in exact_mean]
y_bar_exact = sum(inv_exact) / len(inv_exact)
slope_exact = sum((e - x_bar) * (y - y_bar_exact) for e, y in zip(eps, inv_exact)) / sxx
ratio_exact = fit["predicted_slope_inv_T_vs_eps"] / slope_exact

adversarial["exact_mean_stopping_step_at_zero_radius"] = exact_mean[0]
adversarial["exact_slope_of_inverse_mean"] = {"at": "exact slope of", "value": slope_exact}
adversarial["leading_term_slope_over_exact_slope"] = ratio_exact
adversarial["slope_ratio_over_sensitivity_gap"] = ratio_exact / (twice_l / llr_span)
adversarial["exact_mean_log_likelihood_ratio_at_stop_first_and_last_radius"] = [walk_at_stop[0], walk_at_stop[-1]]
print(f"exact means: {len(exact_mean)}, recursion steps: {[law['steps'] for law in laws]}")

# %% [markdown]
# ## Writing the numbers

# %%
numbers = {
    "adversarial_reward_model_in_a_wasserstein_ball": adversarial,
}
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")

# %% [markdown]
# ## The two-sided translation, scored with the realized model
#
# The chain of the theorem scores each label with the realized pair of emission probabilities. Its worst case inside the
# ball is the two-sided translation, which moves $p_c$ down and $p_w$ up by the radius $\varepsilon$, so that labels are
# drawn with probability $p_c - \varepsilon$ and each label adds $\log((p_c - \varepsilon)/(p_w + \varepsilon))$ (a
# correct label) or $\log((1 - p_c + \varepsilon)/(1 - p_w - \varepsilon))$ (a wrong one). The same forward recursion
# gives the exact law of its stopping step at each stored radius, with the stored boundary and step cap, on a chain
# drawn as correct, so that a wrong stop is an exit at the lower boundary.
#
# The leading term of the bound is read with $L$ replaced by the span of the nominal log-likelihood ratio, the exact
# sensitivity computed above: $A_\delta/(K^\circ - 2L\varepsilon)$. The paper also reads the translation at one radius
# past the sweep, set below in the constant `ILLUSTRATION_RADIUS`; it is chosen for the illustration and is not a setting
# of the run. The radius where that leading term diverges is $K^\circ/(2L)$, and the drift of the translation vanishes
# where the two translated probabilities meet, at half their nominal difference.

# %%
ILLUSTRATION_RADIUS = 0.03


def two_sided_law(radius: float) -> dict:
    p = p_c - radius
    q = p_w + radius
    law = stopping_law(p, math.log(p / q), math.log((1.0 - p) / (1.0 - q)), boundary, params["max_T"], 1e-300)
    law["drift"] = kl_bern(p, q)
    return law


def leading_term(radius: float) -> float:
    return boundary / (params["K_nom"] - 2.0 * llr_span * radius)


two_laws = [two_sided_law(e) for e in eps]
two_mean = [law["mean"] for law in two_laws]
for law in two_laws:
    assert law["running"] < 1e-100 and law["margin"] > 1e-9
    assert close(law["upper"] + law["lower"], 1.0)
    # Wald's identity: the mean value of the ratio at the stop is the realized drift times the mean stopping step.
    assert close(law["s_at_stop"] / law["mean"], law["drift"], 1e-7)
assert close(two_laws[0]["mean"], exact_mean[0])
assert all(x < y for x, y in zip(two_mean, two_mean[1:]))

two_ratio = [m / leading_term(e) for m, e in zip(two_mean, eps)]
two_wrong = [law["lower"] for law in two_laws]
inv_two = [1.0 / m for m in two_mean]
y_bar_two = sum(inv_two) / len(inv_two)
slope_two = sum((e - x_bar) * (y - y_bar_two) for e, y in zip(eps, inv_two)) / sxx
leading_slope_exact_sensitivity = -2.0 * llr_span / boundary
past = two_sided_law(ILLUSTRATION_RADIUS)
assert past["running"] < 1e-100 and past["margin"] > 1e-9
diverging_radius = params["K_nom"] / (2.0 * llr_span)
vanishing_radius = (p_c - p_w) / 2.0
assert abs(kl_bern(p_c - vanishing_radius, p_w + vanishing_radius)) < 1e-15
assert eps[-1] < ILLUSTRATION_RADIUS < diverging_radius < vanishing_radius

two_sided_translation = {
    "_in": "adversarial-prm-wasserstein-ball",
    "first_order_slope_share_of_twice_the_ratio_span": {"at": "of $2l$", "value": two_sided / (2.0 * llr_span)},
    "exact_mean_stopping_step_at_largest_radius": {"at": "exact mean length", "value": two_mean[-1]},
    "exact_mean_over_leading_term_range": {"at": "exact sensitivity", "value": [min(two_ratio), max(two_ratio)]},
    "inverse_mean_slope_over_leading_term_slope": {
        "at": "slope of its inverse",
        "value": slope_two / leading_slope_exact_sensitivity,
    },
    "wrong_stop_probability_range": {"at": "wrong stop", "value": [min(two_wrong), max(two_wrong)]},
    "exact_mean_over_leading_term_past_the_sweep": {"at": "the exact mean,", "value": past["mean"] / leading_term(ILLUSTRATION_RADIUS)},
}
two_sided_translation_supplement = {
    "_in": "sec:synthetic-negatives",
    "exact_mean_over_leading_term_range": {"at": "exact mean chain length", "value": [min(two_ratio), max(two_ratio)]},
    "exact_sensitivity": {"at": "$l =", "value": llr_span},
    "radius_where_leading_term_diverges": {"at": "leading term diverges", "value": diverging_radius},
    "radius_where_drift_vanishes": {"at": "drift vanishes", "value": vanishing_radius},
}
print(f"two-sided exact means: {[round(m, 3) for m in two_mean]}, past the sweep: {past['mean']:.3f}")
print(f"wrong-stop probabilities: {two_wrong}")
print(f"recursion steps: {[law['steps'] for law in two_laws]}, past the sweep: {past['steps']}")

# %% [markdown]
# ## Writing the numbers, with the two-sided translation

# %%
numbers["adversarial_two_sided_translation"] = two_sided_translation
numbers["adversarial_two_sided_translation_in_the_synthetic_supplement"] = two_sided_translation_supplement
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")

# %% [markdown]
# ## The printed range of the wrong-stop probability, rounded outward
#
# The paper prints the range of the two-sided translation's wrong-stop probability over the six radii rounded outward at
# its printed precision of four decimals: the smallest value is rounded down and the largest up, so that the printed
# range contains every exact value. The cell below rounds the exact ends computed above in that way and checks that the
# rounded range contains them. The exact ends stay recorded above.

# %%
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal  # noqa: E402

PRINTED_DECIMALS = 4  # the precision at which the paper prints this range


def round_outward(low: float, high: float, decimals: int) -> list[float]:
    # The lower end rounded down and the upper end rounded up, at the given number of decimals.
    unit = Decimal(1).scaleb(-decimals)
    return [
        float(Decimal(low).quantize(unit, rounding=ROUND_FLOOR)),
        float(Decimal(high).quantize(unit, rounding=ROUND_CEILING)),
    ]


wrong_stop_outward = round_outward(min(two_wrong), max(two_wrong), PRINTED_DECIMALS)
assert wrong_stop_outward[0] <= min(two_wrong) <= max(two_wrong) <= wrong_stop_outward[1]
numbers["adversarial_two_sided_translation_printed_range"] = {
    "_in": "adversarial-prm-wasserstein-ball",
    "wrong_stop_probability_range_rounded_outward": {"at": "wrong stop", "value": wrong_stop_outward},
}
print(f"wrong-stop probability: exact {min(two_wrong)!r} to {max(two_wrong)!r}, rounded outward {wrong_stop_outward}")

# %% [markdown]
# ## Writing the numbers, with the printed range

# %%
OUT.write_text(json.dumps(numbers, indent=1) + "\n")
print(f"groups: {len(numbers)}")
