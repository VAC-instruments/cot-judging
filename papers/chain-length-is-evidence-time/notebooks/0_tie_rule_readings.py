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
# # Tie-rule readings: online allocation, populations that shift, and population shape
#
# The two-phase allocator spends a fixed number of exploration steps on every problem, then funds the problems in the
# order of a lower confidence bound on each rate. Many problems share the lowest value of that bound, so a tie rule
# sets the order among them. The stored run computed three synthetic stages under three tie rules: ties funded in a
# uniformly random order, drawn afresh 40 times for each population seed (`random`); ties funded in index order
# (`stable`); and ties funded in the default order of the sort in numpy 2.1.3 on arm64, replayed (`arm64`). The
# stages are online allocation (`D5`), populations that shift halfway through (`D7`) and the shape of the gap
# population (`D9`). The run covered 20 population seeds: 15 seeds chosen in advance (5 to 19) and the other five
# (0 to 4).
#
# This notebook computes the readings of that run from its stored rows, at full precision. It reads
# `../results/allocation/tie_rule_rerun_cells.jsonl`, which has one row per stage, configuration, population seed
# and tie rule, with the solved counts of every tie draw. It takes the run's resampling settings from the `constants`
# block of the stored summary `../results/allocation/tie_rule_rerun_summary.json`, and the settings that neither file
# contains, from `../configs/tie_rule_readings.json`, where each value comes with a short description. Each interval
# is a 95% percentile bootstrap over population seeds, drawn with the run's seeds and in the run's resample order.
#
# The output is `../results/allocation/tie_rule_readings.json`, laid out as the `readings` block of the stored summary,
# so a reader of that block can read this file instead. The last cell compares every value with the stored block; the
# notebook uses the stored readings for nothing else. It runs on a CPU in about 10 seconds.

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
ROWS = RES / "allocation" / "tie_rule_rerun_cells.jsonl"
SUMMARY = RES / "allocation" / "tie_rule_rerun_summary.json"
OUT = RES / "allocation" / "tie_rule_readings.json"
CONFIG = ROOT / "configs" / "tie_rule_readings.json"

# %% [markdown]
# ## Run settings
#
# The settings that neither the rows nor the stored summary contain: the tag in the seed of each bootstrap generator,
# the sign that counts as matching each shift, the two budgets of the online-allocation counts, and the order of the
# gap populations. The resampling settings come from the summary's `constants` block: the tie rules in the run's order,
# whose positions seed the bootstrap generators, the number of resamples and the run's seed.

# %%
config = json.loads(CONFIG.read_text())
run = {key: entry["value"] for key, entry in config.items()}
for key, entry in config.items():
    print(f"{key} = {entry['value']}  ({entry['about']})")

stored_summary = json.loads(SUMMARY.read_text())
constants = stored_summary["constants"]
RULES = tuple(constants["rules"])
N_RESAMPLES = int(constants["boot"])
RUN_SEED = int(constants["entropy"])
STREAM_TAG = int(run["resampling_stream_tag"])
EXPECTED_SIGN = {name: int(sign) for name, sign in run["expected_sign_of_blind_minus_aware_regret"].items()}
LEAD_BUDGET = int(run["budget_per_problem_for_the_lead_count"])
SHORT_BUDGET = int(run["budget_per_problem_for_the_shortfall_count"])
D9_POPS = [(float(a), float(b)) for a, b in run["population_shapes_in_reading_order"]]
print(f"tie rules = {', '.join(RULES)}  (in the run's order; the position of a rule seeds its bootstrap generator)")
print(f"resamples = {N_RESAMPLES}  (bootstrap resamples of the population seeds)")

# %% [markdown]
# ## The rows
#
# Each row names its stage, configuration, population seed, seed set and tie rule, and has the solved counts of
# every tie draw. The online-allocation rows at 1000 steps per problem are a control of the run under its own rule
# name and enter no reading. The seed sets are read from the rows, in ascending order, which is the order of the run.
# The grids of the online-allocation and shifting-population stages are read from the rows in ascending order too, and
# the population-shape stage takes its size and budget from its rows.

# %%
rows = [json.loads(line) for line in ROWS.read_text().splitlines() if line.strip()]
assert all(r["exit_status"] == "ok" for r in rows)
counts: dict[tuple[str, str], int] = {}
for r in rows:
    key = (r["config"]["stage"], r["config"]["tie_rule"])
    counts[key] = counts.get(key, 0) + 1
print(f"rows: {len(rows)}")
for (stage, rule), n in sorted(counts.items()):
    print(f"  {stage} {rule}: {n}")

seed_sets: dict[str, set[int]] = {}
for r in rows:
    seed_sets.setdefault(r["config"]["seed_set"], set()).add(r["config"]["pop_seed"])
SEED_SETS = {"primary_further_seeds": sorted(seed_sets["further"]), "stored_seeds": sorted(seed_sets["stored"])}
for name, seeds in SEED_SETS.items():
    print(f"{name}: {seeds}")


def grid(stage: str, key: str) -> list:
    return sorted({r["config"][key] for r in rows
                   if r["config"]["stage"] == stage and r["config"]["tie_rule"] in RULES})


D5_NS, D5_TEXPS, D5_TAVGS = grid("D5", "N"), grid("D5", "T_exp"), grid("D5", "T_avg")
D7_NS, D7_TAVGS = grid("D7", "N"), grid("D7", "T_avg")
D7_REGIMES = list(EXPECTED_SIGN)
assert sorted(D7_REGIMES) == grid("D7", "regime")
assert D5_TAVGS == sorted([SHORT_BUDGET, LEAD_BUDGET])
assert sorted(D9_POPS) == sorted({(r["config"]["alpha_p"], r["config"]["beta_p"]) for r in rows
                                  if r["config"]["stage"] == "D9"})
(D9_N,) = grid("D9", "N")
(D9_B,) = grid("D9", "B")
print(f"online allocation: N {D5_NS}, exploration steps {D5_TEXPS}, steps per problem {D5_TAVGS}")
print(f"shifting populations: regimes {D7_REGIMES}, N {D7_NS}, steps per problem {D7_TAVGS}")
print(f"population shape: {len(D9_POPS)} populations, N {D9_N}, budget {D9_B}")

# %% [markdown]
# ## Shared pieces
#
# A reading pools one cell of the grid: the rows of one configuration and tie rule over the seeds of one seed set. The
# rows give a matrix of seeds by tie draws. Its row means are each seed's mean over tie draws, and the reading is their
# mean over seeds. The interval resamples the seeds with replacement and takes the 2.5% and 97.5% quantiles of the
# resampled means. Under the random rule the spread over tie draws is read from the column means, which average each
# tie draw over seeds.

# %%
def boot_ci(per_seed: np.ndarray, rng: np.random.Generator) -> list[float]:
    n = len(per_seed)
    if n < 2:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, n, size=(N_RESAMPLES, n))
    means = per_seed[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def spread(per_draw: np.ndarray) -> dict:
    return {"median": float(np.median(per_draw)), "min": float(per_draw.min()), "max": float(per_draw.max()),
            "share_positive": float(np.mean(per_draw > 0)), "share_negative": float(np.mean(per_draw < 0)),
            "share_zero": float(np.mean(per_draw == 0)), "n_draws": len(per_draw)}


def matrix(sel: list[dict], metric: str, seeds: list[int]) -> np.ndarray:
    by_seed = {r["config"]["pop_seed"]: r["measurements"][metric] for r in sel}
    return np.array([by_seed[s] for s in seeds], dtype=float)  # seeds x draws


def stat_block(mat: np.ndarray, rng: np.random.Generator) -> dict:
    per_seed = mat.mean(axis=1)
    out = {"mean": float(per_seed.mean()), "ci95_seed_bootstrap": boot_ci(per_seed, rng),
           "per_seed_tie_mean": [float(x) for x in per_seed]}
    if mat.shape[1] > 1:
        out["over_tie_draws"] = spread(mat.mean(axis=0))
    return out


def histogram(values) -> dict:
    vals, counts = np.unique(np.asarray(values), return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(vals, counts, strict=True)}


def select(stage: str, rule: str, seeds: list[int], **match) -> list[dict]:
    return [r for r in rows if r["config"]["stage"] == stage and r["config"]["tie_rule"] == rule
            and r["config"]["pop_seed"] in seeds and all(r["config"][k] == v for k, v in match.items())]


# %% [markdown]
# ## Populations that shift halfway (`D7`)
#
# Half of the N problems come from one gap population and half from another: a benign shift from Beta(2, 8) to
# Beta(3, 5) and a harsh shift from Beta(2, 8) to Beta(2, 30). The drift-blind allocator runs once over all the
# problems with the whole budget. The drift-aware allocator restarts at the shift and gives each half half the budget.
# Regret is the oracle's solved count minus the allocator's. For each regime, N and budget per problem the reading is
# drift-blind minus drift-aware regret, with its interval, the per-seed means and the spread over tie draws, beside the
# two mean regrets, their ratio and whether the sign matches the shift. The split counts give the number of cells whose
# sign matches, from the tie means and draw by draw.

# %%
def readings_d7(seeds: list[int], rule: str, rng: np.random.Generator) -> dict:
    cells, match_by_draw = [], []
    for name in D7_REGIMES:
        for N in D7_NS:
            for T_avg in D7_TAVGS:
                sel = select("D7", rule, seeds, regime=name, N=N, T_avg=T_avg)
                if len(sel) != len(seeds):
                    continue
                d = matrix(sel, "regret_blind_minus_aware", seeds)
                rb = matrix(sel, "regret_blind", seeds)
                ra = matrix(sel, "regret_aware", seeds)
                block = stat_block(d, rng)
                want = EXPECTED_SIGN[name]
                block.update({
                    "regime": name, "N": N, "T_avg": T_avg,
                    "regret_blind_mean": float(rb.mean()), "regret_aware_mean": float(ra.mean()),
                    "ratio_blind_over_aware": float(rb.mean() / ra.mean()) if ra.mean() != 0 else None,
                    "sign_matches_shift": bool(np.sign(block["mean"]) == want),
                })
                if d.shape[1] > 1:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ratio_k = rb.mean(axis=0) / ra.mean(axis=0)
                    block["ratio_over_tie_draws"] = {"median": float(np.median(ratio_k)),
                                                     "min": float(np.min(ratio_k)), "max": float(np.max(ratio_k))}
                    match_by_draw.append(np.sign(d.mean(axis=0)) == want)
                cells.append(block)
    out = {"cells": cells, "split_count_of_tie_means": int(sum(c["sign_matches_shift"] for c in cells)),
           "n_cells": len(cells)}
    if match_by_draw:
        out["split_count_over_tie_draws"] = histogram(np.sum(np.array(match_by_draw), axis=0))
    return out


# %% [markdown]
# ## Online allocation (`D5`)
#
# N problems with gaps from Beta(2, 8), a budget of 200 or 500 steps per problem, and 10, 30 or 100 exploration steps
# per problem. For each configuration the reading is the two-phase allocator's solved count minus that of fixed uniform
# allocation, with its interval, the per-seed means and the spread over tie draws, beside the two mean solved counts.
# The counts give the configurations where the two-phase allocator leads at 500 steps per problem and trails at 200,
# from the tie means and draw by draw, and the share of tie draws in which the two-phase allocator trails on every seed
# of every configuration at 200.

# %%
def readings_d5(seeds: list[int], rule: str, rng: np.random.Generator) -> dict:
    configs, above, below, every_seed_below = [], [], [], []
    for T_avg in D5_TAVGS:
        for N in D5_NS:
            for T_exp in D5_TEXPS:
                sel = select("D5", rule, seeds, N=N, T_exp=T_exp, T_avg=T_avg)
                if len(sel) != len(seeds):
                    continue
                g = matrix(sel, "two_phase_minus_fixed", seeds)
                two = matrix(sel, "two_phase_n_solved", seeds)
                fixed = np.array([r["measurements"]["fixed_n_solved"] for r in
                                  sorted(sel, key=lambda r: seeds.index(r["config"]["pop_seed"]))], dtype=float)
                block = stat_block(g, rng)
                block.update({"N": N, "T_exp": T_exp, "T_avg": T_avg, "two_phase_mean": float(two.mean()),
                              "fixed_mean": float(fixed.mean())})
                configs.append(block)
                if T_avg == LEAD_BUDGET:
                    above.append(g.mean(axis=0) > 0)
                else:
                    below.append(g.mean(axis=0) < 0)
                if T_avg == SHORT_BUDGET:
                    every_seed_below.append(np.all(g < 0, axis=0))
    out = {"configs": configs}
    lead = [c for c in configs if c["T_avg"] == LEAD_BUDGET]
    short = [c for c in configs if c["T_avg"] == SHORT_BUDGET]
    out["crossover_count_of_tie_means"] = int(sum(c["mean"] > 0 for c in lead))
    out[f"below_at_{SHORT_BUDGET}_count_of_tie_means"] = int(sum(c["mean"] < 0 for c in short))
    if above:
        out["crossover_count_over_tie_draws"] = histogram(np.sum(np.array(above), axis=0))
    if below:
        out[f"below_at_{SHORT_BUDGET}_count_over_tie_draws"] = histogram(np.sum(np.array(below), axis=0))
    if every_seed_below:
        out[f"share_of_draws_every_seed_below_at_{SHORT_BUDGET}"] = float(
            np.mean(np.all(np.array(every_seed_below), axis=0)))
    return out


# %% [markdown]
# ## Population shape (`D9`)
#
# 200 problems, 500 steps per problem and 30 exploration steps per problem, with gaps from five Beta populations. For
# each population the reading pairs the rate expression sqrt(N B E[1/gap^2]), with the mean inverse squared gap averaged
# over seeds, and the two-phase regret averaged over seeds and tie draws. A straight line is fitted to the regrets
# against the rate expression. Its bootstrap resamples the seeds jointly across populations and refits the line.
# Under the random rule the fit is repeated for each tie draw, beside the share of tie draws whose regrets rank the
# populations as the rate expression does, and the sets of populations whose regret exceeds the mean regret of fixed
# uniform allocation.
#
# The line is the least-squares line, computed from sums about the means. The stored run solved the same least-squares
# problem with a linear-algebra library whose last bits depend on the processor, so two machines can disagree in the
# last few binary digits. The fit below uses elementwise arithmetic and NumPy's pairwise sums, which give the same
# bits on every machine with the pinned packages, so a fitted value can differ from the stored one by a few units in
# the last place.

# %%
def fit(x: np.ndarray, y: np.ndarray) -> dict:
    dx = x - x.mean()
    slope = float(np.sum(dx * (y - y.mean())) / np.sum(dx * dx))
    intercept = float(y.mean() - slope * x.mean())
    resid = y - (slope * x + intercept)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return {"slope": slope, "intercept": intercept, "r2": r2}


def readings_d9(seeds: list[int], rule: str, rng: np.random.Generator) -> dict:
    B = D9_B
    regs, x, fixed_reg, e_inv_ps = [], [], [], []
    for a, b in D9_POPS:
        sel = select("D9", rule, seeds, alpha_p=a, beta_p=b)
        if len(sel) != len(seeds):
            return {}
        sel = sorted(sel, key=lambda r: seeds.index(r["config"]["pop_seed"]))
        regs.append(matrix(sel, "regret_two_phase", seeds))
        e_inv = np.array([r["config"]["E_inv_Delta2"] for r in sel])
        e_inv_ps.append(e_inv)
        x.append(math.sqrt(D9_N * B * e_inv.mean()))
        fixed_reg.append(np.array([r["measurements"]["regret_fixed"] for r in sel], dtype=float))
    regs = np.array(regs)  # populations x seeds x draws
    x = np.array(x)
    tie_mean = regs.mean(axis=(1, 2))
    out = {"populations": [f"Beta({a},{b})" for a, b in D9_POPS], "sqrt_NBE": [float(v) for v in x],
           "regret_two_phase_tie_mean": [float(v) for v in tie_mean],
           "regret_fixed_mean": [float(f.mean()) for f in fixed_reg],
           "fit_of_tie_means": fit(x, tie_mean)}
    n = len(seeds)
    if n >= 2:
        idx = rng.integers(0, n, size=(N_RESAMPLES, n))
        e_inv_arr = np.array(e_inv_ps)  # populations x seeds
        per_seed_tie = regs.mean(axis=2)  # populations x seeds
        fits = []
        for row in idx:
            xb = np.sqrt(D9_N * B * e_inv_arr[:, row].mean(axis=1))
            fits.append(fit(xb, per_seed_tie[:, row].mean(axis=1)))
        out["fit_of_tie_means_ci95_seed_bootstrap"] = {
            k: [float(np.quantile([f[k] for f in fits], 0.025)), float(np.quantile([f[k] for f in fits], 0.975))]
            for k in ("slope", "intercept", "r2")}
    if regs.shape[2] > 1:
        per_draw = regs.mean(axis=1)  # populations x draws
        fits = [fit(x, per_draw[:, k]) for k in range(per_draw.shape[1])]
        out["fit_over_tie_draws"] = {
            k: {"median": float(np.median([f[k] for f in fits])),
                "q05": float(np.quantile([f[k] for f in fits], 0.05)),
                "q95": float(np.quantile([f[k] for f in fits], 0.95)),
                "min": float(np.min([f[k] for f in fits])), "max": float(np.max([f[k] for f in fits]))}
            for k in ("slope", "intercept", "r2")}
        rank_x = np.argsort(np.argsort(x))
        same = [bool(np.array_equal(np.argsort(np.argsort(per_draw[:, k])), rank_x))
                for k in range(per_draw.shape[1])]
        out["share_of_draws_same_order_as_sqrt_NBE"] = float(np.mean(same))
        fixed_means = np.array([f.mean() for f in fixed_reg])
        sets = ["+".join(p for p, flag in zip(out["populations"], per_draw[:, k] > fixed_means, strict=True) if flag)
                for k in range(per_draw.shape[1])]
        vals, counts = np.unique(sets, return_counts=True)
        out["exceeds_fixed_sets_over_tie_draws"] = {str(v): int(c) for v, c in zip(vals, counts, strict=True)}
    return out


# %% [markdown]
# ## The readings
#
# For each seed set and tie rule, one bootstrap generator serves the three stages in turn: the shifting populations
# first, then online allocation, then population shape. Its seed is the run's seed, the tag and the position of the
# rule, so the resamples are those of the run.

# %%
def readings_for(seeds: list[int]) -> dict:
    out = {}
    for rule in RULES:
        rng = np.random.default_rng([RUN_SEED, STREAM_TAG, RULES.index(rule)])
        out[rule] = {"D7": readings_d7(seeds, rule, rng), "D5": readings_d5(seeds, rule, rng),
                     "D9": readings_d9(seeds, rule, rng)}
    return out


readings = {name: readings_for(seeds) for name, seeds in SEED_SETS.items()}
primary = readings["primary_further_seeds"]["random"]
for c in primary["D7"]["cells"]:
    lo, hi = c["ci95_seed_bootstrap"]
    print(f"shift {c['regime']}, N {c['N']}, {c['T_avg']} steps per problem: blind minus aware regret "
          f"{c['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
print(f"cells whose sign matches the shift: {primary['D7']['split_count_of_tie_means']} of "
      f"{primary['D7']['n_cells']}; over tie draws {primary['D7']['split_count_over_tie_draws']}")
print(f"online allocation, configurations where two-phase leads at {LEAD_BUDGET}: "
      f"{primary['D5']['crossover_count_of_tie_means']}; trails at {SHORT_BUDGET}: "
      f"{primary['D5'][f'below_at_{SHORT_BUDGET}_count_of_tie_means']}")
f = primary["D9"]["fit_of_tie_means"]
print(f"population shape, fit of the tie means: slope {f['slope']:.6g}, intercept {f['intercept']:.2f}, "
      f"R^2 {f['r2']:.3f}")

# %% [markdown]
# ## Writing the readings

# %%
OUT.write_text(json.dumps(readings, indent=1) + "\n")
print(f"seed sets: {len(readings)}, tie rules: {len(RULES)}")

# %% [markdown]
# ## Comparison with the stored readings
#
# Every value of the stored `readings` block is compared with the value at the same place in the written file, as a
# reader would load the file. Numbers count as equal only when they are the same double; two infinities of one sign
# are equal. A value that differs is listed with both readings, its relative difference and whether the two agree
# at the precision of the printed values: six decimals for a fitted slope, two for an intercept, three for R^2 and
# one for any other value. Only the fitted lines of the population-shape stage are expected to differ, by a few units
# in the last place.

# %%
def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, (*path, k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, (*path, i))
    else:
        yield path, x


def same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return type(a) is type(b) and a == b


written = dict(leaves(json.loads(json.dumps(readings))))
stored = dict(leaves(stored_summary["readings"]))
compared = [p for p in stored if p in written]
equal = [p for p in compared if same(written[p], stored[p])]
differ = [p for p in compared if not same(written[p], stored[p])]
print(f"stored values: {len(stored)}, written values: {len(written)}, compared: {len(compared)}, equal: {len(equal)}, "
      f"differ: {len(differ)}")
print(f"only in the stored block: {len(set(stored) - set(written))}, only in the written file: "
      f"{len(set(written) - set(stored))}")
for kind in (float, int, bool, str, type(None)):
    of_kind = [p for p in compared if type(stored[p]) is kind]
    print(f"  {kind.__name__}: compared {len(of_kind)}, equal {sum(same(written[p], stored[p]) for p in of_kind)}")
PRINTED_DECIMALS = {"slope": 6, "intercept": 2, "r2": 3}


def printed_decimals(path: tuple) -> int:
    return next((PRINTED_DECIMALS[k] for k in reversed(path) if k in PRINTED_DECIMALS), 1)


at_printed = 0
for p in differ:
    a, b = written[p], stored[p]
    if isinstance(a, float) and isinstance(b, float) and math.isfinite(a) and math.isfinite(b):
        rel = abs(a - b) / max(abs(a), abs(b))
        d = printed_decimals(p)
        agree = f"{a:+.{d}f}" == f"{b:+.{d}f}"
        at_printed += agree
        print(f"  {'/'.join(map(str, p))}: written {a!r}, stored {b!r}, relative difference {rel:.3g}, "
              f"same at {d} decimals: {agree}")
    else:
        print(f"  {'/'.join(map(str, p))}: written {a!r}, stored {b!r}")
print(f"differing values that agree at the printed precision: {at_printed} of {len(differ)}")
