"""Synthetic process-reward chains: stopping steps, step budgets and the stages D1 to D3 and D5 to D10.

The script reproduces `../results/synthetic/synthetic_stages.json` (the path is relative to this folder), which has
the stages D1, D2, D3 and D5. No language model runs: a stage simulates reasoning chains as streams of binary
process-reward observations.

Most stages run the binary chain of `d1_run_chain_binary`. It tests two hypotheses from a uniform prior: the chain is
correct, and each step's reward is 1 with probability `p_c`; or the chain is wrong, and that probability is
`p_w = 0.5`. After each step the posterior is updated, and the chain stops when the posterior of "correct" reaches
`delta_target = 0.95` (a correct decision) or falls to `1 - delta_target` (a wrong one), or at a cap on the number of
steps. The stages simulate correct chains. With `A = log(delta_target / (1 - delta_target)) = log 19`, the gap
`Delta = p_c - p_w` and the information per step `K = KL(Bern(p_c) || Bern(p_w))`, Wald's approximation of the mean
stopping step is `A / K`.

The stored file has four stages:

  * D1, binary chains (`d1_sweep`). For `p_c` in (0.55, 0.60, 0.65, 0.70, 0.80, 0.90), 300 chains each (seeds 0 to
    299, cap 50,000 steps). A row gives the mean, median, standard deviation and standard error of the stopping step;
    the counts of correct, wrong and capped stops; `wald_pred = A / K`; `pinsker_pred = log 20 / (2 Delta^2)`, where
    `log 20 = log(1 / (1 - delta_target))`; and `Q_sum_mean`, the mean over chains of the summed per-step gain. The
    gain of a step is the posterior mean of `-log p(y | h)` minus `-log p(y)`, with the posterior before the update.
    Least-squares lines of the log mean stopping step against log `Delta` and against log `K` give the slopes.
  * D2, `N` classes (`d2_sweep`). For `N` in (3, 5, 10, 30, 100), 200 chains each (seed `7 + 1009 i` for chain `i`,
    cap 100,000 steps); the true class of chain `i` is `i mod N`. A step's reward is 1 with probability 0.65 under the
    true class and 0.50 under every other class, and the observations come from the true class. The chain stops when
    the largest posterior reaches 0.95. A row gives the stopping-step statistics, the share of chains that stop with
    the true class on top (`accuracy`), the bound `(log N + log 20) / K_min` and `A / K_min`, where
    `K_min = KL(Bern(0.65) || Bern(0.50))`.
  * D3, a reward model that weakens with depth (`d3_sweep`). At step `t = 1, 2, ...` a correct chain's reward
    probability is `p_c(t) = max(0.501, 0.70 - alpha (t - 1))`, and the update uses `p_c(t)`. For `alpha` in
    (0, 0.0001, 0.0002, 0.0005, 0.001), 200 chains each (seeds 31 to 230, cap 100,000 steps). A row gives the
    stopping-step statistics; `bar_K_mean`, the mean over chains of the information per step up to the stop;
    `T_iid_pred = A / K(0)` and `T_pred_using_realized_bar_K = A / bar_K_mean`, each with its ratio to the mean
    stopping step; and `S_inf_theoretical`, the information `KL(Bern(0.70 - alpha t) || Bern(0.50))` summed from
    `t = 0` to `int((0.70 - 0.50) / alpha)`, the steps before `p_c` reaches 0.50 (infinite at alpha 0). The flag
    `saturating_regime` marks `S_inf < 1.5 A`.
  * D5, a step budget spread over problems (`d5_run`). For `N` in (50, 200, 1000) problems and population seeds
    `s = 0, ..., 4`, the gaps are `Delta_i = 0.5 X_i` with `X_i ~ Beta(2, 8)`, clipped to [0.02, 0.49] (generator
    seed `7919 s`). The budget is `B = N T_avg` steps, for `T_avg` in (200, 500, 1000). Three rules fund chains of
    the problems, with `p_c = 0.5 + Delta_i`. The oracle knows every `Delta_i` and funds problems in increasing order
    of `A / K_i` (chain seeds `10 s + i`). The fixed rule gives each problem `B // N` steps (seeds `20 s + i`). The
    two-phase rule first charges `T_exp` observations to each problem, for `T_exp` in (10, 30, 100). It then funds
    problems in decreasing order of a lower confidence bound on `K` (`d5_two_phase`). Its phase 1 uses generator seed
    `30 s + 1000 T_exp`, and its chain seeds are `30 s + 1000 T_exp + 100,000 + i`. The oracle and the two-phase rule
    cap each chain by the steps left (and at 100,000 steps) and stop when the budget is spent; every chain's steps are
    charged, whatever its decision. A problem is solved when its chain stops at the correct boundary within its cap.
    A stop at the cap counts for the oracle and the two-phase rule; for the fixed rule only a stop in fewer than
    `B // N` steps counts. The per-seed rows give the solved counts, the regrets (the oracle's count minus a rule's),
    the gaps' minimum, maximum and mean, and the wall-clock time of each call. The summary rows average over the five
    seeds.
    `regret_two_phase_se` divides the standard deviation (divisor `n`) by `sqrt(n)`. `E_inv_Delta2_estimate` is the
    mean over seeds of `1 / (mean gap)^2`, not a mean of `1 / Delta_i^2`. `sqrt_NB_predict` is `sqrt(N B)`.

Most problems tie at the floor of the two-phase lower bound, `KL(Bern(0.501) || Bern(0.5))`, so the order among tied
problems decides which of them are funded. That order comes from numpy's default `argsort`. The order it gives to
ties depends on the numpy build and the CPU; `d5_two_phase` also offers fixed tie rules. On the x86-64 Linux machine
checked (numpy 2.4.4, AVX-512), the default `argsort` is vectorized, and the two-phase counts at `T_avg` 200 and 500
differ from the stored ones, as do the means, regrets and standard errors computed from them. With numpy's dispatched
CPU features turned off, the same machine reproduces every stored count. To turn them off, set
`NPY_DISABLE_CPU_FEATURES` to the features that `numpy._core._multiarray_umath.__cpu_dispatch__` lists and the CPU
supports (`X86_V3,X86_V4,AVX512_ICL` there). Then 23 values still differ in their last bits, each by less than 1e-15
in relative terms: two `Q_sum_mean` values and three fitted slopes and intercepts of D1, and 18 `Delta_max` values
of D5.

Five more stages run from their own functions, with their own settings. They are not in the stored file.

  * D6 (`d6_run`): from `n` observations at `p_c = 0.65` and a Beta(2, 8) prior on `p_c`, the stopping step predicted
    from the posterior and a PAC-Bayes band, against fresh chains, for `n` in (10, 50, 100, 500).
  * D7 (`d7_run`): half the problems come from one gap population and half from another (benign: Beta(2, 8), then
    Beta(3, 5); harsh: Beta(2, 8), then Beta(2, 30)). One two-phase run over all problems with the whole budget is
    compared with two runs, one on each half with half the budget.
  * D8 (`d8_run`): the mean stopping step at gaps (0.05, 0.10, 0.15, 0.20, 0.30) against `A / K`, the
    Wald-Bartlett form `(A / K) tanh(A K / var)`, with `var` the variance of a step's log-likelihood ratio, and the
    Brownian limit `(A / 2) tanh(A / 2) / Delta^2`.
  * D9 (`d9_run`): the D5 comparison at `N = 200`, `T_avg = 500` and `T_exp = 30` over five gap populations, with a
    least-squares line of the two-phase regret against `sqrt(N B E[Delta^-2])`.
  * D10 (`d10_run`): chains whose rewards come from `p_c - eps` while the test assumes `p_c = 0.65`, against the
    bound `A / (K - 2 L eps)` with `L = 1 / (p_c (1 - p_c))`.

`run_all` runs D1 to D3 and D5 to D9 with the functions' defaults. Its D5 grid, `T_avg` in (50, 200, 1000) with
`T_exp = 30`, is not the stored run's grid.

To run the script:

    python reproduce/synthetic_stages.py [--out PATH] [--stages STAGE ...] [--d5-t-avgs N ...] [--d5-t-exps N ...]
                                         [--figures DIR]

By default the script runs D1, D2, D3 and D5 with the stored run's settings and writes its output to a scratch file
in the system's temporary folder. From the paper folder, pass `--out results/synthetic/synthetic_stages.json` to
rewrite the stored file. `--stages` picks other stages, d1 to d3 and d5 to d9. `--figures DIR` draws the figures of
the stages run into `DIR`; the notebooks draw the printed figures from the stored values, so by default the script
draws none. Four keys store wall-clock times and change from run to run: `total_runtime_s` and, in D5, `t_oracle_s`,
`t_fixed_s` and `t_two_phase_s`. Every other value repeats from run to run on one machine. Needs numpy, scipy for D6
and matplotlib for `--figures`. The stored run took about 400 seconds on one CPU, and the default run takes about
10.5 minutes on one core of the machine checked.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent

DEFAULT_OUT: Path = Path(tempfile.gettempdir()) / "synthetic_stages.json"
# The stored file, which a run with the command line's defaults reproduces.
STORED_OUT: Path = _HERE.parent / "results" / "synthetic" / "synthetic_stages.json"
# The stages `run_all` runs, in the order of the output's keys. D10 runs from its own function.
STAGES: tuple[str, ...] = ("d1", "d2", "d3", "d5", "d6", "d7", "d8", "d9")
# The stored run: the stages D1, D2, D3 and D5 and this D5 grid. `run_all` keeps its own D5 defaults.
STORED_STAGES: tuple[str, ...] = ("d1", "d2", "d3", "d5")
STORED_T_AVGS_D5: tuple[int, ...] = (200, 500, 1000)
STORED_T_EXPS_D5: tuple[int, ...] = (10, 30, 100)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def kl_bern(p: float, q: float) -> float:
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    q = min(max(q, 1e-9), 1.0 - 1e-9)
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


# ---------------------------------------------------------------------------
# D1: binary Bernoulli PRM
# ---------------------------------------------------------------------------


def d1_run_chain_binary(
    p_correct: float,
    p_wrong: float,
    delta_target: float,
    is_correct_chain: bool,
    max_T: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    log_post = np.log(np.array([0.5, 0.5]))  # uniform prior
    p_obs = p_correct if is_correct_chain else p_wrong
    log_thresh_correct = math.log(delta_target)
    log_thresh_wrong = math.log(1.0 - delta_target)

    Q_history: list[float] = []
    T = max_T
    decision = "timeout"
    for t in range(1, max_T + 1):
        y = int(rng.random() < p_obs)
        post = np.exp(log_post)
        ell = -np.log(np.array(
            [p_correct if y == 1 else 1.0 - p_correct,
             p_wrong if y == 1 else 1.0 - p_wrong]
        ))
        p_y = float(post @ np.exp(-ell))
        m_t = -math.log(max(p_y, 1e-30))
        delta_t = float(post @ ell) - m_t
        Q_history.append(delta_t)

        # Bayes update
        p_y_given_h = np.array(
            [p_correct if y == 1 else 1.0 - p_correct,
             p_wrong if y == 1 else 1.0 - p_wrong]
        )
        log_lik = np.log(np.clip(p_y_given_h, 1e-12, 1.0))
        log_post = log_post + log_lik
        log_post -= log_post.max()
        Z = np.log(np.exp(log_post).sum())
        log_post = log_post - Z

        if log_post[0] >= log_thresh_correct:
            T = t
            decision = "correct"
            break
        if log_post[0] <= log_thresh_wrong:
            T = t
            decision = "wrong"
            break
    return {"T": T, "decision": decision, "Q_sum": float(sum(Q_history))}


def d1_sweep(
    p_grid: list[float],
    n_trials: int = 300,
    delta_target: float = 0.95,
    p_wrong: float = 0.5,
    max_T: int = 50_000,
    base_seed: int = 0,
) -> dict:
    A = math.log(delta_target / (1 - delta_target))
    summary = []
    for p in p_grid:
        Ts = []
        decisions = []
        Qsums = []
        for trial in range(n_trials):
            r = d1_run_chain_binary(
                p_correct=p,
                p_wrong=p_wrong,
                delta_target=delta_target,
                is_correct_chain=True,
                max_T=max_T,
                seed=base_seed + trial,
            )
            Ts.append(r["T"])
            decisions.append(r["decision"])
            Qsums.append(r["Q_sum"])
        Ts = np.array(Ts, dtype=float)
        Delta = abs(p - p_wrong)
        K = kl_bern(p, p_wrong)
        wald_pred = A / max(K, 1e-12)
        pinsker_pred = math.log(1.0 / (1.0 - delta_target)) / (2.0 * max(Delta, 1e-12) ** 2)
        summary.append({
            "p_correct": p,
            "Delta": Delta,
            "K": K,
            "wald_pred": wald_pred,
            "pinsker_pred": pinsker_pred,
            "T_mean": float(Ts.mean()),
            "T_median": float(np.median(Ts)),
            "T_std": float(Ts.std()),
            "T_se": float(Ts.std() / math.sqrt(n_trials)),
            "Q_sum_mean": float(np.mean(Qsums)),
            "n_correct": sum(1 for d in decisions if d == "correct"),
            "n_wrong": sum(1 for d in decisions if d == "wrong"),
            "n_timeout": sum(1 for d in decisions if d == "timeout"),
            "ratio_T_over_wald": float(Ts.mean() / wald_pred),
        })
    # Slopes
    Deltas = np.array([s["Delta"] for s in summary])
    Ks = np.array([s["K"] for s in summary])
    Tmeans = np.array([s["T_mean"] for s in summary])
    slope_d, intercept_d = np.polyfit(np.log(Deltas), np.log(Tmeans), 1)
    slope_k, intercept_k = np.polyfit(np.log(Ks), np.log(Tmeans), 1)
    return {
        "summary": summary,
        "slope_log_T_vs_log_Delta": float(slope_d),
        "slope_log_T_vs_log_K": float(slope_k),
        "intercept_log_T_vs_log_Delta": float(intercept_d),
        "intercept_log_T_vs_log_K": float(intercept_k),
        "n_trials": n_trials,
        "delta_target": delta_target,
        "A": A,
    }


# ---------------------------------------------------------------------------
# D2: multi-class Bernoulli PRM
# ---------------------------------------------------------------------------


def d2_run_chain_multiclass(
    N: int,
    p_correct: float,
    p_wrong_others: float,
    delta_target: float,
    max_T: int,
    seed: int,
    true_class: int = 0,
) -> dict:
    """N-class chain. Under class k a step's reward is 1 with probability p_correct if k == true_class and
    p_wrong_others otherwise. The rewards are drawn under the true class. The posterior over the N classes, from a
    uniform prior, is updated with each class's likelihood of the reward, and the chain stops when its largest value
    reaches delta_target.

    K_min = KL(Bern(p_correct) || Bern(p_wrong_others)) is the information per step against any wrong class.
    """
    rng = np.random.default_rng(seed)
    log_post = -math.log(N) * np.ones(N)
    p_obs = p_correct  # true class
    delta_thresh = 1.0 - delta_target

    K_min = kl_bern(p_correct, p_wrong_others)
    T = max_T
    decision = "timeout"
    correct = False
    for t in range(1, max_T + 1):
        y = int(rng.random() < p_obs)
        # Per-class log-likelihoods of observation y
        pis = np.full(N, p_wrong_others)
        pis[true_class] = p_correct
        loglik = np.log(np.where(y == 1, pis, 1.0 - pis))
        log_post = log_post + loglik
        log_post -= log_post.max()
        Z = np.log(np.exp(log_post).sum())
        log_post = log_post - Z

        max_k = int(np.argmax(log_post))
        max_p = float(np.exp(log_post[max_k]))
        if max_p >= 1 - delta_thresh:
            T = t
            decision = "stopped"
            correct = (max_k == true_class)
            break
    return {"T": T, "decision": decision, "correct": correct, "K_min": K_min}


def d2_sweep(
    Ns: list[int],
    p_correct: float = 0.65,
    p_wrong_others: float = 0.50,
    delta_target: float = 0.95,
    n_trials: int = 200,
    max_T: int = 100_000,
    base_seed: int = 7,
) -> dict:
    A = math.log(delta_target / (1 - delta_target))
    K_min = kl_bern(p_correct, p_wrong_others)
    summary = []
    for N in Ns:
        Ts = []
        n_correct = 0
        for trial in range(n_trials):
            r = d2_run_chain_multiclass(
                N=N,
                p_correct=p_correct,
                p_wrong_others=p_wrong_others,
                delta_target=delta_target,
                max_T=max_T,
                seed=base_seed + trial * 1009,
                true_class=trial % N,  # vary which class is correct
            )
            Ts.append(r["T"])
            if r["correct"]:
                n_correct += 1
        Ts = np.array(Ts, dtype=float)
        # Theoretical: T* <= (log N + log delta^-1) / K_min + O(1)
        bound = (math.log(N) + math.log(1.0 / (1.0 - delta_target))) / K_min
        wald_only = A / K_min  # binary-only term, for reference
        summary.append({
            "N": N,
            "K_min": K_min,
            "bound_log_N_plus_log_delta_inv_over_Kmin": bound,
            "wald_only": wald_only,
            "T_mean": float(Ts.mean()),
            "T_median": float(np.median(Ts)),
            "T_std": float(Ts.std()),
            "T_se": float(Ts.std() / math.sqrt(n_trials)),
            "n_correct": n_correct,
            "n_trials": n_trials,
            "ratio_T_over_bound": float(Ts.mean() / bound),
            "accuracy": n_correct / n_trials,
        })
    return {"summary": summary, "n_trials": n_trials, "delta_target": delta_target,
            "p_correct": p_correct, "p_wrong_others": p_wrong_others, "K_min": K_min}


# ---------------------------------------------------------------------------
# D3: non-i.i.d. PRM with depth-decay
# ---------------------------------------------------------------------------


def d3_run_chain_decay(
    p_correct_0: float,
    alpha: float,
    p_wrong: float,
    delta_target: float,
    max_T: int,
    seed: int,
) -> dict:
    """Binary chain whose reward model weakens with depth: at step t = 1, 2, ... the reward is 1 with probability
    p_c(t) = max(p_wrong + 0.001, p_correct_0 - alpha (t - 1)), and the update uses p_c(t).

    Returns the stopping step T, the decision, the mean information per step up to T (bar_K_T) and its sum (K_sum_T).
    """
    rng = np.random.default_rng(seed)
    log_post = np.log(np.array([0.5, 0.5]))
    log_thresh_correct = math.log(delta_target)
    log_thresh_wrong = math.log(1.0 - delta_target)
    bar_K_sum = 0.0
    T = max_T
    decision = "timeout"
    for t in range(1, max_T + 1):
        p_c_t = max(p_wrong + 1e-3, p_correct_0 - alpha * (t - 1))
        K_t = kl_bern(p_c_t, p_wrong)
        bar_K_sum += K_t
        y = int(rng.random() < p_c_t)
        p_y_given_h = np.array(
            [p_c_t if y == 1 else 1.0 - p_c_t,
             p_wrong if y == 1 else 1.0 - p_wrong]
        )
        log_lik = np.log(np.clip(p_y_given_h, 1e-12, 1.0))
        log_post = log_post + log_lik
        log_post -= log_post.max()
        Z = np.log(np.exp(log_post).sum())
        log_post = log_post - Z

        if log_post[0] >= log_thresh_correct:
            T = t
            decision = "correct"
            break
        if log_post[0] <= log_thresh_wrong:
            T = t
            decision = "wrong"
            break
    return {"T": T, "decision": decision, "bar_K_T": bar_K_sum / T,
            "K_sum_T": bar_K_sum}


def d3_sweep(
    p_correct_0: float = 0.70,
    alphas: list[float] | None = None,
    p_wrong: float = 0.50,
    delta_target: float = 0.95,
    n_trials: int = 200,
    max_T: int = 100_000,
    base_seed: int = 31,
) -> dict:
    if alphas is None:
        # With p_correct_0 = 0.70 and p_wrong = 0.50, K_0 = 0.082. The information left before p_c reaches 0.50 is
        # S_inf = sum_t KL(Bern(0.70 - alpha t) || Bern(0.50)), about 2 (0.20)^3 / (3 alpha) = 0.0053 / alpha, since
        # the KL term is about 2 (p - 0.5)^2. S_inf falls below A = log 19 = 2.94 for alpha above about 0.0018, where
        # a chain can run out of information before it crosses. Every alpha of this grid is below that level: S_inf
        # at alpha 0.001 is 5.46. The row's flag saturating_regime marks S_inf < 1.5 A.
        alphas = [0.0, 0.0001, 0.0002, 0.0005, 0.001]
    A = math.log(delta_target / (1 - delta_target))
    summary = []
    for alpha in alphas:
        Ts = []
        bar_Ks = []
        decisions = []
        for trial in range(n_trials):
            r = d3_run_chain_decay(
                p_correct_0=p_correct_0,
                alpha=alpha,
                p_wrong=p_wrong,
                delta_target=delta_target,
                max_T=max_T,
                seed=base_seed + trial,
            )
            Ts.append(r["T"])
            bar_Ks.append(r["bar_K_T"])
            decisions.append(r["decision"])
        Ts = np.array(Ts, dtype=float)
        bar_Ks = np.array(bar_Ks, dtype=float)
        K0 = kl_bern(p_correct_0, p_wrong)
        T_iid_pred = A / max(K0, 1e-9)
        T_pred_using_realized_bar_K = A / np.mean(bar_Ks) if np.mean(bar_Ks) > 0 else float("inf")
        # S_inf for this alpha: KL(p_c(t) || p_w) summed over t = 0, ..., int(t_max), where
        # t_max = (p_c(0) - p_w) / alpha is the step at which the gap reaches 0.
        if alpha <= 1e-9:
            S_inf = float("inf")
            saturating_regime = False
        else:
            t_max = (p_correct_0 - p_wrong) / alpha
            ts_grid = np.arange(0, int(t_max) + 1)
            S_inf = float(np.sum([
                kl_bern(p_correct_0 - alpha * t, p_wrong) for t in ts_grid
            ]))
            saturating_regime = S_inf < 1.5 * A
        n_timeout = sum(1 for d in decisions if d == "timeout")
        summary.append({
            "alpha": alpha,
            "T_mean": float(Ts.mean()),
            "T_median": float(np.median(Ts)),
            "T_se": float(Ts.std() / math.sqrt(n_trials)),
            "bar_K_mean": float(np.mean(bar_Ks)),
            "bar_K_se": float(np.std(bar_Ks) / math.sqrt(n_trials)),
            "T_iid_pred": T_iid_pred,
            "T_pred_using_realized_bar_K": T_pred_using_realized_bar_K,
            "ratio_T_over_iid_pred": float(Ts.mean() / T_iid_pred),
            "ratio_T_over_realized_pred": float(Ts.mean() / T_pred_using_realized_bar_K),
            "S_inf_theoretical": S_inf,
            "saturating_regime": saturating_regime,
            "n_correct": sum(1 for d in decisions if d == "correct"),
            "n_timeout": n_timeout,
            "n_wrong": sum(1 for d in decisions if d == "wrong"),
        })
    return {"summary": summary, "n_trials": n_trials,
            "p_correct_0": p_correct_0, "p_wrong": p_wrong}


# ---------------------------------------------------------------------------
# D5: online TTC budget allocation
# ---------------------------------------------------------------------------


@dataclass
class D5Result:
    strategy: str
    n_solved: int
    spend: int
    seeds_solved: list[int] = field(default_factory=list)


def _sprt_solve_one(
    p_correct: float, p_wrong: float, delta_target: float, max_T: int, seed: int
) -> tuple[int, str]:
    """Run binary-PRM SPRT on one problem; return (T spent, decision).
    Decision is 'correct' (solved at upper boundary), 'wrong' (incorrect
    classification), or 'timeout' (max_T reached).
    """
    r = d1_run_chain_binary(p_correct, p_wrong, delta_target, True, max_T, seed)
    return r["T"], r["decision"]


def d5_sample_population(N: int, alpha: float = 2.0, beta: float = 8.0, seed: int = 100) -> np.ndarray:
    """Sample N gaps Delta_i = 0.5 X_i with X_i ~ Beta(alpha, beta), clipped to [0.02, 0.49]."""
    rng = np.random.default_rng(seed)
    Deltas = 0.5 * rng.beta(alpha, beta, size=N)
    Deltas = np.clip(Deltas, 0.02, 0.49)
    return Deltas


def d5_oracle_static(
    Deltas: np.ndarray, B: int, delta_target: float, p_wrong: float = 0.5, max_T: int = 100_000, seed_base: int = 0
) -> D5Result:
    """Oracle that knows {Delta_i}: greedy on T_i^* = A/K_i, ascending.
    A problem counts as solved iff its SPRT terminates at the correct
    boundary within the remaining budget; if max_T is hit, it does not
    count as solved (and the budget is consumed up to remaining).
    """
    A = math.log(delta_target / (1 - delta_target))
    Ts_required = []
    for i, D in enumerate(Deltas):
        K = kl_bern(p_wrong + D, p_wrong)
        Ts_required.append((A / max(K, 1e-9), i, D))
    Ts_required.sort(key=lambda x: x[0])
    spend = 0
    solved = []
    for ti, idx, D in Ts_required:
        if spend >= B:
            break
        budget_remaining = B - spend
        actual_T, decision = _sprt_solve_one(
            p_wrong + D, p_wrong, delta_target, min(max_T, budget_remaining), seed_base + idx
        )
        spend += min(actual_T, budget_remaining)
        # Counted solved only if SPRT terminated at the correct boundary
        # AND within the budget. (decision == 'timeout' if hit budget cap.)
        if decision == "correct" and actual_T <= budget_remaining:
            solved.append(idx)
    return D5Result(strategy="oracle_static", n_solved=len(solved), spend=spend, seeds_solved=solved)


def d5_fixed_uniform(
    Deltas: np.ndarray, B: int, delta_target: float, p_wrong: float = 0.5, max_T: int = 100_000, seed_base: int = 1000
) -> D5Result:
    """Fixed-length uniform: every problem gets T_per = B // N steps. A problem counts as solved when its chain stops
    at the correct boundary in fewer than T_per steps; a stop at step T_per does not count. (The oracle and the
    two-phase rule count a stop at the last step left.)"""
    N = len(Deltas)
    T_per = B // N
    solved = []
    spend = 0
    for i, D in enumerate(Deltas):
        actual_T, decision = _sprt_solve_one(p_wrong + D, p_wrong, delta_target, min(max_T, T_per), seed_base + i)
        spend += min(actual_T, T_per)
        if decision == "correct" and actual_T < T_per:
            solved.append(i)
    return D5Result(strategy="fixed_uniform", n_solved=len(solved), spend=spend, seeds_solved=solved)


def _phase2_order(K_lcb: np.ndarray, tie_break, tie_rng: np.random.Generator | None) -> np.ndarray:
    # Funding order for phase 2 under an explicit tie rule (see d5_two_phase).
    keys = -K_lcb
    if isinstance(tie_break, str):
        if tie_break == "stable":
            return np.argsort(keys, kind="stable")
        if tie_break == "random":
            if tie_rng is None:
                raise ValueError("tie_break='random' needs tie_rng")
            perm = tie_rng.permutation(len(keys))
            return perm[np.argsort(keys[perm], kind="stable")]
        raise ValueError(f"unknown tie_break {tie_break!r}")
    order = np.asarray(tie_break(K_lcb.copy()), dtype=np.int64)
    if not np.array_equal(np.sort(order), np.arange(len(keys))) or np.any(np.diff(keys[order]) < 0):
        raise ValueError("tie_break must return a permutation that sorts -K_lcb in ascending order")
    return order


def d5_two_phase(
    Deltas: np.ndarray,
    B: int,
    delta_target: float,
    T_exp_per_problem: int = 30,
    p_wrong: float = 0.5,
    max_T: int = 100_000,
    seed_base: int = 2000,
    tie_break=None,
    tie_rng: np.random.Generator | None = None,
    solve_one=None,
) -> D5Result:
    """Two-phase explore/LCB-greedy rule of the paper.

    Phase 1 draws T_exp_per_problem rewards of each problem from a generator seeded with seed_base, charges them to
    the budget, and computes K_lcb = KL(Bern(p_lcb) || Bern(p_wrong)) with
    p_lcb = max(p_hat - sqrt(log(2 N) / (2 T_exp_per_problem)), p_wrong + 0.001). Phase 2 funds the problems in
    decreasing order of K_lcb: each runs a fresh chain (seed seed_base + 100,000 + index), capped by the steps left,
    until the budget is spent.

    Most problems tie at the LCB floor kl_bern(p_wrong + 1e-3, p_wrong), so the
    order inside a tie group decides which of them are funded. ``tie_break``
    sets that order:
      None      np.argsort(-K_lcb), numpy's default sort, as every stored stage
                ran. Its tie order is arbitrary and differs between numpy
                builds and platforms.
      "stable"  ties in index order.
      "random"  ties in a uniformly random order drawn from ``tie_rng``.
      callable  ``tie_break(K_lcb)`` returns the order; it must be a
                permutation that sorts -K_lcb in ascending order.
    ``solve_one`` replaces ``_sprt_solve_one`` in phase 2 (same arguments, same
    results), so a caller can share chain simulations across calls. Phase 1 and
    its random draws are the same under every option. The defaults reproduce
    the stored stages where numpy's default argsort orders ties as it did in
    the stored run, as numpy's generic sort does (see the module docstring).
    """
    N = len(Deltas)
    K_lcb = np.zeros(N)
    K_hat = np.zeros(N)
    spend = 0
    rng = np.random.default_rng(seed_base)
    for i, D in enumerate(Deltas):
        p_c = p_wrong + D
        ys = rng.binomial(1, p_c, size=T_exp_per_problem)
        p_hat = ys.mean()
        K_hat[i] = kl_bern(max(p_hat, p_wrong + 1e-3), p_wrong)
        radius = math.sqrt(math.log(2 * N) / (2 * T_exp_per_problem))
        p_hat_lcb = max(p_hat - radius, p_wrong + 1e-3)
        K_lcb[i] = kl_bern(p_hat_lcb, p_wrong)
        spend += T_exp_per_problem
    if tie_break is None:
        order = np.argsort(-K_lcb)
    else:
        order = _phase2_order(K_lcb, tie_break, tie_rng)
    solve = _sprt_solve_one if solve_one is None else solve_one
    solved = []
    for rank in order:
        idx = int(rank)
        if spend >= B:
            break
        D = Deltas[idx]
        budget_remaining = B - spend
        actual_T, decision = solve(
            p_wrong + D, p_wrong, delta_target, min(max_T, budget_remaining),
            seed_base + 100_000 + idx,
        )
        spend += min(actual_T, budget_remaining)
        if decision == "correct" and actual_T <= budget_remaining:
            solved.append(idx)
    return D5Result(strategy="two_phase_lcb", n_solved=len(solved), spend=spend, seeds_solved=solved)


def d5_run(
    Ns: list[int],
    T_avgs: list[int] | None = None,
    delta_target: float = 0.95,
    n_pop_seeds: int = 5,
    base_seed: int = 0,
    T_exps: list[int] | None = None,
) -> dict:
    if T_avgs is None:
        T_avgs = [50, 200, 1000]
    if T_exps is None:
        T_exps = [30]
    results = []
    for N in Ns:
        for T_avg in T_avgs:
            B = N * T_avg
            for T_exp in T_exps:
                for s in range(n_pop_seeds):
                    Deltas = d5_sample_population(N, alpha=2.0, beta=8.0, seed=base_seed + 7919 * s)
                    t0 = time.time()
                    oracle = d5_oracle_static(Deltas, B, delta_target, seed_base=10 * s)
                    t_oracle = time.time() - t0
                    t0 = time.time()
                    fixed = d5_fixed_uniform(Deltas, B, delta_target, seed_base=20 * s)
                    t_fixed = time.time() - t0
                    t0 = time.time()
                    two_phase = d5_two_phase(
                        Deltas, B, delta_target,
                        T_exp_per_problem=T_exp,
                        seed_base=30 * s + 1000 * T_exp,
                    )
                    t_two = time.time() - t0
                    results.append({
                        "N": N,
                        "T_avg": T_avg,
                        "B": B,
                        "T_exp": T_exp,
                        "pop_seed": s,
                        "oracle_n_solved": oracle.n_solved,
                        "fixed_n_solved": fixed.n_solved,
                        "two_phase_n_solved": two_phase.n_solved,
                        "regret_oracle_minus_two_phase": oracle.n_solved - two_phase.n_solved,
                        "regret_oracle_minus_fixed": oracle.n_solved - fixed.n_solved,
                        "Delta_min": float(Deltas.min()),
                        "Delta_max": float(Deltas.max()),
                        "Delta_mean": float(Deltas.mean()),
                        "t_oracle_s": t_oracle,
                        "t_fixed_s": t_fixed,
                        "t_two_phase_s": t_two,
                    })
    summary = []
    for N in Ns:
        for T_avg in T_avgs:
            for T_exp in T_exps:
                entries = [r for r in results if r["N"] == N and r["T_avg"] == T_avg and r["T_exp"] == T_exp]
                if not entries:
                    continue
                B = N * T_avg
                oracle_avg = float(np.mean([e["oracle_n_solved"] for e in entries]))
                fixed_avg = float(np.mean([e["fixed_n_solved"] for e in entries]))
                two_phase_avg = float(np.mean([e["two_phase_n_solved"] for e in entries]))
                E_inv_Delta2 = float(np.mean(
                    [1.0 / (e["Delta_mean"] ** 2) for e in entries]
                ))
                summary.append({
                    "N": N,
                    "T_avg": T_avg,
                    "T_exp": T_exp,
                    "B": B,
                    "n_pop_seeds": len(entries),
                    "oracle_n_solved_mean": oracle_avg,
                    "fixed_n_solved_mean": fixed_avg,
                    "two_phase_n_solved_mean": two_phase_avg,
                    "regret_two_phase_mean": oracle_avg - two_phase_avg,
                    "regret_fixed_mean": oracle_avg - fixed_avg,
                    "regret_two_phase_se": float(np.std(
                        [e["oracle_n_solved"] - e["two_phase_n_solved"] for e in entries]
                    ) / math.sqrt(len(entries))),
                    "E_inv_Delta2_estimate": E_inv_Delta2,
                    "sqrt_NB_predict": math.sqrt(N * B),
                })
    return {"per_seed": results, "summary": summary,
            "Ns": Ns, "T_avgs": T_avgs, "T_exps": T_exps, "delta_target": delta_target}


# ---------------------------------------------------------------------------
# D6: PAC-Bayes calibration
#
# A calibration set of n reward observations gives the posterior
# nu_n = Beta(alpha + sum y, beta + sum (1-y)) on the reward probability p_c of
# a correct chain. Across calibration sizes n = {10, 50, 100, 500}, with prior
# Beta(2, 8), the stage compares the stopping step of a fresh chain with:
#   - Wald's T_star = A / K at the true p_c;
#   - T_post_mean = A / (2 max(E_nu[Delta], 0.005)^2) and
#     T_post_secmom = A / (2 E_nu[Delta^2]);
#   - the PAC-Bayes band
#     T_band = A / (2 E_nu[Delta^2]) * (1 + (KL/n) / (2 E_nu[Delta^2])),
#     the first-order expansion of A / (2 E_nu[Delta^2] - KL/n), with
#     KL = KL(nu_n || prior).
# ---------------------------------------------------------------------------


def _beta_moment(alpha: float, beta: float, k: int = 2) -> float:
    # E[X^k] for X ~ Beta(alpha, beta) on [0,1]
    num = 1.0
    for j in range(k):
        num *= (alpha + j) / (alpha + beta + j)
    return num


def d6_run(
    n_calibs: list[int] | None = None,
    true_p_c: float = 0.65,
    p_wrong: float = 0.5,
    delta_target: float = 0.95,
    n_seeds: int = 200,
    alpha_prior: float = 2.0,
    beta_prior: float = 8.0,
    base_seed: int = 0,
) -> dict:
    """For each calibration size n in n_calibs, sample n PRM observations,
    form the Beta posterior on p_c, compute the PAC-Bayes-predicted T*, and
    run a fresh chain to compare.

    The chain-length predictive is heavy-tailed at small n because the
    posterior mass on Delta near 0 makes 1/Delta^2 unbounded under nu_n.
    We report median + 90th-percentile in addition to the mean; the
    median is the robust point estimate, the 90th-percentile is a
    one-sided PAC-Bayes-style band.
    """
    if n_calibs is None:
        n_calibs = [10, 50, 100, 500]
    A = math.log(delta_target / (1 - delta_target))
    rows = []
    for n_calib in n_calibs:
        T_emp_list, T_post_mean_list, T_post_secmom_list = [], [], []
        T_band_list, KL_list = [], []
        for seed in range(n_seeds):
            r = np.random.default_rng(base_seed + 11 * n_calib + seed)
            # generate calibration set at p_c = true_p_c
            y_calib = r.binomial(1, true_p_c, size=n_calib)
            sum_y = int(y_calib.sum())
            a_post = alpha_prior + sum_y
            b_post = beta_prior + n_calib - sum_y
            mean_pc = a_post / (a_post + b_post)
            sec_mom_pc = _beta_moment(a_post, b_post, 2)
            # E_nu[Delta^2] where Delta = p_c - p_wrong
            E_Delta2 = sec_mom_pc - 2 * p_wrong * mean_pc + p_wrong**2
            Delta_post_mean = mean_pc - p_wrong
            # When the posterior puts much of its mass below p_wrong, the
            # posterior-mean gap is small or negative; the gap is clipped
            # below at 0.005.
            Delta_post_mean_clip = max(Delta_post_mean, 5e-3)
            T_post_mean = A / max(2 * Delta_post_mean_clip**2, 1e-9)
            T_post_secmom = A / max(2 * E_Delta2, 1e-9)
            # KL(Beta(a, b) || Beta(a0, b0))
            from math import lgamma
            def lbeta(a: float, b: float) -> float:
                return lgamma(a) + lgamma(b) - lgamma(a + b)
            from scipy.special import digamma
            kl = (lbeta(alpha_prior, beta_prior) - lbeta(a_post, b_post)
                  + (a_post - alpha_prior) * digamma(a_post)
                  + (b_post - beta_prior) * digamma(b_post)
                  - (a_post + b_post - alpha_prior - beta_prior)
                    * digamma(a_post + b_post))
            kl_per_n = float(kl) / n_calib
            # PAC-Bayes band:
            # T_band = A * (1 + KL/n / (2 E[Delta^2])) / (2 E[Delta^2]),
            # the first-order expansion of A / (2 E[Delta^2] - KL/n), defined
            # for every KL/n.
            T_band = A / max(2 * E_Delta2, 1e-9) * (1 + kl_per_n / max(2 * E_Delta2, 1e-9))
            # d1_run_chain_binary takes delta_target (0.95) as the threshold on
            # the posterior of "correct", the same threshold d1_sweep passes.
            res = d1_run_chain_binary(
                true_p_c, p_wrong, delta_target, True, max_T=50000,
                seed=10000 * n_calib + seed,
            )
            T_emp_list.append(res["T"])
            T_post_mean_list.append(T_post_mean)
            T_post_secmom_list.append(T_post_secmom)
            T_band_list.append(T_band)
            KL_list.append(float(kl))
        T_emp_arr = np.array(T_emp_list)
        T_post_secmom_arr = np.array(T_post_secmom_list)
        T_band_arr = np.array(T_band_list)
        coverage = float(np.mean(T_emp_arr <= T_band_arr))
        rows.append({
            "n_calib": n_calib,
            "true_p_c": true_p_c,
            "true_Delta": true_p_c - p_wrong,
            "true_K": kl_bern(true_p_c, p_wrong),
            "T_star_oracle": A / kl_bern(true_p_c, p_wrong),
            "T_emp_mean": float(T_emp_arr.mean()),
            "T_emp_median": float(np.median(T_emp_arr)),
            "T_post_mean_pred_median": float(np.median(T_post_mean_list)),
            "T_post_secmom_pred_mean": float(T_post_secmom_arr.mean()),
            "T_post_secmom_pred_median": float(np.median(T_post_secmom_arr)),
            "T_band_pred_mean": float(T_band_arr.mean()),
            "T_band_pred_median": float(np.median(T_band_arr)),
            "T_band_pred_p90": float(np.percentile(T_band_arr, 90)),
            "T_band_coverage": coverage,
            "KL_post_to_prior_mean": float(np.mean(KL_list)),
            "ratio_band_median_to_oracle": float(np.median(T_band_arr) / (A / kl_bern(true_p_c, p_wrong))),
            "n_seeds": n_seeds,
        })
    return {
        "summary": rows,
        "alpha_prior": alpha_prior,
        "beta_prior": beta_prior,
        "true_p_c": true_p_c,
        "p_wrong": p_wrong,
        "delta_target": delta_target,
    }


# ---------------------------------------------------------------------------
# D7: Non-stationary populations
#
# A single shift: the first N // 2 problems draw their gaps from Beta(2, 8) and
# the rest from a second population, Beta(3, 5) ("benign") or Beta(2, 30)
# ("harsh"), so E_P[Delta_i^{-2}] changes. The stage compares, over all N
# problems and the whole budget B:
#   - the oracle, which knows every Delta_i;
#   - a drift-aware two-phase rule: one two-phase run on each half, with
#     B // 2 and B - B // 2 steps;
#   - a drift-blind two-phase rule: one two-phase run over all N problems.
# The regrets count the problems of both halves.
# ---------------------------------------------------------------------------


def d7_run(
    Ns: list[int] | None = None,
    T_avgs: list[int] | None = None,
    delta_target: float = 0.95,
    n_pop_seeds: int = 5,
    base_seed: int = 0,
    drift_regimes: list[dict] | None = None,
) -> dict:
    if Ns is None:
        Ns = [50, 200]
    if T_avgs is None:
        T_avgs = [500, 1000]
    if drift_regimes is None:
        drift_regimes = [
            # benign drift: easier post-shift
            {"name": "benign", "pre": (2.0, 8.0), "post": (3.0, 5.0)},
            # harsh drift: harder post-shift (post-shift mean Delta ~ 0.06)
            {"name": "harsh", "pre": (2.0, 8.0), "post": (2.0, 30.0)},
        ]
    results = []
    for regime in drift_regimes:
        for N in Ns:
            for T_avg in T_avgs:
                B = N * T_avg
                for s in range(n_pop_seeds):
                    pre_alpha, pre_beta = regime["pre"]
                    post_alpha, post_beta = regime["post"]
                    Deltas_pre = d5_sample_population(
                        N // 2, alpha=pre_alpha, beta=pre_beta,
                        seed=base_seed + 7919 * s,
                    )
                    Deltas_post = d5_sample_population(
                        N - N // 2, alpha=post_alpha, beta=post_beta,
                        seed=base_seed + 7919 * s + 13,
                    )
                    Deltas_concat = np.concatenate([Deltas_pre, Deltas_post])
                    t0 = time.time()
                    oracle = d5_oracle_static(
                        Deltas_concat, B, delta_target, seed_base=10 * s,
                    )
                    t_oracle = time.time() - t0
                    t0 = time.time()
                    blind = d5_two_phase(
                        Deltas_concat, B, delta_target,
                        T_exp_per_problem=30, seed_base=20 * s,
                    )
                    t_blind = time.time() - t0
                    t0 = time.time()
                    B_half = B // 2
                    aware_pre = d5_two_phase(
                        Deltas_pre, B_half, delta_target,
                        T_exp_per_problem=30, seed_base=30 * s,
                    )
                    aware_post = d5_two_phase(
                        Deltas_post, B - B_half, delta_target,
                        T_exp_per_problem=30,
                        seed_base=30 * s + 100_000,
                    )
                    t_aware = time.time() - t0
                    aware_total_solved = aware_pre.n_solved + aware_post.n_solved
                    results.append({
                        "regime": regime["name"], "N": N, "T_avg": T_avg, "B": B,
                        "pop_seed": s,
                        "oracle_n_solved": oracle.n_solved,
                        "blind_n_solved": blind.n_solved,
                        "aware_n_solved": aware_total_solved,
                        "regret_blind": oracle.n_solved - blind.n_solved,
                        "regret_aware": oracle.n_solved - aware_total_solved,
                        "Delta_mean_pre": float(Deltas_pre.mean()),
                        "Delta_mean_post": float(Deltas_post.mean()),
                        "t_oracle_s": t_oracle, "t_blind_s": t_blind, "t_aware_s": t_aware,
                    })
    summary = []
    for regime in drift_regimes:
        for N in Ns:
            for T_avg in T_avgs:
                entries = [
                    r for r in results
                    if r["regime"] == regime["name"]
                    and r["N"] == N and r["T_avg"] == T_avg
                ]
                if not entries:
                    continue
                B = N * T_avg
                summary.append({
                    "regime": regime["name"], "N": N, "T_avg": T_avg, "B": B,
                    "n_pop_seeds": len(entries),
                    "oracle_n_solved_mean": float(np.mean([e["oracle_n_solved"] for e in entries])),
                    "blind_n_solved_mean": float(np.mean([e["blind_n_solved"] for e in entries])),
                    "aware_n_solved_mean": float(np.mean([e["aware_n_solved"] for e in entries])),
                    "regret_blind_mean": float(np.mean([e["regret_blind"] for e in entries])),
                    "regret_aware_mean": float(np.mean([e["regret_aware"] for e in entries])),
                    "regret_aware_se": float(np.std([e["regret_aware"] for e in entries]) / math.sqrt(len(entries))),
                    "regret_blind_se": float(np.std([e["regret_blind"] for e in entries]) / math.sqrt(len(entries))),
                    "Delta_pre_mean": float(np.mean([e["Delta_mean_pre"] for e in entries])),
                    "Delta_post_mean": float(np.mean([e["Delta_mean_post"] for e in entries])),
                })
    return {"per_seed": results, "summary": summary,
            "Ns": Ns, "T_avgs": T_avgs, "delta_target": delta_target,
            "drift_regimes": drift_regimes}


# ---------------------------------------------------------------------------
# D8: Diffusive limit
#
# Tests whether the mean stopping step E[T*(Delta)] approaches the Brownian
# first-passage prediction
#   E[tau] = (A_delta / 2) * tanh(A_delta / 2) / Delta^2
# with boundary a = A_delta = log((1 - delta) / delta), delta = 0.05, and
# per-step drift 2 Delta^2 and variance 4 Delta^2. As Delta shrinks, the
# rescaled log-likelihood-ratio walk tends to a drifted Brownian motion, and
# the stopping step tends to its exit time. The mean stopping step is
# expected to track the prediction at leading order, with an O(Delta)
# correction.
# ---------------------------------------------------------------------------


def d8_run(
    Deltas: list[float] | None = None,
    n_chains: int = 1000,
    p_wrong: float = 0.5,
    delta_target: float = 0.95,
    max_T: int = 200_000,
    base_seed: int = 17,
) -> dict:
    if Deltas is None:
        Deltas = [0.05, 0.10, 0.15, 0.20, 0.30]
    A = math.log(delta_target / (1 - delta_target))
    # Brownian first-passage prediction (Wald-Bartlett identity for
    # symmetric SPRT with two boundaries at +/- A): under H_correct with
    # cumulative LLR drift mu_step = K and step-variance sigma^2_step,
    # the expected time to leave (-A, A) is
    #   E[tau] = (A / mu) * (1 - exp(-2*A*mu/sigma^2))
    #           / (1 + exp(-2*A*mu/sigma^2))
    #          = (A / mu) * tanh(A * mu / sigma^2).
    # At small Delta, mu = K ~ 2 Delta^2 and sigma^2 ~ 2K ~ 4 Delta^2 (the
    # LLR increment's variance over its mean tends to 2), so
    # mu / sigma^2 -> 1/2 and the correction is tanh(A/2) = 0.9 at
    # A = log 19. Hence E[T*] -> (A/K) tanh(A/2), a tenth below Wald's
    # A/K, with an O(Delta) refinement from the discrete-walk overshoot.
    rows = []
    for Delta in Deltas:
        p_c = p_wrong + Delta
        Ts = []
        for trial in range(n_chains):
            r = d1_run_chain_binary(
                p_correct=p_c,
                p_wrong=p_wrong,
                delta_target=delta_target,
                is_correct_chain=True,
                max_T=max_T,
                seed=base_seed + 1009 * trial,
            )
            Ts.append(r["T"])
        Ts_arr = np.array(Ts, dtype=float)
        K = kl_bern(p_c, p_wrong)
        wald_pred = A / max(K, 1e-12)
        # Wald-Bartlett (symmetric SPRT, drift mu, variance sigma^2):
        # use the discrete-LLR variance estimate sigma_step^2 evaluated
        # at the true model. For Bernoulli LLR increment Y_t with values
        # log(p_c/p_w) (prob p_c) and log((1-p_c)/(1-p_w)) (prob 1-p_c),
        # E[Y] = K, Var(Y) = E[Y^2] - K^2.
        l1 = math.log(p_c / p_wrong)
        l0 = math.log((1.0 - p_c) / (1.0 - p_wrong))
        var_step = p_c * l1 ** 2 + (1.0 - p_c) * l0 ** 2 - K ** 2
        ratio_mu_var = K / max(var_step, 1e-12)
        wald_bartlett_pred = (A / max(K, 1e-12)) * math.tanh(A * ratio_mu_var)
        # Brownian first-passage prediction (continuous-time limit, with
        # leading Pinsker mu = 2 Delta^2 and sigma^2 = 4 Delta^2)
        brownian_pred = (A / 2.0) * math.tanh(A / 2.0) / Delta**2
        # Pinsker leading-order
        pinsker_pred = A / (2.0 * Delta**2)
        rows.append({
            "Delta": Delta,
            "K": K,
            "var_step": var_step,
            "wald_pred": wald_pred,
            "wald_bartlett_pred": wald_bartlett_pred,
            "brownian_first_passage_pred": brownian_pred,
            "pinsker_pred": pinsker_pred,
            "T_mean": float(Ts_arr.mean()),
            "T_median": float(np.median(Ts_arr)),
            "T_se": float(Ts_arr.std() / math.sqrt(n_chains)),
            "ratio_T_over_brownian": float(Ts_arr.mean() / brownian_pred),
            "ratio_T_over_wald": float(Ts_arr.mean() / wald_pred),
            "ratio_T_over_wald_bartlett": float(Ts_arr.mean() / wald_bartlett_pred),
            "ratio_T_over_pinsker": float(Ts_arr.mean() / pinsker_pred),
            "n_chains": n_chains,
        })
    return {
        "summary": rows,
        "Deltas": Deltas,
        "n_chains": n_chains,
        "delta_target": delta_target,
        "A": A,
        "comment": (
            "Brownian first-passage prediction is "
            "E[T*] = (A/2) * tanh(A/2) / Delta^2 = A/K * tanh(A/2) at "
            "K = 2 Delta^2 (Wald-Bartlett at the Pinsker limit "
            "mu = sigma^2 / 2). The Wald-Bartlett finite-Delta refinement "
            "uses the discrete-LLR variance-step. At small Delta the "
            "ratio T_emp / brownian_pred approaches 1 with O(Delta) "
            "correction reflecting the discrete-LLR overshoot."
        ),
    }


# ---------------------------------------------------------------------------
# D9: Population-shape sensitivity (sweep Beta family)
#
# Re-runs D5 across (alpha, beta) pairs at fixed (N, T_avg, T_exp), to test
# whether the sqrt(NB * E[Delta^{-2}]) regret scaling holds beyond the
# Beta(2, 8) population. E[Delta^{-2}] is estimated from each population's
# samples, with the gaps clipped below at 0.001. One least-squares line of the
# mean two-phase regret against sqrt(NB * E[Delta^{-2}]) is fitted across the
# populations (slope and intercept 0 when no mean regret is positive).
# ---------------------------------------------------------------------------


def d9_run(
    populations: list[tuple[float, float]] | None = None,
    N: int = 200,
    T_avg: int = 500,
    T_exp: int = 30,
    delta_target: float = 0.95,
    n_pop_seeds: int = 5,
    base_seed: int = 41,
) -> dict:
    if populations is None:
        populations = [(1.5, 8.0), (2.0, 8.0), (3.0, 8.0), (2.0, 5.0), (2.0, 12.0)]
    B = N * T_avg
    rows = []
    per_seed_rows = []
    for alpha_p, beta_p in populations:
        Ts_required_means = []
        regrets_two_phase = []
        regrets_fixed = []
        for s in range(n_pop_seeds):
            Deltas = d9_sample_population(
                N, alpha=alpha_p, beta=beta_p, seed=base_seed + 7919 * s,
            )
            # Empirical E[Delta^{-2}] estimator on this population
            E_inv_Delta2 = float(np.mean(1.0 / np.clip(Deltas, 1e-3, None) ** 2))
            oracle = d5_oracle_static(Deltas, B, delta_target, seed_base=10 * s)
            two_phase = d5_two_phase(
                Deltas, B, delta_target, T_exp_per_problem=T_exp,
                seed_base=30 * s + 1000 * T_exp,
            )
            fixed = d5_fixed_uniform(Deltas, B, delta_target, seed_base=20 * s)
            regret_two = oracle.n_solved - two_phase.n_solved
            regret_fix = oracle.n_solved - fixed.n_solved
            regrets_two_phase.append(regret_two)
            regrets_fixed.append(regret_fix)
            Ts_required_means.append(E_inv_Delta2)
            per_seed_rows.append({
                "alpha_p": alpha_p, "beta_p": beta_p, "seed": s,
                "Delta_mean": float(Deltas.mean()),
                "Delta_min": float(Deltas.min()),
                "E_inv_Delta2": E_inv_Delta2,
                "oracle": oracle.n_solved, "two_phase": two_phase.n_solved,
                "fixed": fixed.n_solved,
                "regret_two_phase": regret_two,
                "regret_fixed": regret_fix,
            })
        regrets_two_phase = np.array(regrets_two_phase, dtype=float)
        E_inv_mean = float(np.mean(Ts_required_means))
        # Theoretical scaling: regret ~ sqrt(NB * E[Delta^{-2}])
        sqrt_predict = math.sqrt(N * B * E_inv_mean)
        rows.append({
            "alpha_p": alpha_p, "beta_p": beta_p,
            "Delta_mean_population_avg": float(np.mean(
                [r["Delta_mean"] for r in per_seed_rows
                 if r["alpha_p"] == alpha_p and r["beta_p"] == beta_p]
            )),
            "E_inv_Delta2_pop_avg": E_inv_mean,
            "sqrt_NBE_inv_Delta2_predict": sqrt_predict,
            "regret_two_phase_mean": float(regrets_two_phase.mean()),
            "regret_two_phase_se": float(
                regrets_two_phase.std() / math.sqrt(n_pop_seeds)
            ),
            "regret_fixed_mean": float(np.mean(regrets_fixed)),
            "n_pop_seeds": n_pop_seeds,
        })
    # Linear-fit regret_two_phase vs sqrt(NB * E[Delta^{-2}])
    sqrts = np.array([r["sqrt_NBE_inv_Delta2_predict"] for r in rows])
    regrets = np.array([r["regret_two_phase_mean"] for r in rows])
    if regrets.max() > 0:
        slope, intercept = np.polyfit(sqrts, regrets, 1)
    else:
        slope, intercept = 0.0, 0.0
    return {
        "summary": rows,
        "per_seed": per_seed_rows,
        "regret_vs_sqrt_NBE_inv_Delta2_slope": float(slope),
        "regret_vs_sqrt_NBE_inv_Delta2_intercept": float(intercept),
        "N": N, "T_avg": T_avg, "T_exp": T_exp, "B": B,
        "delta_target": delta_target,
        "populations": populations,
    }


def d9_sample_population(
    N: int, alpha: float = 2.0, beta: float = 8.0, seed: int = 100,
) -> np.ndarray:
    """The same draw as d5_sample_population: 0.5 X with X ~ Beta(alpha, beta), clipped to [0.02, 0.49]."""
    rng = np.random.default_rng(seed)
    Deltas = 0.5 * rng.beta(alpha, beta, size=N)
    return np.clip(Deltas, 0.02, 0.49)


# ---------------------------------------------------------------------------
# Top level: run the stages, write the JSON, return the payload
# ---------------------------------------------------------------------------


def run_all(
    out_dir: Path | None = None,
    p_grid_d1: list[float] | None = None,
    Ns_d2: list[int] | None = None,
    Ns_d5: list[int] | None = None,
    T_avgs_d5: list[int] | None = None,
    T_exps_d5: list[int] | None = None,
    n_trials_d1: int = 300,
    n_trials_d2: int = 200,
    n_trials_d3: int = 200,
    n_pop_seeds_d5: int = 5,
    delta_target: float = 0.95,
) -> dict:
    """Run the stages D1 to D3 and D5 to D9 and write their payload to `out_dir / "synthetic_stages.json"`.

    `out_dir` defaults to the system's temporary folder. The D5 defaults here are `T_avg` in (50, 200, 1000) and
    `T_exp = 30`. The stored run used the grid of `STORED_T_AVGS_D5` and `STORED_T_EXPS_D5`, which the command line
    passes to `run_stages`.
    """
    if out_dir is None:
        out_dir = DEFAULT_OUT.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    return run_stages(
        STAGES, out_dir / "synthetic_stages.json",
        p_grid_d1=p_grid_d1, Ns_d2=Ns_d2, Ns_d5=Ns_d5, T_avgs_d5=T_avgs_d5, T_exps_d5=T_exps_d5,
        n_trials_d1=n_trials_d1, n_trials_d2=n_trials_d2, n_trials_d3=n_trials_d3,
        n_pop_seeds_d5=n_pop_seeds_d5, delta_target=delta_target,
    )


def run_stages(
    stages: tuple[str, ...] | list[str],
    out_path: Path,
    p_grid_d1: list[float] | None = None,
    Ns_d2: list[int] | None = None,
    Ns_d5: list[int] | None = None,
    T_avgs_d5: list[int] | None = None,
    T_exps_d5: list[int] | None = None,
    n_trials_d1: int = 300,
    n_trials_d2: int = 200,
    n_trials_d3: int = 200,
    n_pop_seeds_d5: int = 5,
    delta_target: float = 0.95,
) -> dict:
    """Run the named stages (any of d1 to d3 and d5 to d9) in the order d1 to d9, write their payload to `out_path`,
    and return the payload.

    The payload has one key per stage run and `total_runtime_s`, the wall-clock time of the run. The other
    defaults are those of `run_all`.
    """
    unknown = sorted(set(stages) - set(STAGES))
    if unknown:
        msg = f"unknown stages {unknown}; the stages are {list(STAGES)}"
        raise ValueError(msg)
    if p_grid_d1 is None:
        p_grid_d1 = [0.55, 0.60, 0.65, 0.70, 0.80, 0.90]
    if Ns_d2 is None:
        Ns_d2 = [3, 5, 10, 30, 100]
    if Ns_d5 is None:
        Ns_d5 = [50, 200, 1000]
    if T_avgs_d5 is None:
        T_avgs_d5 = [50, 200, 1000]
    if T_exps_d5 is None:
        T_exps_d5 = [30]
    payload = {}
    t0 = time.time()
    if "d1" in stages:
        print(f"[D1] Binary Bernoulli PRM sweep, n_trials={n_trials_d1}, |grid|={len(p_grid_d1)} ...")
        payload["d1"] = d1_sweep(
            p_grid=p_grid_d1, n_trials=n_trials_d1, delta_target=delta_target
        )
        print(f"  -> slope log T vs log Delta = {payload['d1']['slope_log_T_vs_log_Delta']:.3f} (theory -2.0)")
        print(f"  -> slope log T vs log K     = {payload['d1']['slope_log_T_vs_log_K']:.3f} (theory -1.0)")
    if "d2" in stages:
        print(f"[D2] Multi-class sweep, Ns={Ns_d2}, n_trials={n_trials_d2} ...")
        payload["d2"] = d2_sweep(
            Ns=Ns_d2, n_trials=n_trials_d2, delta_target=delta_target
        )
        for s in payload["d2"]["summary"]:
            print(
                f"  N={s['N']:3d}  T_mean={s['T_mean']:7.1f}  "
                f"bound={s['bound_log_N_plus_log_delta_inv_over_Kmin']:7.1f}  "
                f"ratio={s['ratio_T_over_bound']:.3f}  acc={s['accuracy']:.3f}"
            )
    if "d3" in stages:
        print(f"[D3] Non-i.i.d. PRM decay sweep, n_trials={n_trials_d3} ...")
        payload["d3"] = d3_sweep(n_trials=n_trials_d3, delta_target=delta_target)
        for s in payload["d3"]["summary"]:
            print(
                f"  alpha={s['alpha']:.4f}  T_mean={s['T_mean']:7.1f}  bar_K={s['bar_K_mean']:.5f}  "
                f"ratio_realized_pred={s['ratio_T_over_realized_pred']:.3f}"
            )
    if "d5" in stages:
        print(
            f"[D5] Online TTC sweep, Ns={Ns_d5}, T_avgs={T_avgs_d5}, T_exps={T_exps_d5}, "
            f"n_pop_seeds={n_pop_seeds_d5} ..."
        )
        payload["d5"] = d5_run(
            Ns=Ns_d5, T_avgs=T_avgs_d5, T_exps=T_exps_d5,
            n_pop_seeds=n_pop_seeds_d5, delta_target=delta_target,
        )
        for s in payload["d5"]["summary"]:
            print(
                f"  N={s['N']:4d}  T_avg={s['T_avg']:4d}  T_exp={s['T_exp']:3d}  B={s['B']}  "
                f"oracle={s['oracle_n_solved_mean']:.1f}  "
                f"two_phase={s['two_phase_n_solved_mean']:.1f}  "
                f"fixed={s['fixed_n_solved_mean']:.1f}  "
                f"regret_two_phase={s['regret_two_phase_mean']:.2f}"
            )
    if "d6" in stages:
        print("[D6] PAC-Bayes calibration uncertainty sweep ...")
        payload["d6"] = d6_run(delta_target=delta_target)
        for s in payload["d6"]["summary"]:
            print(
                f"  n_calib={s['n_calib']:4d}  T_oracle={s['T_star_oracle']:.1f}  "
                f"T_post_mean_med={s['T_post_mean_pred_median']:.1f}  "
                f"T_post_secmom={s['T_post_secmom_pred_mean']:.1f}  "
                f"T_band_med={s['T_band_pred_median']:.1f}  "
                f"coverage={s['T_band_coverage']:.3f}"
            )
    if "d7" in stages:
        print("[D7] Non-stationary population sweep ...")
        payload["d7"] = d7_run(delta_target=delta_target)
        for s in payload["d7"]["summary"]:
            print(
                f"  N={s['N']:4d}  T_avg={s['T_avg']:4d}  B={s['B']}  "
                f"oracle={s['oracle_n_solved_mean']:.1f}  "
                f"aware={s['aware_n_solved_mean']:.1f}  "
                f"blind={s['blind_n_solved_mean']:.1f}  "
                f"regret_aware={s['regret_aware_mean']:.2f}  "
                f"regret_blind={s['regret_blind_mean']:.2f}"
            )
    if "d8" in stages:
        print("[D8] Diffusive-limit verification (Brownian first-passage) ...")
        payload["d8"] = d8_run(delta_target=delta_target)
        for s in payload["d8"]["summary"]:
            print(
                f"  Delta={s['Delta']:.3f}  T_emp={s['T_mean']:8.1f}  "
                f"brownian_pred={s['brownian_first_passage_pred']:8.1f}  "
                f"ratio={s['ratio_T_over_brownian']:.3f}  "
                f"se={s['T_se']:.2f}"
            )
    if "d9" in stages:
        print("[D9] Population-shape sensitivity sweep ...")
        payload["d9"] = d9_run(delta_target=delta_target)
        for s in payload["d9"]["summary"]:
            print(
                f"  Beta(a={s['alpha_p']:.1f}, b={s['beta_p']:.1f})  "
                f"E[Delta^-2]={s['E_inv_Delta2_pop_avg']:.1f}  "
                f"sqrt_NBE={s['sqrt_NBE_inv_Delta2_predict']:.0f}  "
                f"regret_2p={s['regret_two_phase_mean']:.2f}+-{s['regret_two_phase_se']:.2f}"
            )
        print(
            f"  -> linear fit regret vs sqrt(NB*E[Delta^-2]): "
            f"slope={payload['d9']['regret_vs_sqrt_NBE_inv_Delta2_slope']:.4g}"
        )
    payload["total_runtime_s"] = time.time() - t0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        # numpy types -> python natives
        json.dump(_to_jsonable(payload), f, indent=2)
    print(f"[total] {payload['total_runtime_s']:.1f}s. Wrote {out_path}.")
    return payload


def _to_jsonable(x):
    if isinstance(x, dict):
        return {k: _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(e) for e in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    if isinstance(x, (bool, str, int, float, type(None))):
        return x
    return str(x)


# ---------------------------------------------------------------------------
# Plotting. The command line draws these figures only with --figures DIR; the
# notebooks draw the printed figures from the stored values.
# ---------------------------------------------------------------------------


def plot_d1(d1: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = d1["summary"]
    Deltas = np.array([x["Delta"] for x in s])
    Tmeans = np.array([x["T_mean"] for x in s])
    Tses = np.array([x["T_se"] for x in s])
    walds = np.array([x["wald_pred"] for x in s])
    pinskers = np.array([x["pinsker_pred"] for x in s])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.errorbar(Deltas, Tmeans, yerr=Tses, fmt="o-", label="empirical $\\bar{T}$", capsize=3)
    ax.plot(Deltas, walds, "s--", label=r"Wald $A/K(p_c\|p_w)$")
    ax.plot(Deltas, pinskers, "x:", label=r"Pinsker $A/(2\Delta^2)$")
    ax.set_xlabel(r"$\Delta = p_c - 1/2$")
    ax.set_ylabel(r"$T^\star$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax = axes[1]
    ax.scatter(Deltas, Tmeans / walds, marker="o")
    ax.axhline(1.0, color="grey", ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel(r"$\bar T / T_\mathrm{Wald}$")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "binary_chain_length.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_d2(d2: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = d2["summary"]
    Ns = np.array([x["N"] for x in s])
    Tmeans = np.array([x["T_mean"] for x in s])
    Tses = np.array([x["T_se"] for x in s])
    bounds = np.array([x["bound_log_N_plus_log_delta_inv_over_Kmin"] for x in s])
    K_min = d2["K_min"]
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 5))
    ax.errorbar(Ns, Tmeans, yerr=Tses, fmt="o-", label="empirical $\\bar T$", capsize=3)
    ax.plot(Ns, bounds, "s--", label=r"$(\log N + \log\delta^{-1})/K_{\min}$")
    log_N = np.log(Ns)
    # Slope of T_mean vs log N (should be ~ 1/K_min)
    slope, intercept = np.polyfit(log_N, Tmeans, 1)
    ax.plot(Ns, intercept + slope * log_N, "k:", alpha=0.6,
            label=f"linear fit: slope={slope:.2f}, $1/K_\\mathrm{{min}}$={1/K_min:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel(r"Number of classes $N$")
    ax.set_ylabel(r"$T^\star$")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "multi_class_chain_length.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_d3(d3: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = d3["summary"]
    alphas = np.array([x["alpha"] for x in s])
    Tmeans = np.array([x["T_mean"] for x in s])
    Tses = np.array([x["T_se"] for x in s])
    bar_Ks = np.array([x["bar_K_mean"] for x in s])
    realized_preds = np.array([x["T_pred_using_realized_bar_K"] for x in s])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.errorbar(alphas, Tmeans, yerr=Tses, fmt="o-", label=r"empirical $\bar T$", capsize=3)
    ax.plot(alphas, realized_preds, "s--", label=r"$\log\delta^{-1}/\bar K_T$ (realized)")
    ax.set_xlabel(r"PRM decay rate $\alpha$ ($p_c(t) = p_c(0) - \alpha t$)")
    ax.set_ylabel(r"$T^\star$")
    ax.legend(fontsize=9)
    ax.grid(True, ls=":", alpha=0.5)
    ax = axes[1]
    ax.scatter(bar_Ks, Tmeans, marker="o")
    K_grid = np.linspace(bar_Ks.min(), bar_Ks.max(), 50)
    A = math.log(0.95 / 0.05)
    ax.plot(K_grid, A / K_grid, "k--", label=r"$T = \log\delta^{-1}/\bar K$")
    ax.set_xlabel(r"realized $\bar K_T$")
    ax.set_ylabel(r"$T^\star$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "noniid_prm_depth_decay.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_d5(d5: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = d5["summary"]
    # Use only the smallest T_exp for the main plot; if multiple, plot all.
    T_exps = sorted(set(x["T_exp"] for x in s))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # Solved-fraction-vs-budget for the smallest T_exp value (representative)
    representative_T_exp = T_exps[0]
    s_rep = [x for x in s if x["T_exp"] == representative_T_exp]
    ax = axes[0]
    Ns = sorted(set(x["N"] for x in s_rep))
    for N in Ns:
        rows = [x for x in s_rep if x["N"] == N]
        rows.sort(key=lambda x: x["B"])
        Bs = [x["B"] for x in rows]
        oracle = [x["oracle_n_solved_mean"] / x["N"] for x in rows]
        fixed = [x["fixed_n_solved_mean"] / x["N"] for x in rows]
        two = [x["two_phase_n_solved_mean"] / x["N"] for x in rows]
        ax.plot(Bs, oracle, "o-", label=f"oracle (N={N})")
        ax.plot(Bs, two, "s--", label=f"two-phase (N={N})")
        ax.plot(Bs, fixed, "x:", label=f"fixed (N={N})")
    ax.set_xscale("log")
    ax.set_xlabel(r"Budget $B$")
    ax.set_ylabel("Fraction solved")
    ax.set_title(rf"Solved fraction vs budget ($T_\mathrm{{exp}}={representative_T_exp}$)")
    ax.legend(fontsize=8, loc="best", ncol=2)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    # Regret vs sqrt(NB), color by T_exp
    ax = axes[1]
    colors = ["C0", "C1", "C2", "C3"]
    for ci, T_exp in enumerate(T_exps):
        s_te = [x for x in s if x["T_exp"] == T_exp]
        sqrt_NB = np.array([math.sqrt(x["N"] * x["B"]) for x in s_te])
        regret = np.array([x["regret_two_phase_mean"] for x in s_te])
        regret_se = np.array([x["regret_two_phase_se"] for x in s_te])
        ax.errorbar(sqrt_NB, regret, yerr=regret_se, fmt="o", capsize=3,
                    color=colors[ci % len(colors)],
                    label=rf"$T_\mathrm{{exp}}={T_exp}$")
    # Pool all points for one global linear fit
    sqrt_NB_all = np.array([math.sqrt(x["N"] * x["B"]) for x in s])
    regret_all = np.array([x["regret_two_phase_mean"] for x in s])
    if regret_all.max() > 0:
        slope_reg, intercept_reg = np.polyfit(sqrt_NB_all, regret_all, 1)
        x_grid = np.linspace(sqrt_NB_all.min(), sqrt_NB_all.max(), 50)
        ax.plot(x_grid, intercept_reg + slope_reg * x_grid, "k--", alpha=0.5,
                label=f"pooled fit: slope={slope_reg:.3g}")
    ax.set_xlabel(r"$\sqrt{NB}$")
    ax.set_ylabel("Regret to oracle")
    ax.set_title(r"Regret vs $\sqrt{NB}$ (theory: $\widetilde O(\sqrt{NB})$)")
    ax.legend(fontsize=9)
    ax.grid(True, ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "online_ttc_budget_allocation.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_d6(d6: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = d6["summary"]
    n_calibs = np.array([x["n_calib"] for x in s])
    T_oracle = s[0]["T_star_oracle"]
    T_band_med = np.array([x["T_band_pred_median"] for x in s])
    T_band_p90 = np.array([x["T_band_pred_p90"] for x in s])
    T_post_med = np.array([x["T_post_secmom_pred_median"] for x in s])
    T_emp_med = np.array([x["T_emp_median"] for x in s])
    coverage = np.array([x["T_band_coverage"] for x in s])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.semilogx(n_calibs, T_post_med, "o-", label="$T^\\star$ posterior-median")
    ax.semilogx(n_calibs, T_band_med, "s--", label="$T_\\mathrm{band}$ median (PAC-Bayes)")
    ax.semilogx(n_calibs, T_band_p90, "^:", label="$T_\\mathrm{band}$ 90th percentile")
    ax.semilogx(n_calibs, T_emp_med, "x-", label="empirical $T$ (median)")
    ax.axhline(T_oracle, color="grey", ls=":", label=f"$T^\\star$ oracle = {T_oracle:.1f}")
    ax.set_xlabel("Calibration set size $n$")
    ax.set_ylabel("Predicted $T^\\star$")
    ax.set_title(r"PAC-Bayes chain length vs calibration set size")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax = axes[1]
    ax.semilogx(n_calibs, coverage, "o-", label=r"$P(T_\mathrm{emp} \leq T_\mathrm{band})$")
    ax.axhline(0.95, color="grey", ls="--", label="target coverage 0.95")
    ax.set_xlabel("Calibration set size $n$")
    ax.set_ylabel("Coverage")
    ax.set_ylim(0.5, 1.02)
    ax.set_title("PAC-Bayes band coverage")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "pac_bayes_calibration.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_d7(d7: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = d7["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    regimes = sorted(set(x["regime"] for x in s))
    for ax, regime in zip(axes, regimes):
        s_r = [x for x in s if x["regime"] == regime]
        Ns = sorted(set(x["N"] for x in s_r))
        x_labels: list[str] = []
        oracle_vals = []
        aware_vals = []
        blind_vals = []
        regret_aware_vals = []
        regret_blind_vals = []
        for N in Ns:
            for T_avg in sorted(set(x["T_avg"] for x in s_r)):
                row = next((x for x in s_r if x["N"] == N and x["T_avg"] == T_avg), None)
                if row is None:
                    continue
                x_labels.append(f"$N$={N}\n$T_a$={T_avg}")
                oracle_vals.append(row["oracle_n_solved_mean"])
                aware_vals.append(row["aware_n_solved_mean"])
                blind_vals.append(row["blind_n_solved_mean"])
                regret_aware_vals.append(row["regret_aware_mean"])
                regret_blind_vals.append(row["regret_blind_mean"])
        idx = np.arange(len(x_labels))
        w = 0.27
        ax.bar(idx - w, regret_blind_vals, width=w, label="drift-blind regret", color="C3")
        ax.bar(idx, regret_aware_vals, width=w, label="drift-aware regret", color="C0")
        ax.bar(idx + w, np.zeros_like(idx), width=w)  # spacer
        ax.set_xticks(idx)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_ylabel("Regret to oracle (problems unsolved)")
        title = (
            f"{regime}: $\\Delta$-shift "
            + ("(easier)" if regime == "benign" else "(harder)")
        )
        ax.set_title(title)
        ax.axhline(0, color="black", lw=0.5)
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", ls=":", alpha=0.5)
    fig.suptitle(
        "Drift-aware vs drift-blind two-phase under non-stationary populations",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "nonstationary_populations.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_d8(d8: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = d8["summary"]
    Deltas = np.array([x["Delta"] for x in s])
    Tmeans = np.array([x["T_mean"] for x in s])
    Tses = np.array([x["T_se"] for x in s])
    brownian = np.array([x["brownian_first_passage_pred"] for x in s])
    wald_bartlett = np.array([x["wald_bartlett_pred"] for x in s])
    walds = np.array([x["wald_pred"] for x in s])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.errorbar(Deltas, Tmeans, yerr=Tses, fmt="o-", capsize=3,
                label=r"empirical $\bar T$")
    ax.plot(Deltas, walds, "^:", label=r"Wald $A/K$", alpha=0.6)
    ax.plot(Deltas, wald_bartlett, "s--",
            label=r"Wald-Bartlett $\frac{A}{K}\tanh\!\frac{AK}{\sigma^2}$")
    ax.plot(Deltas, brownian, "x:",
            label=r"Brownian limit $\frac{A}{2\Delta^2}\tanh\frac{A}{2}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel(r"$T^\star$")
    ax.set_title(r"Chain length vs $\Delta$ on log-log axes")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax = axes[1]
    ratios_brown = Tmeans / brownian
    ratios_wb = Tmeans / wald_bartlett
    ratios_wald = Tmeans / walds
    ax.errorbar(Deltas, ratios_brown, yerr=Tses / brownian, fmt="o-",
                capsize=3, label=r"$\bar T / T_\mathrm{Brown}$")
    ax.errorbar(Deltas, ratios_wb, yerr=Tses / wald_bartlett, fmt="s--",
                capsize=3, label=r"$\bar T / T_\mathrm{WB}$")
    ax.errorbar(Deltas, ratios_wald, yerr=Tses / walds, fmt="^:",
                capsize=3, label=r"$\bar T / T_\mathrm{Wald}$", alpha=0.7)
    ax.axhline(1.0, color="grey", ls=":")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel("ratio")
    ax.set_title(r"Ratio of $\bar T$ to predictions")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.suptitle("Chain length and the Brownian first-passage limit",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "diffusive_limit_verification.png", dpi=130,
                bbox_inches="tight")
    plt.close(fig)


def plot_d9(d9: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = d9["summary"]
    sqrts = np.array([x["sqrt_NBE_inv_Delta2_predict"] for x in s])
    regrets = np.array([x["regret_two_phase_mean"] for x in s])
    regrets_se = np.array([x["regret_two_phase_se"] for x in s])
    labels = [f"Beta({x['alpha_p']:.1f}, {x['beta_p']:.1f})" for x in s]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    for i, lbl in enumerate(labels):
        ax.errorbar(sqrts[i], regrets[i], yerr=regrets_se[i],
                    fmt="o", capsize=4, markersize=8, label=lbl)
    slope = d9["regret_vs_sqrt_NBE_inv_Delta2_slope"]
    intercept = d9["regret_vs_sqrt_NBE_inv_Delta2_intercept"]
    if sqrts.max() > 0:
        x_grid = np.linspace(sqrts.min(), sqrts.max(), 50)
        ax.plot(x_grid, intercept + slope * x_grid, "k--", alpha=0.5,
                label=f"linear fit: slope={slope:.3g}")
    ax.set_xlabel(r"$\sqrt{NB \cdot \mathbb{E}_{\mathcal{P}}[\Delta_i^{-2}]}$")
    ax.set_ylabel("Two-phase regret to oracle")
    ax.set_title(
        rf"Regret vs $\sqrt{{NB\,\mathbb{{E}}[\Delta^{{-2}}]}}$ "
        rf"(N={d9['N']}, $T_\mathrm{{avg}}$={d9['T_avg']})"
    )
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, ls=":", alpha=0.5)
    ax = axes[1]
    Delta_means = np.array([x["Delta_mean_population_avg"] for x in s])
    ax.scatter(Delta_means, regrets, s=50)
    for i, lbl in enumerate(labels):
        ax.annotate(lbl, (Delta_means[i], regrets[i]), fontsize=8,
                    textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel(r"$\mathbb{E}_{\mathcal{P}}[\Delta_i]$")
    ax.set_ylabel("Two-phase regret")
    ax.set_title("Regret vs population mean gap")
    ax.grid(True, ls=":", alpha=0.5)
    fig.suptitle("Population-shape sensitivity of the regret bound", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "population_shape_sensitivity.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_all(payload: dict, out_dir: Path | None = None) -> None:
    """Draw the figures of D1, D2, D3 and D5, and of D6 to D9 when the payload has them, into `out_dir`.

    `out_dir` defaults to a folder in the system's temporary folder.
    """
    if out_dir is None:
        out_dir = Path(tempfile.gettempdir()) / "synthetic_stages_figures"
    out_dir.mkdir(exist_ok=True)
    plot_d1(payload["d1"], out_dir)
    plot_d2(payload["d2"], out_dir)
    plot_d3(payload["d3"], out_dir)
    plot_d5(payload["d5"], out_dir)
    plotted = ["d1", "d2", "d3", "d5"]
    if "d6" in payload:
        plot_d6(payload["d6"], out_dir)
        plotted.append("d6")
    if "d7" in payload:
        plot_d7(payload["d7"], out_dir)
        plotted.append("d7")
    if "d8" in payload:
        plot_d8(payload["d8"], out_dir)
        plotted.append("d8")
    if "d9" in payload:
        plot_d9(payload["d9"], out_dir)
        plotted.append("d9")
    print(f"[plots] wrote the figures of {', '.join(plotted)} to {out_dir}/")


# ---------------------------------------------------------------------------
# D10: Adversarial reward model in a Wasserstein ball
#
# Tests the paper's adversarial bound: under a Wasserstein-1 perturbation of
# radius epsilon of the nominal binary reward model, with Lipschitz constant
# L, the worst-case chain length scales as A_delta / (K_nom - 2 L * epsilon).
# The translation along the LLR direction is the extreme point of the ball:
# the correct chain's reward probability moves down by epsilon, and the
# chains run the test with the nominal p_correct and p_wrong (the observer
# does not know the perturbed value). Only correct chains are simulated, so
# the wrong-chain probability p_wrong + epsilon (p_obs_w) is not used.
#
# Reference: p_correct = 0.65, p_wrong = 0.50  ->  K_nom ~= 0.0457,
# L ~= 1/(p_correct (1-p_correct)) ~= 4.40, critical radius K_nom/(2L)
# ~= 0.0052. Sweep epsilon in {0, 0.001, ..., 0.005}.
# ---------------------------------------------------------------------------


def d10_run_chain_adversarial(
    p_correct_nom: float,
    p_wrong_nom: float,
    p_obs: float,
    delta_target: float,
    max_T: int,
    seed: int,
) -> dict:
    """Run one binary-PRM SPRT chain where the observer uses nominal
    (p_correct_nom, p_wrong_nom) for LLR / threshold updates but
    observations are drawn from Bern(p_obs)."""
    rng = np.random.default_rng(seed)
    log_post = np.log(np.array([0.5, 0.5]))
    log_thresh_correct = math.log(delta_target)
    log_thresh_wrong = math.log(1.0 - delta_target)

    T = max_T
    decision = "timeout"
    llr_sum = 0.0
    for t in range(1, max_T + 1):
        y = int(rng.random() < p_obs)
        # log-likelihood under each hypothesis at the nominal parameters
        p_y_given_correct = p_correct_nom if y == 1 else 1.0 - p_correct_nom
        p_y_given_wrong = p_wrong_nom if y == 1 else 1.0 - p_wrong_nom
        ll_corr = math.log(max(p_y_given_correct, 1e-12))
        ll_wrong = math.log(max(p_y_given_wrong, 1e-12))
        llr_sum += ll_corr - ll_wrong
        log_post[0] += ll_corr
        log_post[1] += ll_wrong
        m = log_post.max()
        log_post -= m
        Z = math.log(math.exp(log_post[0]) + math.exp(log_post[1]))
        log_post -= Z

        if log_post[0] >= log_thresh_correct:
            T = t
            decision = "correct"
            break
        if log_post[0] <= log_thresh_wrong:
            T = t
            decision = "wrong"
            break
    return {"T": T, "decision": decision, "llr_sum": llr_sum}


def d10_run(
    eps_grid: list[float] | None = None,
    p_correct_nom: float = 0.65,
    p_wrong_nom: float = 0.50,
    delta_target: float = 0.95,
    n_chains: int = 500,
    max_T: int = 50_000,
    n_boot: int = 1000,
    base_seed: int = 4242,
) -> dict:
    """Sweep epsilon over the Wasserstein-1 ball; compare empirical
    chain length to the bound T_bound(eps) = A_delta / (K_nom - 2 L eps)."""
    if eps_grid is None:
        eps_grid = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005]
    A = math.log(delta_target / (1.0 - delta_target))
    K_nom = kl_bern(p_correct_nom, p_wrong_nom)
    # Lipschitz constant of the binary LLR map y -> log(p_c/p_w) on Bern in TV:
    # the paper's expression L = 1/(p_c(1-p_c)) for the binary Bernoulli case.
    L_lip = 1.0 / (p_correct_nom * (1.0 - p_correct_nom))
    crit_radius = K_nom / (2.0 * L_lip)

    per_eps = []
    for eps_idx, eps in enumerate(eps_grid):
        # The extreme point: p_c moves down by eps. Moving p_w up by eps does not enter below.
        p_obs_c = p_correct_nom - eps
        # Realized per-step LLR drift under the adversarial truth:
        # K^r = E_{Y~p_obs_c}[log(p_nom_c/p_nom_w) over the LLR]
        K_real = (
            p_obs_c * math.log(p_correct_nom / p_wrong_nom)
            + (1.0 - p_obs_c) * math.log((1.0 - p_correct_nom) / (1.0 - p_wrong_nom))
        )
        K_predicted = K_nom - 2.0 * L_lip * eps
        T_bound = A / max(K_predicted, 1e-9)
        T_bound_realised = A / max(K_real, 1e-9)

        Ts = np.empty(n_chains, dtype=float)
        decisions = []
        for trial in range(n_chains):
            r = d10_run_chain_adversarial(
                p_correct_nom=p_correct_nom,
                p_wrong_nom=p_wrong_nom,
                p_obs=p_obs_c,
                delta_target=delta_target,
                max_T=max_T,
                seed=base_seed + 7919 * eps_idx + trial,
            )
            Ts[trial] = r["T"]
            decisions.append(r["decision"])
        T_mean = float(Ts.mean())
        T_median = float(np.median(Ts))
        T_se = float(Ts.std(ddof=1) / math.sqrt(n_chains))
        # Percentile bootstrap of the mean (n_boot resamples): the 2.5th and
        # 97.5th percentiles. No bias or acceleration correction (not BCa).
        rng_boot = np.random.default_rng(base_seed + 9001 + eps_idx)
        boot_means = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng_boot.integers(0, n_chains, size=n_chains)
            boot_means[b] = Ts[idx].mean()
        T_lo = float(np.percentile(boot_means, 2.5))
        T_hi = float(np.percentile(boot_means, 97.5))
        n_correct = sum(1 for d in decisions if d == "correct")
        n_wrong = sum(1 for d in decisions if d == "wrong")
        n_timeout = sum(1 for d in decisions if d == "timeout")
        per_eps.append({
            "eps": eps,
            "eps_over_crit": eps / crit_radius if crit_radius > 0 else 0.0,
            "K_predicted": K_predicted,
            "K_realised": K_real,
            "T_bound_first_order": T_bound,
            "T_bound_realised_K": T_bound_realised,
            "T_mean": T_mean,
            "T_median": T_median,
            "T_se": T_se,
            "T_ci_lo": T_lo,
            "T_ci_hi": T_hi,
            "ratio_Tmean_over_bound": T_mean / T_bound if T_bound > 0 else float("nan"),
            "ratio_Tmean_over_bound_realised": T_mean / T_bound_realised if T_bound_realised > 0 else float("nan"),
            "n_correct": n_correct,
            "n_wrong": n_wrong,
            "n_timeout": n_timeout,
            "err_rate": n_wrong / max(n_chains, 1),
        })

    # Fit slope of (1/T_mean) vs eps; the bound predicts slope = -2L/A
    eps_arr = np.array([e["eps"] for e in per_eps])
    inv_T = np.array([1.0 / e["T_mean"] for e in per_eps])
    slope_inv, intercept_inv = np.polyfit(eps_arr, inv_T, 1)
    predicted_slope_inv = -2.0 * L_lip / A
    return {
        "params": {
            "p_correct_nom": p_correct_nom,
            "p_wrong_nom": p_wrong_nom,
            "K_nom": K_nom,
            "L_lipschitz": L_lip,
            "critical_radius": crit_radius,
            "delta_target": delta_target,
            "A_delta": A,
            "n_chains": n_chains,
            "max_T": max_T,
        },
        "per_eps": per_eps,
        "fit": {
            "slope_inv_T_vs_eps": float(slope_inv),
            "intercept_inv_T_vs_eps": float(intercept_inv),
            "predicted_slope_inv_T_vs_eps": predicted_slope_inv,
            "slope_rel_err": float((slope_inv - predicted_slope_inv) / predicted_slope_inv),
        },
    }


def plot_d10(d10: dict, out_dir: Path) -> None:
    """D10: the mean chain length and its inverse against eps, with the first-order bound."""
    import matplotlib.pyplot as plt
    per_eps = d10["per_eps"]
    eps = np.array([e["eps"] for e in per_eps])
    T_mean = np.array([e["T_mean"] for e in per_eps])
    T_ci_lo = np.array([e["T_ci_lo"] for e in per_eps])
    T_ci_hi = np.array([e["T_ci_hi"] for e in per_eps])
    T_bound = np.array([e["T_bound_first_order"] for e in per_eps])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.errorbar(eps, T_mean, yerr=[T_mean - T_ci_lo, T_ci_hi - T_mean],
                fmt="o-", color="#0072B2", label=r"empirical $\bar T(\varepsilon)$",
                capsize=3)
    ax.plot(eps, T_bound, "s--", color="#D55E00",
            label=r"bound $A_\delta/(K^\circ - 2L\varepsilon)$")
    ax.set_xlabel(r"Wasserstein radius $\varepsilon$")
    ax.set_ylabel("expected chain length")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Chain length vs adversarial budget")

    ax = axes[1]
    inv_T = 1.0 / T_mean
    inv_T_bound = 1.0 / T_bound
    ax.plot(eps, inv_T, "o-", color="#0072B2", label=r"empirical $1/\bar T$")
    ax.plot(eps, inv_T_bound, "s--", color="#D55E00",
            label=r"bound $(K^\circ - 2L\varepsilon)/A_\delta$")
    fit = d10["fit"]
    ax.plot(eps, fit["intercept_inv_T_vs_eps"] + fit["slope_inv_T_vs_eps"] * eps,
            ":", color="#009E73",
            label=f"linear fit (slope {fit['slope_inv_T_vs_eps']:.2f}, "
                  f"predicted {fit['predicted_slope_inv_T_vs_eps']:.2f})")
    ax.set_xlabel(r"Wasserstein radius $\varepsilon$")
    ax.set_ylabel(r"$1/\bar T$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Inverse chain length is linear in $\\varepsilon$")
    fig.tight_layout()
    fig.savefig(out_dir / "adversarial_wasserstein_ball.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "adversarial_wasserstein_ball.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic process-reward stages D1 to D3 and D5 to D9")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"where to write the output JSON (default: {DEFAULT_OUT}; the stored file is "
                             f"{STORED_OUT})")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STORED_STAGES), metavar="STAGE",
                        help="stages to run, d1 to d3 and d5 to d9 (default: d1, d2, d3 and d5, the stages of the "
                             "stored file)")
    parser.add_argument("--d5-t-avgs", nargs="+", type=int, default=list(STORED_T_AVGS_D5), metavar="N",
                        help="D5 budgets per problem, T_avg (default: the stored run's 200 500 1000)")
    parser.add_argument("--d5-t-exps", nargs="+", type=int, default=list(STORED_T_EXPS_D5), metavar="N",
                        help="D5 exploration steps per problem, T_exp (default: the stored run's 10 30 100)")
    parser.add_argument("--figures", type=Path, default=None, metavar="DIR",
                        help="draw the figures of the stages run into DIR (default: no figures)")
    args = parser.parse_args()

    payload = run_stages(args.stages, args.out.resolve(), T_avgs_d5=args.d5_t_avgs, T_exps_d5=args.d5_t_exps)
    if args.figures is not None:
        plotters = {"d1": plot_d1, "d2": plot_d2, "d3": plot_d3, "d5": plot_d5,
                    "d6": plot_d6, "d7": plot_d7, "d8": plot_d8, "d9": plot_d9}
        drawn = [stage for stage in plotters if stage in payload]
        args.figures.mkdir(parents=True, exist_ok=True)
        for stage in drawn:
            plotters[stage](payload[stage], args.figures)
        print(f"[plots] wrote the figures of {', '.join(drawn) or 'no stage'} to {args.figures}/")


if __name__ == "__main__":
    main()
