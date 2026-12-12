"""The two-scorer chains: per-chain sequential-test statistics and the paired per-problem analysis.

Each chain was generated once and scored by two reward models of one family (Skywork 1.5B and 7B). For a chain
the increment is xi_t = log(p_t / (1 - p_t)); the two-sided sequential probability ratio test stops at the first t
with |S_t| >= A(delta) and is censored at the chain's length otherwise. ``analyse`` pairs the two scorers' stopping
times and evidence rates per problem; its ``per_problem`` rows are what the paired-transport figure plots.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from chain_labels import relabel


DELTA: float = 0.05

A_DELTA: float = math.log((1.0 - DELTA) / DELTA)

def _per_step_kl_from_probs(step_probs: np.ndarray) -> float:
    """Empirical per-step KL gap K-hat for a chain.

    K-hat is the mean over steps of the Bernoulli KL between the PRM's
    per-step correctness probability ``p_t`` and the indifference point
    1/2, the sufficient statistic of the binary reward-model theorem; it is the x-axis quantity of
    the slope-(-1) identity.
    """
    p = np.clip(step_probs, 1e-4, 1.0 - 1e-4)
    # KL(Bern(p) || Bern(1/2)) = p log(2p) + (1-p) log(2(1-p)).
    kl = p * np.log(2.0 * p) + (1.0 - p) * np.log(2.0 * (1.0 - p))
    return float(np.mean(kl))

N_BOOT_INCELL = 2000

EPS_K = 1e-6

PRM_TAGS: tuple[str, str] = ("prm_a", "prm_b")

def _acf1(xi: np.ndarray) -> float:
    if xi.size < 3 or np.std(xi) == 0:
        return float("nan")
    a, b = xi[:-1] - xi.mean(), xi[1:] - xi.mean()
    d = float(np.sum((xi - xi.mean()) ** 2))
    return float(np.sum(a * b) / d) if d > 0 else float("nan")

def chain_stats(p_t: np.ndarray, a_delta: float = A_DELTA) -> dict[str, Any]:
    """SPRT stopping time and the two evidence-rate conventions for one chain.

    The increment is xi_t = log(p_t/(1-p_t)); the two-sided SPRT stops at the
    first t with |S_t| >= a_delta and is censored at the chain's length
    otherwise.  `verdict` is the sign of S at the stop (+1 = the PRM calls
    the chain correct)."""
    p = np.clip(np.asarray(p_t, dtype=float), 1e-4, 1.0 - 1e-4)
    n = int(p.size)
    if n == 0:
        return {"T": 0, "S_T": 0.0, "censored": True, "K_stop": 0.0,
                "K_full": 0.0, "k_mean": 0.0, "verdict": 0, "n_steps": 0,
                "xi2_mean": 0.0, "xiabs_mean": 0.0, "T_pred": 0.0,
                "xi_acf1": float("nan"), "xi_half1": 0.0, "xi_half2": 0.0}
    xi = np.log(p / (1.0 - p))
    S = np.cumsum(xi)
    hit = np.nonzero(np.abs(S) >= a_delta)[0]
    if hit.size:
        T = int(hit[0]) + 1
        censored = False
    else:
        T = n
        censored = True
    S_T = float(S[T - 1])
    k_full = float(abs(np.mean(xi)))
    xiabs = float(np.mean(np.abs(xi)))
    o_chain = float(np.mean(xi ** 2) / (2.0 * xiabs)) if xiabs > 0 else 0.0
    return {
        "T": T,
        "S_T": S_T,
        "censored": censored,
        "K_stop": abs(S_T) / T,
        "K_full": k_full,
        "k_mean": float(_per_step_kl_from_probs(p)),
        "verdict": int(np.sign(S_T)) if S_T != 0 else 0,
        "n_steps": n,
        # Renewal/overshoot inputs: E[xi^2] and E|xi| over the whole chain.
        "xi2_mean": float(np.mean(xi ** 2)),
        "xiabs_mean": float(np.mean(np.abs(xi))),
        # Chain-level renewal prediction of the stopping time, censored at
        # the chain's length: the identity T ~ (A + o)/K holds PER CHAIN, so
        # a problem's mean T is the mean of these, not (A + o)/mean(K).
        "T_pred": float(min((a_delta + o_chain) / max(k_full, EPS_K), n)),
        # Mechanism descriptors: is the evidence stream stationary within
        # the chain?  Lag-1 autocorrelation of xi_t, and the signed mean of
        # the first and second halves (sign reversal / late sharpening).
        "xi_acf1": _acf1(xi),
        "xi_half1": float(np.mean(xi[: max(1, n // 2)])),
        "xi_half2": float(np.mean(xi[max(1, n // 2):])) if n >= 2 else float(np.mean(xi)),
    }

def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Slope, intercept of y on x (NaN, NaN if degenerate)."""
    if x.size < 3 or np.allclose(x, x[0]):
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)

def _slope_through_origin(x: np.ndarray, y: np.ndarray) -> float:
    d = float(np.dot(x, x))
    return float(np.dot(x, y) / d) if d > 0 else float("nan")

def _boot_ci(stat: Any, n: int, rng: np.random.Generator,
             n_boot: int = N_BOOT_INCELL) -> tuple[float, float]:
    """Percentile bootstrap over problems (BCa is done post hoc, locally)."""
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        v = stat(idx)
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 50:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def _pooled_fit(logK: np.ndarray, logT: np.ndarray, is_b: np.ndarray) -> tuple[float, float, float]:
    """log T = c + beta * log K + gamma * 1[PRM B]; returns (beta, gamma, c)."""
    X = np.column_stack([np.ones_like(logK), logK, is_b.astype(float)])
    coef, *_ = np.linalg.lstsq(X, logT, rcond=None)
    return float(coef[1]), float(coef[2]), float(coef[0])

def analyse(chains: list[dict[str, Any]], seed: int = 0) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rng = np.random.default_rng(1000 + seed)
    # Per-chain stats for each tag; chains scored under BOTH tags only.
    paired = [c for c in chains if all(t in c for t in PRM_TAGS)]
    for c in paired:
        for t in PRM_TAGS:
            c[t].update(chain_stats(np.asarray(c[t]["p_t"])))

    by_prob: dict[int, list[dict[str, Any]]] = {}
    for c in paired:
        by_prob.setdefault(int(c["problem_idx"]), []).append(c)

    per_problem: list[dict[str, Any]] = []
    for qi, cs in sorted(by_prob.items()):
        even = [c for c in cs if c["chain_idx"] % 2 == 0]
        odd = [c for c in cs if c["chain_idx"] % 2 == 1]
        row: dict[str, Any] = {
            "problem_idx": qi, "n_chains": len(cs),
            "pass_rate": float(np.mean([c["final_correct"] for c in cs])),
            "usable_disjoint": bool(len(even) >= 2 and len(odd) >= 2),
        }
        for t in PRM_TAGS:
            row[f"T_all_{t}"] = float(np.mean([c[t]["T"] for c in cs]))
            row[f"K_stop_all_{t}"] = float(np.mean([c[t]["K_stop"] for c in cs]))
            row[f"censored_{t}"] = float(np.mean([c[t]["censored"] for c in cs]))
            row[f"T_odd_{t}"] = float(np.mean([c[t]["T"] for c in odd])) if odd else float("nan")
            row[f"K_full_even_{t}"] = float(np.mean([c[t]["K_full"] for c in even])) if even else float("nan")
            if even:
                xi2 = float(np.mean([c[t]["xi2_mean"] for c in even]))
                xia = float(np.mean([c[t]["xiabs_mean"] for c in even]))
                row[f"o_even_{t}"] = xi2 / (2.0 * xia) if xia > 0 else float("nan")
                row[f"log_Tpred_even_{t}"] = math.log((A_DELTA + row[f"o_even_{t}"]) / max(row[f"K_full_even_{t}"], EPS_K))
            else:
                row[f"o_even_{t}"] = row[f"log_Tpred_even_{t}"] = float("nan")
            h1 = [c for c in even if c["chain_idx"] % 4 == 0]
            h2 = [c for c in even if c["chain_idx"] % 4 == 2]
            row[f"K_full_h1_{t}"] = float(np.mean([c[t]["K_full"] for c in h1])) if h1 else float("nan")
            row[f"K_full_h2_{t}"] = float(np.mean([c[t]["K_full"] for c in h2])) if h2 else float("nan")
            row[f"Tpred_even_{t}"] = float(np.mean([c[t]["T_pred"] for c in even])) if even else float("nan")
            row[f"Tpred_h1_{t}"] = float(np.mean([c[t]["T_pred"] for c in h1])) if h1 else float("nan")
            row[f"Tpred_h2_{t}"] = float(np.mean([c[t]["T_pred"] for c in h2])) if h2 else float("nan")
        row["log_T_ratio_all"] = math.log(row["T_all_prm_b"] / row["T_all_prm_a"])
        row["log_K_ratio_same"] = math.log(max(row["K_stop_all_prm_a"], EPS_K) / max(row["K_stop_all_prm_b"], EPS_K))
        if row["usable_disjoint"]:
            row["log_T_ratio_odd"] = math.log(row["T_odd_prm_b"] / row["T_odd_prm_a"])
            row["log_K_ratio_even"] = math.log(max(row["K_full_even_prm_a"], EPS_K) / max(row["K_full_even_prm_b"], EPS_K))
            # Overshoot-adjusted target: the renewal identity predicts
            # log(T_B/T_A) = log((A+o_B)/(A+o_A)) - log(K_B/K_A).
            row["log_T_ratio_odd_adj"] = row["log_T_ratio_odd"] - math.log(
                (A_DELTA + row["o_even_prm_b"]) / (A_DELTA + row["o_even_prm_a"]))
            for h in ("h1", "h2"):
                ka, kb = row[f"K_full_{h}_prm_a"], row[f"K_full_{h}_prm_b"]
                row[f"log_K_ratio_{h}"] = (math.log(max(ka, EPS_K) / max(kb, EPS_K))
                                           if np.isfinite(ka) and np.isfinite(kb) else float("nan"))
                ta, tb = row[f"Tpred_{h}_prm_a"], row[f"Tpred_{h}_prm_b"]
                row[f"log_Tpred_ratio_{h}"] = (math.log(tb / ta)
                                               if np.isfinite(ta) and np.isfinite(tb) and ta > 0 and tb > 0 else float("nan"))
            # Chain-level renewal transport: predicted log(T_B/T_A) from the
            # even chains' per-chain predictions; identity predicts slope 1.
            row["log_Tpred_ratio_even"] = math.log(row["Tpred_even_prm_b"] / row["Tpred_even_prm_a"])
        per_problem.append(row)

    meas: dict[str, Any] = {
        "delta": DELTA, "a_delta": A_DELTA,
        "n_chains_paired": len(paired), "n_problems_paired": len(per_problem),
    }
    for t in PRM_TAGS:
        Ts = np.array([c[t]["T"] for c in paired], dtype=float)
        cens = np.array([c[t]["censored"] for c in paired], dtype=bool)
        verd = np.array([c[t]["verdict"] for c in paired])
        corr = np.array([1 if c["final_correct"] else -1 for c in paired])
        unc = ~cens
        meas[f"{t}_mean_T"] = float(Ts.mean()) if Ts.size else float("nan")
        meas[f"{t}_median_T"] = float(np.median(Ts)) if Ts.size else float("nan")
        meas[f"{t}_censored_frac"] = float(cens.mean()) if cens.size else float("nan")
        meas[f"{t}_mean_K_stop"] = float(np.mean([c[t]["K_stop"] for c in paired])) if paired else float("nan")
        meas[f"{t}_mean_K_full"] = float(np.mean([c[t]["K_full"] for c in paired])) if paired else float("nan")
        meas[f"{t}_mean_k_mean_kl"] = float(np.mean([c[t]["k_mean"] for c in paired])) if paired else float("nan")
        meas[f"{t}_verdict_accuracy_uncensored"] = (
            float(np.mean(verd[unc] == corr[unc])) if unc.any() else float("nan"))
        meas[f"{t}_mean_n_steps"] = float(np.mean([c[t]["n_steps"] for c in paired])) if paired else float("nan")
        acf = np.array([c[t]["xi_acf1"] for c in paired], dtype=float)
        meas[f"{t}_mean_xi_acf1"] = float(np.nanmean(acf)) if np.isfinite(acf).any() else float("nan")
        h1 = np.array([c[t]["xi_half1"] for c in paired])
        h2 = np.array([c[t]["xi_half2"] for c in paired])
        meas[f"{t}_sign_reversal_frac"] = float(np.mean(np.sign(h1) != np.sign(h2))) if h1.size else float("nan")
        meas[f"{t}_late_over_early_abs"] = float(np.mean(np.abs(h2)) / np.mean(np.abs(h1))) if h1.size and np.mean(np.abs(h1)) > 0 else float("nan")
        meas[f"{t}_mean_abs_xi"] = float(np.mean([c[t]["xiabs_mean"] for c in paired])) if paired else float("nan")
    both_unc = np.array([not c["prm_a"]["censored"] and not c["prm_b"]["censored"] for c in paired], dtype=bool)
    disagree = np.array([c["prm_a"]["verdict"] != c["prm_b"]["verdict"] for c in paired], dtype=bool)
    meas["verdict_disagreement_frac_both_uncensored"] = (
        float(disagree[both_unc].mean()) if both_unc.any() else float("nan"))
    meas["mean_pass_rate"] = float(np.mean([r["pass_rate"] for r in per_problem])) if per_problem else float("nan")

    # Paired transport, same chains (near-tautological) and disjoint chains.
    x_same = np.array([r["log_K_ratio_same"] for r in per_problem])
    y_same = np.array([r["log_T_ratio_all"] for r in per_problem])
    s, b = _ols(x_same, y_same)
    meas["paired_slope_same"] = s
    meas["paired_intercept_same"] = b
    meas["paired_slope_same_ci95"] = list(_boot_ci(lambda i: _ols(x_same[i], y_same[i])[0], x_same.size, rng)) if x_same.size else [float("nan")] * 2

    usable = [r for r in per_problem if r["usable_disjoint"]]
    x_dis = np.array([r["log_K_ratio_even"] for r in usable])
    y_dis = np.array([r["log_T_ratio_odd"] for r in usable])
    s, b = _ols(x_dis, y_dis)
    meas["n_problems_disjoint"] = len(usable)
    meas["paired_slope_disjoint"] = s
    meas["paired_intercept_disjoint"] = b
    meas["paired_slope_disjoint_origin"] = _slope_through_origin(x_dis, y_dis) if x_dis.size else float("nan")
    meas["paired_slope_disjoint_ci95"] = list(_boot_ci(lambda i: _ols(x_dis[i], y_dis[i])[0], x_dis.size, rng)) if x_dis.size else [float("nan")] * 2
    meas["paired_intercept_disjoint_ci95"] = list(_boot_ci(lambda i: _ols(x_dis[i], y_dis[i])[1], x_dis.size, rng)) if x_dis.size else [float("nan")] * 2
    nz = (x_dis != 0) & (y_dis != 0)
    meas["order_agreement_disjoint"] = float(np.mean(np.sign(x_dis[nz]) == np.sign(y_dis[nz]))) if nz.any() else float("nan")
    meas["order_agreement_n"] = int(nz.sum())
    meas["mean_T_ratio_b_over_a"] = float(np.mean([r["T_all_prm_b"] / r["T_all_prm_a"] for r in per_problem])) if per_problem else float("nan")
    meas["mean_K_ratio_b_over_a_full_even"] = (
        float(np.mean([r["K_full_even_prm_b"] / max(r["K_full_even_prm_a"], EPS_K) for r in usable])) if usable else float("nan"))

    # Overshoot-adjusted transport (the renewal identity, per problem).
    y_adj = np.array([r["log_T_ratio_odd_adj"] for r in usable])
    s_adj, b_adj = _ols(x_dis, y_adj)
    meas["paired_slope_disjoint_adj"] = s_adj
    meas["paired_intercept_disjoint_adj"] = b_adj
    meas["paired_slope_disjoint_adj_ci95"] = list(_boot_ci(lambda i: _ols(x_dis[i], y_adj[i])[0], x_dis.size, rng)) if x_dis.size else [float("nan")] * 2

    # Attenuation: the regressor is an ESTIMATE of log(K_A/K_B) from finitely
    # many chains, so the OLS slope is shrunk by its reliability.  Split-half
    # reliability of the even-chain regressor (Spearman-Brown) gives the
    # disattenuated slope -- the paper's attenuation identity applied to its
    # own instrument.  Reported only beside the raw slope.
    xh1 = np.array([r.get("log_K_ratio_h1", float("nan")) for r in usable])
    xh2 = np.array([r.get("log_K_ratio_h2", float("nan")) for r in usable])
    ok = np.isfinite(xh1) & np.isfinite(xh2)
    if ok.sum() >= 5 and np.std(xh1[ok]) > 0 and np.std(xh2[ok]) > 0:
        r_half = float(np.corrcoef(xh1[ok], xh2[ok])[0, 1])
        rel = 2.0 * r_half / (1.0 + r_half) if r_half > -1 else float("nan")
    else:
        r_half, rel = float("nan"), float("nan")
    meas["regressor_split_half_corr"] = r_half
    meas["regressor_reliability_even"] = rel
    meas["paired_slope_disjoint_disattenuated"] = s / rel if np.isfinite(rel) and rel > 0 else float("nan")
    meas["paired_slope_disjoint_adj_disattenuated"] = s_adj / rel if np.isfinite(rel) and rel > 0 else float("nan")

    # Sufficiency on the renewal prediction: log Tbar_odd on log((A+o)/K)_even
    # pooled over (problem, PRM) with a PRM indicator; predicted slope 1,
    # indicator 0.
    logP = np.array([r[f"log_Tpred_even_{t}"] for r in usable for t in PRM_TAGS])
    logTo = np.array([math.log(r[f"T_odd_{t}"]) for r in usable for t in PRM_TAGS])
    isb = np.array([t == "prm_b" for _ in usable for t in PRM_TAGS])
    if logP.size >= 6 and np.all(np.isfinite(logP)):
        bp, gp, cp = _pooled_fit(logP, logTo, isb)
        meas["pooled_renewal_slope"] = bp
        meas["pooled_renewal_prm_indicator"] = gp
        meas["pooled_renewal_intercept"] = cp
        nu2 = len(usable)

        def _pool_stat2(i: np.ndarray, which: int) -> float:
            sel = np.concatenate([[2 * j, 2 * j + 1] for j in i])
            return _pooled_fit(logP[sel], logTo[sel], isb[sel])[which]

        meas["pooled_renewal_slope_ci95"] = list(_boot_ci(lambda i: _pool_stat2(i, 0), nu2, rng))
        meas["pooled_renewal_prm_indicator_ci95"] = list(_boot_ci(lambda i: _pool_stat2(i, 1), nu2, rng))
    else:
        for k in ("pooled_renewal_slope", "pooled_renewal_prm_indicator", "pooled_renewal_intercept"):
            meas[k] = float("nan")
        meas["pooled_renewal_slope_ci95"] = meas["pooled_renewal_prm_indicator_ci95"] = [float("nan")] * 2

    # PRIMARY: chain-level renewal transport on disjoint chains.  x is the
    # log-ratio of the even chains' mean per-chain predicted T (censoring-
    # aware), y the odd chains' observed log-ratio; slope 1, intercept 0.
    x_ren = np.array([r["log_Tpred_ratio_even"] for r in usable])
    s_ren, b_ren = _ols(x_ren, y_dis)
    meas["paired_slope_renewal"] = s_ren
    meas["paired_intercept_renewal"] = b_ren
    meas["paired_slope_renewal_ci95"] = list(_boot_ci(lambda i: _ols(x_ren[i], y_dis[i])[0], x_ren.size, rng)) if x_ren.size else [float("nan")] * 2
    meas["paired_intercept_renewal_ci95"] = list(_boot_ci(lambda i: _ols(x_ren[i], y_dis[i])[1], x_ren.size, rng)) if x_ren.size else [float("nan")] * 2
    nz2 = (x_ren != 0) & (y_dis != 0)
    meas["order_agreement_renewal"] = float(np.mean(np.sign(x_ren[nz2]) == np.sign(y_dis[nz2]))) if nz2.any() else float("nan")
    rh1 = np.array([r.get("log_Tpred_ratio_h1", float("nan")) for r in usable])
    rh2 = np.array([r.get("log_Tpred_ratio_h2", float("nan")) for r in usable])
    okr = np.isfinite(rh1) & np.isfinite(rh2)
    if okr.sum() >= 5 and np.std(rh1[okr]) > 0 and np.std(rh2[okr]) > 0:
        rr = float(np.corrcoef(rh1[okr], rh2[okr])[0, 1])
        rel_ren = 2.0 * rr / (1.0 + rr) if rr > -1 else float("nan")
    else:
        rel_ren = float("nan")
    meas["renewal_regressor_reliability_even"] = rel_ren
    meas["paired_slope_renewal_disattenuated"] = s_ren / rel_ren if np.isfinite(rel_ren) and rel_ren > 0 else float("nan")
    logPc = np.array([math.log(max(r[f"Tpred_even_{t}"], 1e-9)) for r in usable for t in PRM_TAGS])
    logToc = np.array([math.log(r[f"T_odd_{t}"]) for r in usable for t in PRM_TAGS])
    isbc = np.array([t == "prm_b" for _ in usable for t in PRM_TAGS])
    if logPc.size >= 6:
        bpc, gpc, cpc = _pooled_fit(logPc, logToc, isbc)
        meas["pooled_chainrenewal_slope"] = bpc
        meas["pooled_chainrenewal_prm_indicator"] = gpc
        meas["pooled_chainrenewal_intercept"] = cpc
        nu3 = len(usable)

        def _pool_stat3(i: np.ndarray, which: int) -> float:
            sel = np.concatenate([[2 * j, 2 * j + 1] for j in i])
            return _pooled_fit(logPc[sel], logToc[sel], isbc[sel])[which]

        meas["pooled_chainrenewal_slope_ci95"] = list(_boot_ci(lambda i: _pool_stat3(i, 0), nu3, rng))
        meas["pooled_chainrenewal_prm_indicator_ci95"] = list(_boot_ci(lambda i: _pool_stat3(i, 1), nu3, rng))
    else:
        for k in ("pooled_chainrenewal_slope", "pooled_chainrenewal_prm_indicator", "pooled_chainrenewal_intercept"):
            meas[k] = float("nan")
        meas["pooled_chainrenewal_slope_ci95"] = meas["pooled_chainrenewal_prm_indicator_ci95"] = [float("nan")] * 2
    # Level check of the chain-level prediction per scorer.
    for t in PRM_TAGS:
        obs = [r[f"T_odd_{t}"] for r in usable]
        prd = [r[f"Tpred_even_{t}"] for r in usable]
        meas[f"{t}_level_ratio_obs_over_chainrenewal"] = float(np.mean(obs) / np.mean(prd)) if prd and np.mean(prd) > 0 else float("nan")

    # Sufficiency: pooled (problem, PRM) regression with a PRM indicator.
    logK = np.array([math.log(max(r[f"K_full_even_{t}"], EPS_K)) for r in usable for t in PRM_TAGS])
    logT = np.array([math.log(r[f"T_odd_{t}"]) for r in usable for t in PRM_TAGS])
    is_b = np.array([t == "prm_b" for _ in usable for t in PRM_TAGS])
    if logK.size >= 6:
        beta, gamma, c0 = _pooled_fit(logK, logT, is_b)
        meas["pooled_K_slope"] = beta
        meas["pooled_prm_indicator"] = gamma
        meas["pooled_intercept"] = c0
        nu = len(usable)

        def _pool_stat(i: np.ndarray, which: int) -> float:
            sel = np.concatenate([[2 * j, 2 * j + 1] for j in i])
            out = _pooled_fit(logK[sel], logT[sel], is_b[sel])
            return out[which]

        meas["pooled_K_slope_ci95"] = list(_boot_ci(lambda i: _pool_stat(i, 0), nu, rng))
        meas["pooled_prm_indicator_ci95"] = list(_boot_ci(lambda i: _pool_stat(i, 1), nu, rng))
    else:
        for k in ("pooled_K_slope", "pooled_prm_indicator", "pooled_intercept"):
            meas[k] = float("nan")
        meas["pooled_K_slope_ci95"] = meas["pooled_prm_indicator_ci95"] = [float("nan")] * 2

    # Level check (renewal prediction with the overshoot correction) per PRM:
    # Tbar_odd vs (A + E[xi^2]/(2 E[xi]))/K_full_even, averaged over problems.
    for t in PRM_TAGS:
        xi_all = np.concatenate([np.log(np.clip(np.asarray(c[t]["p_t"]), 1e-4, 1 - 1e-4) /
                                        (1 - np.clip(np.asarray(c[t]["p_t"]), 1e-4, 1 - 1e-4)))
                                 for c in paired if c["chain_idx"] % 2 == 0]) if paired else np.array([])
        if xi_all.size and np.mean(np.abs(xi_all)) > 0:
            overshoot = float(np.mean(xi_all ** 2) / (2.0 * np.mean(np.abs(xi_all))))
        else:
            overshoot = float("nan")
        meas[f"{t}_overshoot_est"] = overshoot
        preds = [(A_DELTA + overshoot) / max(r[f"K_full_even_{t}"], EPS_K) for r in usable]
        obs = [r[f"T_odd_{t}"] for r in usable]
        meas[f"{t}_level_ratio_obs_over_renewal"] = float(np.mean(obs) / np.mean(preds)) if preds and np.mean(preds) > 0 else float("nan")

    meas["per_problem"] = per_problem
    trajectory = [{
        "problem_idx": c["problem_idx"], "chain_idx": c["chain_idx"], "n_steps": c["n_steps"],
        "final_correct": c["final_correct"], "gold": c["gold"], "pred": c["pred"],
        "completion": c["completion"],
        **{t: {k: c[t][k] for k in ("p_t", "T", "S_T", "censored", "K_stop", "K_full", "k_mean", "verdict",
                                    "T_pred", "xi_acf1", "xi_half1", "xi_half2")}
           for t in PRM_TAGS},
    } for c in paired]
    return meas, trajectory

def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in gzip.open(path, "rt").read().splitlines() if line.strip()]
    return [r for r in rows if r.get("config", {}).get("smoke") is False or r.get("measurements", {}).get("substrate") == "real"]

def chains_from_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Re-key problems so the seeds pool without (problem_idx) collisions."""
    chains: list[dict[str, Any]] = []
    for si, r in enumerate(rows):
        seed = int(r["config"]["seed"])
        for t in r["trajectory"]:
            c = {"problem_idx": 100000 * (si + 1) + int(t["problem_idx"]), "chain_idx": int(t["chain_idx"]),
                 "n_steps": int(t["n_steps"]), "final_correct": relabel(t), "seed": seed,
                 "gold": t.get("gold"), "pred": t.get("pred"), "completion": t.get("completion", "")}
            for tag in PRM_TAGS:
                c[tag] = {"p_t": list(t[tag]["p_t"])}
            chains.append(c)
    return chains


