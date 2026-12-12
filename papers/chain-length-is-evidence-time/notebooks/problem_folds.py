"""The evidence reading of the four-scorer chains with folds of problems, and the estimators that read it.

`evidence_reading` fits the three-parameter recalibration on the chains of one fold and applies it to the chains of
the other. Its loader sets a chain's fold to its seed. `problem_folds` assigns the folds by problem. The two seeds drew
their 200 problems from the 1,319 GSM8K test problems independently, and 29 test rows were drawn by both. Fold 0
contains the rows drawn by seed 0 only, fold 1 the rows drawn by seed 1 only, and a row drawn by both seeds goes, with
every chain of both seeds, to fold 0 when its row index is even and to fold 1 when it is odd. Every chain of a problem
is then in one fold, and the map applied to a chain was fitted on the chains of other problems only.

The rest of the module computes the summaries that the paper's notebooks read from `../results/reanalysis/`, with
the estimators that wrote them, on any assignment of folds. With the seed folds they reproduce the stored summaries;
with the folds of problems they give the summaries the paper reads. The reading, the stop and the bootstrap come
from `evidence_reading` unchanged. The estimators are:

- `stop_table`: the stop at one error level, with its mean step, censored share, verdict accuracy over all chains and
  over the chains it stops (decided-chain rate and both bounds), and, with a bootstrap, intervals over problems and
  the share of the decided chains that stop at the wrong boundary;
- the stop-rule frontier: raw-score rules (last step, running minimum, running product, fixed length), the stop's own
  sweep over 41 error levels and a fixed length on the walk's posterior, with matched-accuracy step gaps;
- the paired-scorer estimators: per-chain increments of the walk, the prefix-rate transport test with its
  exact-identity yardstick on simulated worlds, the Kendall concordance of four scorers, and evidence profiles by
  depth;
- `denominators`: the stop's crossings and censoring split by the chain's label, for comparisons whose denominator
  matches each guarantee.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri
from scipy.stats import norm

import evidence_reading as er

SCORERS = er.SCORERS
DELTAS = er.DELTAS
TAUS = (2, 3, 4, 5, 8, 10 ** 6)
OLD_CLIP = 1e-4  # the clip of the raw-score rules
A05 = math.log(0.95 / 0.05)
EPS_K = 1e-6
SPRT_DELTAS = np.geomspace(0.001, 0.45, 40)
FIXED_LENGTHS = list(range(1, 25))


# ------------------------------------------------------------------------------------------------ #
# Folds                                                                                            #
# ------------------------------------------------------------------------------------------------ #

def problem_folds(chains: list[dict]) -> np.ndarray:
    """One fold per chain, by problem: rows of one seed only keep that seed's fold, and a row drawn by both seeds goes
    to the fold of its index's parity, with all of its chains."""
    rows = {s: {c["gsm_row"] for c in chains if c["seed"] == s} for s in (0, 1)}
    both = rows[0] & rows[1]
    return np.array([int(c["gsm_row"]) % 2 if c["gsm_row"] in both else int(c["seed"]) for c in chains], dtype=int)


def with_folds(chains: list[dict], folds: np.ndarray) -> list[dict]:
    """Shallow copies of the chains with their fold replaced."""
    return [{**c, "fold": int(f)} for c, f in zip(chains, folds, strict=True)]


def fold_summary(chains: list[dict], folds: np.ndarray) -> dict:
    """Counts of problems and chains per fold, and the rows drawn by both seeds."""
    rows = {s: {c["gsm_row"] for c in chains if c["seed"] == s} for s in (0, 1)}
    both = sorted(rows[0] & rows[1])
    out = {"rows_drawn_by_both_seeds": both, "folds": {}}
    for f in (0, 1):
        sel = folds == f
        frows = {c["gsm_row"] for c, k in zip(chains, sel, strict=True) if k}
        out["folds"][str(f)] = {
            "problems": len(frows),
            "chains": int(sel.sum()),
            "rows_drawn_by_both_seeds": sum(r in frows for r in both),
            "chains_of_seed_0": int(sum(c["seed"] == 0 for c, k in zip(chains, sel, strict=True) if k)),
            "chains_of_seed_1": int(sum(c["seed"] == 1 for c, k in zip(chains, sel, strict=True) if k)),
        }
    by_row: dict[int, set[int]] = {}
    for c, f in zip(chains, folds, strict=True):
        by_row.setdefault(int(c["gsm_row"]), set()).add(int(f))
    out["problems_split_across_folds"] = sum(len(v) > 1 for v in by_row.values())
    return out


# ------------------------------------------------------------------------------------------------ #
# Labels, rates and a general problem-level BCa                                                    #
# ------------------------------------------------------------------------------------------------ #

def base_rate(y: np.ndarray) -> dict:
    """Decided rate with the bounds that count an undecided label as wrong (lower) or right (upper)."""
    dec = ~np.isnan(y)
    n, nd = len(y), int(dec.sum())
    k = float(np.nansum(y))
    return {"decided": k / nd if nd else float("nan"), "lower": k / n, "upper": (k + (n - nd)) / n,
            "n": n, "n_decided": nd, "n_true": int(k)}


def agree_counts(v: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    """Agreement of a 0/1 verdict v with labels y over `mask`: decided-only rate and both bounds."""
    dec = ~np.isnan(y)
    yy = np.where(dec, y, -1.0)
    good = mask & dec & (v == yy)
    nm, nmd = int(mask.sum()), int((mask & dec).sum())
    g = int(good.sum())
    und = nm - nmd
    return {"decided": g / nmd if nmd else float("nan"), "lower": g / nm if nm else float("nan"),
            "upper": (g + und) / nm if nm else float("nan"), "n": nm, "n_decided": nmd, "n_undecided": und}


def cluster_sums(cb: er.ClusterBoot, x: np.ndarray) -> np.ndarray:
    """Per-cluster sums of each column of x (rows aligned with the bootstrap's cluster array)."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return cb.sums(x)[:, None]
    return np.column_stack([cb.sums(x[:, j]) for j in range(x.shape[1])])


def cluster_bca(cb: er.ClusterBoot, stats: np.ndarray, f, present: np.ndarray | None = None,
                alpha_one: float = 0.05) -> dict:
    """BCa for a smooth statistic f of cluster-summed sufficient statistics, on the bootstrap's common draws; with
    f = x/m it is `ClusterBoot.ratio`."""
    stats = np.asarray(stats, dtype=float)
    tot = stats.sum(axis=0)
    est = float(f(tot[None, :])[0])
    out = {"est": est, "lower": float("nan"), "upper": float("nan"), "ci95": [float("nan"), float("nan")],
           "flag": "", "B": int(cb.W.shape[0])}
    if not math.isfinite(est):
        out["flag"] = "nonfinite_estimate"
        return out
    # Column by column, the same matrix-vector products as ClusterBoot.ratio.
    boot = np.column_stack([cb.W @ stats[:, j] for j in range(stats.shape[1])])
    th = f(boot)
    th = th[np.isfinite(th)]
    if th.size < 10:
        out["flag"] = "few_finite_replicates"
        return out
    if float(np.ptp(th)) == 0.0:
        out.update(lower=est, upper=est, ci95=[est, est], flag="degenerate")
        return out
    if present is None:
        present = np.any(stats != 0, axis=1)
    jk = f(tot[None, :] - stats[present])
    jk = jk[np.isfinite(jk)]
    d = jk.mean() - jk
    denom = (d ** 2).sum()
    a = (d ** 3).sum() / (6.0 * denom ** 1.5) if denom > 0 else 0.0
    frac = 0.5 * (np.mean(th < est) + np.mean(th <= est))
    z0 = ndtri(np.clip(frac, 1.0 / (len(th) + 1), 1 - 1.0 / (len(th) + 1)))

    def q(al: float) -> float:
        z = ndtri(al)
        adj = norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
        return float(np.quantile(th, adj))

    out.update(lower=q(alpha_one), upper=q(1 - alpha_one), ci95=[q(0.025), q(0.975)], accel=float(a), z0=float(z0),
               n_finite=int(th.size))
    return out


def f_ratio(t: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return t[:, 0] / t[:, 1]


def ols_stats(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-unit sufficient statistics of a simple regression: [1, x, y, x^2, x y, y^2]."""
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def f_ols_slope(t: np.ndarray) -> np.ndarray:
    n, sx, sy, sxx, sxy = t[:, 0], t[:, 1], t[:, 2], t[:, 3], t[:, 4]
    with np.errstate(divide="ignore", invalid="ignore"):
        return (sxy - sx * sy / n) / (sxx - sx * sx / n)


def ls_stats(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-unit sufficient statistics of a multiple regression: the upper triangle of x x^T and x y."""
    p = X.shape[1]
    iu = np.triu_indices(p)
    xx = (X[:, :, None] * X[:, None, :])[:, iu[0], iu[1]]
    return np.column_stack([xx, X * y[:, None]])


def f_ls_coef(p: int, j: int):
    iu = np.triu_indices(p)
    m = len(iu[0])

    def f(t: np.ndarray) -> np.ndarray:
        n = t.shape[0]
        A = np.zeros((n, p, p))
        A[:, iu[0], iu[1]] = t[:, :m]
        A[:, iu[1], iu[0]] = t[:, :m]
        b = t[:, m:m + p]
        out = np.full(n, np.nan)
        ok = np.abs(np.linalg.det(A)) > 1e-12
        if ok.any():
            out[ok] = np.linalg.solve(A[ok], b[ok][:, :, None])[:, j, 0]
        return out

    return f


def rate_with_bounds(cb: er.ClusterBoot, v: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    """Agreement rate over `mask` with a BCa interval on decided chains and both bounds."""
    dec = ~np.isnan(y)
    yy = np.where(dec, y, -1.0)
    good = (mask & dec & (v == yy)).astype(float)
    r = cb.ratio(good, (mask & dec).astype(float))
    c = agree_counts(v, y, mask)
    return {"est": r["est"], "ci95": r["ci95"], "lower_one_sided": r["lower"], "upper_one_sided": r["upper"],
            "bound_lower": c["lower"], "bound_upper": c["upper"], "n": c["n"], "n_decided": c["n_decided"],
            "n_undecided": c["n_undecided"]}


def mean_with_ci(cb: er.ClusterBoot, x: np.ndarray, mask: np.ndarray | None = None) -> dict:
    m = np.ones(len(x), dtype=bool) if mask is None else mask
    r = cb.ratio(np.where(m, x, 0.0), m.astype(float))
    return {"est": r["est"], "ci95": r["ci95"], "n": int(m.sum())}


# ------------------------------------------------------------------------------------------------ #
# Stop rules: raw-score rules, the stop's sweep and a fixed length on the posterior                #
# ------------------------------------------------------------------------------------------------ #

def grids() -> dict[str, list[float]]:
    """The threshold grids of the stop-rule comparison."""
    return {"sprt": sorted({math.log((1 - d) / d) for d in SPRT_DELTAS} | {A05}),
            "last": sorted(set(np.geomspace(1e-4, 0.49, 60).tolist())),
            "min": sorted(set(np.geomspace(1e-4, 0.49, 60).tolist())),
            "prod": sorted(set(np.geomspace(1e-6, 0.9, 60).tolist())),
            "fixed": FIXED_LENGTHS}


def r2lr_deltas() -> list[float]:
    """The stop's sweep: delta = 1 / (1 + e^A) for each A of the cumulative grid."""
    return [1.0 / (1.0 + math.exp(a)) for a in grids()["sprt"]]


def _first_ge(arr_nondecr: np.ndarray, thr: np.ndarray) -> np.ndarray:
    return np.searchsorted(arr_nondecr, thr, side="left")


def raw_tables(paths: list[np.ndarray], rule: str, thrs: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """(T[thr, chain], verdict[thr, chain]) for one raw-score rule (verdict 1 = 'correct'), scores clipped at 1e-4."""
    thr = np.asarray(thrs, dtype=float)
    T = np.empty((len(thrs), len(paths)))
    V = np.empty((len(thrs), len(paths)))
    for j, p0 in enumerate(paths):
        p = np.clip(np.asarray(p0, dtype=float), OLD_CLIP, 1 - OLD_CLIP)
        n = p.size
        if rule == "sprt":
            Sx = np.cumsum(np.log(p / (1 - p)))
            M = np.maximum.accumulate(np.abs(Sx))
            k = _first_ge(M, thr)
            stop = k < n
            t = np.where(stop, k + 1, n)
            v = np.where(stop, Sx[np.minimum(k, n - 1)] > 0, Sx[-1] > 0)
        elif rule == "last":
            m = np.minimum(p, 1 - p)
            R = np.minimum.accumulate(m)
            k = np.searchsorted(-R, -thr, side="left")
            stop = k < n
            idx = np.minimum(k, n - 1)
            t = np.where(stop, k + 1, n)
            v = np.where(stop, p[idx] > 0.5, p[-1] > 0.5)
        elif rule == "min":
            R = np.minimum.accumulate(p)
            k = np.searchsorted(-R, -thr, side="left")
            stop = k < n
            t = np.where(stop, k + 1, n)
            v = np.where(stop, False, True)
        elif rule == "prod":
            cp = np.cumprod(p)
            R = np.minimum.accumulate(cp)
            k = np.searchsorted(-R, -thr, side="left")
            stop = k < n
            t = np.where(stop, k + 1, n)
            v = np.where(stop, False, True)
        elif rule == "fixed":
            tt = np.minimum(n, np.maximum(1, np.round(thr).astype(int)))
            t = tt
            v = p[tt - 1] > 0.5
        else:
            msg = f"unknown rule {rule}"
            raise ValueError(msg)
        T[:, j] = t
        V[:, j] = v
    return T, V


def r2lr_tables(cs: er.ChainSet, L: np.ndarray, deltas: list[float]) -> tuple[np.ndarray, np.ndarray]:
    T = np.empty((len(deltas), cs.n_chains))
    V = np.empty((len(deltas), cs.n_chains))
    for i, d in enumerate(deltas):
        st = er.stop(cs, L, d)
        T[i] = np.where(st["stopped"], st["T"], cs.n)
        V[i] = st["verdict"]
    return T, V


def posterior_fixed_tables(cs: er.ChainSet, L: np.ndarray, ms: list[int]) -> tuple[np.ndarray, np.ndarray]:
    T = np.empty((len(ms), cs.n_chains))
    V = np.empty((len(ms), cs.n_chains))
    for i, m in enumerate(ms):
        t = np.minimum(cs.n, m)
        T[i] = t
        V[i] = (L[cs.offsets + t - 1] >= 0).astype(float)
    return T, V


def correct_table(V: np.ndarray, y: np.ndarray) -> np.ndarray:
    """1 where the verdict matches a decided label; nan on undecided chains."""
    out = (V == y[None, :]).astype(float)
    out[:, np.isnan(y)] = np.nan
    return out


def curve(T: np.ndarray, Cc: np.ndarray, thrs: list[float]) -> list[dict]:
    """Mean stopping step and accuracy per threshold over the decided chains."""
    sel = ~np.isnan(Cc[0])
    return [{"thr": float(th), "mean_T": float(T[i, sel].mean()), "accuracy": float(Cc[i, sel].mean())}
            for i, th in enumerate(thrs)]


def steps_at_accuracy(cv: list[dict], target: float) -> float:
    ok = [p["mean_T"] for p in cv if p["accuracy"] >= target]
    return float(min(ok)) if ok else float("nan")


def accuracy_at_steps(cv: list[dict], steps: float) -> float:
    ok = [p["accuracy"] for p in cv if p["mean_T"] <= steps + 1e-9]
    return float(max(ok)) if ok else float("nan")


def gap_cluster_bca(cb: er.ClusterBoot, Tref: np.ndarray, Cref: np.ndarray, Tr: np.ndarray, Cr: np.ndarray,
                    dec: np.ndarray) -> dict:
    """Matched-accuracy step gap (rule minus reference) over decided chains, with a problem-level BCa interval."""
    d = dec.astype(float)
    k = Tr.shape[0]
    cols = [d, np.where(dec, Tref, 0.0), np.where(dec, Cref, 0.0)]
    for i in range(k):
        cols.append(np.where(dec, Tr[i], 0.0))
    for i in range(k):
        cols.append(np.where(dec, np.nan_to_num(Cr[i]), 0.0))
    st = cluster_sums(cb, np.column_stack(cols))

    def f(t: np.ndarray) -> np.ndarray:
        n = t[:, 0]
        tref = t[:, 1] / n
        target = t[:, 2] / n
        mt = t[:, 3:3 + k] / n[:, None]
        acc = t[:, 3 + k:3 + 2 * k] / n[:, None]
        ok = acc >= target[:, None] - 1e-12
        cand = np.where(ok, mt, np.inf)
        best = cand.min(axis=1)
        return np.where(np.isfinite(best), best - tref, np.nan)

    return cluster_bca(cb, st, f)


# ------------------------------------------------------------------------------------------------ #
# The stop at one error level                                                                      #
# ------------------------------------------------------------------------------------------------ #

def stop_table(cs: er.ChainSet, L: np.ndarray, y: np.ndarray, delta: float, cb: er.ClusterBoot | None = None) -> dict:
    """Mean stop (censored chains at their length), accuracy over all chains and among stopped chains, censored share,
    and with a bootstrap the intervals and the share of the decided chains that stop at the wrong boundary."""
    st = er.stop(cs, L, delta)
    Tc = np.where(st["stopped"], st["T"], cs.n).astype(float)
    dec = ~np.isnan(y)
    v = st["verdict"].astype(float)
    allm = np.ones(cs.n_chains, dtype=bool)
    out = {"delta": delta, "A": er.boundary(delta), "mean_T": float(Tc.mean()), "median_T": float(np.median(Tc)),
           "mean_T_decided": float(Tc[dec].mean()), "censored": float((~st["stopped"]).mean()),
           "n_stopped": int(st["stopped"].sum()), "n": int(cs.n_chains),
           "acc_all": agree_counts(v, y, allm), "acc_stopped": agree_counts(v, y, st["stopped"]),
           "fires_within": float((st["stopped"] & (Tc < cs.n)).mean())}
    if cb is not None:
        out["acc_all_ci"] = rate_with_bounds(cb, v, y, allm)
        out["acc_stopped_ci"] = rate_with_bounds(cb, v, y, st["stopped"])
        out["mean_T_ci"] = mean_with_ci(cb, Tc)
        yy = np.where(dec, y, 0.0)
        stopped_dec = st["stopped"] & dec
        wrong = (st["verdict"] != yy) & dec
        err = cb.ratio((stopped_dec & wrong).astype(float), stopped_dec.astype(float))
        out["error_at_stop"] = {"est": err["est"], "upper_one_sided": err["upper"], "ci95": err["ci95"],
                                "bound": er.bound_of(delta), "status": er.status(err, er.bound_of(delta))}
    return out


def r2_raw_path(cs: er.ChainSet) -> np.ndarray:
    """The walk on raw scores: logit pi_t = sum_{s<=t} logit p_s."""
    return cs.seg_cumsum(er.safe_logit(cs.p))


# ------------------------------------------------------------------------------------------------ #
# The recalibrated walk of each scorer                                                             #
# ------------------------------------------------------------------------------------------------ #

def walks(chains: list[dict]) -> dict:
    """Per scorer: the chain set (folds and clusters from the chains), the held-out walk and its two fits."""
    y = er.label_array(chains, "y_v3")
    out = {}
    for s in SCORERS:
        cs = er.chainset(chains, s)
        L, fits = er.r2lr_held_out(cs, y)
        out[s] = {"cs": cs, "L": L, "fits": fits}
    return out


# ------------------------------------------------------------------------------------------------ #
# The recalibrated stop on the four scorers                                                        #
# ------------------------------------------------------------------------------------------------ #

def calibrated_stop(chains: list[dict], r2: dict, B: int) -> dict:
    """Per scorer: the two fits, the stop on the recalibrated walk and on raw scores at each error level, and the mean
    magnitude of the walk's increments and of the raw step log-odds."""
    y3 = er.label_array(chains, "y_v3")
    new = {}
    for s in SCORERS:
        cs, L, fits = r2[s]["cs"], r2[s]["L"], r2[s]["fits"]
        cb = er.ClusterBoot(cs.cluster, B=B)
        blk = {"fits": {k: {"b0": v["intercept"], "b1": v["coef"][0], "b2": v["coef"][1], "n_rows": v["n_rows"]}
                        for k, v in fits.items()}}
        raw_L = r2_raw_path(cs)
        for delta in DELTAS:
            blk[f"r2lr_{delta}"] = stop_table(cs, L, y3, delta, cb)
            blk[f"raw_r2_{delta}"] = stop_table(cs, raw_L, y3, delta, cb)
        prev = np.empty_like(L)
        prev[1:] = L[:-1]
        b0 = np.where(cs.fold == 0, fits["fit_fold1"]["intercept"], fits["fit_fold0"]["intercept"])
        prev[cs.offsets] = b0
        blk["mean_abs_increment"] = float(np.mean(np.abs(L - prev)))
        blk["mean_abs_raw_logodds"] = float(np.mean(np.abs(er.safe_logit(cs.p))))
        new[s] = blk
    return {"new": new}


def stop_rules(chains: list[dict], r2: dict, B: int) -> dict:
    """Per scorer: the swept curves of every rule, and at each error level the stop's operating point against them."""
    g = grids()
    y3 = er.label_array(chains, "y_v3")
    new = {}
    for s in SCORERS:
        paths = [c["p"][s] for c in chains]
        tabs = {rule: raw_tables(paths, rule, g[rule]) for rule in ("last", "min", "prod", "fixed")}
        cs, L = r2[s]["cs"], r2[s]["L"]
        dels = r2lr_deltas()
        Tz, Vz = r2lr_tables(cs, L, dels)
        Tp, Vp = posterior_fixed_tables(cs, L, FIXED_LENGTHS)
        Cz, Cp = correct_table(Vz, y3), correct_table(Vp, y3)
        Craw = {rule: correct_table(tabs[rule][1], y3) for rule in ("last", "min", "prod", "fixed")}
        curves = {"r2lr": curve(Tz, Cz, g["sprt"]), "pfixed": curve(Tp, Cp, FIXED_LENGTHS)}
        for rule in ("last", "min", "prod", "fixed"):
            curves[rule] = curve(tabs[rule][0], Craw[rule], g[rule])
        cb = er.ClusterBoot(cs.cluster, B=B)
        dec = ~np.isnan(y3)
        everyone = np.ones(len(y3), dtype=bool)
        blk = {"curves": curves}
        for delta in DELTAS:
            Tz1, Vz1 = r2lr_tables(cs, L, [delta])
            Tref, Cref = Tz1[0], correct_table(Vz1, y3)[0]
            ref = {"mean_T": float(Tref[dec].mean()), "mean_T_all": float(Tref.mean()),
                   "accuracy": float(np.nanmean(Cref[dec]))}
            fr = {"ref": ref, "ref_acc_bounds": agree_counts(Vz1[0], y3, everyone),
                  "ref_acc_ci": rate_with_bounds(cb, Vz1[0], y3, everyone)}
            for rule in ("pfixed", "last", "min", "prod", "fixed"):
                cvr = curves[rule]
                fr[f"{rule}_steps_at_matched_accuracy"] = steps_at_accuracy(cvr, ref["accuracy"])
                fr[f"{rule}_max_accuracy"] = max(p["accuracy"] for p in cvr)
                fr[f"{rule}_accuracy_at_matched_steps"] = accuracy_at_steps(cvr, ref["mean_T"])
            for rule, (Tr, Cr) in (("pfixed", (Tp, Cp)), ("min", (tabs["min"][0], Craw["min"])),
                                   ("fixed", (tabs["fixed"][0], Craw["fixed"])), ("last", (tabs["last"][0], Craw["last"]))):
                fr[f"{rule}_minus_r2lr_steps_bca"] = gap_cluster_bca(cb, Tref, Cref, Tr, Cr, dec)
            blk[str(delta)] = fr
        new[s] = blk
    base = base_rate(y3)
    return {"new": new, "majority_class_v3": {"decided": max(base["decided"], 1 - base["decided"]), "base_rate": base}}


def without_curves(res: dict) -> dict:
    out = {}
    for k, v in res.items():
        if k == "curves":
            continue
        out[k] = without_curves(v) if isinstance(v, dict) else v
    return out


# ------------------------------------------------------------------------------------------------ #
# Paired-scorer estimators                                                                         #
# ------------------------------------------------------------------------------------------------ #

@dataclass
class Series:
    """Flattened increments of one scorer under one reading, with the stop at A."""

    xi: np.ndarray          # all steps
    offsets: np.ndarray
    n: np.ndarray
    origin: np.ndarray      # L_0 per chain
    A: float
    T: np.ndarray           # stop step, censored chains at their length
    stopped: np.ndarray
    verdict: np.ndarray     # 1 = the reading calls the chain correct
    L_at: np.ndarray        # L at T

    @property
    def chain_of_step(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.n)), self.n)

    @property
    def pos(self) -> np.ndarray:
        return np.arange(len(self.xi)) - np.repeat(self.offsets, self.n) + 1

    def chain_sum(self, x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        w = x if mask is None else np.where(mask, x, 0.0)
        return np.bincount(self.chain_of_step, weights=w, minlength=len(self.n))

    def prefix_stats(self, tau: int) -> dict[str, np.ndarray]:
        m = self.pos <= tau
        k = np.minimum(self.n, tau).astype(float)
        s = self.chain_sum(self.xi, m)
        s2 = self.chain_sum(self.xi ** 2, m)
        sa = self.chain_sum(np.abs(self.xi), m)
        return {"k": k, "mean": s / k, "mean_sq": s2 / k, "mean_abs": sa / k}

    def chain_values(self) -> list[np.ndarray]:
        return np.split(self.xi, self.offsets[1:])


def r2lr_fold_params(fits: dict, fold: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(b0, b1, b2) per chain: the parameters of the fit trained on the other fold."""
    b0 = np.empty(len(fold))
    b1 = np.empty(len(fold))
    b2 = np.empty(len(fold))
    for f in (0, 1):
        prm = fits[f"fit_fold{1 - f}"]
        sel = fold == f
        b0[sel], b1[sel], b2[sel] = prm["intercept"], prm["coef"][0], prm["coef"][1]
    return b0, b1, b2


def r2lr_series(cs: er.ChainSet, L: np.ndarray, fits: dict, delta: float) -> Series:
    """The walk's increments xi_t = L_t - L_{t-1} (L_0 = b0), with the stop at delta."""
    b0, _, _ = r2lr_fold_params(fits, cs.fold)
    prev = np.empty_like(L)
    prev[1:] = L[:-1]
    prev[cs.offsets] = b0
    xi = L - prev
    st = er.stop(cs, L, delta)
    T = np.where(st["stopped"], st["T"], cs.n)
    return Series(xi=xi, offsets=cs.offsets, n=cs.n, origin=b0, A=er.boundary(delta), T=T.astype(int),
                  stopped=st["stopped"], verdict=st["verdict"].astype(int), L_at=st["L_at"])


def walk_series(xs: list[np.ndarray], origin: np.ndarray, A: float, cs_like: er.ChainSet) -> Series:
    """A simulated walk L = origin + cumsum(xi) on the chains of `cs_like`, stopped as the real walk is."""
    xi = np.concatenate(xs)
    L = cs_like.seg_cumsum(xi) + origin[cs_like.chain_of_step]
    delta = 1.0 / (1.0 + math.exp(A))
    st = er.stop(cs_like, L, delta)
    T = np.where(st["stopped"], st["T"], cs_like.n)
    return Series(xi=xi, offsets=cs_like.offsets, n=cs_like.n, origin=origin, A=A, T=T.astype(int),
                  stopped=st["stopped"], verdict=st["verdict"].astype(int), L_at=st["L_at"])


def chain_stats(se: Series) -> dict[str, np.ndarray]:
    n = se.n.astype(float)
    s = se.chain_sum(se.xi)
    s2 = se.chain_sum(se.xi ** 2)
    sa = se.chain_sum(np.abs(se.xi))
    mean = s / n
    k_full = np.abs(mean)
    xiabs = sa / n
    o_chain = np.where(xiabs > 0, (s2 / n) / (2.0 * np.where(xiabs > 0, xiabs, 1.0)), 0.0)
    dist = se.A - np.sign(mean) * se.origin
    t_pred = np.minimum(np.maximum(dist + o_chain, 0.0) / np.maximum(k_full, EPS_K), n)
    t_pred = np.where(dist <= 0, 1.0, t_pred)
    half = np.maximum(1, se.n // 2)
    pos = se.pos
    first = pos <= np.repeat(half, se.n)
    h1 = se.chain_sum(se.xi, first) / half
    h2 = np.where(se.n >= 2, se.chain_sum(se.xi, ~first) / np.maximum(se.n - half, 1), mean)
    k_stop = np.abs(se.L_at - se.origin) / se.T
    return {"K_full": k_full, "K_stop": k_stop, "xiabs_mean": xiabs, "xi2_mean": s2 / n, "o_chain": o_chain,
            "T_pred": t_pred, "half1": h1, "half2": h2, "mean": mean}


@dataclass
class Units:
    key: np.ndarray        # per chain: 100000 * (rank of seed in file order + 1) + problem
    chain_idx: np.ndarray
    order: list            # sorted unit keys
    members: dict          # unit -> chain indices
    cluster: np.ndarray    # per unit: the bootstrap cluster (GSM8K row)


def make_units(chains: list[dict]) -> Units:
    """The units of the paired estimators: one per (seed, problem), with the GSM8K row as its cluster."""
    seeds_in_order: list[int] = []
    for c in chains:
        if c["seed"] not in seeds_in_order:
            seeds_in_order.append(c["seed"])
    rank = {s: i for i, s in enumerate(seeds_in_order)}
    key = np.array([100000 * (rank[c["seed"]] + 1) + c["problem"] for c in chains])
    order = sorted(set(key.tolist()))
    members = {u: np.nonzero(key == u)[0] for u in order}
    clus_name = {}
    for c, k in zip(chains, key, strict=True):
        clus_name.setdefault(int(k), c["cluster"])
    names = sorted(set(clus_name.values()))
    cid = {nm: i for i, nm in enumerate(names)}
    cluster = np.array([cid[clus_name[u]] for u in order])
    return Units(key=key, chain_idx=np.array([c["chain"] for c in chains]), order=order, members=members,
                 cluster=cluster)


def scorer_summary(se: Series, y: np.ndarray | None = None) -> dict:
    cs = chain_stats(se)
    out = {"mean_T": float(se.T.mean()), "median_T": float(np.median(se.T)), "censored_frac": float((~se.stopped).mean()),
           "mean_K_stop": float(cs["K_stop"].mean()), "mean_K_full": float(cs["K_full"].mean()),
           "mean_abs_xi": float(cs["xiabs_mean"].mean()),
           "late_over_early_abs": float(np.mean(np.abs(cs["half2"])) / np.mean(np.abs(cs["half1"]))),
           "mean_T_stopped": float(se.T[se.stopped].mean()) if se.stopped.any() else float("nan"),
           "n_stopped": int(se.stopped.sum()), "n": int(len(se.n))}
    if y is not None:
        out["verdict_accuracy_stopped"] = agree_counts(se.verdict.astype(float), y, se.stopped)
        out["verdict_accuracy_all"] = agree_counts(se.verdict.astype(float), y, np.ones(len(se.n), dtype=bool))
    return out


def prefix_pred(se: Series, tau: int) -> np.ndarray:
    ps = se.prefix_stats(tau)
    K = np.abs(ps["mean"])
    o = np.where(ps["mean_abs"] > 0, ps["mean_sq"] / (2 * np.where(ps["mean_abs"] > 0, ps["mean_abs"], 1.0)), 0.0)
    dist = se.A - np.sign(ps["mean"]) * se.origin
    pred = np.minimum(np.maximum(dist + o, 0.0) / np.maximum(K, EPS_K), se.n)
    return np.where(dist <= 0, 1.0, pred)


def rate_rows(units: Units, sa: Series, sb: Series, tau: int) -> dict[str, np.ndarray]:
    """Per unit: the predicted stop on even chains (prefix tau) and the mean stop on odd chains, for both scorers."""
    pa, pb = prefix_pred(sa, tau), prefix_pred(sb, tau)
    rows = {k: [] for k in ("u", "Tpred_a", "Tpred_b", "Todd_a", "Todd_b", "cluster")}
    for j, u in enumerate(units.order):
        mem = units.members[u]
        even = mem[units.chain_idx[mem] % 2 == 0]
        odd = mem[units.chain_idx[mem] % 2 == 1]
        if len(even) < 2 or len(odd) < 2:
            continue
        rows["u"].append(u)
        rows["Tpred_a"].append(pa[even].mean())
        rows["Tpred_b"].append(pb[even].mean())
        rows["Todd_a"].append(sa.T[odd].mean())
        rows["Todd_b"].append(sb.T[odd].mean())
        rows["cluster"].append(units.cluster[j])
    out = {k: np.asarray(v, dtype=float) for k, v in rows.items()}
    out["cluster"] = out["cluster"].astype(int)
    out["x"] = np.log(out["Tpred_b"] / out["Tpred_a"])
    out["y"] = np.log(out["Todd_b"] / out["Todd_a"])
    return out


def _pooled_design(r: dict) -> tuple[np.ndarray, np.ndarray]:
    n = len(r["x"])
    logP = np.column_stack([np.log(r["Tpred_a"]), np.log(r["Tpred_b"])]).reshape(-1)
    logT = np.column_stack([np.log(r["Todd_a"]), np.log(r["Todd_b"])]).reshape(-1)
    isb = np.tile([0.0, 1.0], n)
    X = np.column_stack([np.ones(2 * n), logP, isb])
    return X, logT


def rate_test_points(r: dict) -> dict:
    x, y = r["x"], r["y"]
    slope = float(np.polyfit(x, y, 1)[0]) if len(x) >= 3 and not np.allclose(x, x[0]) else float("nan")
    X, logT = _pooled_design(r)
    coef = np.linalg.lstsq(X, logT, rcond=None)[0]
    nz = (x != 0) & (y != 0)
    order = float(np.mean(np.sign(x[nz]) == np.sign(y[nz]))) if nz.any() else float("nan")
    return {"paired_slope": slope, "pooled_slope": float(coef[1]), "prm_indicator": float(coef[2]),
            "order_agreement": order, "order_n": int(nz.sum()), "n_units": int(len(x)),
            "mean_Tpred_a": float(r["Tpred_a"].mean()), "mean_Tpred_b": float(r["Tpred_b"].mean()),
            "mean_Todd_a": float(r["Todd_a"].mean()), "mean_Todd_b": float(r["Todd_b"].mean())}


def rate_test_cluster_bca(r: dict, B: int) -> dict:
    """Problem-level BCa of the transport test (clusters = GSM8K rows)."""
    cb = er.ClusterBoot(r["cluster"], B=B)
    x, y = r["x"], r["y"]
    out = {}
    out["paired_slope"] = cluster_bca(cb, cluster_sums(cb, ols_stats(x, y)), f_ols_slope)
    X, logT = _pooled_design(r)
    st = ls_stats(X, logT)
    st_u = st[0::2] + st[1::2]
    sums = cluster_sums(cb, st_u)
    out["pooled_slope"] = cluster_bca(cb, sums, f_ls_coef(3, 1))
    out["prm_indicator"] = cluster_bca(cb, sums, f_ls_coef(3, 2))
    nz = (x != 0) & (y != 0)
    agree = ((np.sign(x) == np.sign(y)) & nz).astype(float)
    out["order_agreement"] = cb.ratio(agree, nz.astype(float))
    return out


def analyse_points(units: Units, sa: Series, sb: Series, A: float) -> dict:
    """The chain-average point estimates of a scorer pair."""
    ca, cbs = chain_stats(sa), chain_stats(sb)
    rows = []
    for j, u in enumerate(units.order):
        mem = units.members[u]
        even = mem[units.chain_idx[mem] % 2 == 0]
        odd = mem[units.chain_idx[mem] % 2 == 1]
        r = {"u": u, "cluster": units.cluster[j], "T_all_a": sa.T[mem].mean(), "T_all_b": sb.T[mem].mean(),
             "usable": len(even) >= 2 and len(odd) >= 2}
        if r["usable"]:
            for tag, se, cst in (("a", sa, ca), ("b", sb, cbs)):
                r[f"T_odd_{tag}"] = se.T[odd].mean()
                r[f"K_full_even_{tag}"] = cst["K_full"][even].mean()
                xi2 = cst["xi2_mean"][even].mean()
                xia = cst["xiabs_mean"][even].mean()
                r[f"o_even_{tag}"] = xi2 / (2.0 * xia) if xia > 0 else float("nan")
                org = se.origin[even].mean()
                r[f"log_Tpred_even_{tag}"] = math.log(max(A - org + r[f"o_even_{tag}"], 1e-9) /
                                                      max(r[f"K_full_even_{tag}"], EPS_K))
            r["log_T_ratio_odd"] = math.log(r["T_odd_b"] / r["T_odd_a"])
            r["log_K_ratio_even"] = math.log(max(r["K_full_even_a"], EPS_K) / max(r["K_full_even_b"], EPS_K))
            r["log_T_ratio_odd_adj"] = r["log_T_ratio_odd"] - math.log((A + r["o_even_b"]) / (A + r["o_even_a"]))
        rows.append(r)
    use = [r for r in rows if r["usable"]]
    x = np.array([r["log_K_ratio_even"] for r in use])
    y = np.array([r["log_T_ratio_odd"] for r in use])
    yadj = np.array([r["log_T_ratio_odd_adj"] for r in use])
    out = {"mean_T_ratio_b_over_a": float(np.mean([r["T_all_b"] / r["T_all_a"] for r in rows])),
           "paired_slope_disjoint": float(np.polyfit(x, y, 1)[0]),
           "paired_slope_disjoint_adj": float(np.polyfit(x, yadj, 1)[0])}
    nz = (x != 0) & (y != 0)
    out["order_agreement_disjoint"] = float(np.mean(np.sign(x[nz]) == np.sign(y[nz])))
    both = sa.stopped & sb.stopped
    out["verdict_disagreement_both_stopped"] = (float(np.mean(sa.verdict[both] != sb.verdict[both]))
                                                if both.any() else float("nan"))
    out["n_both_stopped"] = int(both.sum())
    return out


def profile_table(unit_of_chain: np.ndarray, se: Series, t_max: int = 12) -> tuple[np.ndarray, list]:
    """Per unit (rows) x depth (cols): mean |xi_t| over the unit's chains alive at t (nan if none)."""
    units = sorted(set(unit_of_chain.tolist()))
    idx = {u: i for i, u in enumerate(units)}
    pos = se.pos
    keep = pos <= t_max
    ch = se.chain_of_step[keep]
    row = np.array([idx[u] for u in unit_of_chain])[ch]
    col = pos[keep] - 1
    sums = np.zeros((len(units), t_max))
    cnt = np.zeros((len(units), t_max))
    np.add.at(sums, (row, col), np.abs(se.xi[keep]))
    np.add.at(cnt, (row, col), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        tab = sums / cnt
    return tab, units


def profile_cluster(unit_of_chain: np.ndarray, cluster_of_unit: dict, se: Series, B: int, t_max: int = 12) -> dict:
    """The evidence profile by depth, with a problem-level BCa for the ramp E|xi_10| / E|xi_2|."""
    per_prob, units = profile_table(unit_of_chain, se, t_max)
    mean = np.nanmean(per_prob, axis=0)
    a10 = np.isfinite(per_prob[:, 9]).astype(float)
    a2 = np.isfinite(per_prob[:, 1]).astype(float)
    m10 = np.nan_to_num(per_prob[:, 9])
    m2 = np.nan_to_num(per_prob[:, 1])
    cl = np.array([cluster_of_unit[u] for u in units])
    cb = er.ClusterBoot(cl, B=B)
    st = cluster_sums(cb, np.column_stack([m10 * a10, a10, m2 * a2, a2]))

    def f(t: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return (t[:, 0] / t[:, 1]) / (t[:, 2] / t[:, 3])

    ramp = cluster_bca(cb, st, f)
    return {"mean": mean.tolist(), "ramp_10_over_2": float(mean[9] / mean[1]), "ramp_bca": ramp,
            "n_units": len(units), "mean_steps": float(se.n.mean()),
            "n_alive": [int(np.isfinite(per_prob[:, t]).sum()) for t in range(t_max)]}


def chain_moments(unit_key: np.ndarray, se: Series) -> dict[str, np.ndarray]:
    """Per chain: increment mean shrunk within (problem, sign of mean), and sd."""
    xs = se.chain_values()
    mu = np.array([float(np.mean(x)) for x in xs])
    sd = np.array([float(np.std(x, ddof=1)) if len(x) > 1 else 0.5 for x in xs])
    n = se.n
    groups: dict[tuple, list[int]] = {}
    for i in range(len(xs)):
        groups.setdefault((int(unit_key[i]), int(np.sign(mu[i]))), []).append(i)
    mu_s = np.empty(len(xs))
    for _, lst in groups.items():
        lst = np.array(lst)
        mus = mu[lst]
        noise = sd[lst] ** 2 / np.maximum(n[lst], 1)
        tau2 = max(0.0, float(np.var(mus, ddof=1) - np.mean(noise))) if mus.size > 1 else 0.0
        mbar = float(np.mean(mus))
        lam = np.where(tau2 + noise > 0, tau2 / np.where(tau2 + noise > 0, tau2 + noise, 1.0), 1.0)
        mu_s[lst] = mbar + lam * (mus - mbar)
    return {"mu": mu_s, "sd": sd, "n": n}


def matched_world(unit_key: np.ndarray, series: dict[str, Series], tags: tuple, rng: np.random.Generator,
                  A: float, cs_like: er.ChainSet) -> dict[str, Series]:
    """One exact-identity world: i.i.d. Gaussian increments with each chain's shrunk mean and sd of its walk's
    increments, walked from the chain's own origin, stopped at |L| >= A."""
    mom = {t: chain_moments(unit_key, series[t]) for t in tags}
    nch = len(series[tags[0]].n)
    draws = {t: [] for t in tags}
    for i in range(nch):
        for t in tags:
            m = mom[t]
            draws[t].append(m["mu"][i] + m["sd"][i] * rng.standard_normal(int(m["n"][i])))
    return {t: walk_series(draws[t], series[t].origin, A, cs_like) for t in tags}


def four_rows(units: Units, series: dict[str, Series], tags: list[str], tau: int) -> dict:
    preds = {t: prefix_pred(series[t], tau) for t in tags}
    rows = {"cluster": []}
    for t in tags:
        rows[f"pred_{t}"] = []
        rows[f"T_{t}"] = []
    for j, u in enumerate(units.order):
        mem = units.members[u]
        even = mem[units.chain_idx[mem] % 2 == 0]
        odd = mem[units.chain_idx[mem] % 2 == 1]
        if len(even) < 2 or len(odd) < 2:
            continue
        rows["cluster"].append(units.cluster[j])
        for t in tags:
            rows[f"pred_{t}"].append(preds[t][even].mean())
            rows[f"T_{t}"].append(series[t].T[odd].mean())
    return {k: np.asarray(v) for k, v in rows.items()}


def kendall_per_unit(rows: dict, tags: list[str]) -> np.ndarray:
    k = len(tags)
    pr = np.column_stack([-rows[f"pred_{t}"] for t in tags])
    T = np.column_stack([rows[f"T_{t}"] for t in tags])
    conc = np.zeros(len(pr))
    disc = np.zeros(len(pr))
    for i, j in itertools.combinations(range(k), 2):
        d = (pr[:, i] - pr[:, j]) * (T[:, i] - T[:, j])
        conc += d < 0
        disc += d > 0
    return (conc - disc) / (k * (k - 1) / 2)


def four_cluster(rows: dict, tags: list[str], B: int) -> dict:
    cb = er.ClusterBoot(rows["cluster"].astype(int), B=B)
    n = len(rows["cluster"])
    k = len(tags)
    logP = np.column_stack([np.log(rows[f"pred_{t}"]) for t in tags])
    logT = np.column_stack([np.log(rows[f"T_{t}"]) for t in tags])
    p = 2 + (k - 1)
    st_u = np.zeros((n, p * (p + 1) // 2 + p))
    for q, t in enumerate(tags):
        X = np.column_stack([np.ones(n), logP[:, q]] + [np.full(n, 1.0 if t == s else 0.0) for s in tags[1:]])
        st_u += ls_stats(X, logT[:, q])
    sums = cluster_sums(cb, st_u)
    out = {}
    for j, lab in enumerate(["intercept", "slope"] + [f"ind_{s}" for s in tags[1:]]):
        out[lab] = cluster_bca(cb, sums, f_ls_coef(p, j))
    taus = kendall_per_unit(rows, tags)
    out["kendall_rate_vs_T"] = cb.ratio(taus, np.ones(n))
    return out


def ratio_diff_ci(units: Units, sa: Series, sb: Series, B: int) -> dict:
    """The mean over (seed, problem) of the ratio of the two scorers' mean stops, and the paired mean difference over
    chains, each with a problem-level BCa."""
    r = np.array([sb.T[units.members[u]].mean() / sa.T[units.members[u]].mean() for u in units.order])
    cb_u = er.ClusterBoot(units.cluster, B=B)
    ratio = cluster_bca(cb_u, cluster_sums(cb_u, np.column_stack([r, np.ones_like(r)])), f_ratio)
    clus_chain = np.empty(len(sa.T), dtype=int)
    for j, u in enumerate(units.order):
        clus_chain[units.members[u]] = units.cluster[j]
    cb_c = er.ClusterBoot(clus_chain, B=B)
    d = (sb.T - sa.T).astype(float)
    diff = cluster_bca(cb_c, cluster_sums(cb_c, np.column_stack([d, np.ones_like(d)])), f_ratio)
    return {"mean_ratio": ratio, "mean_diff": diff}


def drift_by_class(chains: list[dict], se: dict, tags) -> dict:
    """The mean increment of the walk on correct and on wrong chains."""
    y = er.label_array(chains, "y_v3")
    out = {}
    for t in tags:
        s = se[t]
        mean_inc = s.chain_sum(s.xi) / s.n
        cs = chain_stats(s)
        out[t] = {"K_correct_mean_increment": float(np.sum(s.chain_sum(s.xi)[y == 1]) / np.sum(s.n[y == 1])),
                  "K_wrong_mean_increment": float(np.sum(s.chain_sum(s.xi)[y == 0]) / np.sum(s.n[y == 0])),
                  "chain_mean_increment_correct": float(mean_inc[y == 1].mean()),
                  "chain_mean_increment_wrong": float(mean_inc[y == 0].mean()),
                  "mean_abs_increment": float(cs["xiabs_mean"].mean())}
    return out


def two_scorers(chains: list[dict], units: Units, r2: dict, B: int, n_world: int) -> dict:
    """The two Skywork scorers on the recalibrated walk: stops, rates, transport tests with their yardstick, profiles
    and drift."""
    tags = ("prm_a", "prm_b")
    y3 = er.label_array(chains, "y_v3")
    new: dict = {}
    for delta in DELTAS:
        se = {t: r2lr_series(r2[t]["cs"], r2[t]["L"], r2[t]["fits"], delta) for t in tags}
        blk: dict = {}
        for t in tags:
            blk[t] = scorer_summary(se[t], y3)
            cb = er.ClusterBoot(r2[t]["cs"].cluster, B=B)
            blk[t]["verdict_accuracy_stopped_ci"] = rate_with_bounds(cb, se[t].verdict.astype(float), y3, se[t].stopped)
            blk[t]["mean_T_ci"] = mean_with_ci(cb, se[t].T.astype(float))
            blk[t]["censored_ci"] = mean_with_ci(cb, (~se[t].stopped).astype(float))
        p2 = analyse_points(units, se["prm_a"], se["prm_b"], se["prm_a"].A)
        blk["mean_T_ratio_b_over_a"] = p2["mean_T_ratio_b_over_a"]
        blk["T_ratio_and_diff_ci"] = ratio_diff_ci(units, se["prm_a"], se["prm_b"], B)
        blk["verdict_disagreement_both_stopped"] = p2["verdict_disagreement_both_stopped"]
        blk["n_both_stopped"] = p2["n_both_stopped"]
        blk["rate_tests"] = {}
        for tau in TAUS:
            rr = rate_rows(units, se["prm_a"], se["prm_b"], tau)
            blk["rate_tests"][str(tau)] = {"points": rate_test_points(rr), "bca": rate_test_cluster_bca(rr, B)}
        rngw = np.random.default_rng(int(1000 * delta) + 7)
        ysn = {str(t): [] for t in (4, 10 ** 6)}
        for _ in range(n_world):
            w = matched_world(units.key, se, tags, rngw, se["prm_a"].A, r2["prm_a"]["cs"])
            for tau in (4, 10 ** 6):
                ysn[str(tau)].append(rate_test_points(rate_rows(units, w["prm_a"], w["prm_b"], tau)))
        blk["yardstick"] = {tau: {k: {"mean": float(np.nanmean([v[k] for v in vs])),
                                      "sd": float(np.nanstd([v[k] for v in vs]))}
                                  for k in ("paired_slope", "prm_indicator", "order_agreement")}
                            for tau, vs in ysn.items()}
        new[str(delta)] = blk
    se0 = {t: r2lr_series(r2[t]["cs"], r2[t]["L"], r2[t]["fits"], 0.05) for t in tags}
    clus = {u: int(units.cluster[j]) for j, u in enumerate(units.order)}
    new["profile"] = {t: profile_cluster(units.key, clus, se0[t], B) for t in tags}
    new["drift"] = drift_by_class(chains, se0, tags)
    return {"new": new}


def scorer_families(chains: list[dict], units: Units, r2: dict, B: int, n_world: int) -> dict:
    """The four scorers on the recalibrated walk: pair transport tests with their yardstick, the Kendall concordance,
    each scorer's stop, profiles and drift."""
    y3 = er.label_array(chains, "y_v3")
    new: dict = {}
    for delta in DELTAS:
        se = {t: r2lr_series(r2[t]["cs"], r2[t]["L"], r2[t]["fits"], delta) for t in SCORERS}
        blk: dict = {"pairs": {}}
        rngw = np.random.default_rng(int(1000 * delta) + 39)
        for a, b in itertools.combinations(SCORERS, 2):
            rr4 = rate_rows(units, se[a], se[b], 4)
            pts = analyse_points(units, se[a], se[b], se[a].A)
            rep = {"mean_T": [float(se[a].T.mean()), float(se[b].T.mean())],
                   "mean_K_full": [float(chain_stats(se[a])["K_full"].mean()), float(chain_stats(se[b])["K_full"].mean())],
                   "verdict_disagreement_both_stopped": pts["verdict_disagreement_both_stopped"],
                   "n_both_stopped": pts["n_both_stopped"],
                   "tau4_points": rate_test_points(rr4), "tau4_bca": rate_test_cluster_bca(rr4, B)}
            yd = {k: [] for k in ("tau4_slope", "tau4_indicator", "tau4_order")}
            view = {"prm_a": se[a], "prm_b": se[b]}
            for _ in range(n_world):
                w = matched_world(units.key, view, ("prm_a", "prm_b"), rngw, se[a].A, r2[a]["cs"])
                t4 = rate_test_points(rate_rows(units, w["prm_a"], w["prm_b"], 4))
                yd["tau4_slope"].append(t4["paired_slope"])
                yd["tau4_indicator"].append(t4["prm_indicator"])
                yd["tau4_order"].append(t4["order_agreement"])
            rep["yardstick"] = {k: {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v))} for k, v in yd.items()}
            ind = rep["tau4_bca"]["prm_indicator"]
            ymean = rep["yardstick"]["tau4_indicator"]["mean"]
            rep["yardstick_inside_ci"] = bool(ind["ci95"][0] <= ymean <= ind["ci95"][1]) if math.isfinite(ymean) else None
            rep["gap_to_yardstick"] = float(abs(ind["est"] - ymean)) if math.isfinite(ymean) else float("nan")
            blk["pairs"][f"{a}|{b}"] = rep
        rows4 = four_rows(units, se, list(SCORERS), 4)
        blk["pooled_four_tau4"] = four_cluster(rows4, list(SCORERS), B)
        blk["scorers"] = {}
        for s in SCORERS:
            cb = er.ClusterBoot(r2[s]["cs"].cluster, B=B)
            blk["scorers"][s] = {"mean_T": float(se[s].T.mean()), "censored": float((~se[s].stopped).mean()),
                                 "acc_stopped": rate_with_bounds(cb, se[s].verdict.astype(float), y3, se[s].stopped),
                                 "acc_all": rate_with_bounds(cb, se[s].verdict.astype(float), y3,
                                                             np.ones(len(se[s].n), dtype=bool))}
        blk["agree_qwen_shepherd_both_stopped"] = 1.0 - blk["pairs"]["qwen_prm|shepherd"]["verdict_disagreement_both_stopped"]
        new[str(delta)] = blk
    se0 = {t: r2lr_series(r2[t]["cs"], r2[t]["L"], r2[t]["fits"], 0.05) for t in SCORERS}
    clus = {u: int(units.cluster[j]) for j, u in enumerate(units.order)}
    new["profiles"] = {s: profile_cluster(units.key, clus, se0[s], B) for s in SCORERS}
    new["drift"] = drift_by_class(chains, se0, SCORERS)
    return {"new": new}


# ------------------------------------------------------------------------------------------------ #
# Crossings and censoring by the chain's label                                                     #
# ------------------------------------------------------------------------------------------------ #

def denominators(chains: list[dict], r2: dict, B: int) -> dict:
    """Per scorer and error level, the recalibrated stop's outcomes split by the chain's label.

    A decided chain is correct (y = 1) or wrong (y = 0). The stop crosses the upper boundary (verdict correct) or the
    lower one (verdict wrong), or the chain ends inside the band (censored), at its natural end or at the generation
    cap. Each rate is a ratio of counts over chains with a problem-level BCa interval:

    - `wrong_boundary_share_of_crossings`: wrong verdicts among the decided chains that cross a boundary, both
      boundaries pooled;
    - `wrong_share_of_upper_crossings` and `wrong_share_of_lower_crossings`: the same among the chains that cross one
      boundary;
    - `lower_crossing_given_correct` and `upper_crossing_given_wrong`: the probability that a decided chain of one
      label crosses the boundary of the other label, over all decided chains of that label, censored ones included;
    - `crossing_share_of_decided`: the share of the decided chains that cross, overall and by label;
    - `censored`: the censored chains, all and decided, split by whether the chain was cut at the generation cap.
    """
    y = er.label_array(chains, "y_v3")
    capped = np.array([bool(c["capped"]) for c in chains])
    dec = ~np.isnan(y)
    yy = np.where(dec, y, -1.0)
    out = {}
    for s in SCORERS:
        cs, L = r2[s]["cs"], r2[s]["L"]
        cb = er.ClusterBoot(cs.cluster, B=B)
        out[s] = {}
        for delta in DELTAS:
            st = er.stop(cs, L, delta)
            crossed = st["stopped"]
            upper = crossed & (st["verdict"] == 1)
            lower = crossed & (st["verdict"] == 0)
            corr, wr = dec & (yy == 1), dec & (yy == 0)

            def ratio(num: np.ndarray, den: np.ndarray, cb=cb) -> dict:
                r = cb.ratio(num.astype(float), den.astype(float))
                return {"num": int(r["num"]), "den": int(r["den"]), "est": r["est"], "ci95": r["ci95"],
                        "lower_one_sided": r["lower"], "upper_one_sided": r["upper"]}

            cens = ~crossed
            out[s][str(delta)] = {
                "delta": delta,
                "n_decided": int(dec.sum()), "n_correct": int(corr.sum()), "n_wrong": int(wr.sum()),
                "wrong_boundary_share_of_crossings": ratio((crossed & dec) & ((upper & wr) | (lower & corr)),
                                                           crossed & dec),
                "wrong_share_of_upper_crossings": ratio(upper & wr, upper & dec),
                "wrong_share_of_lower_crossings": ratio(lower & corr, lower & dec),
                "lower_crossing_given_correct": ratio(lower & corr, corr),
                "upper_crossing_given_wrong": ratio(upper & wr, wr),
                "upper_crossing_given_correct": ratio(upper & corr, corr),
                "lower_crossing_given_wrong": ratio(lower & wr, wr),
                "crossing_share_of_decided": ratio(crossed & dec, dec),
                "crossing_share_of_correct": ratio(crossed & corr, corr),
                "crossing_share_of_wrong": ratio(crossed & wr, wr),
                "censored": {
                    "all_chains": int(cens.sum()), "all_chains_at_the_cap": int((cens & capped).sum()),
                    "all_chains_at_their_natural_end": int((cens & ~capped).sum()),
                    "decided": int((cens & dec).sum()), "decided_at_the_cap": int((cens & dec & capped).sum()),
                    "decided_at_their_natural_end": int((cens & dec & ~capped).sum()),
                    "correct": int((cens & corr).sum()), "wrong": int((cens & wr).sum()),
                    "share_of_all_chains": float(cens.mean()),
                },
                "crossed_at_the_cap": int((crossed & capped).sum()),
                "bounds": {"history_posterior": delta, "class_conditional": er.bound_of(delta)},
            }
    return out


# ------------------------------------------------------------------------------------------------ #
# Comparing two summaries                                                                          #
# ------------------------------------------------------------------------------------------------ #

def compare(stored, computed, path: str = "", rel: float = 1e-9) -> dict:
    """Leaf-by-leaf comparison of a stored summary with a recomputed one: counts of leaves, of exact matches, the
    largest relative difference, and the paths that differ (beyond `rel`) or are missing."""
    out = {"leaves": 0, "exact": 0, "max_rel_diff": 0.0, "differ": [], "missing": []}

    def walk(a, b, p: str) -> None:
        if isinstance(a, dict):
            if not isinstance(b, dict):
                out["differ"].append(p)
                return
            for k, v in a.items():
                if k not in b:
                    out["missing"].append(f"{p}/{k}")
                    continue
                walk(v, b[k], f"{p}/{k}")
            return
        if isinstance(a, list):
            if not isinstance(b, list) or len(a) != len(b):
                out["differ"].append(p)
                return
            for i, (x, z) in enumerate(zip(a, b, strict=True)):
                walk(x, z, f"{p}[{i}]")
            return
        out["leaves"] += 1
        if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or a is None or b is None:
            if a == b:
                out["exact"] += 1
            else:
                out["differ"].append(p)
            return
        fa, fb = float(a), float(b)
        if (math.isnan(fa) and math.isnan(fb)) or fa == fb:
            out["exact"] += 1
            return
        d = abs(fa - fb) / max(1.0, abs(fa), abs(fb))
        out["max_rel_diff"] = max(out["max_rel_diff"], d)
        if not d <= rel:
            out["differ"].append(p)

    walk(stored, computed, path)
    return out


def jsonable(o):
    """A summary with numpy scalars and arrays turned into Python numbers and lists."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o
