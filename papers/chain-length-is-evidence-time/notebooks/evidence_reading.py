"""The evidence reading of process reward model scores on reasoning chains.

A process reward model scores step t of a chain with p_t, its probability that the chain is correct so far. The reading
turns these scores into a recalibrated log-odds path, stops each chain when the path first leaves a confidence band,
and puts problem-level bootstrap bounds on the error of the stopped verdicts.

- Recalibration: logit pi_t = b0 + b1 * sum_{s<=t} logit p_s + b2 * t, an unpenalised (C = 1e8) logistic regression
  of each chain's final-answer label on all steps of the labelled chains of one fold, applied to the other fold's
  chains, and the reverse; the loader sets a chain's fold to its seed, and `problem_folds` assigns folds by problem.
  Scores are clipped to [P_CLIP, 1 - P_CLIP] before the logit.
- Stop: at error level delta the band is (-A, A) with A = log((1 - delta) / delta). A chain stops at the first step
  with |logit pi_t| >= A - TOL, and its verdict is the sign of logit pi_t there. A chain that ends inside the band is
  censored, and its verdict is the sign of its last logit.
- Bounds: a ratio of sums over chains, such as wrong verdicts over stopped chains, gets BCa bounds from a bootstrap
  over problems with common draws (20,000 resamples, seed 20261005, one-sided level 0.05).
- Status: FEW below 20 stopped chains; otherwise PASS, CONSISTENT, REJECT or FAIL as the error's upper bound, estimate
  and lower bound fall against delta / (1 - delta).

The method's constants are the clip P_CLIP = 1e-6, the boundary tolerance TOL = 1e-12 and the error levels
DELTAS = (0.2, 0.1, 0.05).

`load_four_scorer_chains` reads the stored chains of one generator, Qwen2.5-1.5B, on GSM8K test problems: two seeds,
200 problems per seed and 16 chains per problem, each chain scored step by step by four process reward models, prm_a
(Skywork 1.5B), prm_b (Skywork 7B), qwen_prm (Qwen2.5-Math-PRM-7B) and shepherd (Math-Shepherd 7B).
"""

from __future__ import annotations

import gzip
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import expit, logit, ndtri
from scipy.stats import beta as beta_dist
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

P_CLIP = 1e-6
TOL = 1e-12
DELTAS = (0.2, 0.1, 0.05)
SKYWORK = ("prm_a", "prm_b")  # prm_a = Skywork 1.5B, prm_b = Skywork 7B
SCORERS = ("prm_a", "prm_b", "qwen_prm", "shepherd")  # the scorer keys of the stored chains
SOURCE = "four_scorer_chains"  # the `src` value of every chain the loader returns


# ------------------------------------------------------------------------------------------------ #
# Reading the stored files                                                                         #
# ------------------------------------------------------------------------------------------------ #

def iter_jsonl(p: Path) -> Iterator[dict]:
    """The records of a JSON-lines file, gzipped when its name ends in .gz."""
    opener = gzip.open if str(p).endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def draw_indices(n_rows: int, draw_size: int, n: int, seed: int) -> list[int]:
    """The first n rows of a draw: default_rng(seed) choosing draw_size of n_rows rows without replacement."""
    idx = np.random.default_rng(seed).choice(n_rows, size=draw_size, replace=False)
    return [int(i) for i in idx[:n]]


# ------------------------------------------------------------------------------------------------ #
# Chains                                                                                           #
# ------------------------------------------------------------------------------------------------ #

def safe_logit(p: np.ndarray) -> np.ndarray:
    """The log-odds of scores clipped to [P_CLIP, 1 - P_CLIP]."""
    return logit(np.clip(p, P_CLIP, 1.0 - P_CLIP))


@dataclass
class ChainSet:
    """Flattened score paths of one scorer, with chain-level metadata."""

    p: np.ndarray            # all steps, concatenated
    t: np.ndarray            # 1-based depth of each step
    chain_of_step: np.ndarray
    offsets: np.ndarray      # start index of each chain
    n: np.ndarray            # steps per chain
    fold: np.ndarray         # 0 / 1
    cluster: np.ndarray      # int cluster id (problem) for the bootstrap
    meta: list = field(default_factory=list)

    @property
    def n_chains(self) -> int:
        """The number of chains."""
        return len(self.n)

    @classmethod
    def build(cls, paths: list[np.ndarray], fold, cluster, meta=None) -> ChainSet:
        """A chain set from one score path per chain, with each chain's fold and cluster."""
        n = np.array([len(x) for x in paths], dtype=int)
        if (n < 1).any():
            msg = "every chain needs at least one scored step"
            raise ValueError(msg)
        offsets = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(int)
        p = np.concatenate(paths).astype(float)
        chain_of_step = np.repeat(np.arange(len(n)), n)
        t = np.arange(len(p)) - offsets[chain_of_step] + 1
        return cls(p=p, t=t, chain_of_step=chain_of_step, offsets=offsets, n=n, fold=np.asarray(fold),
                   cluster=np.asarray(cluster), meta=meta or [])

    def seg_cumsum(self, x: np.ndarray) -> np.ndarray:
        """The cumulative sum of a per-step array within each chain."""
        c = np.cumsum(x)
        start = c[self.offsets] - x[self.offsets]
        return c - start[self.chain_of_step]

    def last_index(self) -> np.ndarray:
        """The index of each chain's last step."""
        return self.offsets + self.n - 1


def chainset(chains: list[dict], scorer: str, fold_key: str = "fold", cluster_key: str = "cluster") -> ChainSet:
    """The chain set of one scorer; clusters are numbered in the sorted order of their names."""
    ids = {c: i for i, c in enumerate(sorted({str(ch[cluster_key]) for ch in chains}))}
    return ChainSet.build([np.asarray(ch["p"][scorer], dtype=float) for ch in chains],
                          fold=np.array([int(ch[fold_key]) for ch in chains]),
                          cluster=np.array([ids[str(ch[cluster_key])] for ch in chains]))


def label_array(chains: list[dict], key: str) -> np.ndarray:
    """One label per chain as 1.0 or 0.0, and NaN where the label is None."""
    return np.array([np.nan if ch[key] is None else float(bool(ch[key])) for ch in chains])


# ------------------------------------------------------------------------------------------------ #
# The recalibrated reading                                                                         #
# ------------------------------------------------------------------------------------------------ #

def _fit_logistic(X: np.ndarray, y: np.ndarray) -> dict:
    # Unpenalized fit on standardized features, mapped back to the raw scale.
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    lr = LogisticRegression(C=1e8, solver="lbfgs", max_iter=20000, tol=1e-10)
    lr.fit((X - mu) / sd, y)
    coef = lr.coef_[0] / sd
    intercept = float(lr.intercept_[0] - (lr.coef_[0] * mu / sd).sum())
    return {"coef": coef.tolist(), "intercept": intercept, "n_rows": int(len(y)), "n_iter": int(lr.n_iter_[0])}


def r2lr_features(cs: ChainSet) -> np.ndarray:
    """Two features per step: the cumulative log-odds of the chain's scores so far, and the step's depth."""
    return np.column_stack([cs.seg_cumsum(safe_logit(cs.p)), cs.t.astype(float)])


def r2lr_fit(cs: ChainSet, y: np.ndarray, train: np.ndarray) -> dict:
    """Fit on all (chain, step) rows of the decided chains selected by `train`."""
    rows = (train & ~np.isnan(y))[cs.chain_of_step]
    prm = _fit_logistic(r2lr_features(cs)[rows], y[cs.chain_of_step][rows])
    prm["prior"] = float(np.nanmean(y[train]))
    return prm


def r2lr_path(cs: ChainSet, prm: dict) -> np.ndarray:
    """logit pi_t for every step of every chain under fitted parameters."""
    return r2lr_features(cs) @ np.asarray(prm["coef"]) + prm["intercept"]


def r2lr_held_out(cs: ChainSet, y: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fit on fold 0 and apply to fold 1, and the reverse. Returns the pooled held-out path and both fits."""
    L = np.full(len(cs.p), np.nan)
    fits = {}
    for train_fold in (0, 1):
        train = cs.fold == train_fold
        test_steps = (cs.fold != train_fold)[cs.chain_of_step]
        prm = r2lr_fit(cs, y, train)
        fits[f"fit_fold{train_fold}"] = prm
        L[test_steps] = r2lr_path(cs, prm)[test_steps]
    assert np.isfinite(L).all()
    return L, fits


# ------------------------------------------------------------------------------------------------ #
# The stop                                                                                         #
# ------------------------------------------------------------------------------------------------ #

def boundary(delta: float) -> float:
    """The half-width A = log((1 - delta) / delta) of the band at error level delta."""
    return math.log((1 - delta) / delta)


def stop(cs: ChainSet, L: np.ndarray, delta: float) -> dict[str, np.ndarray]:
    """First exit of logit pi_t from (-A, A); T is 1-based, 0 when censored."""
    A = boundary(delta)
    pos = cs.t
    hit = np.abs(L) >= A - TOL
    big = np.iinfo(np.int64).max
    first = np.minimum.reduceat(np.where(hit, pos, big), cs.offsets)
    stopped = first != big
    T = np.where(stopped, first, 0)
    idx = np.where(stopped, cs.offsets + T - 1, cs.last_index())
    L_at = L[idx]
    verdict = np.where(stopped, (L_at >= A - TOL).astype(int), (L[cs.last_index()] >= 0).astype(int))
    return {"T": T, "stopped": stopped, "verdict": verdict, "L_at": L_at, "L_end": L[cs.last_index()]}


def bound_of(delta: float) -> float:
    """The error bound delta / (1 - delta) that the status rule tests at error level delta."""
    return delta / (1.0 - delta)


# ------------------------------------------------------------------------------------------------ #
# Problem-level cluster bootstrap with BCa                                                         #
# ------------------------------------------------------------------------------------------------ #

class ClusterBoot:
    """Common bootstrap draws over the clusters present in a chain subset."""

    def __init__(self, cluster: np.ndarray, B: int = 20000, seed: int = 20261005):
        self.ids, self.inv = np.unique(cluster, return_inverse=True)
        self.K = len(self.ids)
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(self.K, np.full(self.K, 1.0 / self.K), size=B).astype(np.float64)

    def sums(self, x: np.ndarray) -> np.ndarray:
        """The sum of a per-chain array within each cluster."""
        return np.bincount(self.inv, weights=x, minlength=self.K)

    def ratio(self, num: np.ndarray, den: np.ndarray, alpha_one: float = 0.05) -> dict:
        """Ratio sum(num)/sum(den) over chains, with problem-level BCa bounds."""
        xk = self.sums(num)
        mk = self.sums(den)
        X, M = xk.sum(), mk.sum()
        out = {"num": float(X), "den": float(M), "est": float("nan"), "upper": float("nan"),
               "lower": float("nan"), "ci95": [float("nan"), float("nan")], "cp_eff_upper": float("nan"),
               "clusters": int((mk > 0).sum()), "flag": ""}
        if M <= 0:
            out["flag"] = "empty"
            return out
        est = X / M
        out["est"] = float(est)
        bx = self.W @ xk
        bm = self.W @ mk
        assert np.isfinite(bx).all() and np.isfinite(bm).all()
        ok = bm > 0
        th = bx[ok] / bm[ok]
        var_b = float(np.var(th))
        var_bin = est * (1 - est) / M if 0 < est < 1 else 0.0
        deff = max(1.0, var_b / var_bin) if var_bin > 0 else float("nan")
        n_eff = M / deff if deff == deff else float((mk > 0).sum())
        if X == 0 or X == M:
            ncl = float((mk > 0).sum())
            if X == 0:
                out["upper"] = float(1 - (alpha_one) ** (1 / ncl))
                out["lower"] = 0.0
            else:
                out["lower"] = float((alpha_one) ** (1 / ncl))
                out["upper"] = 1.0
            out["ci95"] = [out["lower"], out["upper"]]
            out["cp_eff_upper"] = out["upper"]
            out["flag"] = "degenerate_exact_cluster_bound"
            return out
        present = (mk > 0) | (xk > 0)
        jk = (X - xk[present]) / (M - mk[present])
        jk = jk[np.isfinite(jk)]
        d = jk.mean() - jk
        denom = (d ** 2).sum()
        a = (d ** 3).sum() / (6.0 * denom ** 1.5) if denom > 0 else 0.0
        frac = 0.5 * (np.mean(th < est) + np.mean(th <= est))
        z0 = ndtri(np.clip(frac, 1.0 / (len(th) + 1), 1 - 1.0 / (len(th) + 1)))

        def q(alpha):
            z = ndtri(alpha)
            adj = norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
            return float(np.quantile(th, adj))

        out["upper"] = q(1 - alpha_one)
        out["lower"] = q(alpha_one)
        out["ci95"] = [q(0.025), q(0.975)]
        x_eff = est * n_eff
        out["cp_eff_upper"] = float(beta_dist.ppf(1 - alpha_one, x_eff + 1, max(n_eff - x_eff, 1e-9)))
        out["deff"] = float(deff)
        out["accel"] = float(a)
        out["z0"] = float(z0)
        return out


def status(err: dict, bound: float, min_stops: int = 20) -> str:
    """The status of an error ratio from `ClusterBoot.ratio` against a bound."""
    if err["den"] < min_stops:
        return "FEW"
    if err["upper"] <= bound:
        return "PASS"
    if err["est"] <= bound:
        return "CONSISTENT"
    if err["lower"] > bound:
        return "REJECT"
    return "FAIL"


def expit_safe(x: np.ndarray) -> np.ndarray:
    """The logistic function, the inverse of the log-odds."""
    return expit(x)


# ------------------------------------------------------------------------------------------------ #
# The stored chains                                                                                #
# ------------------------------------------------------------------------------------------------ #

def load_four_scorer_chains(results_dir: Path, *, test_problems: int, problems_per_seed: int) -> list[dict]:
    """The 6,400 stored chains with their four scorers' step scores and their labels, one dict per chain.

    Reads `shared_chains/four_scorer_chains.jsonl.gz` and `shared_chains/four_scorer_labels.jsonl.gz` under
    `results_dir`. Each seed's problems are a draw of `problems_per_seed` of the `test_problems` GSM8K test problems
    (`draw_indices`); problem k of a seed is the k-th problem of its draw. `p` maps each scorer to its step scores.
    `y_v3` says whether the final answer is correct under the labels in `label_new` (None where the label is
    undecided). fold = seed; cluster = the problem's GSM8K test row, so a problem that
    both seeds drew is one cluster.
    """
    shared = Path(results_dir) / "shared_chains"
    v3 = {(int(r["seed"]), int(r["problem"]), int(r["chain"])): r
          for r in iter_jsonl(shared / "four_scorer_labels.jsonl.gz")}
    draws: dict[int, list[int]] = {}
    chains = []
    for cell in iter_jsonl(shared / "four_scorer_chains.jsonl.gz"):
        seed = int(cell["config"]["seed"])
        if seed not in draws:
            draws[seed] = draw_indices(test_problems, problems_per_seed, problems_per_seed, seed)
        for t in cell["trajectory"]:
            prob, ci = int(t["problem_idx"]), int(t["chain_idx"])
            lab = v3[(seed, prob, ci)]
            n = int(t["n_steps"])
            p = {s: np.asarray(t[s]["p_t"], dtype=float) for s in SCORERS}
            if any(len(v) != n for v in p.values()):
                msg = f"seed {seed} problem {prob} chain {ci}: p_t length differs from n_steps {n}"
                raise ValueError(msg)
            chains.append({"src": SOURCE, "seed": seed, "fold": seed, "problem": prob, "chain": ci,
                           "gsm_row": draws[seed][prob], "cluster": f"gsm8k_row{draws[seed][prob]}",
                           "n": n, "p": p, "y_v3": lab["label_new"],
                           "capped": bool(lab["capped"]), "n_tokens": int(lab["n_tokens"]),
                           "completion": t.get("completion")})
    return chains
