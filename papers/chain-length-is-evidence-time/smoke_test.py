"""Smoke test: the chain statistics behind the figures recover closed-form answers.

Each check compares the folder's own code with a value fixed in advance, not with a number recorded from an earlier
run:

1. The sequential-test boundary at confidence target delta = 0.05 is A = log((1 - delta) / delta) = log 19.
2. A chain whose reward model reports the same step probability p at every step accumulates the same evidence
   xi = log(p / (1 - p)) per step, so the two-sided test stops at T = ceil(A / xi) (Wald), with
   |S_T| = T * xi and the stopped evidence rate |S_T| / T = xi.
3. The per-step Bernoulli relative entropy to the indifference point 1/2 is p log(2p) + (1 - p) log(2(1 - p)),
   which is 0 at p = 1/2.
4. Numeric answer normalization reads '15.', '42.00', '1,200' and '0.50' as 15, 42, 1200 and 0.5, and a chain
   whose numeric answer '15.' meets the gold '15' is labeled correct.

Run it from this directory: ``python smoke_test.py``. Exit status 0 means every check passed.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "notebooks"))

import chain_labels  # noqa: E402
import two_scorer_chains as T  # noqa: E402


def main() -> int:
    failures = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(("ok   " if ok else "FAIL ") + name + ": " + detail)
        if not ok:
            failures.append(name)

    a = T.A_DELTA
    check("boundary", math.isclose(a, math.log(19.0), rel_tol=0, abs_tol=1e-12), f"A = {a:.12f}, log 19 = {math.log(19):.12f}")

    for p in (0.6, 0.75, 0.9):
        xi = math.log(p / (1 - p))
        n = 200
        s = T.chain_stats(np.full(n, p), a_delta=a)
        t_wald = math.ceil(a / xi - 1e-12)
        check(f"Wald stop at p={p}", s["T"] == t_wald and not s["censored"],
              f"T = {s['T']}, ceil(A/xi) = {t_wald}")
        check(f"stopped rate at p={p}", math.isclose(s["K_stop"], xi, rel_tol=1e-9),
              f"|S_T|/T = {s['K_stop']:.12f}, xi = {xi:.12f}")
        kl = p * math.log(2 * p) + (1 - p) * math.log(2 * (1 - p))
        check(f"Bernoulli KL at p={p}", math.isclose(s["k_mean"], kl, rel_tol=1e-9),
              f"{s['k_mean']:.12f} vs {kl:.12f}")
    half = T.chain_stats(np.full(10, 0.5), a_delta=a)
    check("no evidence at p=1/2", half["censored"] and half["k_mean"] == 0.0,
          f"censored = {half['censored']}, KL = {half['k_mean']}")

    for raw, want in (("15.", "15"), ("42.00", "42"), ("1,200", "1200"), ("0.50", "0.5")):
        got = chain_labels.norm_num(raw)
        check(f"normalize {raw!r}", got == want, f"{got!r}")
    got = chain_labels.relabel({"pred": "15.", "gold": "15", "final_correct": False})
    check("relabel a numeric answer", got is True, f"'15.' against gold '15': {got}")

    print(f"{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
