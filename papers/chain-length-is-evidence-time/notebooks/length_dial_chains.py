"""Loader for the forced-answer chains: forced answers at every length, the natural answer and the scorers' stops.

Each chain has the answer forced at every length t from 1 to min(n - 1, 16), its own answer, and the per-step
scores of the Skywork 1.5B and 7B reward models. Correctness is recomputed from the stored answer strings under
the numeric normalization ('52.' and '80.00' count as 52 and 80) for the natural answer and every forced answer.
``correct_at(c, t)`` is the accuracy of the answer emitted at length t.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from chain_labels import norm_num as _norm_num


A05 = float(np.log(0.95 / 0.05))

EPS = 1e-4

def load(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in gzip.open(path, "rt").read().splitlines() if line.strip()]
    chains = []
    for r in rows:
        if r.get("measurements", {}).get("substrate") != "real":
            continue
        seed = int(r["config"]["seed"])
        for t in r["trajectory"]:
            n = int(t["n_steps_split"])
            gold = _norm_num(str(t["gold"]))
            # correctness recomputed from the persisted prediction strings under one numeric normalization
            # ('52.' and '80.00' count as 52 and 80), for the natural answer and every forced answer
            forced = {int(k): (v["pred"] != "" and _norm_num(v["pred"]) == gold) for k, v in t["forced"].items()}
            c = {"seed": seed, "pid": 100000 * (seed + 1) + int(t["problem_idx"]), "n": n, "natural": (_norm_num(str(t["pred"])) == gold), "forced": forced,
                 "natural_persisted": bool(t["final_correct"])}
            for s in ("prm_a", "prm_b"):
                if s in t:
                    p = np.clip(np.asarray(t[s]["p_t"], float), EPS, 1 - EPS)
                    lo = np.log(p / (1 - p))
                    S = np.cumsum(lo)
                    hit = np.nonzero(np.abs(S) >= A05)[0]
                    c[s] = {"T": int(hit[0]) + 1 if hit.size else lo.size}
            chains.append(c)
    return chains

def correct_at(c: dict[str, Any], t: int) -> bool:
    if t >= c["n"]:
        return c["natural"]
    return c["forced"].get(t, c["natural"] if t >= c["n"] - 1 and (c["n"] - 1) not in c["forced"] else False)


