"""Chain-correctness labels recomputed from the stored answer strings.

Where a chain's stored prediction and gold answer are both numeric, `relabel` compares them as numbers under one
normalization, so '15.' or '42.00' matches a gold '15' or '42'. For every other chain it returns the stored per-chain
flag. `two_scorer_chains.py` labels its chains with `relabel`; `length_dial_chains.py` compares each natural and
forced answer with the gold answer under `norm_num`.
"""
from __future__ import annotations

from typing import Any


def norm_num(s: Any) -> str:
    """Canonical numeric string: '52.' -> '52', '80.00' -> '80', '1,200' -> '1200'; non-numbers pass through stripped."""
    s = str(s).strip().replace(",", "").rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return s
    # A digit run past ~309 digits parses to inf; such a string passes through like a non-number.
    if v != v or abs(v) == float("inf"):
        return s
    if v == int(v):
        return str(int(v))
    return ("%.6f" % v).rstrip("0").rstrip(".")


def _is_num(s: Any) -> bool:
    try:
        float(str(s).strip().replace(",", "").rstrip("."))
        return True
    except ValueError:
        return False


def is_correct(pred: Any, gold: Any) -> bool:
    p = norm_num(pred) if str(pred) != "" else ""
    return p != "" and p == norm_num(gold)


def relabel(t: dict[str, Any], pred_key: str = "pred") -> bool:
    """A chain record's correctness under the normalization.

    Overrides the stored flag only when both strings are numeric (the GSM8K case); a LaTeX answer keeps its stored
    label, since the numeric normalizer is the wrong instrument there.
    """
    if pred_key in t and "gold" in t and _is_num(t[pred_key]) and _is_num(t["gold"]):
        return is_correct(t[pred_key], t["gold"])
    return bool(t.get("final_correct", False))
