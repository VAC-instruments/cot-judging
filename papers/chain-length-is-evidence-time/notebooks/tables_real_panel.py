"""The real-LM panel table, written as a LaTeX ``tabular`` fragment.

It reads ``results/intrinsic_time/real_panel_ledger.json`` (the ledger accounted over the cached panel, by dataset)
and ``results/intrinsic_time/real_panel_generation_cells.jsonl`` (one row per generator configuration). The caption
and label stay in the manuscript, which inputs the fragment.
"""
from __future__ import annotations

import json
from pathlib import Path

LM_LABEL = {"Qwen/Qwen2.5-1.5B": "Qwen2.5-1.5B", "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct"}
GSM8K_GENERATORS = ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-1.5B")


def _ledger(res: Path) -> dict:
    rows = json.loads((res / "intrinsic_time" / "real_panel_ledger.json").read_text())["grid_rows"]
    return {r["dataset"]: r for r in rows}


def _cells(res: Path) -> list[dict]:
    text = (res / "intrinsic_time" / "real_panel_generation_cells.jsonl").read_text()
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def real_panel_profile(res: Path) -> str:
    """Per dataset: chains, mean emitted chain length, mean total intrinsic time, the first decile's share of it and
    the positivity rate. The pooled GSM8K row is split by generator for chain count, length and first-decile share."""
    led = _ledger(res)
    cells = _cells(res)
    out = "\\begin{tabular}{llccccc}\n\\toprule\n"
    out += ("Base LM & Data & Chains & $\\overline{\\mathrm{len}}$ & $\\overline{\\Tau}$ & 1st-decile $Q$ share & "
            "positivity \\\\\n\\midrule\n")

    g = led["gsm8k"]
    out += (f"Both generators (pooled) & GSM8K & ${g['n_chains']}$ & ${g['mean_chain_len']:.1f}$ & "
            f"${g['mean_tau']:.3f}$ & ${g['frac_tau_per_decile'][0]:.3f}$ & ${g['positivity_rate']:.3f}$ \\\\\n")
    for lm in GSM8K_GENERATORS:
        c = next(c for c in cells if c["config"]["dataset"] == "gsm8k" and c["config"]["base_model"] == lm)
        cf, m = c["config"], c["measurements"]
        out += (f"\\quad {LM_LABEL[lm]} & GSM8K & ${cf['n_problems']}\\times{cf['n_chains']}$ & "
                f"${m['mean_chain_len']:.1f}$ & -- & ${m['frac_tau_per_decile'][0]:.3f}$ & -- \\\\\n")

    c = next(c for c in cells if c["config"]["dataset"] == "math")
    cf, mm = c["config"], led["math"]
    out += (f"{LM_LABEL[cf['base_model']]} & MATH & ${cf['n_problems']}\\times{cf['n_chains']}$ & "
            f"${mm['mean_chain_len']:.1f}$ & ${mm['mean_tau']:.3f}$ & ${mm['frac_tau_per_decile'][0]:.3f}$ & "
            f"${mm['positivity_rate']:.3f}$ \\\\\n")
    return out + "\\bottomrule\n\\end{tabular}\n"


TABLES = {
    "real_panel_profile": real_panel_profile,
}


def write_all(res: Path, tabdir: Path) -> list[Path]:
    tabdir.mkdir(parents=True, exist_ok=True)
    out = []
    for name, fn in TABLES.items():
        p = tabdir / f"{name}.tex"
        p.write_text(fn(res))
        out.append(p)
    return out
