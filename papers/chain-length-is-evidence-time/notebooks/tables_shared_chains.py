"""Tables of the shared-chain studies, written as LaTeX ``tabular`` fragments.

``calibrated_stop`` reads ``results/problem_folds/calibrate_then_stop.json``: the three-parameter recalibration of
each reward model's summed step log-odds and step index, fitted on one fold of problems and applied to the other, and
the sequential test at delta = 0.05 on raw and recalibrated scores. The caption and label stay in the manuscript,
which inputs the fragment.
"""
from __future__ import annotations

import json
from pathlib import Path

TOP = "\\begin{tabular}{%s}\n\\toprule\n"
END = "\\bottomrule\n\\end{tabular}\n"

SCORERS = (("prm_a", "Skywork $1.5$B"), ("prm_b", "Skywork $7$B"), ("qwen_prm", "Qwen2.5-Math-PRM $7$B"),
           ("shepherd", "Math-Shepherd $7$B"))


def calibrated_stop(res: Path) -> str:
    """Slope b1 fitted on each fold of problems; mean stopping step, verdict accuracy and censored share, raw and
    recalibrated."""
    d = json.loads((res / "problem_folds" / "calibrate_then_stop.json").read_text())["new"]
    out = TOP % "lcccccccc"
    out += (" & \\multicolumn{2}{c}{Slope $b_1$} & \\multicolumn{2}{c}{Mean $T^\\star$} & "
            "\\multicolumn{2}{c}{Verdict accuracy} & \\multicolumn{2}{c}{Censored} \\\\\n"
            "Scorer & fit on fold 0 & fit on fold 1 & raw & calibrated & raw & calibrated & raw & calibrated \\\\\n"
            "\\midrule\n")
    for s, name in SCORERS:
        f, r, q = d[s]["fits"], d[s]["raw_r2_0.05"], d[s]["r2lr_0.05"]
        tl, th = q["mean_T_ci"]["ci95"]
        al, ah = q["acc_all_ci"]["ci95"]
        out += (f"{name} & ${f['fit_fold0']['b1']:.2f}$ & ${f['fit_fold1']['b1']:.2f}$ & "
                f"${r['mean_T']:.2f}$ & ${q['mean_T']:.2f}$ $[{tl:.2f}, {th:.2f}]$ & "
                f"${r['acc_all']['decided']:.3f}$ & ${q['acc_all']['decided']:.3f}$ $[{al:.3f}, {ah:.3f}]$ & "
                f"${r['censored']:.2f}$ & ${q['censored']:.2f}$ \\\\\n")
    return out + END


TABLES = {"calibrated_stop": calibrated_stop}


def write_all(res: Path, tabdir: Path) -> list[Path]:
    tabdir.mkdir(parents=True, exist_ok=True)
    out = []
    for name, fn in TABLES.items():
        p = tabdir / f"{name}.tex"
        p.write_text(fn(res))
        out.append(p)
    return out
