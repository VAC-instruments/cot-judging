"""Figure: GRPO fine-tuning under four training rewards, by checkpoint, under the evidence reading.

Held-out greedy accuracy, tokens per chain, prefix evidence rate, cumulative-stop time and accuracy per hundred
tokens against the training step for the dense log-odds reward, the progress reward, the outcome-only reward and
the terminal bonus (seed means with min-max bands over three seeds); last panel, the change in the raw terminal
score under the training scorer and the held-out 7B scorer from the first to the last checkpoint. Pure plotter over
results/training/dense_reward_reanalysis.json and, for the prefix rate,
results/training/dense_reward_reanalysis_independent_port.json. Drawn in the house style at the text width, with the
reward colours and line styles of the study's other figure.

Each panel and its reading: accuracy and accuracy per hundred tokens are scored against the gold answer on the
chains whose label the answer checker could decide (third label version; undecided chains set aside),
``levels[<arm>|<step>|greedy].acc`` and ``.apt_acc``; tokens per chain need no label, ``.tokens``; the prefix
evidence rate is read on the 1.5B scorer recalibrated on the first four steps of each policy's chains,
``dense.readings.p.K4_Q.levels[<arm>|<step>]`` of the independent port; the cumulative stop is the 1.5B scorer's at
error level 0.2 on the scorer recalibrated on each policy's whole chains, as the mean stopping step over the chains
it fires on, ``levels[...]["Tstop|P|0.2"]``; the terminal scores are raw, ``levels[...].pT`` and ``.p7bT``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import figure_style as st  # noqa: E402

ARMS = ["dense", "progress", "outcome", "terminal"]
STEPS = [0, 50, 100, 150, 200]
LABEL = {"dense": "dense log-odds reward", "progress": "progress reward", "outcome": "outcome only",
         "terminal": "terminal bonus only"}

# The long titles wrap onto two lines at the printed width.
PANELS = [("acc", "greedy accuracy"), ("tokens", "mean tokens per chain"),
          ("K4_Q", "prefix evidence rate\n(first four steps)"),
          ("Tstop|P|0.2", "cumulative-stop time\n(steps, $\\delta = 0.2$)"),
          ("apt_acc", "accuracy per 100 tokens")]
BAR_TITLE = "change in terminal score,\nfirst to last checkpoint"
HATCH = "//"
NEUTRAL = st.OKABE_ITO["grey"]


def _tint(colour: str, f: float = 0.6) -> str:
    return to_hex(tuple(c + (1.0 - c) * f for c in to_rgb(colour)))


def _band(e: dict) -> tuple[float, float, float] | None:
    m = e.get("mean")
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return None
    if "min" in e:
        return m, e["min"], e["max"]
    return m, min(e["per_seed"]), max(e["per_seed"])


def _series(d: dict, port: dict) -> dict[str, dict[str, dict[int, tuple[float, float, float]]]]:
    lv = d["levels"]
    k4q = port["dense"]["readings"]["p"]["K4_Q"]["levels"]
    out: dict[str, dict[str, dict[int, tuple[float, float, float]]]] = {}
    for key, _ in PANELS:
        out[key] = {}
        for a in ARMS:
            got = {s: _band(k4q[f"{a}|{s}"] if key == "K4_Q" else lv[f"{a}|{s}|greedy"][key]) for s in STEPS}
            out[key][a] = {s: b for s, b in got.items() if b is not None}
    return out


def _figure(series: dict, delta: dict[str, tuple[float, float]], path: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(st.TEXTWIDTH_IN, 4.2), layout="constrained")
    for ax, (key, lab) in zip(axes.flat[:5], PANELS, strict=True):
        for a in ARMS:
            xs = sorted(series[key][a])
            m = [series[key][a][s][0] for s in xs]
            lo = [series[key][a][s][1] for s in xs]
            hi = [series[key][a][s][2] for s in xs]
            ls, mk, filled = st.REWARD_STYLE[a]
            ax.plot(xs, m, ls, marker=mk, color=st.REWARD_COLOR[a], ms=2.8, lw=1.1, label=LABEL[a],
                    mfc=st.REWARD_COLOR[a] if filled else "white")
            ax.fill_between(xs, lo, hi, color=st.REWARD_COLOR[a], alpha=0.15, lw=0)
        ax.set_xticks(STEPS)
        ax.set_xlabel("GRPO step")
        ax.set_title(lab)
        ax.grid(alpha=0.25, lw=0.4)
        ax.set_axisbelow(True)
    ax = axes.flat[5]
    xs = np.arange(len(ARMS))
    dtr = [delta[a][0] for a in ARMS]
    dho = [delta[a][1] for a in ARMS]
    for x, a, vt, vh in zip(xs, ARMS, dtr, dho, strict=True):
        col = st.REWARD_COLOR[a]
        ls, _, filled = st.REWARD_STYLE[a]
        # The arm drawn with open markers gets open bars, outlined in its line style.
        edge = {"edgecolor": col, "lw": 0.0} if filled else {"edgecolor": col, "lw": 0.8, "ls": ls}
        ax.bar(x - 0.18, vt, width=0.34, facecolor=col if filled else "white", **edge)
        ax.bar(x + 0.18, vh, width=0.34, facecolor=_tint(col) if filled else "white", lw=0.0)
        # The hatch is a separate unfilled layer. A hatch drawn with a face color fills every tile of the PDF
        # pattern, and the seams between tiles print as thin white lines across the bar.
        for p in ax.bar(x + 0.18, vh, width=0.34, facecolor="none", hatch=HATCH, **edge):
            p.set_hatch_linewidth(0.6)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL[a].replace(" ", "\n") for a in ARMS])
    ax.set_title(BAR_TITLE)
    ax.grid(alpha=0.25, lw=0.4, axis="y")
    ax.set_axisbelow(True)
    # Headroom above the tallest bar leaves room for the legend, so no bar runs under its text.
    ax.set_ylim(min(0.0, *dtr, *dho) * 1.1, max(0.0, *dtr, *dho) * 1.75)
    train = Patch(facecolor=NEUTRAL, lw=0.0)
    heldout = (Patch(facecolor=_tint(NEUTRAL), lw=0.0), Patch(facecolor="none", edgecolor=NEUTRAL, hatch=HATCH, lw=0.0))
    ax.legend([train, heldout], ["training PRM (1.5B)", "held-out PRM (7B)"], handler_map={tuple: HandlerTuple(ndivide=1)},
              loc="upper center", borderaxespad=0.3, borderpad=0.3, labelspacing=0.3, handlelength=1.4,
              handletextpad=0.5)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, handlelength=1.8, columnspacing=1.2)
    return st.save(fig, path)


def draw(res: Path, figdir: Path) -> Path:
    st.apply()
    d = json.loads((res / "training" / "dense_reward_reanalysis.json").read_text())
    port = json.loads((res / "training" / "dense_reward_reanalysis_independent_port.json").read_text())
    lv = d["levels"]
    # Change of the seed-mean raw terminal score from the first to the last checkpoint: training scorer, held-out 7B.
    delta = {a: tuple(lv[f"{a}|200|greedy"][k]["mean"] - lv[f"{a}|0|greedy"][k]["mean"] for k in ("pT", "p7bT"))
             for a in ARMS}
    return _figure(_series(d, port), delta, figdir / "dense_reward_finetune.pdf")
