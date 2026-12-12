"""Figure: fine-tuning with the dense log-odds reward against a progress reward, an outcome-only reward and a
terminal bonus, under the evidence reading.

Inputs: results/training/dense_reward_reanalysis.json (the re-analysis of the four arms: per arm, checkpoint and
seed, on the greedy held-out chains) and results/training/dense_reward_reanalysis_independent_port.json (its
independent port, which alone has the prefix rate on the first-four-steps recalibration).

Each panel and its reading:
- (a) greedy accuracy, scored against the gold answer on the chains whose label the answer checker could decide
  (third label version; undecided chains set aside): ``levels[<arm>|<step>|greedy].acc``.
- (b) tokens per chain: ``levels[...].tokens`` (no label or reading enters).
- (c) the cumulative stop of the 1.5B scorer at error level 0.2, read on the scorer recalibrated on each trained
  policy's whole chains (per-generator two-parameter recalibration, cross-fitted by problem): the mean stopping
  step over the chains the stop fires on, ``levels[...]["Tstop|P|0.2"]``.
- (d) the evidence rate over the first four steps, read on the 1.5B scorer recalibrated on the first four steps of
  each policy's chains: ``dense.readings.p.K4_Q.levels[<arm>|<step>]`` of the independent port.
- (e) change in the raw terminal score p_T from the first to the last checkpoint, under the training scorer
  (``levels[...].pT``), its 7B sibling (``levels[...].p7bT``) and two scorers of other families
  (``xfam.families[<scorer>].levels[<arm>|<step>].pT``); raw scores need no reading, and the terminal-bonus arm was
  not scored by the other families.
- (f) accuracy per 100 tokens over the decided chains: ``levels[...].apt_acc``.
Lines are seed means and bands the seed minimum and maximum (three seeds).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt

import figure_style as st

ARMS = ("dense", "progress", "outcome", "terminal")
STEPS = (0, 50, 100, 150, 200)
LABEL = {"dense": "dense log-odds reward", "progress": "progress reward", "outcome": "outcome only",
         "terminal": "terminal bonus only"}


def _num(x: float | None) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def _band(e: dict) -> tuple[float, float, float] | None:
    # A level has the seed mean and either the seed minimum and maximum or the per-seed values.
    m = _num(e.get("mean"))
    if m is None:
        return None
    if "min" in e:
        return m, e["min"], e["max"]
    return m, min(e["per_seed"]), max(e["per_seed"])


def load(res: Path) -> tuple[dict, dict]:
    d = json.loads((res / "training" / "dense_reward_reanalysis.json").read_text())
    port = json.loads((res / "training" / "dense_reward_reanalysis_independent_port.json").read_text())
    return d, port


def draw(res: Path, figdir: Path) -> Path:
    st.apply()
    d, port = load(res)
    lv = d["levels"]
    k4q = port["dense"]["readings"]["p"]["K4_Q"]["levels"]
    fig, axes = plt.subplots(2, 3, figsize=(st.TEXTWIDTH_IN, 4.1), layout="constrained")
    curves = [
        (axes[0, 0], lambda a, s: lv[f"{a}|{s}|greedy"]["acc"], "greedy accuracy", "a"),
        (axes[0, 1], lambda a, s: lv[f"{a}|{s}|greedy"]["tokens"], "tokens per chain", "b"),
        (axes[0, 2], lambda a, s: lv[f"{a}|{s}|greedy"]["Tstop|P|0.2"],
         "stopping step of the 1.5B\nscorer's test ($\\delta = 0.2$)", "c"),
        (axes[1, 0], lambda a, s: k4q[f"{a}|{s}"], "evidence rate over\nthe first four steps", "d"),
        (axes[1, 2], lambda a, s: lv[f"{a}|{s}|greedy"]["apt_acc"], "accuracy per 100 tokens", "f"),
    ]
    for ax, get, lab, letter in curves:
        for a in ARMS:
            pts = [(s, _band(get(a, s))) for s in STEPS]
            pts = [(s, b) for s, b in pts if b is not None]
            xs = [s for s, _ in pts]
            ls, mk, filled = st.REWARD_STYLE[a]
            ax.plot(xs, [b[0] for _, b in pts], ls, marker=mk, color=st.REWARD_COLOR[a], ms=2.8, lw=1.1,
                    label=LABEL[a], mfc=st.REWARD_COLOR[a] if filled else "white")
            ax.fill_between(xs, [b[1] for _, b in pts], [b[2] for _, b in pts], color=st.REWARD_COLOR[a], alpha=0.15,
                            lw=0)
        ax.set_xticks([0, 100, 200])
        ax.set_xlabel("GRPO step")
        ax.set_ylabel(lab)
        st.panel_label(ax, letter)

    # (e) change in the raw terminal score by scorer and reward: the last checkpoint's seed mean, minimum and maximum
    # less the first checkpoint's seed mean.
    ax = axes[1, 1]
    scorers = [("pT", "1.5B"), ("p7bT", "7B"), ("qwen_prm", "Qwen"), ("shepherd", "Shep.")]
    offs = {"dense": -0.22, "progress": -0.075, "outcome": 0.075, "terminal": 0.22}
    fam = d["xfam"]["families"]
    for j, (sk, _) in enumerate(scorers):
        for a in ARMS:
            if sk in ("pT", "p7bT"):
                c0, c1 = lv[f"{a}|0|greedy"][sk], lv[f"{a}|200|greedy"][sk]
            else:
                if f"{a}|200" not in fam[sk]["levels"]:
                    continue
                c0, c1 = fam[sk]["levels"][f"{a}|0"]["pT"], fam[sk]["levels"][f"{a}|200"]["pT"]
            v = c1["mean"] - c0["mean"]
            lo, hi = c1["min"] - c0["mean"], c1["max"] - c0["mean"]
            ax.errorbar(j + offs[a], v, yerr=[[v - lo], [hi - v]], fmt="o", color=st.REWARD_COLOR[a], ms=3.6,
                        mfc=st.REWARD_COLOR[a] if st.REWARD_STYLE[a][2] else "white", capsize=1.2, elinewidth=0.7)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(len(scorers)))
    ax.set_xticklabels([s[1] for s in scorers])
    ax.set_xlabel("scorer")
    ax.set_ylabel("change in terminal\nconfidence $p_T$")
    st.panel_label(ax, "e")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, handlelength=1.8, columnspacing=1.2)
    return st.save(fig, figdir / "dense_reward.pdf")
