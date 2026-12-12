"""Figure: each panel measures one instrument on real chains against a reference from the evidence ledger.

Inputs, one per panel:
- (a) results/shared_chains/four_scorer_chains.jsonl.gz and four_scorer_labels.jsonl.gz: the summed raw step log-odds
  of the smaller Skywork scorer on a seeded sample of chains with a decided label, colored by the label, with each
  chain's stop at the boundary log 19 (delta = 0.05). The worked chain, the first chain of the corpus, is drawn on top
  with the answer forced at its stop and the step at which its own answer first appears, both from
  results/stopping/length_dial_chains.jsonl.gz.
- (b) results/allocation/metering_reliability_demerged.json: the two variance components of the per-step relative
  entropy over the cached panel, which give the reliability R(m) of an m-step probe without labels, and the rank
  correlations with realized cost of a probe read on two set-aside chains and of the rate over all of a problem's
  chains (dashed line). The dotted curve is sqrt(R(m)), the probe's label-free fidelity to the rate.
- (c) results/allocation/budgeting_value_under_shift_demerged.json: the allocation sweep at a three-step probe over the
  350 problems of the cached panel, with the budget slack of the unprobed orders and of the orders that pay for the
  probe. The two vertical lines are the budgets at which each slack reaches zero.
- (d) results/training/dense_reward_reanalysis.json: the training scorer's terminal score (solid; dashed for the
  terminal bonus) and greedy accuracy (dotted) by reward and checkpoint, seed means, with each reward's emitted
  tokens per chain at step 200.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import evidence_reading as er
import figure_style as st

# Decided-label colors for the evidence-walk panel: the Okabe-Ito blue and vermillion already in the palette.
LABEL_COLOR = {True: st.OKABE_ITO["blue"], False: st.OKABE_ITO["vermillion"]}
DELTA_WALK = 0.05
ARMS = ("dense", "progress", "outcome", "terminal")
STEPS = (0, 50, 100, 150, 200)
ARM_LABEL = {"dense": "dense log-odds", "progress": "progress", "outcome": "outcome only",
             "terminal": "terminal bonus only"}
ALLOC = [
    ("oracle_cost", "difficulty oracle", st.POLICY_COLOR["oracle"], "-", None),
    ("random_order", "random order", st.POLICY_COLOR["random-unprobed"], "-", "s"),
    ("meter", "probe order, probe paid", st.POLICY_COLOR["ledger"], "-", "o"),
    ("random_order_probed", "random order, probe paid", st.POLICY_COLOR["random-probed"], "-", "^"),
]


def attenuation(res: Path) -> dict:
    cells = json.loads((res / "allocation" / "metering_reliability_demerged.json").read_text())["cells"]
    rel = cells["reliability_all"]
    split = cells["probelength_disjoint_k2"]
    rho_k = split["true_K"]["abs_rho"]
    rows = []
    for m in sorted(split["curve"], key=int):
        v = split["curve"][m]
        lo, hi = sorted(abs(x) for x in v["ci"])
        r = rel["s2b"] / (rel["s2b"] + rel["s2w"] / int(m))
        rows.append({"m": int(m), "observed": v["abs_rho"], "lo": lo, "hi": hi,
                     "predicted": math.sqrt(r) * rho_k, "fidelity": math.sqrt(r)})
    return {"s2b": rel["s2b"], "s2w": rel["s2w"], "rho_k": rho_k, "rows": rows}


def allocation(res: Path) -> dict:
    grid = json.loads((res / "allocation" / "budgeting_value_under_shift_demerged.json").read_text())
    grid = grid["cells"]["sweep_all"]["by_probe_depth"]["3"]["grid"]
    n = grid[0]["budget"] / grid[0]["budget_mult"]
    unprobed = grid[0]["budget_mult"] - grid[0]["slack_probe_free"] / n
    metered = grid[0]["budget_mult"] - grid[0]["slack_metered"] / n
    return {"grid": grid, "zero_slack_unprobed": unprobed, "zero_slack_metered": metered}


def terminal_score(res: Path) -> dict:
    return json.loads((res / "training" / "dense_reward_reanalysis.json").read_text())["levels"]


# ---------------------------------------------------------------------------------------------------------------- #
# The figure. Panel (a) draws real evidence walks under the smaller Skywork scorer, with the worked chain on top;  #
# the numbers of the worked chain are reported by ``numbers_worked_chain``.                                        #
# ---------------------------------------------------------------------------------------------------------------- #

WALK_SAMPLE = 60       # chains drawn for the walk panel, besides the worked chain
WALK_SEED = 0
WALK_STEP_CAP = 22     # steps shown on the x axis
ARM_ACC_COLOR = {"dense": st.OKABE_ITO["black"], "progress": st.OKABE_ITO["orange"],
                 "outcome": st.OKABE_ITO["skyblue"], "terminal": st.OKABE_ITO["black"]}


def evidence_walks(res: Path) -> dict:
    """The Skywork-1.5B summed raw step log-odds of a seeded sample of chains, the stop of each, their decided
    label, and the worked chain (the first chain of the corpus) with the answers it is forced to give."""
    shared = res / "shared_chains"
    labels = {}
    with gzip.open(shared / "four_scorer_labels.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            labels[(int(r["seed"]), int(r["problem"]), int(r["chain"]))] = r["label_new"]
    chains = []
    worked = None
    with gzip.open(shared / "four_scorer_chains.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            cell = json.loads(line)
            seed = int(cell["config"]["seed"])
            for t in cell["trajectory"]:
                key = (seed, int(t["problem_idx"]), int(t["chain_idx"]))
                s = np.cumsum(er.safe_logit(np.asarray(t["prm_a"]["p_t"], dtype=float)))
                lab = labels.get(key)
                hit = np.nonzero(np.abs(s) >= er.boundary(DELTA_WALK) - er.TOL)[0]
                rec = {"S": s, "label": lab, "T": int(hit[0]) + 1 if hit.size else None,
                       "gold": str(t["gold"]), "n": int(t["n_steps"])}
                if worked is None:
                    worked = {**rec, "key": key}
                chains.append(rec)
    rng = np.random.default_rng(WALK_SEED)
    # Sample from the chains with a decided label, skipping the worked chain (index 0); it is drawn on top.
    pool = [i for i in range(1, len(chains)) if chains[i]["label"] is not None]
    pick = rng.choice(pool, size=min(WALK_SAMPLE, len(pool)), replace=False)
    sample = [chains[i] for i in pick]

    # The answers the worked chain is forced to give, from the record of forced answers of the same chain.
    seed, prob, ci = worked["key"]
    forced = {}
    natural = None
    with gzip.open(res / "stopping" / "length_dial_chains.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if int(r["config"]["seed"]) != seed:
                continue
            for t in r["trajectory"]:
                if int(t["problem_idx"]) == prob and int(t["chain_idx"]) == ci:
                    forced = {int(k): v["pred"] for k, v in t["forced"].items()}
                    natural = str(t["pred"])
    worked["forced_at_stop"] = forced.get(worked["T"], "")
    worked["natural"] = natural
    worked["natural_step"] = min((k for k, a in forced.items() if a == natural and a != ""), default=worked["n"])
    return {"sample": sample, "worked": worked, "A": er.boundary(DELTA_WALK)}


def dense_rows(res: Path) -> dict:
    """Terminal score, greedy accuracy and emitted tokens by arm at each checkpoint."""
    lv = terminal_score(res)
    out = {}
    for a in ARMS:
        out[a] = {s: {"pT": lv[f"{a}|{s}|greedy"]["pT"]["mean"], "acc": lv[f"{a}|{s}|greedy"]["acc"]["mean"],
                      "tokens": lv[f"{a}|{s}|greedy"]["tokens"]["mean"]} for s in STEPS}
    return out


def draw_v2(res: Path, figdir: Path) -> Path:
    st.apply()
    fig, axes = plt.subplots(2, 2, figsize=(st.TEXTWIDTH_IN, 3.9), layout="constrained")
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # (a) the stop: real evidence walks, summed raw step log-odds against step, colored by the decided label.
    w = evidence_walks(res)
    A = w["A"]
    for ch in w["sample"]:
        s = ch["S"][:WALK_STEP_CAP]
        xs = np.arange(1, len(s) + 1)
        col = LABEL_COLOR[bool(ch["label"])]
        ax_a.plot(xs, s, "-", color=col, lw=0.6, alpha=0.3)
        if ch["T"] is not None and ch["T"] <= WALK_STEP_CAP:
            ax_a.plot(ch["T"], ch["S"][ch["T"] - 1], ".", color=col, ms=3.0, alpha=0.7)
    ax_a.axhline(A, color="#444444", lw=0.7, ls="--")
    ax_a.axhline(-A, color="#444444", lw=0.7, ls="--")
    bbox = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.82)
    ax_a.text(WALK_STEP_CAP, -A - 0.6, r"$\pm\log 19$ ($\delta{=}0.05$)", fontsize=7, ha="right", va="top",
              color="#444444", bbox=bbox)
    wc = w["worked"]
    ws = wc["S"][:WALK_STEP_CAP]
    ax_a.plot(np.arange(1, len(ws) + 1), ws, "-", color="black", lw=1.6, zorder=5)
    ax_a.plot(wc["T"], wc["S"][wc["T"] - 1], "o", color="black", ms=4.5, zorder=6)
    # The annotations name the bold line, so the legend keys only the two label colors and leaves the bold line clear.
    ax_a.annotate(f"worked chain stops at step {wc['T']}:\nforced answer “{wc['forced_at_stop']}” (wrong)",
                  xy=(wc["T"], wc["S"][wc["T"] - 1]), xytext=(4.6, -9.0), fontsize=7, ha="left", va="center",
                  bbox=bbox, zorder=7, arrowprops=dict(arrowstyle="->", lw=0.6, color="black"))
    ns = min(wc["natural_step"], WALK_STEP_CAP)
    ax_a.plot(ns, wc["S"][ns - 1], "s", color="black", ms=4.0, zorder=6)
    ax_a.annotate(f"own answer “{wc['natural']}” (correct)\nfirst appears at step {wc['natural_step']}",
                  xy=(ns, wc["S"][ns - 1]), xytext=(11.6, 29.0), fontsize=7, ha="left", va="top", bbox=bbox,
                  zorder=7, arrowprops=dict(arrowstyle="->", lw=0.6, color="black"))
    ax_a.set_xlim(1, WALK_STEP_CAP)
    ax_a.set_ylim(-13, 30)
    ax_a.set_yticks([-10, 0, 10, 20])
    ax_a.set_xlabel("step")
    ax_a.set_ylabel("summed raw step log-odds $S_t$")
    ax_a.set_title("the stop", fontsize=8)
    ax_a.legend(handles=[
        plt.Line2D([], [], color=LABEL_COLOR[True], lw=1.2, label="labeled correct"),
        plt.Line2D([], [], color=LABEL_COLOR[False], lw=1.2, label="labeled wrong"),
    ], loc="upper left", handlelength=1.4, borderaxespad=0.3, fontsize=7)
    st.panel_label(ax_a, "a")

    # (b) the meter: a probe's rank correlation with cost, the fidelity curve, and the full-rate reference.
    att = attenuation(res)
    m_fine = np.geomspace(2.5, 60, 200)
    r_fine = att["s2b"] / (att["s2b"] + att["s2w"] / m_fine)
    ax_b.plot(m_fine, np.sqrt(r_fine), ":", color=st.OKABE_ITO["grey"], lw=1.0)
    ax_b.text(60, 0.84, "fidelity to the rate $\\sqrt{R(m)}$", color=st.OKABE_ITO["grey"], fontsize=7.5, va="top",
              ha="right")
    ax_b.axhline(att["rho_k"], color="black", lw=0.8, ls="--")
    # The label sits above the highest interval, clear of every error bar.
    top = max(r["hi"] for r in att["rows"])
    ax_b.text(60, top + 0.02, "full rate over all a problem's chains", color="black", fontsize=7.5,
              va="bottom", ha="right")
    rows = att["rows"]
    ms = np.array([r["m"] for r in rows])
    ob = np.array([r["observed"] for r in rows])
    ax_b.errorbar(ms, ob, yerr=[ob - np.array([r["lo"] for r in rows]), np.array([r["hi"] for r in rows]) - ob],
                  fmt="o", color=st.POLICY_COLOR["ledger"], ms=3.2, capsize=1.0, elinewidth=0.7)
    ax_b.text(60, 0.26, "probe read on two set-aside chains", color=st.POLICY_COLOR["ledger"], fontsize=7.5,
              va="bottom", ha="right")
    ax_b.set_xscale("log")
    ax_b.set_xticks([3, 5, 10, 25, 50])
    ax_b.set_xticklabels(["3", "5", "10", "25", "50"])
    ax_b.minorticks_off()
    ax_b.set_xlim(2.4, 65)
    ax_b.set_ylim(0.2, 1.02)
    ax_b.set_xlabel("probe length $m$ (steps)")
    ax_b.set_ylabel("rank correlation with cost")
    ax_b.set_title("the meter", fontsize=8)
    st.panel_label(ax_b, "b")

    # (c) the allocator: solved fraction against budget, with the two zero-slack budgets.
    al = allocation(res)
    grid = al["grid"]
    bn = [r["budget_mult"] for r in grid]
    for key, label, color, ls, mk in ALLOC:
        ax_c.plot(bn, [r[key] for r in grid], ls, color=color, marker=mk, label=label,
                  markersize=3.0 if mk else None, lw=1.0)
    # The zero-slack lines stop below the legend, and their labels sit in a margin below zero, clear of the curves.
    lo_c, hi_c = -0.11, 0.86
    for x, lab, side in ((al["zero_slack_unprobed"], "zero slack,\nunprobed", "right"),
                         (al["zero_slack_metered"], "zero slack,\nprobe paid", "left")):
        ax_c.axvline(x, ymax=(0.62 - lo_c) / (hi_c - lo_c), color="#555555", lw=0.7, ls=":")
        ax_c.text(x / 1.04 if side == "right" else x * 1.04, lo_c + 0.015, lab, fontsize=7.5, color="#444444",
                  va="bottom", ha=side)
    ax_c.set_xscale("log")
    ax_c.set_xticks([2, 4, 8, 16, 40])
    ax_c.set_xticklabels(["2", "4", "8", "16", "40"])
    ax_c.minorticks_off()
    ax_c.set_xlabel("budget per problem $B/N$ (steps)")
    ax_c.set_ylabel("fraction of problems solved")
    ax_c.set_ylim(lo_c, hi_c)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_c.set_title("the allocator", fontsize=8)
    ax_c.legend(loc="upper left", ncol=2, handlelength=1.6, columnspacing=1.0, borderaxespad=0.3, fontsize=7)
    st.panel_label(ax_c, "c")

    # (d) the dense reward: terminal score under each reward, with greedy accuracy on a second axis and the tokens at
    # the last step.
    rows_d = dense_rows(res)
    ax_d2 = ax_d.twinx()
    for a in ARMS:
        ls, mk, filled = st.REWARD_STYLE[a]
        color = st.REWARD_COLOR[a]
        pT = [rows_d[a][s]["pT"] for s in STEPS]
        acc = [rows_d[a][s]["acc"] for s in STEPS]
        ax_d.plot(STEPS, pT, ls, marker=mk, color=color, ms=2.8, lw=1.1, label=ARM_LABEL[a],
                  mfc=color if filled else "white")
        ax_d2.plot(STEPS, acc, ":", color=ARM_ACC_COLOR[a], lw=0.9, alpha=0.8)
    # Emitted tokens per chain at the last checkpoint, two by two in the free space below the curves.
    tok = sorted(((rows_d[a][200]["tokens"], a) for a in ARMS), reverse=True)
    for i, (tk, a) in enumerate(tok):
        ax_d.text(62 + 70 * (i % 2), 0.33 - 0.08 * (i // 2), f"{ARM_LABEL[a].split(' ')[0]}: {tk:.0f} tok",
                  fontsize=6.5, color=st.REWARD_COLOR[a], ha="left", va="center")
    # Both axes share one range, so the legend sits above every curve and the tokens below.
    ax_d.set_xlim(0, 200)
    ax_d.set_xticks([0, 50, 100, 150, 200])
    for ax in (ax_d, ax_d2):
        ax.set_ylim(0.2, 1.08)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_xlabel("GRPO step")
    ax_d.set_ylabel("terminal score $p_T$ (solid)")
    ax_d2.set_ylabel("greedy accuracy (dotted)", color="#333333")
    ax_d.set_title("the dense reward", fontsize=8)
    ax_d.legend(loc="upper left", ncol=2, handlelength=1.6, columnspacing=1.0, borderaxespad=0.3, fontsize=6.5)
    st.panel_label(ax_d, "d")

    return st.save(fig, figdir / "instruments_summary_v2.pdf")
