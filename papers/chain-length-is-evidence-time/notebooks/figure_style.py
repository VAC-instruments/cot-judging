"""Shared style for the paper's figures, so the figure set reads as one visual system.

Figures are drawn at the size they print (the article text block is 6.5 in wide) with 8 pt text, a serif face
close to the body font, the Okabe-Ito palette, one colour per reward model and one colour per policy across every
figure. ``save`` writes a PDF with no creation date, so a rerun writes the same bytes.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

TEXTWIDTH_IN = 6.5

OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "bluishgreen": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "reddishpurple": "#CC79A7",
    "grey": "#7F7F7F",
}

# One color per reward model (scorer), in every figure that shows scorers.
SCORER_COLOR = {
    "skywork-1.5b": OKABE_ITO["blue"],
    "skywork-7b": OKABE_ITO["vermillion"],
    "qwen-prm-7b": OKABE_ITO["bluishgreen"],
    "math-shepherd-7b": OKABE_ITO["reddishpurple"],
}
SCORER_NAME = {
    "skywork-1.5b": "Skywork 1.5B",
    "skywork-7b": "Skywork 7B",
    "qwen-prm-7b": "Qwen2.5-Math-PRM-7B",
    "math-shepherd-7b": "Math-Shepherd 7B",
}

# One color per policy or reference, in every figure that compares policies.
POLICY_COLOR = {
    "ledger": OKABE_ITO["blue"],
    "random-probed": OKABE_ITO["orange"],
    "random-unprobed": OKABE_ITO["grey"],
    "uniform": OKABE_ITO["skyblue"],
    "oracle": OKABE_ITO["black"],
    "best-of-n": OKABE_ITO["vermillion"],
    "fixed-length": OKABE_ITO["reddishpurple"],
}

# Training rewards in the dense-reward fine-tuning study. Distinct from the scorer colors; the terminal bonus
# shares the dense reward's color with a dashed line, since it reproduces the dense arm.
REWARD_COLOR = {
    "dense": OKABE_ITO["black"],
    "progress": OKABE_ITO["orange"],
    "outcome": OKABE_ITO["skyblue"],
    "terminal": OKABE_ITO["black"],
}
REWARD_STYLE = {"dense": ("-", "o", True), "progress": ("-", "o", True), "outcome": ("-", "o", True),
                "terminal": ("--", "o", False)}


def apply() -> None:
    """The house style: serif 8 pt text, thin spines, no frame on legends, tight bounding box."""
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def apply_default() -> None:
    """Matplotlib's own defaults, for the appendix figures drawn in that style."""
    mpl.rcdefaults()


def panel_label(ax, letter: str) -> None:
    """Bold (a), (b), ... at the top-left of a panel, outside the axes."""
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", ha="right", va="bottom")


def save(fig, path: Path, **kwargs) -> Path:
    """Write ``fig`` as a PDF with no creation date and close the figure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None}, **kwargs)
    plt.close(fig)
    return path
