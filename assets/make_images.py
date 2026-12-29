"""Draw the README images: the cover and the method diagram.

    python assets/make_images.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).parent
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def flow(path, steps, note):
    """Draw the method as a row of boxes. `steps` is a list of (title, detail)."""
    fig, ax = plt.subplots(figsize=(12, 2.9))
    n = len(steps)
    for i, (title, detail) in enumerate(steps):
        x = i * 1.0
        ax.add_patch(FancyBboxPatch((x, 0), 0.8, 1, boxstyle="round,pad=0,rounding_size=0.04", fc="#f3f7fd", ec=BLUE, lw=1.4))
        ax.text(x + 0.4, 0.8, title, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(x + 0.4, 0.38, detail, ha="center", va="center", fontsize=9.5, color=MUTED, linespacing=1.45)
        if i < n - 1:
            ax.annotate("", (x + 0.985, 0.5), (x + 0.815, 0.5), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.4})
    ax.text(0, -0.2, note, fontsize=10, color=MUTED, va="top")
    ax.set_xlim(-0.03, n - 0.17)
    ax.set_ylim(-0.38, 1.05)
    ax.axis("off")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cover(delay=12, tau=10.0):
    """One relevant cue, then distractors, then the reward. Traces follow the real formula."""
    steps = np.arange(16)
    relevant = steps == 1
    busy = (steps > 1) & (steps < 1 + delay)
    decay = np.exp(-1 / tau)
    fine = np.linspace(0, 15.6, 1000)

    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True, height_ratios=[1, 1.7], layout="constrained")
    ax = axes[0]
    ax.axhline(0, color="#c8c8c8", lw=1.2, zorder=0)
    ax.scatter(steps[relevant], [0], s=330, color=BLUE, zorder=3)
    ax.scatter(steps[busy], np.zeros(busy.sum()), s=120, color="#c8c8c8", zorder=3)
    ax.scatter([1 + delay], [0], s=420, marker="*", color=INK, zorder=3)
    ax.text(1, 0.5, "the choice that matters", ha="center", fontsize=11, color=INK)
    ax.text(1 + delay / 2, 0.5, "other cues and choices keep coming", ha="center", fontsize=11, color=MUTED)
    ax.text(1 + delay, 0.5, "the reward arrives", ha="center", fontsize=11, color=INK)
    ax.set_ylim(-0.5, 0.95)
    ax.axis("off")

    ax = axes[1]
    for s in steps[busy]:
        ax.plot(fine[fine >= s], decay ** (fine[fine >= s] - s), color=ORANGE, lw=1.4, alpha=0.75)
    right = decay ** (fine[fine >= 1] - 1)
    ax.plot(fine[fine >= 1], right, color=BLUE, lw=3)
    ax.axvline(1 + delay, color=INK, lw=1.2)
    at_reward = decay**delay
    ax.scatter([1 + delay], [at_reward], s=70, color=BLUE, edgecolor="white", zorder=4)
    ax.text(1.1, 0.5, "blue: memory of the\nchoice that matters", color=INK, fontsize=10.5)
    ax.text(13.15, 1.03, "orange: memories of the rest", color=INK, fontsize=10.5)
    ax.annotate(f"only {at_reward:.0%} is left\nwhen the reward comes", (1 + delay, at_reward), (13.7, 0.03), fontsize=10.5,
                va="bottom", color=INK, arrowprops={"arrowstyle": "-", "color": MUTED})
    ax.set_ylim(0, 1.14)
    ax.set_xlim(0, 16.2)
    ax.set_xticks(range(0, 16, 3))
    ax.set_xlabel("Time (steps)")
    ax.set_ylabel("Eligibility left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "cover.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cover()
    flow(
        HERE / "method.png",
        [
            ("Cue stream", "4 relevant cues,\n8 distractors,\none cue per step"),
            ("Small network", "10 shared inputs,\none layer of weights,\n3 actions"),
            ("Eligibility", "none, plain trace,\ngated trace, or oracle"),
            ("Late reward", "arrives 0 to 80\nsteps later"),
            ("Weight change", "learning rate x\nreward surprise x\neligibility"),
        ],
        "Only the eligibility step changes between rules.",
    )
