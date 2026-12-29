"""Turn the saved numbers into the README figures and table.

    python -m late_rewards.plot
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

NAMES = {
    "oracle": "Oracle (knows the right step)",
    "gated": "Gated trace",
    "trace": "Plain trace",
    "immediate": "No memory",
}
COLORS = {"oracle": "#8a8a8a", "gated": "#257de0", "trace": "#f47230", "immediate": "#00b894"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
CHANCE = 100 / 3


def make_all(results="results"):
    results = Path(results)
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results / "delay.csv")
    df["success"] *= 100
    delays = sorted(df["delay"].unique())
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for rule in [r for r in NAMES if r in set(df["rule"])]:
        g = df[df["rule"] == rule].groupby("delay")["success"]
        x = range(len(delays))
        ax.plot(x, g.mean(), color=COLORS[rule], linewidth=2, marker="o", markersize=7, label=NAMES[rule])
        ax.fill_between(x, g.quantile(0.25), g.quantile(0.75), color=COLORS[rule], alpha=0.15, linewidth=0)
    ax.axhline(CHANCE, color="#8a8a8a", linewidth=1)
    ax.text(len(delays) - 1, CHANCE - 1, "chance", ha="right", va="top", color="#666666", fontsize=9)
    ax.set_xticks(range(len(delays)), delays)
    ax.set_ylim(0, 104)
    ax.set_xlabel("Reward delay (steps)")
    ax.set_ylabel("Correct choices on relevant cues (%)")
    ax.set_title("Line: mean over agents. Band: middle half of agents.", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig(figures / "delay.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    sweep = pd.read_csv(results / "tau_sweep.csv")
    rules = [r for r in ("trace", "gated") if r in set(sweep["rule"])]
    fig, axes = plt.subplots(1, len(rules), figsize=(5.4 * len(rules), 3.6), squeeze=False, layout="constrained")
    for ax, rule in zip(axes[0], rules):
        grid = sweep[sweep["rule"] == rule].pivot(index="tau", columns="delay", values="success") * 100
        image = ax.imshow(grid, cmap=BLUES, vmin=CHANCE, vmax=100, aspect="auto", origin="lower")
        ax.set_xticks(range(grid.shape[1]), grid.columns)
        ax.set_yticks(range(grid.shape[0]), grid.index)
        ax.set_xlabel("Reward delay (steps)")
        ax.set_ylabel("Trace time constant (steps)")
        ax.set_title(NAMES[rule], loc="left", fontsize=11)
        ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=axes[0], label="Correct choices (%)", shrink=0.9)
    fig.savefig(figures / "tau_sweep.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    table = df.pivot_table(index="rule", columns="delay", values="success").reindex([r for r in NAMES if r in set(df["rule"])])
    lines = ["| Rule | " + " | ".join(f"Delay {d}" for d in delays) + " |", "|---" * (len(delays) + 1) + "|"]
    lines += [f"| {NAMES[r]} | " + " | ".join(f"{v:.0f}%" for v in row) + " |" for r, row in zip(table.index, table.values)]
    (results / "table.md").write_text("\n".join(lines) + "\n")
    return figures


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    print(f"saved figures in {make_all(p.parse_args().results)}")
