"""Draws study 1's main comparison from the numbers in FINDINGS.md. No games are played."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ["short (H=40)", "medium (H=150)", "long (H=400)", "game ply only"]
# mean, lower and upper 95% bounds: dynamic minus baseline, paired
SCORE = [(4.2, -2.3, 10.6), (4.2, -2.2, 10.6), (2.5, -3.6, 8.6), (4.7, -1.7, 10.9)]
MOVES = [(2.0, -2.0, 5.9), (-0.6, -4.7, 3.5), (-0.7, -4.0, 2.6), (-4.3, -8.6, 0.0)]

fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
for ax, rows, label in zip(axes, (SCORE, MOVES),
                           ("score difference (points)", "moves to win, both won")):
    for y, (mean, low, high) in enumerate(rows):
        ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt="o", color="#2a78d6", capsize=3)
    ax.axvline(0, color="#888", linewidth=1)
    ax.set_xlabel(label)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(range(len(BASELINES)), BASELINES)
axes[0].invert_yaxis()
fig.suptitle("Dynamic discounting minus each baseline (95% intervals)")
fig.tight_layout()
fig.savefig(ROOT / "figures" / "dynamic_discounting.png", dpi=170)
