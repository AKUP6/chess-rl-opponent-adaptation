"""Pre-registered analysis of match.py (see PREREG.md). Run with .venv."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "match"
rows = [json.loads(line) for line in (HERE / "results" / f"{TAG}.jsonl").read_text().splitlines()]
ARMS = ["ev", "alpha-1", "alpha-0.5", "alpha+0.5", "alpha+1", "fixed", "belief", "known"]
OPPONENTS = ["maia1100", "maia1500", "maia1900", "stockfish1320"]
positions = sorted({r["position"] for r in rows})
table = np.full((len(positions), len(ARMS), len(OPPONENTS)), np.nan)
for r in rows:
    table[positions.index(r["position"]), ARMS.index(r["arm"]), OPPONENTS.index(r["opponent"])] = r["score"]
assert not np.isnan(table).any(), "unbalanced results"
rng = np.random.default_rng(0)
draws = rng.integers(0, len(positions), (20000, len(positions)))


def interval(per_position, level=95):
    means = per_position[draws].mean(1)
    tail = (100 - level) / 2
    return [float(per_position.mean()), float(np.percentile(means, tail)),
            float(np.percentile(means, 100 - tail))]


def diff(a, b, opponents=slice(None)):
    return (table[:, ARMS.index(a)][:, opponents] - table[:, ARMS.index(b)][:, opponents]).reshape(
        len(positions), -1).mean(1)


out = {"games": len(rows), "positions": len(positions)}
out["score"] = {a: {o: float(table[:, i, j].mean()) for j, o in enumerate(OPPONENTS)} |
                {"all": float(table[:, i].mean())} for i, a in enumerate(ARMS)}
out["primary"] = {
    "known - ev (95%)": interval(diff("known", "ev")),
    "belief - fixed (95%)": interval(diff("belief", "fixed")),
    **{f"{a} - ev (98.75%)": interval(diff(a, "ev"), 98.75)
       for a in ("alpha-1", "alpha-0.5", "alpha+0.5", "alpha+1")}}
out["by_opponent_vs_ev (95%, exploratory)"] = {
    o: {a: interval(diff(a, "ev", [j])) for a in ARMS[1:]} for j, o in enumerate(OPPONENTS)}

# Best alpha per opponent, picked on one half of positions and scored on the other, so that the
# "adaptive alpha" is not credited for picking the luckiest arm.
alpha_arms = ["alpha-1", "alpha-0.5", "ev", "alpha+0.5", "alpha+1"]
gains, chosen = np.zeros(len(positions)), []
for fold in (0, 1):
    train, test = np.arange(len(positions)) % 2 != fold, np.arange(len(positions)) % 2 == fold
    for j, o in enumerate(OPPONENTS):
        best = max(alpha_arms, key=lambda a: table[train, ARMS.index(a), j].mean())
        chosen.append((o, best))
        gains[test] += (table[test, ARMS.index(best), j] - table[test, ARMS.index("known"), j]) / 4
out["cross_fitted_adaptive_alpha - known (95%)"] = interval(gains)
out["alpha_picked_per_opponent_in_each_half"] = chosen
out["behaviour"] = {a: {k: float(np.mean([r[k] for r in rows if r["arm"] == a]))
                        for k in ("S", "regret", "forcing", "moves")} for a in ARMS}
out["behaviour_note"] = "S and regret are measured with each arm's own assumed rating"
out["decided_before_move_cap"] = float(np.mean([r["ended"] for r in rows]))
out["belief_in_true_level_at_end"] = {
    o: float(np.mean([r["belief"][o[4:]] for r in rows if r["opponent"] == o and r["arm"] == "belief"]))
    for o in OPPONENTS[:3]}
d = diff("known", "ev")
out["pairs_sd_known_minus_ev"] = float(d.std())
out["positions_needed_for_80pct_power_at_2_points"] = int(np.ceil((2.8 * d.std() / 0.02) ** 2))
(HERE / "results" / f"{TAG}_analysis.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 5, figsize=(12, 3.6), sharey=True)
for ax, (title, which) in zip(axes, [("all opponents", slice(None))] +
                              [(o, [j]) for j, o in enumerate(OPPONENTS)]):
    for k, arm in enumerate(ARMS[1:]):
        m, low, high = interval(diff(arm, "ev", which))
        ax.errorbar(m * 100, k, xerr=[[(m - low) * 100], [(high - m) * 100]], fmt="o",
                    color="#2a78d6", capsize=2, ms=4)
    ax.axvline(0, color="#8a8984", lw=.8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("score points vs ev")
axes[0].set_yticks(range(len(ARMS) - 1), ARMS[1:])
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig(HERE / "figures" / f"{TAG}.png", dpi=170)
