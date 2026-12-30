"""
Analysis of experiment 1 (positions.py): tables and figures. Run with .venv (has matplotlib).

    .venv/bin/python experiments/03_risk_preference/analyze_positions.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"
LEVELS = ["1100", "1500", "1900"]
ALPHAS = [-2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2]
SOUND = 0.05  # a move losing no more than this objectively is "sound"
BLUE, GREY = "#2a78d6", "#8a8984"

data = json.loads((RESULTS / "positions.json").read_text())
out = {"positions": len(data), "moves": sum(len(p["rows"]) for p in data)}


def column(level, name):
    return np.array([r["by_opp"][level][name] for p in data for r in p["rows"]], float)


def total(m):
    return m["b_opp"] + m["b_us"]


DEFINITIONS = {
    "variance": lambda m: m["var"],
    "volatility": lambda m: m["vol"],
    "vulnerability (sum)": total,
}

# 1. Do the measures differ between the candidate moves of one position?
out["spread_within_position"] = {}
for name, f in DEFINITIONS.items():
    values = [[f(r["by_opp"]["1500"]) for r in p["rows"]] for p in data]
    spread = np.array([np.nanmax(v) - np.nanmin(v) for v in values])
    pooled = np.nanstd([x for v in values for x in v])
    out["spread_within_position"][name] = dict(
        median_range=float(np.median(spread)), pooled_sd=float(pooled),
        share_range_over_half_sd=float(np.mean(spread > pooled / 2)))

# 2. Redundancy with expected value, and with each other (opponent 1500).
v_star, regret = column("1500", "v_star"), np.concatenate(
    [[max(r["by_opp"]["1500"]["v_star"] for r in p["rows"]) - r["by_opp"]["1500"]["v_star"]
      for r in p["rows"]] for p in data])
columns = {"value": v_star, "regret": regret, "variance": column("1500", "var"),
           "volatility": column("1500", "vol"),
           "vulnerability": column("1500", "b_opp") + column("1500", "b_us"),
           "edge (b_opp - b_us)": column("1500", "b_opp") - column("1500", "b_us")}
good = ~np.isnan(columns["variance"])
names = list(columns)
corr = np.corrcoef(np.stack([columns[n][good] for n in names]))
out["correlation"] = {a: {b: round(float(corr[i, j]), 2) for j, b in enumerate(names)}
                      for i, a in enumerate(names)}
x = np.stack([v_star, v_star ** 2, np.ones_like(v_star)], 1)[good]
out["r2_explained_by_value"] = {}
for name in ("variance", "volatility", "vulnerability"):
    y = columns[name][good]
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    out["r2_explained_by_value"][name] = float(1 - residual.var() / y.var())


# 3. Does alpha change the chosen move, among sound moves only and among all candidates?
def choose(rows, level, alpha, risk, guard):
    top = max(r["by_opp"][level]["v_star"] for r in rows)
    pool = [r for r in rows if not guard or r["by_opp"][level]["v_star"] >= top - SOUND]
    score = lambda r: (r["by_opp"][level]["v_star"]
                       + (alpha * risk(r["by_opp"][level]) if alpha else 0.0))
    return max(pool, key=score)


out["alpha"] = {}
for name, risk in DEFINITIONS.items():
    safe = lambda m, f=risk: float(np.nan_to_num(f(m)))
    for guard in (True, False):
        table = {}
        for alpha in ALPHAS:
            changed, cost, edge = [], [], []
            for p in data:
                base = choose(p["rows"], "1500", 0, safe, guard)
                new = choose(p["rows"], "1500", alpha, safe, guard)
                a, b = base["by_opp"]["1500"], new["by_opp"]["1500"]
                changed.append(base is not new)
                cost.append(a["v_star"] - b["v_star"])
                edge.append(b["q2"] - a["q2"])
            table[str(alpha)] = dict(moves_changed=float(np.mean(changed)),
                                     objective_value_given_up=float(np.mean(cost)),
                                     change_in_two_ply_value=float(np.mean(edge)))
        out["alpha"][f"{name} ({'sound moves' if guard else 'all candidates'})"] = table

# 4. Opponent dependence: the measures, the chosen move, and the slope alpha(e).
out["by_opponent"] = {}
q_choice = {}
for level in LEVELS:
    opp, me = column(level, "b_opp"), column(level, "b_us")
    premium = column(level, "q2") - column(level, "v_star")  # what expectation adds to v*
    s = opp + me
    # within-position slope of the premium on total vulnerability: the "measured alpha"
    groups = np.repeat(np.arange(len(data)), [len(p["rows"]) for p in data])
    def centred(y):
        return y - (np.bincount(groups, y) / np.bincount(groups))[groups]
    xs, ys = centred(s), centred(premium)
    slope = float((xs @ ys) / (xs @ xs))
    boot, rng = [], np.random.default_rng(0)
    per = [(float(xs[groups == g] @ ys[groups == g]), float(xs[groups == g] @ xs[groups == g]))
           for g in range(len(data))]
    per = np.array(per)
    for _ in range(2000):
        pick = per[rng.integers(0, len(per), len(per))].sum(0)
        boot.append(pick[0] / pick[1])
    r2 = float(1 - np.var(ys - slope * xs) / np.var(ys))
    out["by_opponent"][level] = dict(
        mean_b_opp=float(opp.mean()), mean_b_us=float(me.mean()),
        alpha_hat=slope, alpha_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        r2_of_alpha_s=r2)
    q_choice[level] = [max(range(len(p["rows"])), key=lambda i: p["rows"][i]["by_opp"][level]["q2"])
                       for p in data]
ev_choice = [max(range(len(p["rows"])), key=lambda i: p["rows"][i]["by_opp"]["1500"]["v_star"])
             for p in data]
out["opponent_aware_choice"] = {
    "differs_from_objective_best": {e: float(np.mean(np.array(q_choice[e]) != ev_choice))
                                    for e in LEVELS},
    "differs_between_1100_and_1900": float(np.mean(np.array(q_choice["1100"]) != q_choice["1900"])),
}
gap = []
for i, p in enumerate(data):  # value lost against a 1100 by playing the 1900-optimal move
    rows = p["rows"]
    gap.append(rows[q_choice["1100"][i]]["by_opp"]["1100"]["q2"]
               - rows[q_choice["1900"][i]]["by_opp"]["1100"]["q2"])
out["opponent_aware_choice"]["mean_cost_of_wrong_rating"] = float(np.mean(gap))
(RESULTS / "positions_analysis.json").write_text(json.dumps(out, indent=1))

# ---------- figures ----------
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
for ax, name in zip(axes, ("variance", "volatility", "vulnerability")):
    ax.scatter(columns["value"][good], columns[name][good], s=4, alpha=.35, color=BLUE, lw=0)
    ax.set_title(f"{name}  (R² from value: {out['r2_explained_by_value'][name]:.2f})", fontsize=9)
    ax.set_xlabel("objective value of the move")
fig.tight_layout()
fig.savefig(FIGURES / "risk_vs_value.png", dpi=170)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for name, colour in zip(DEFINITIONS, ("#2a78d6", "#1baf7a", "#eda100")):
    table = out["alpha"][f"{name} (sound moves)"]
    for ax, key in zip(axes, ("moves_changed", "change_in_two_ply_value")):
        ax.plot(ALPHAS, [table[str(a)][key] for a in ALPHAS], marker="o", ms=4, lw=2,
                label=name, color=colour)
axes[0].set_title("share of positions where the move changes", fontsize=9)
axes[1].set_title("change in expected value vs a 1500 (two plies)", fontsize=9)
for ax in axes:
    ax.set_xlabel("alpha")
    ax.axvline(0, color=GREY, lw=.8)
axes[1].axhline(0, color=GREY, lw=.8)
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGURES / "alpha_sweep.png", dpi=170)

book = json.loads((RESULTS / "book.json").read_text())
order = sorted(book, key=lambda r: total(r["by_opp"]["1500"]))
fig, ax = plt.subplots(figsize=(8.5, 6))
y = np.arange(len(order))
ax.barh(y, [r["by_opp"]["1500"]["b_opp"] for r in order], color="#2a78d6",
        label="opponent's expected error")
ax.barh(y, [r["by_opp"]["1500"]["b_us"] for r in order],
        left=[r["by_opp"]["1500"]["b_opp"] for r in order], color="#eda100",
        edgecolor="white", label="our expected error")
ax.set_yticks(y, [f"{r['label']}  [{r['kind']}]" for r in order], fontsize=8)
ax.set_xlabel("win expectation at stake over the next two moves (1500 vs 1500)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGURES / "textbook_moves.png", dpi=170)

# calibration figure, if experiment 2 has run
path = RESULTS / "calibration.json"
if path.exists():
    cal = json.loads(path.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    pred = [b["predicted"] for b in cal["reliability"]]
    axes[0].plot([0, .8], [0, .8], color=GREY, lw=.8)
    axes[0].plot(pred, [b["observed"] for b in cal["reliability"]], marker="o", color=BLUE, lw=2)
    axes[0].set_xlabel("predicted chance of a blunder")
    axes[0].set_ylabel("observed share")
    axes[0].set_title("all 3,000 positions", fontsize=9)
    ratings = cal["contested"]["by_rating"]
    xs = np.arange(len(ratings))
    axes[1].plot(xs, [r["predicted"] for r in ratings.values()], marker="o", lw=2, color=BLUE,
                 label="predicted")
    axes[1].plot(xs, [r["observed"] for r in ratings.values()], marker="s", lw=2,
                 color="#eda100", label="observed")
    axes[1].set_xticks(xs, list(ratings), fontsize=8)
    axes[1].set_title("contested positions, by rating", fontsize=9)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "calibration.png", dpi=170)

print(json.dumps(out, indent=1))
for r in order[::-1]:
    m = r["by_opp"]["1500"]
    print(f"{r['label'][:38]:38s} {r['kind'][:14]:14s} v={m['v_star']:.2f} sum={total(m):.2f} "
          f"vol={m['vol']:.2f} var={m['var']:.2f} edge={m['b_opp'] - m['b_us']:+.2f}")
