"""Figures from the exact solver and the saved diagnostics. python experiments/05_strategic_probing/figures.py"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

import game as G

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
INK, GREY, BLUE, ORANGE, GREEN = "#2b2a27", "#8a8984", "#2a78d6", "#eda100", "#1baf7a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=170)
    plt.close(fig)


# ---------- 1. where the optimal agent probes ----------
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, kappa in zip(axes, (0.03, 0.1, 0.18)):
    b, region = G.probe_region(30, 0.3, kappa, 0.8)
    b0 = 0.5 - kappa / 0.6, 0.5 + kappa / 0.6  # between these, safe scores more right now
    ax.imshow(region[1:], origin="lower", aspect="auto", extent=(0, 1, 0.5, 30.5),
              cmap=ListedColormap(["#ffffff", BLUE]), interpolation="nearest", vmin=0, vmax=1)
    for x in b0:
        ax.axvline(x, color=GREY, lw=.8, ls="--")
    ax.set_title(f"cost of probing {kappa:.2f}")
    ax.set_xlabel("belief that opponent is weak at tactics")
axes[0].set_ylabel("games left")
save(fig, "probe_region.png")

# ---------- 2. the probing threshold ----------
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
horizons = list(range(1, 31))
for rho, colour in ((0.65, GREEN), (0.8, BLUE), (0.95, ORANGE)):
    axes[0].plot(horizons, [G.critical_cost(n, 0.3, rho) for n in horizons], color=colour, lw=2,
                 label=f"signal accuracy {rho}")
for delta, colour in ((0.15, GREEN), (0.3, BLUE), (0.45, ORANGE)):
    axes[1].plot(horizons, [G.critical_cost(n, delta, 0.8) for n in horizons], color=colour, lw=2,
                 label=f"weakness size {delta}")
for leak, colour in ((0.0, BLUE), (0.3, ORANGE), (0.7, GREEN)):
    axes[2].plot(horizons, [G.critical_cost(n, 0.3, 0.8, leak) for n in horizons], color=colour, lw=2,
                 label=f"free-information rate {leak}")
for ax in axes:
    ax.set_xlabel("games in the match")
    ax.legend(frameon=False)
axes[0].set_ylabel("largest cost still worth paying")
save(fig, "threshold.png")

# ---------- 3 and 4. what reward-only learners do ----------
data = json.loads((HERE / "results" / "diagnostics.json").read_text())
traces = np.load(HERE / "results" / "traces.npz")
kappas, leaks = np.array(data["kappas"]), data["leaks"]
names = {"gd": "exact gradient", "entropy": "+ entropy bonus", "adam": "exact gradient, Adam",
         "sampled": "sampled, Adam, entropy"}
fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
for ax, (kind, title) in zip(axes, names.items()):
    probe = np.array(data["learners"][kind]["probe_prob"])
    image = ax.imshow(probe, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=1)
    for i, row in enumerate(data["bayes_probes"]):
        edge = sum(row) - 0.5
        ax.plot([edge, edge], [i - 0.5, i + 0.5], color=ORANGE, lw=2.5)
    ax.set_xticks(range(0, len(kappas), 3), [f"{k:.2f}" for k in kappas[::3]])
    ax.set_yticks(range(len(leaks)), leaks)
    ax.set_title(title)
    ax.set_xlabel("cost of probing")
axes[0].set_ylabel("free-information rate")
fig.colorbar(image, ax=axes, shrink=.85, label="P(probe in game 1) after training")
fig.savefig(OUT / "learned_vs_optimal.png", dpi=170, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
column = int(np.argmin(abs(kappas - 0.14)))
for ax, (kind, title) in zip(axes, names.items()):
    steps = traces[f"{kind}_step"]
    for leak, colour in ((0.0, BLUE), (0.1, ORANGE), (0.3, GREEN)):
        index = leaks.index(leak) * len(kappas) + column
        ax.plot(steps, traces[f"{kind}_probe"][:, :, index].mean(0), color=colour, lw=2,
                label=f"free-information rate {leak}")
    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel("updates")
axes[0].set_ylabel(f"P(probe), cost {kappas[column]:.2f}")
axes[0].legend(frameon=False)
save(fig, "learning_curves.png")
