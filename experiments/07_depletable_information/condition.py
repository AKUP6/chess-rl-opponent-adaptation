"""
The smallest case of "probe before exploiting": 2 rounds, weakness known to be at T, still live with
probability q. Closed form of REPORT.md checked against the exact solver, and the region drawn.
    python experiments/07_depletable_information/condition.py
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import solve as S

HERE = Path(__file__).resolve().parent


def later(p, q, acc, f):
    """Expected excess over safe play in round 2, after an action of accuracy acc and patch factor f."""
    crack = q * acc + (1 - q) * (1 - acc)
    after_crack = 2 * p.X * q * acc * (1 - f * p.mu) - crack * (p.X + p.kappa)
    after_none = 2 * p.X * q * (1 - acc) - (1 - crack) * (p.X + p.kappa)
    return max(after_crack, 0) + max(after_none, 0)


def closed_form(p, q):
    """Q(subtle) - Q(exploit) at round 1 of 2."""
    return (-p.cs + later(p, q, p.rs, p.fs)) - (2 * p.X * q - p.X - p.kappa + later(p, q, p.ra, 1.0))


def solved(p, q, n=2):
    values = S.exact_q(p, np.array([[q, 0.0, 1 - q]]), 0, n)[0]
    return values


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    worst, region = 0.0, 0
    for _ in range(3000):
        p = S.P(mu=rng.uniform(), X=rng.uniform(.1, .5), kappa=rng.uniform(0, .1), cs=rng.uniform(0, .1),
                rs=rng.uniform(.5, .8), ra=rng.uniform(.8, 1), fs=rng.uniform(0, 1))
        q = rng.uniform()
        v = solved(p, q)
        worst = max(worst, abs(closed_form(p, q) - (v[1] - v[5])))
        region += q > 0.5 + p.kappa / (2 * p.X) and closed_form(p, q) > S.TOL and v[1] >= v.max() - 1e-12
    print(f"closed form vs solver, largest error {worst:.1e}; random cases where it happens {region}/3000")

    qs, mus = np.linspace(0.55, 1, 46), np.linspace(0, 1, 41)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, n in zip(axes, (2, 6)):
        p = S.P(cs=0.0, ca=0.15, rs=0.65, ra=0.7, X=0.45, fs=0.1)
        gain = np.zeros((len(mus), len(qs)))
        for i, mu in enumerate(mus[:: 1 if n == 2 else 4]):
            for j, q in enumerate(qs[:: 1 if n == 2 else 3]):
                v = solved(S.P(**{**p.__dict__, "mu": float(mu)}), float(q), n)
                edge = max(v[1:5]) - v[5]
                profitable = q > 0.5 + p.kappa / (2 * p.X)
                if n == 2:
                    gain[i, j] = max(edge, 0) if profitable else 0
                else:
                    gain[i:i + 4, j:j + 3] = max(edge, 0) if profitable else 0
        image = ax.imshow(gain, origin="lower", aspect="auto", cmap="Blues", vmin=0,
                          extent=(qs[0], qs[-1], 0, 1))
        ax.set_title(f"{n} rounds: points gained by probing first", fontsize=9)
        ax.set_xlabel("probability the weakness is still there")
        ax.axvline(0.5 + p.kappa / (2 * p.X), color="#8a8984", ls="--", lw=.8)
        fig.colorbar(image, ax=ax, shrink=.85)
    axes[0].set_ylabel("patch chance after a successful exploit")
    fig.tight_layout()
    fig.savefig(HERE / "figure.png", dpi=170)

    import verify as V
    for name, change in (("probes patch as much as exploits", lambda p: dict(fs=1.0, fa=1.0)),):
        print(name, V.frequency(change, ["hold_patch"], base=V.GRID[1::3]))
