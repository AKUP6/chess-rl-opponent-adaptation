"""
Stage 0 of PREREG.md: the opponent may fix a weakness once it is attacked. Solved exactly.

Hidden state: weak at T, weak at P, or fixed. Only attacks change the belief, so a belief is a
sequence of (attack, cracked) pairs: 4 ** depth of them, all enumerated.

    python experiments/06_adaptive_opponents/patching.py      # checks, grid, results/patching.json, figures/patching.png
"""

import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "05_strategic_probing"))
import game as G  # noqa: E402
DELTA, RHO, N_MAX, TIE = 0.3, 0.8, 10, 1e-9
KAPPAS = np.round(np.arange(0.02, 0.201, 0.03), 2)
MUS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
HORIZONS = range(3, 11)
SAFE = 0  # actions: 0 safe, 1 attack T, 2 attack P; hidden states: 0 weak T, 1 weak P, 2 fixed


@lru_cache(None)
def beliefs(mu):
    """Per depth: belief [4**d, 3], P(cracked) [4**d, 2] and attack scores [4**d, 2]."""
    levels, b = [], np.array([[0.5, 0.5, 0.0]])
    for depth in range(N_MAX):
        p_crack = np.stack([(1 - RHO) + (2 * RHO - 1) * b[:, a] for a in (0, 1)], 1)
        score = np.stack([0.5 - DELTA + 2 * DELTA * b[:, a] for a in (0, 1)], 1)
        levels.append((b, p_crack, score))
        if depth == N_MAX - 1:
            break
        children = np.zeros((len(b), 2, 2, 3))  # parent, attack, cracked, state
        for a in (0, 1):
            for cracked in (0, 1):
                like = np.full(3, 1 - RHO)
                like[a] = RHO
                joint = b * (like if cracked else 1 - like)
                joint[:, 2] += mu * joint[:, a]
                joint[:, a] *= 1 - mu
                children[:, a, cracked] = joint / joint.sum(1, keepdims=True)
        b = children.reshape(-1, 3)
    return levels


def action_values(levels, value, kappa, depth, left):
    """Q [4**depth, 3] with `left` games to play."""
    _, p_crack, score = levels[depth]
    q = np.empty((len(score), 3))
    q[:, SAFE] = 0.5 + kappa + value[depth][:, left - 1]
    later = (value[depth + 1][:, left - 1].reshape(-1, 2, 2) if left > 1
             else np.zeros((len(score), 2, 2)))
    q[:, 1:] = score + p_crack * later[:, :, 1] + (1 - p_crack) * later[:, :, 0]
    return q


def evaluate(mu, kappa, choose=None):
    """Values [4**depth, left] of the optimal policy, or of `choose(depth, left)` probabilities."""
    levels = beliefs(mu)
    value = [np.zeros((4 ** d, N_MAX - d + 1)) for d in range(N_MAX)]
    for depth in range(N_MAX - 1, -1, -1):
        for left in range(1, N_MAX - depth + 1):
            q = action_values(levels, value, kappa, depth, left)
            value[depth][:, left] = q.max(1) if choose is None else (choose(depth, left) * q).sum(1)
    return value


def best(q):
    """Which actions are optimal (ties included)."""
    return q >= q.max(1, keepdims=True) - TIE


def myopic_set(mu, kappa, depth):
    score = beliefs(mu)[depth][2]
    return best(np.column_stack([np.full(len(score), 0.5 + kappa), score]))


def analyse(kappa, mu, n, v_mu, v_0):
    """Follow optimal play and record where it differs from both comparators."""
    levels, levels0 = beliefs(mu), beliefs(0.0)
    mass = [np.zeros((4 ** d, 2)) for d in range(n)]  # [history, already differed]
    mass[0][0, 0] = 1
    ever, kinds, games_differing = 0.0, {}, 0.0
    for left in range(n, 0, -1):
        new = [np.zeros_like(m) for m in mass]
        for depth in range(0, n - left + 1):
            m = mass[depth]
            if not m.any():
                continue
            opt = best(action_values(levels, v_mu, kappa, depth, left))
            old = best(action_values(levels0, v_0, kappa, depth, left))
            now = myopic_set(mu, kappa, depth)
            differs = ~(opt & old).any(1) & ~(opt & now).any(1)
            total = m.sum(1)
            games_differing += total[differs].sum()
            if differs.any():
                for i in np.flatnonzero(differs & (total > 0)):
                    words = lambda s: "safe" if s[i, 0] else "attack"
                    key = f"optimal {words(opt)}, mu=0 {words(old)}, myopic {words(now)}"
                    kinds[key] = kinds.get(key, 0.0) + float(total[i])
            flow = m.copy()
            flow[differs] = np.stack([np.zeros(differs.sum()), total[differs]], 1)
            share = opt / opt.sum(1, keepdims=True)
            new[depth] += flow * share[:, :1]
            if depth + 1 < n:
                p = levels[depth][1]
                for a in (0, 1):
                    for cracked in (0, 1):
                        prob = share[:, 1 + a] * (p[:, a] if cracked else 1 - p[:, a])
                        new[depth + 1][a * 2 + cracked::4] += flow * prob[:, None]
            if left == 1:
                ever += (flow * share[:, :1])[:, 1].sum()
                ever += (flow[:, 1] * share[:, 1:].sum(1)).sum()
        mass = new
    return float(ever), float(games_differing), kinds


def policy_of(sets):
    return lambda depth, left: sets(depth, left) / sets(depth, left).sum(1, keepdims=True)


def brute(n, kappa, mu):
    """Optimal value from raw histories, summing over every hidden path. Independent of the above."""
    def step(weights, a, cracked):
        out = [0.0, 0.0, 0.0]
        for s, w in enumerate(weights):
            p = RHO if s == a else 1 - RHO
            w *= p if cracked else 1 - p
            if s == a:
                out[2] += w * mu
                out[s] += w * (1 - mu)
            else:
                out[s] += w
        return tuple(out)

    @lru_cache(None)
    def value(weights, left):
        if left == 0:
            return 0.0
        total = sum(weights)
        options = [0.5 + kappa + value(weights, left - 1)]
        for a in (0, 1):
            score = 0.5 - DELTA + 2 * DELTA * weights[a] / total
            later = 0.0
            for cracked in (0, 1):
                child = step(weights, a, cracked)
                later += sum(child) / total * value(child, left - 1)
            options.append(score + later)
        return max(options)

    return value((0.5, 0.5, 0.0), n)


def check():
    for kappa, mu in ((0.05, 0.3), (0.14, 1.0), (0.02, 0.05)):
        assert abs(brute(6, kappa, mu) - evaluate(mu, kappa)[0][0, 6]) < 1e-10, (kappa, mu)
    for kappa in (0.05, 0.14):
        value = evaluate(0.0, kappa)[0][0]
        for n in (2, 5, 10):
            assert abs(value[n] - G.start_value(G.Game(n=n, kappa=kappa))) < 1e-10, (kappa, n)
    print("checks passed: brute force (patching) and the original solver (mu = 0)", flush=True)


def main():
    check()
    began, cells, kinds_total = time.time(), [], {}
    for kappa in map(float, KAPPAS):
        v_0 = evaluate(0.0, kappa)
        old_policy = policy_of(lambda d, l: best(action_values(beliefs(0.0), v_0, kappa, d, l)))
        for mu in MUS:
            v_mu = evaluate(mu, kappa)
            v_old = evaluate(mu, kappa, old_policy)
            v_now = evaluate(mu, kappa, policy_of(lambda d, l: myopic_set(mu, kappa, d)))
            for n in HORIZONS:
                ever, games, kinds = analyse(kappa, mu, n, v_mu, v_0)
                for key, weight in kinds.items():
                    kinds_total[key] = kinds_total.get(key, 0.0) + weight
                opt, a, b = v_mu[0][0, n], v_old[0][0, n], v_now[0][0, n]
                cells.append(dict(kappa=kappa, mu=mu, n=n, p_match_differs=ever, games_differing=games,
                                  optimal=float(opt), mu0_policy=float(a), myopic=float(b),
                                  loss_of_better=float(opt - max(a, b))))
        print(f"kappa {kappa}: {time.time() - began:.0f}s", flush=True)
        time.sleep(3)
    counted = [c for c in cells if c["p_match_differs"] >= 0.10]
    loss = np.array([c["loss_of_better"] for c in cells])
    summary = dict(cells=len(cells), counted=len(counted), share=len(counted) / len(cells),
                   passes=len(counted) / len(cells) >= 0.10,
                   largest_p=max(c["p_match_differs"] for c in cells),
                   mean_loss=float(loss.mean()), max_loss=float(loss.max()),
                   cells_losing_005=int((loss > 0.05).sum()), differing_games_by_kind=kinds_total)
    (HERE / "results" / "patching.json").write_text(json.dumps(dict(summary=summary, cells=cells), indent=1))
    print(json.dumps(summary, indent=1))

    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    table = np.array([[next(c["loss_of_better"] for c in cells if c["n"] == 10 and c["mu"] == mu
                            and c["kappa"] == float(k)) for k in KAPPAS] for mu in MUS])
    image = ax.imshow(table, origin="lower", aspect="auto", cmap="Blues", vmin=0)
    ax.set_xticks(range(len(KAPPAS)), [f"{k:.2f}" for k in KAPPAS])
    ax.set_yticks(range(len(MUS)), MUS)
    ax.set_title("points lost by the better of the two simple policies (10 games)", fontsize=9)
    ax.set_xlabel("cost of probing")
    ax.set_ylabel("chance an attacked weakness is fixed")
    fig.colorbar(image, ax=ax, shrink=.85)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "patching.png", dpi=170)


if __name__ == "__main__":
    main()
