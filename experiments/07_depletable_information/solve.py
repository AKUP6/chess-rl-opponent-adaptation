"""
The depletable-information game of PREREG.md (this folder), solved by dynamic programming.

Belief over (weak at T, weak at P, patched) is a point in the triangle. Two solvers:
    Grid   values on a lattice over the triangle with linear interpolation (long horizons, sweeps)
    exact  every history from the prior, no approximation (short horizons, used to confirm)
"""

from dataclasses import dataclass

import numpy as np

# action index: 0 safe, then (kind, side) with kind in subtle/aggressive/exploit and side in T/P
NAMES = ["safe", "subtle T", "subtle P", "aggressive T", "aggressive P", "exploit T", "exploit P"]
SAFE, SUBTLE, AGGRESSIVE, EXPLOIT = 0, (1, 2), (3, 4), (5, 6)
KIND = np.array([0, 1, 1, 2, 2, 3, 3])
TOL = 1e-3


@dataclass(frozen=True)
class P:
    mu: float = 0.5       # patch chance after an exploit cracks a live weakness
    X: float = 0.3        # exploit reward above / below 1/2
    kappa: float = 0.05   # safe reward above 1/2
    cs: float = 0.02      # immediate cost of a subtle probe (below safe)
    ca: float = 0.10      # immediate cost of an aggressive probe
    rs: float = 0.65      # accuracy of a subtle probe
    ra: float = 0.85      # accuracy of an aggressive probe and of an exploit
    r0: float = 0.5       # accuracy of the passive signal in safe play (0.5 = none)
    fs: float = 0.1       # patch chance of a subtle probe, as a fraction of mu
    fa: float = 0.5       # same for an aggressive probe
    trigger: str = "crack"  # "crack": only a successful hit can be patched; "attempt": any hit on it


def model(p):
    """like[a, y, s] = P(signal y, state s); patch[a, y, s] = chance s becomes patched."""
    like, patch = np.zeros((7, 2, 3)), np.zeros((7, 2, 3))
    # safe: y = 1 points at T
    like[SAFE, 1] = [p.r0, 1 - p.r0, 0.5]
    like[SAFE, 0] = 1 - like[SAFE, 1]
    for acc, factor, actions in ((p.rs, p.fs, SUBTLE), (p.ra, p.fa, AGGRESSIVE), (p.ra, 1.0, EXPLOIT)):
        for side, a in enumerate(actions):
            crack = np.full(3, 1 - acc)
            crack[side] = acc
            like[a, 1], like[a, 0] = crack, 1 - crack
            patch[a, 1, side] = factor * p.mu
            if p.trigger == "attempt":
                patch[a, 0, side] = factor * p.mu
    return like, patch


def rewards(p, b):
    """Expected immediate score [points, actions] for beliefs b [points, 3]."""
    out = np.empty((len(b), 7))
    out[:, SAFE] = 0.5 + p.kappa
    out[:, list(SUBTLE)] = 0.5 + p.kappa - p.cs
    out[:, list(AGGRESSIVE)] = 0.5 + p.kappa - p.ca
    for side, a in enumerate(EXPLOIT):
        out[:, a] = 0.5 - p.X + 2 * p.X * b[:, side]
    return out


def transition(like, patch, b):
    """P(signal) [points, a, y] and next belief [points, a, y, 3]."""
    joint = b[:, None, None, :] * like[None]
    moved = joint * patch[None]
    after = joint - moved
    after[..., 2] += moved.sum(-1)
    prob = joint.sum(-1)
    return prob, after / np.maximum(prob[..., None], 1e-300)


class Grid:
    def __init__(self, p, n, size=80):
        self.p, self.n, self.size = p, n, size
        i, j = np.meshgrid(np.arange(size + 1), np.arange(size + 1), indexing="ij")
        keep = i + j <= size
        self.index = np.full((size + 1, size + 1), -1)
        self.index[keep] = np.arange(keep.sum())
        self.b = np.stack([i[keep], j[keep], size - i[keep] - j[keep]], 1) / size
        self.r = rewards(p, self.b)
        like, patch = model(p)
        self.prob, after = transition(like, patch, self.b)
        self.corner, self.weight = self.locate(after)

    def locate(self, b):
        """Triangle corners and barycentric weights for beliefs [..., 3]."""
        x, y = b[..., 0] * self.size, b[..., 1] * self.size
        i = np.clip(np.floor(x + 1e-9).astype(int), 0, self.size - 1)
        j = np.clip(np.floor(y + 1e-9).astype(int), 0, self.size - 1 - i)
        u, v = np.clip(x - i, 0, 1), np.clip(y - j, 0, 1)
        upper = (u + v > 1) & (i + j < self.size - 1)
        c = np.stack([np.where(upper, self.index[i + 1, j + 1], self.index[i, j]),
                      self.index[i + 1, j], self.index[i, j + 1]], -1)
        w = np.where(upper[..., None],
                     np.stack([u + v - 1, 1 - v, 1 - u], -1),
                     np.stack([np.clip(1 - u - v, 0, 1), u, v], -1))
        assert (c >= 0).all()
        return c, w / w.sum(-1, keepdims=True)

    def solve(self, stakes=None, allowed=None):
        """Q[left] = [points, actions]. stakes[t] weights the t-th round (0 = first)."""
        stakes = np.ones(self.n) if stakes is None else np.asarray(stakes, float)
        value = np.zeros(len(self.b))
        self.q = [None]
        for left in range(1, self.n + 1):
            later = (value[self.corner] * self.weight).sum(-1)
            q = stakes[self.n - left] * self.r + (self.prob * later).sum(-1)
            if allowed is not None:
                q[:, [a for a in range(7) if a not in allowed]] = -np.inf
            self.q.append(q)
            value = q.max(1)
        self.value = value
        return self

    def at(self, b, left):
        c, w = self.locate(np.atleast_2d(b))
        return (self.q[left][c] * w[..., None]).sum(-2)


def exact_q(p, b, t, n, stakes=None, allowed=None):
    """Q [points, actions] at round t of n for beliefs b, over every future history. n <= 6."""
    stakes = np.ones(n) if stakes is None else np.asarray(stakes, float)
    like, patch = model(p)
    arms = [a for a in range(7) if allowed is None or a in allowed]
    q = np.full((len(b), 7), -np.inf)
    now = stakes[t] * rewards(p, b)
    q[:, arms] = now[:, arms]
    if t == n - 1:
        return q
    if p.r0 == 0.5 and SAFE in arms:  # silent safe play: same belief, one round later
        q[:, SAFE] += exact_q(p, b, t + 1, n, stakes, allowed).max(1)
        arms = arms[1:]
    prob, after = transition(like[arms], patch[arms], b)
    later = exact_q(p, after.reshape(-1, 3), t + 1, n, stakes, allowed).max(1)
    q[:, arms] += (prob * later.reshape(len(b), len(arms), 2)).sum(-1)
    return q
