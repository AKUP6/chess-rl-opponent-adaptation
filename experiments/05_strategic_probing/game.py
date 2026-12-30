"""
The probing game, solved exactly.

A match has N games. The opponent is weak at tactics (T) or at positional play (P), drawn 50/50 and
fixed for the match. Each game the agent picks
    safe      expected score 1/2 + kappa, whatever the type
    tactical  expected score 1/2 + delta if the type is T, 1/2 - delta if P
    position  the mirror image
An attacking game also shows whether the opponent cracked: a signal pointing at the true type with
probability rho. A safe game shows the same signal only with probability `leak` (passive evidence).
Scores are not observed during the match. There is no discounting and no information bonus.

All signals have the same strength, so the belief is a function of one integer k (signals for T
minus signals for P): P(T) = 1 / (1 + ((1 - rho) / rho) ** k).
"""

from dataclasses import dataclass

import numpy as np

SAFE, TACTICAL, POSITION = 0, 1, 2


@dataclass(frozen=True)
class Game:
    n: int = 10
    delta: float = 0.3
    kappa: float = 0.05
    rho: float = 0.8
    leak: float = 0.0

    def beliefs(self):
        k = np.arange(-self.n, self.n + 1)
        return 1 / (1 + ((1 - self.rho) / self.rho) ** k)

    def rewards(self):
        """[belief state, action] expected score."""
        b = self.beliefs()
        return np.stack([np.full_like(b, 0.5 + self.kappa),
                         0.5 + self.delta * (2 * b - 1),
                         0.5 - self.delta * (2 * b - 1)], 1)

    def up(self):
        """P(the next signal points at T), given a signal arrives."""
        b = self.beliefs()
        return b * self.rho + (1 - b) * (1 - self.rho)

    def seen(self):
        return np.array([self.leak, 1.0, 1.0])


def shifted(v, step):
    """v[k + step], clamped at the ends (which cannot be reached from k = 0 in time)."""
    i = np.clip(np.arange(len(v)) + step, 0, len(v) - 1)
    return v[i]


def backup(game, later):
    """Action values when `later` is the value of the remaining games."""
    up = game.up()
    informed = up * shifted(later, 1) + (1 - up) * shifted(later, -1)
    seen = game.seen()
    return game.rewards() + seen * informed[:, None] + (1 - seen) * later[:, None]


def solve(game, rule="bayes"):
    """Value [games left, state] and action table [games left, state] for a decision rule."""
    size = 2 * game.n + 1
    value = np.zeros((game.n + 1, size))
    action = np.zeros((game.n + 1, size), int)
    for left in range(1, game.n + 1):
        q = backup(game, value[left - 1])
        if rule == "bayes":
            a = q.argmax(1)  # ties go to safe
        elif rule == "certainty":  # best expected score now, using the current belief
            a = game.rewards().argmax(1)
        elif rule == "memoryless":
            a = np.zeros(size, int)
        action[left], value[left] = a, q[np.arange(size), a]
    return value, action


def oracle_value(game):
    return game.n * (0.5 + max(game.kappa, game.delta))


def start_value(game, rule="bayes"):
    return solve(game, rule)[0][game.n, game.n]


def probes_at_start(game):
    """Does the optimal agent attack at P(T) = 1/2, where safe scores more right now?"""
    return solve(game)[1][game.n, game.n] != SAFE


def critical_cost(n, delta, rho, leak=0.0):
    """Largest kappa at which the optimal agent still probes in the first game."""
    low, high = 0.0, delta
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if probes_at_start(Game(n, delta, mid, rho, leak)) else (low, mid)
    return low


def critical_cost_two_games(delta, rho, leak=0.0):
    """Closed form for N = 2 (derived in REPORT.md)."""
    return (1 - leak) * delta * (2 * rho - 1) / (2 - leak)


def probe_region(n, delta, kappa, rho, points=2001):
    """[games left, belief]: True where the optimal agent attacks although safe scores more now."""
    b = np.linspace(0, 1, points)
    up = b * rho + (1 - b) * (1 - rho)
    b_up = b * rho / up
    b_down = b * (1 - rho) / (1 - up)
    now = np.stack([np.full_like(b, 0.5 + kappa), 0.5 + delta * (2 * b - 1), 0.5 - delta * (2 * b - 1)])
    value = np.zeros_like(b)
    region = np.zeros((n + 1, points), bool)
    for left in range(1, n + 1):
        informed = up * np.interp(b_up, b, value) + (1 - up) * np.interp(b_down, b, value)
        q = now + np.stack([value, informed, informed])
        best = q.argmax(0)
        region[left] = (best != SAFE) & (now.argmax(0) == SAFE)
        value = q.max(0)
    return b, region
