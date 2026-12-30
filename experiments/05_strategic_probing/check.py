"""Checks of the solver against brute force, closed forms and the negative controls."""

from functools import lru_cache


import game as G


def brute(g):
    """Optimal value computed on raw observation histories with Bayes' rule, no sufficient statistic."""
    @lru_cache(None)
    def value(history):
        if len(history) == g.n:
            return 0.0
        weight = {"T": 0.5, "P": 0.5}
        for action, signal in history:
            if signal is None:
                continue
            for t in weight:
                weight[t] *= g.rho if signal == t else 1 - g.rho
        b = weight["T"] / sum(weight.values())
        up = b * g.rho + (1 - b) * (1 - g.rho)
        best = -1.0
        for action, now, seen in ((0, 0.5 + g.kappa, g.leak), (1, 0.5 + g.delta * (2 * b - 1), 1.0),
                                  (2, 0.5 - g.delta * (2 * b - 1), 1.0)):
            later = seen * (up * value(history + ((action, "T"),))
                            + (1 - up) * value(history + ((action, "P"),)))
            if seen < 1:
                later += (1 - seen) * value(history + ((action, None),))
            best = max(best, now + later)
        return best
    return value(())


if __name__ == "__main__":
    for g in (G.Game(n=4), G.Game(n=4, leak=0.3), G.Game(n=5, kappa=0.1, rho=0.7)):
        assert abs(brute(g) - G.start_value(g)) < 1e-12, g
    print("solver matches brute force")
    for leak in (0.0, 0.3, 0.7):
        for rho in (0.65, 0.8, 0.95):
            exact, found = G.critical_cost_two_games(0.3, rho, leak), G.critical_cost(2, 0.3, rho, leak)
            assert abs(exact - found) < 1e-8, (leak, rho, exact, found)
    print("two-game threshold matches the closed form")
    # controls: probing must vanish
    assert not G.probes_at_start(G.Game(leak=1.0, kappa=1e-6)), "information arrives free"
    assert not G.probes_at_start(G.Game(rho=0.5, kappa=1e-6)), "signals carry nothing"
    assert not G.probes_at_start(G.Game(n=1, kappa=1e-6)), "no later game"
    print("controls: no probing when information is free, useless, or cannot be used")
