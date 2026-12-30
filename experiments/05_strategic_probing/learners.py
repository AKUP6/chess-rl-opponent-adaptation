"""
Cheap diagnostic: does reward-only policy gradient find the probing that the solver says is optimal?

No neural network. The learner is a table of softmax logits over (games left, belief state), so it is
handed a perfect Bayesian memory and only has to learn what to do with it. A recurrent network has to
learn the memory as well, so failures here are a lower bar than the real problem, not proof about it.

    gd       exact policy gradient, plain ascent
    entropy  exact gradient plus an entropy bonus of 0.01
    adam     exact gradient, Adam
    sampled  REINFORCE on sampled matches (win/loss rewards), batch 256, Adam, entropy 0.01,
             exact value function as the baseline

    python experiments/05_strategic_probing/learners.py        # writes results/diagnostics.json and results/traces.npz
"""

import json
import time
from pathlib import Path

import numpy as np

import game as G

HERE = Path(__file__).resolve().parent
KAPPAS = np.round(np.linspace(0.02, 0.24, 12), 3)
LEAKS = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.7])
N = 10
STEPS = {"gd": 40000, "entropy": 40000, "adam": 4000, "sampled": 4000}
RATE = {"gd": 1.0, "entropy": 1.0, "adam": 0.02, "sampled": 0.02}


class Batch:
    """Several games (same N, delta, rho) stacked so one array operation serves all of them."""

    def __init__(self, games):
        first = games[0]
        self.n, self.c, self.k = first.n, len(games), 2 * first.n + 1
        self.rho, self.delta = first.rho, first.delta
        self.r = np.stack([g.rewards() for g in games])                    # [c, k, a]
        self.seen = np.stack([g.seen() for g in games])[:, None, :]        # [c, 1, a]
        self.up = first.up()[None, :]                                      # [1, k]
        self.hi = np.minimum(np.arange(self.k) + 1, self.k - 1)
        self.lo = np.maximum(np.arange(self.k) - 1, 0)

    def evaluate(self, pi):
        """pi [c, n+1, k, a] -> action values q and state values v of that policy."""
        q = np.zeros_like(pi)
        v = np.zeros(pi.shape[:3])
        for left in range(1, self.n + 1):
            later = v[:, left - 1]
            informed = self.up * later[:, self.hi] + (1 - self.up) * later[:, self.lo]
            q[:, left] = self.r + self.seen * informed[..., None] + (1 - self.seen) * later[..., None]
            v[:, left] = (pi[:, left] * q[:, left]).sum(-1)
        return q, v

    def visits(self, pi):
        d = np.zeros(pi.shape[:3])
        d[:, self.n, self.n] = 1
        for left in range(self.n, 1, -1):
            flow = d[:, left, :, None] * pi[:, left]
            moved = (flow * self.seen).sum(-1)
            d[:, left - 1] = (flow * (1 - self.seen)).sum(-1)
            d[:, left - 1][:, self.hi[:-1]] += (moved * self.up)[:, :-1]
            d[:, left - 1][:, self.lo[1:]] += (moved * (1 - self.up))[:, 1:]
        return d


def softmax(theta):
    z = theta - theta.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def sampled_gradient(batch, pi, v, rng, episodes):
    """REINFORCE estimate from real trajectories: hidden type, noisy signals, win/loss rewards."""
    c, n = batch.c, batch.n
    weak_t = rng.random((c, episodes)) < 0.5
    k = np.full((c, episodes), n)
    rows = np.arange(c)[:, None]
    path = []
    for left in range(n, 0, -1):
        p = pi[rows, left, k]
        a = (rng.random((c, episodes))[..., None] > p.cumsum(-1)[..., :2]).sum(-1)
        edge = batch.delta * np.where(weak_t, 1, -1) * np.where(a == G.TACTICAL, 1, -1)
        safe = 0.5 + batch.r[:, n, G.SAFE] - 0.5  # safe score, per game
        win = rng.random((c, episodes)) < np.where(a == G.SAFE, safe[:, None], 0.5 + edge)
        path.append((left, k, a, p, win))
        seen = rng.random((c, episodes)) < batch.seen[rows, 0, a]
        towards_t = np.where(rng.random((c, episodes)) < batch.rho, weak_t, ~weak_t)
        k = k + seen * np.where(towards_t, 1, -1)
    grad = np.zeros_like(pi)
    to_go = np.zeros((c, episodes))
    for left, k, a, p, win in reversed(path):
        to_go = to_go + win
        adv = to_go - v[rows, left, k]
        score = np.eye(3)[a] - p
        index = (rows * batch.k + k).ravel()
        for j in range(3):
            total = np.bincount(index, (score[..., j] * adv).ravel(), c * batch.k)
            grad[:, left, :, j] = total.reshape(c, batch.k) / episodes
    return grad


def train(games, kind, seed=0, record=()):
    batch = Batch(games)
    theta = np.zeros((batch.c, batch.n + 1, batch.k, 3))
    m, s = np.zeros_like(theta), np.zeros_like(theta)
    rng = np.random.default_rng(seed)
    trace = []
    for step in range(1, STEPS[kind] + 1):
        pi = softmax(theta)
        q, v = batch.evaluate(pi)
        d = batch.visits(pi)
        if kind == "sampled":
            grad = sampled_gradient(batch, pi, v, rng, 256)
        else:
            grad = d[..., None] * pi * (q - v[..., None])
        if kind in ("entropy", "sampled"):
            logp = np.log(pi + 1e-300)
            grad += 0.01 * d[..., None] * pi * ((pi * logp).sum(-1, keepdims=True) - logp)
        if kind in ("adam", "sampled"):
            m = 0.9 * m + 0.1 * grad
            s = 0.999 * s + 0.001 * grad ** 2
            theta += RATE[kind] * (m / (1 - 0.9 ** step)) / (np.sqrt(s / (1 - 0.999 ** step)) + 1e-8)
        else:
            theta += RATE[kind] * grad
        if record and (step in record):
            trace.append((step, 1 - pi[:, batch.n, batch.n, G.SAFE], v[:, batch.n, batch.n]))
    pi = softmax(theta)
    _, v = batch.evaluate(pi)
    return 1 - pi[:, batch.n, batch.n, G.SAFE], v[:, batch.n, batch.n], trace


def main():
    (HERE / "results").mkdir(exist_ok=True)
    games = [G.Game(n=N, kappa=float(k), leak=float(l)) for l in LEAKS for k in KAPPAS]
    shape = (len(LEAKS), len(KAPPAS))
    best = np.array([G.start_value(g) for g in games])
    passive = np.array([G.start_value(g, "certainty") for g in games])
    optimal = np.array([G.probes_at_start(g) for g in games])
    out = {"kappas": KAPPAS.tolist(), "leaks": LEAKS.tolist(), "n": N,
           "bayes_value": best.reshape(shape).tolist(),
           "certainty_value": passive.reshape(shape).tolist(),
           "bayes_probes": optimal.reshape(shape).tolist(), "learners": {}}
    traces = {}
    record = sorted(set(np.unique(np.geomspace(1, 40000, 200).astype(int)).tolist()))
    for kind in STEPS:
        seeds = range(5) if kind == "sampled" else range(1)
        began = time.time()
        results = [train(games, kind, seed, record) for seed in seeds]
        probe = np.stack([r[0] for r in results])
        value = np.stack([r[1] for r in results])
        out["learners"][kind] = {
            "steps": STEPS[kind], "seeds": len(results),
            "probe_prob": probe.mean(0).reshape(shape).tolist(),
            "value": value.mean(0).reshape(shape).tolist(),
            "share_of_seeds_probing": (probe > 0.5).mean(0).reshape(shape).tolist(),
        }
        traces[f"{kind}_step"] = np.array([t[0] for t in results[0][2]])
        traces[f"{kind}_probe"] = np.stack([np.stack([t[1] for t in r[2]]) for r in results])
        traces[f"{kind}_value"] = np.stack([np.stack([t[2] for t in r[2]]) for r in results])
        print(f"{kind}: {time.time() - began:.0f}s", flush=True)
        time.sleep(5)  # let the machine cool
    (HERE / "results" / "diagnostics.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(HERE / "results" / "traces.npz", **traces)
    for kind, r in out["learners"].items():
        probe = np.array(r["probe_prob"])
        print(f"\n{kind}: P(probe in game 1); rows leak, columns kappa; * = optimal is to probe")
        for i, leak in enumerate(LEAKS):
            print(f"{leak:4.1f} " + " ".join(
                f"{probe[i, j]:.2f}{'*' if out['bayes_probes'][i][j] else ' '}" for j in range(len(KAPPAS))))


if __name__ == "__main__":
    main()
