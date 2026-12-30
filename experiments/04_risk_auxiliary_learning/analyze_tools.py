"""Paired comparison of saved full-size runs (same bootstrap as analyze.py)."""

import numpy as np

import train as T


def compare_runs(d, first, second, size="full", draws=4000, level=95):
    """Mean of loss(second) - loss(first) on seen + unseen; positive means `first` is better."""
    rows = np.concatenate([d["ids"]["seen"], d["ids"]["unseen"]])
    _, index = np.unique(d["game"][rows], return_inverse=True)
    truth = d["y"].cpu().numpy()[rows]

    def losses(arm, weight):
        out = []
        for seed in range(T.SEEDS):
            r = np.load(T.RUNS / f"{arm}_{size}_{seed}_{weight}.npz")
            p = np.concatenate([r["seen_true"], r["unseen_true"]])
            loss = -np.log(np.clip(p[np.arange(len(rows)), truth], 1e-7, 1))
            out.append(np.bincount(index, loss) / np.bincount(index))
        return np.array(out)

    diff = losses(*second) - losses(*first)
    seeds, games = diff.shape
    rng = np.random.default_rng(0)
    boot = [diff[rng.integers(0, seeds, seeds)].mean(0)[rng.integers(0, games, games)].mean()
            for _ in range(draws)]
    tail = (100 - level) / 2
    return dict(gain=float(diff.mean()), low=float(np.percentile(boot, tail)),
                high=float(np.percentile(boot, 100 - tail)),
                seeds_in_favour=int((diff.mean(1) > 0).sum()))
