"""
Re-measure each behaviour on the exact history tree (matches of 6 rounds) and switch off its
suspected cause. Run after experiments.py.   python experiments/07_depletable_information/verify.py
"""

import itertools
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import experiments as X
import solve as S

HERE = Path(__file__).resolve().parent
TOL, PER_BEHAVIOUR = S.TOL, 60
GRID = list(itertools.product([0.2, 0.5, 1.0], [0.7, 0.85, 0.95], [0.55, 0.65],
                              [(0.02, 0.1), (0.05, 0.05), (0.0, 0.15)], [0.15, 0.3, 0.45], [0.5, 0.75, 0.95]))


def setting(mu, ra, rs, costs, x, pi0):
    return S.P(mu=mu, ra=ra, rs=rs, cs=costs[0], ca=costs[1], X=x), pi0


def collect():
    """Flagged states from 6-round matches, as (params, t, belief, behaviour, chosen, rival)."""
    found = {k: [] for k in ("stop_then_act", "probe_before_exploit", "less_informative", "switch_type")}
    for g in GRID:
        p, pi0 = setting(*g)
        grid = S.Grid(p, 6, X.SIZE).solve()
        grid0 = S.Grid(replace(p, mu=0.0), 6, X.SIZE).solve()

        def record(t, b, a, q, r, idled, last, p=p):
            chosen = q[np.arange(len(a)), a]
            kind = S.KIND[a]
            masks = {"stop_then_act": [((a == 0) & (r[:, 5:].max(1) > 0.5 + p.kappa + TOL), None)]}
            q0 = grid0.at(b, 6 - t)
            masks["probe_before_exploit"] = [
                ((r[:, e] > 0.5 + p.kappa + TOL) & ((kind == 1) | (kind == 2)) & (chosen - q[:, e] > TOL)
                 & (q0[:, e] >= q0.max(1) - 1e-9), e) for e in S.EXPLOIT]
            masks["less_informative"] = [
                ((a == S.SUBTLE[i]) & (chosen - q[:, S.AGGRESSIVE[i]] > TOL), S.AGGRESSIVE[i]) for i in (0, 1)]
            switched = ((last == 1) & (kind == 2)) | ((last == 2) & (kind == 1))
            masks["switch_type"] = [(switched & (a == k), r_) for k, r_ in
                                    zip((1, 2, 3, 4), (3, 4, 1, 2))]
            for name, parts in masks.items():
                for mask, rival in parts:
                    if mask.any() and len(found[name]) < 3000:
                        i = int(np.flatnonzero(mask)[0])
                        found[name].append((p, t, b[i].copy(), int(a[i]), rival))

        X.simulate(p, 6, pi0, grid, grid0, "optimal", 300, record=record)
    return found


def exact_check(found):
    rng = np.random.default_rng(0)
    out = {}
    for name, states in found.items():
        began = time.time()
        picks = rng.permutation(len(states))[:PER_BEHAVIOUR] if states else []
        margins = []
        for i in picks:
            if time.time() - began > 40:
                break
            p, t, b, chosen, rival = states[i]
            q = S.exact_q(p, b[None], t, 6)[0]
            if name == "stop_then_act":  # safe must beat every other action strictly
                margins.append(float(q[0] - q[1:].max()))
            else:
                margins.append(float(q[chosen] - q[rival]) if q[chosen] > q.max() - 1e-6 else -1.0)
        out[name] = dict(flagged=len(states), rechecked=len(margins),
                         confirmed=int(sum(m > TOL for m in margins)),
                         largest_margin=max(margins, default=None))
        print(name, out[name], flush=True)
    return out


def frequency(changes, name, n=12, base=GRID):
    """Mean share of matches showing a behaviour, over the grid, with some rule changed."""
    shares = []
    for g in base:
        p, pi0 = setting(*g)
        p = replace(p, **changes(p))
        grid = S.Grid(p, n, 40).solve()
        grid0 = S.Grid(replace(p, mu=0.0), n, 40).solve()
        flags = X.simulate(p, n, pi0, grid, grid0, "optimal", 200)[1]
        shares.append(sum(flags[k] for k in name))
    return float(np.mean(shares))


def ablations():
    base = GRID[1::3]
    rules = {"as specified": lambda p: {},
             "subtle patches as much as aggressive": lambda p: dict(fs=p.fa),
             "probes never patch": lambda p: dict(fs=0.0, fa=0.0),
             "both probes cost the same": lambda p: dict(ca=p.cs),
             "same cost and same patching": lambda p: dict(ca=p.cs, fs=p.fa),
             "nothing is ever patched": lambda p: dict(mu=0.0)}
    names = {"probe_before_exploit": ["hold_patch"], "less_informative": ["less_informative"],
             "switch_type": ["subtle_to_aggressive", "aggressive_to_subtle"]}
    out = {}
    for rule, change in rules.items():
        out[rule] = {k: frequency(change, v, base=base) for k, v in names.items()}
        print(rule, {k: round(v, 3) for k, v in out[rule].items()}, flush=True)
    return out


if __name__ == "__main__":
    result = dict(exact=exact_check(collect()), ablations=ablations())
    (HERE / "verify.json").write_text(json.dumps(result, indent=1))
