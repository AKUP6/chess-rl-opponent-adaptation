"""
Checks, theory tests, parameter sweep and behaviour search for PREREG.md.

    python experiments/07_depletable_information/experiments.py        # writes results.json and figure.png
"""

import itertools
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

import solve as S

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "05_strategic_probing"))
import game as G  # noqa: E402  (the earlier two-action solver, used as a check)

TOL, SIZE = S.TOL, 60
BASE = S.P()


def oracle_value(p, n, pi0):
    """Told the weakness and whether it is patched. Returns value and whether it ever waits."""
    m, high = 0.5 + p.kappa, 0.5 + p.X
    value, waits = 0.0, False
    for k in range(1, n + 1):
        idle = m + value
        exploit = high + value - p.mu * p.ra * (value - m * (k - 1))
        waits |= p.X > p.kappa and idle > exploit + 1e-12
        value = max(idle, exploit)
    return value, waits  # the same for either side, so the prior does not matter


def simulate(p, n, pi0, grid, grid0, policy, episodes=1000, seed=1, record=None):
    """Play a policy on the belief process. Returns mean score and, for the optimal one, behaviours."""
    rng = np.random.default_rng(seed)
    p0 = replace(p, mu=0.0)
    like, patch = S.model(p)
    like0, patch0 = S.model(p0)
    b = np.tile([pi0, 1 - pi0, 0.0], (episodes, 1))
    b0 = b.copy()  # belief of the agent that thinks weaknesses are permanent
    total = np.zeros(episodes)
    rows = np.arange(episodes)
    m = 0.5 + p.kappa
    flags = {k: np.zeros(episodes, bool) for k in
             ("hold_safe", "hold_probe", "hold_patch", "less_informative", "idle_then_act",
              "subtle_to_aggressive", "aggressive_to_subtle")}
    idled, last_probe = np.zeros(episodes, bool), np.zeros(episodes, int)
    examples = []
    for t in range(n):
        left = n - t
        r = S.rewards(p, b)
        if policy == "myopic":
            a = r.argmax(1)
        else:
            q = grid.at(b, left) if policy == "optimal" else grid0.at(b0, left)
            near = q >= q.max(1, keepdims=True) - 1e-9
            near[:, S.SAFE] &= near[:, 1:].sum(1) == 0  # postpone idling when it is only a tie
            a = near.argmax(1)
        if policy == "optimal":
            chosen, last_probe_before = q[rows, a], last_probe
            kind = S.KIND[a]
            flags["idle_then_act"] |= idled & (kind != 0)
            idled |= kind == 0
            for side, exploit in enumerate(S.EXPLOIT):
                held = (r[:, exploit] > m + TOL) & (chosen - q[:, exploit] > TOL)
                flags["hold_safe"] |= held & (kind == 0)
                probe = held & ((kind == 1) | (kind == 2))
                flags["hold_probe"] |= probe
                if probe.any():
                    # same belief, but nothing can be patched from now on
                    q_perm = grid0.at(b[probe], left)
                    would = q_perm[:, exploit] >= q_perm.max(1) - 1e-9
                    index = np.flatnonzero(probe)[would]
                    flags["hold_patch"][index] = True
                    if len(index) and len(examples) < 3 and left <= 6:
                        i = index[0]
                        examples.append(dict(behaviour="hold_patch", t=t, belief=b[i].tolist(),
                                             chosen=int(a[i]), other=int(exploit),
                                             margin=float(chosen[i] - q[i, exploit])))
                subtle = (a == S.SUBTLE[side]) & (chosen - q[:, S.AGGRESSIVE[side]] > TOL)
                flags["less_informative"] |= subtle
            flags["subtle_to_aggressive"] |= (last_probe == 1) & (kind == 2)
            flags["aggressive_to_subtle"] |= (last_probe == 2) & (kind == 1)
            last_probe = np.where((kind == 1) | (kind == 2), kind, last_probe)
        if record is not None and policy == "optimal" and left <= 6:
            record(t, b, a, q, r, idled, last_probe_before)
        total += r[rows, a]
        joint = b[:, None, :] * like[a]
        y = (rng.random(episodes) < joint[:, 1].sum(1)).astype(int)
        for belief, l, w, idx in ((b, like, patch, True), (b0, like0, patch0, False)):
            j = belief * l[a, y]
            moved = j * w[a, y]
            j = j - moved
            j[:, 2] += moved.sum(1)
            j /= np.maximum(j.sum(1, keepdims=True), 1e-300)
            belief[:] = j
    if policy != "optimal":
        return float(total.mean()), None, examples
    return float(total.mean()), {k: float(v.mean()) for k, v in flags.items()}, examples


def run_setting(p, n, pi0, size=SIZE, episodes=1000):
    grid = S.Grid(p, n, size).solve()
    grid0 = S.Grid(replace(p, mu=0.0), n, size).solve()
    start = [pi0, 1 - pi0, 0.0]
    out = dict(n=n, pi0=pi0, **asdict(p))
    out["optimal"] = float(grid.at(start, n).max())
    _, out["behaviour"], examples = simulate(p, n, pi0, grid, grid0, "optimal", episodes)
    out["myopic"] = simulate(p, n, pi0, grid, grid0, "myopic", episodes)[0]
    out["permanent"] = simulate(p, n, pi0, grid, grid0, "permanent", episodes)[0]
    out["oracle"] = oracle_value(p, n, pi0)[0]
    return out, examples


def checks():
    report = {}
    # two actions, no patching: must reproduce the earlier solver
    p = S.P(mu=0.0, X=0.3, ra=0.8)
    value = S.exact_q(p, np.array([[0.5, 0.5, 0.0]]), 0, 6, allowed=[0, 5, 6]).max()
    old = G.start_value(G.Game(n=6, delta=0.3, kappa=0.05, rho=0.8))
    assert abs(value - old) < 1e-10, (value, old)
    # grid against exact
    errors = []
    for p in (BASE, S.P(mu=0.2, cs=0.0, ca=0.15), S.P(mu=1.0, X=0.45, ra=0.95), S.P(r0=0.6)):
        exact = S.exact_q(p, np.array([[0.5, 0.5, 0.0]]), 0, 5).max()
        errors.append(float(S.Grid(p, 5, SIZE).solve().at([0.5, 0.5, 0.0], 5).max() - exact))
    report["grid_minus_exact_n5"] = errors
    assert max(map(abs, errors)) < 0.02, errors
    return report


def theory():
    report = {}
    # P2: an oracle never waits
    cases = list(itertools.product([0.05, 0.3, 1.0], [0.1, 0.3, 0.45], [0.0, 0.05, 0.09], [2, 10, 100]))
    report["P2_oracle_ever_waits"] = sum(oracle_value(S.P(mu=mu, X=X, kappa=k), n, 1.0)[1]
                                         for mu, X, k, n in cases)
    # P1: forbidding any return from safe loses nothing (safe gives no signal)
    gaps = []
    for p in (BASE, S.P(mu=0.2, cs=0.0, ca=0.15), S.P(mu=1.0, X=0.45, ra=0.95)):
        grid = S.Grid(p, 12, SIZE).solve()
        stop = np.zeros(len(grid.b))
        for left in range(1, 13):
            later = (stop[grid.corner] * grid.weight).sum(-1)
            active = (grid.r + (grid.prob * later).sum(-1))[:, 1:].max(1)
            stop = np.maximum(active, left * (0.5 + p.kappa))
        gaps.append(float(np.max(grid.value - stop)))
    report["P1_value_of_returning_from_safe"] = gaps
    # P3: accuracy of the subtle probe, with the patch law tied to the crack or not
    for trigger in ("crack", "attempt"):
        values = []
        for rs in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            p = S.P(mu=1.0, fs=0.5, fa=0.6, cs=0.0, ca=0.3, rs=rs, trigger=trigger)
            values.append(float(S.exact_q(p, np.array([[0.5, 0.5, 0.0]]), 0, 5).max()))
        report[f"P3_value_by_subtle_accuracy_{trigger}"] = values
    return report


def stakes_test():
    """P5: one round worth three times the others, at each position of a 6-round match."""
    out = []
    for big in range(6):
        stakes = np.ones(6)
        stakes[big] = 3
        for mu in (0.2, 0.8):
            p = S.P(mu=mu)
            q = S.exact_q(p, np.array([[0.97, 0.03, 0.0]]), 0, 6, stakes)[0]
            out.append(dict(big_round=big + 1, mu=mu, first_action=S.NAMES[int(q.argmax())],
                            margin_over_exploit=float(q.max() - q[S.EXPLOIT[0]])))
    return out


def sweep():
    settings = list(itertools.product([3, 6, 12, 20], [0.0, 0.2, 0.5, 1.0], [0.7, 0.85, 0.95],
                                      [0.55, 0.65], [(0.02, 0.1), (0.05, 0.05), (0.0, 0.15)],
                                      [0.15, 0.3, 0.45], [0.5, 0.75, 0.95]))
    rows, examples, began = [], [], time.time()
    for i, (n, mu, ra, rs, (cs, ca), X, pi0) in enumerate(settings):
        if time.time() - began > 200:  # stay inside the five-minute budget
            break
        out, found = run_setting(S.P(mu=mu, ra=ra, rs=rs, cs=cs, ca=ca, X=X), n, pi0)
        rows.append(out)
        for e in found:
            e.update(n=n, pi0=pi0, p=dict(mu=mu, ra=ra, rs=rs, cs=cs, ca=ca, X=X))
            examples.append(e)
        if i % 400 == 0:
            print(f"{i}/{len(settings)} {time.time() - began:.0f}s", flush=True)
    return rows, examples, len(settings)


def confirm(examples, limit=40):
    """Re-measure each strict preference on the exact history tree."""
    best = sorted(examples, key=lambda e: -e["margin"])[:limit]
    for e in best:
        q = S.exact_q(S.P(**e["p"]), np.array([e["belief"]]), e["t"], e["n"])[0]
        e["exact_margin"] = float(q[e["chosen"]] - q[e["other"]])
        e["exact_optimal"] = S.NAMES[int(q.argmax())]
    return best


def main():
    out = dict(checks=checks())
    print("checks", out["checks"], flush=True)
    out["theory"] = theory()
    print("theory", json.dumps(out["theory"]), flush=True)
    out["stakes"] = stakes_test()
    rows, examples, planned = sweep()
    out["settings_run"], out["settings_planned"] = len(rows), planned
    out["confirmed"] = confirm(examples)
    out["rows"] = rows
    (HERE / "results.json").write_text(json.dumps(out))
    print("run", len(rows), "of", planned)


if __name__ == "__main__":
    main()
