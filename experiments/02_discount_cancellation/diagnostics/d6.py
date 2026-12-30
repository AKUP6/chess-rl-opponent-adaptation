"""Toy, part 2: how much does belief-aware patience beat simpler rules? Exact evaluation."""
import numpy as np
a = np.array([0.13, 0.047]); b = 0.07
def value_of_waiting(prior_weak, p, T):
    """Expected score of 'keep tension for T moves, then take p'."""
    w = np.array([prior_weak, 1 - prior_weak]); s = 1 - a - b
    st = s ** T
    return float(w @ (a / (a + b) * (1 - st) + st * p))
def stop_updating(prior, p):
    """Re-estimate after each move, but plan with the averaged hazard."""
    pi, t = prior, 0
    while t < 2000:
        am = pi * a[0] + (1 - pi) * a[1]
        if am / (am + b) <= p: return t
        pi = pi * (1 - a[0] - b) / (pi * (1 - a[0] - b) + (1 - pi) * (1 - a[1] - b)); t += 1
    return t
worst = {"never update": 0, "update then average": 0}
print("p prior | optimal T value | update-then-average T value | never-update T value")
for p in (0.45, 0.50, 0.55, 0.60):
    for prior in np.linspace(0.05, 0.95, 19):
        vals = [value_of_waiting(prior, p, T) for T in range(0, 2001)]
        T_opt = int(np.argmax(vals)); best = vals[T_opt]
        Tu = stop_updating(prior, p); vu = value_of_waiting(prior, p, Tu)
        am = prior * a[0] + (1 - prior) * a[1]
        Tn = 2000 if am / (am + b) > p else 0; vn = value_of_waiting(prior, p, Tn)
        worst["update then average"] = max(worst["update then average"], best - vu)
        worst["never update"] = max(worst["never update"], best - vn)
        if p == 0.55 and round(prior, 2) in (0.4, 0.6, 0.8):
            print(p, round(float(prior), 2), "|", T_opt, round(best, 4), "|", Tu, round(vu, 4), "|", Tn, round(vn, 4))
print("largest score lost against optimal, over the grid:", {k: round(v, 4) for k, v in worst.items()})
