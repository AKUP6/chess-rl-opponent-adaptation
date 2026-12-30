"""Toy: keep the tension or simplify, against an opponent of unknown type. Exact DP, illustrative."""
import numpy as np
a_w, a_s, b = 0.13, 0.047, 0.07     # opp blunder per move (weak, strong), own blunder
grid = np.linspace(0, 1, 20001)
ea = grid*a_w + (1-grid)*a_s
stay_w, stay_s = 1-a_w-b, 1-a_s-b
survive = grid*stay_w + (1-grid)*stay_s
nxt = grid*stay_w/survive
for p in (0.50, 0.55, 0.60):
    V = np.full_like(grid, p)
    for _ in range(3000):
        new = np.maximum(p, ea + survive*np.interp(nxt, grid, V))
        if np.max(np.abs(new-V)) < 1e-12: break
        V = new
    cont = ea + survive*np.interp(nxt, grid, V)
    out = []
    for prior in (0.2, 0.4, 0.6, 0.8, 0.95):
        pi, t = prior, 0
        while np.interp(pi, grid, cont) > p + 1e-9 and t < 500:
            pi = pi*(1-a_w-b)/(pi*(1-a_w-b)+(1-pi)*(1-a_s-b)); t += 1
        out.append((prior, t, round(float(np.interp(prior, grid, V)), 4)))
    print("simplify value p=%.2f  q_weak=%.3f q_strong=%.3f  (prior P(weak), moves of patience, value):" % (p, a_w/(a_w+b), a_s/(a_s+b)), out)
