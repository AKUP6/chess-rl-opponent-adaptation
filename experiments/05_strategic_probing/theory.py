"""
The two-number learner of REPORT.md section 6 (two games, no leak): p = P(probe), q = P(act on what
was seen). Integrate its gradient flow and compare the lowest p with the closed form

    alpha_min + exp(alpha_min) = a0 + exp(a0) - (F(b0) - F(logit q*)),
    F(b) = (1 - 2 q*) b + (1 - q*) exp(b) + q* exp(-b),     q* = kappa / G.

    python experiments/05_strategic_probing/theory.py
"""

import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def closed_form(q_star, q0, p0=0.5):
    a0, b0 = np.log(p0 / (1 - p0)), np.log(q0 / (1 - q0))
    if q0 >= q_star:
        return p0

    def f(b):
        return (1 - 2 * q_star) * b + (1 - q_star) * np.exp(b) + q_star * np.exp(-b)

    target = a0 + np.exp(a0) - (f(b0) - f(np.log(q_star / (1 - q_star))))
    low, high = -1e4, a0
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if mid + np.exp(mid) < target else (low, mid)
    return sigmoid(low)


def simulate(q_star, q0, p0=0.5, dt=0.02, steps=2_000_000):
    """Returns (lowest p, time until p is back above its start), with G = 1."""
    a, b = np.log(p0 / (1 - p0)), np.log(q0 / (1 - q0))
    lowest = p0
    for i in range(steps):
        p, q = sigmoid(a), sigmoid(b)
        a, b = a + dt * p * (1 - p) * (q - q_star), b + dt * p * q * (1 - q)
        lowest = min(lowest, p)
        if q > q_star and p >= p0:
            return lowest, i * dt
    return lowest, float("inf")


if __name__ == "__main__":
    print(" q*    q0    lowest p (flow)  (closed form)   time to recover")
    for q_star, q0 in [(0.7, 0.5), (0.9, 0.5), (0.5, 1 / 3), (0.5, 0.1), (0.8, 0.1), (0.5, 0.05)]:
        low, t = simulate(q_star, q0)
        print(f"{q_star:4.2f}  {q0:4.2f}   {low:12.5f}   {closed_form(q_star, q0):12.5f}   {t:12.0f}")
