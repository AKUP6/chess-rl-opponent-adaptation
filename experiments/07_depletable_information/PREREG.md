# Depletable information: predictions and tests

Written 2026-12-30, before the solver for this version existed.

## Model
Hidden state s: weak at T, weak at P, or patched. Prior P(T) = pi0, P(P) = 1 - pi0.
Actions: safe, and {subtle probe, aggressive probe, exploit} x {T, P}.

| action | expected reward | signal accuracy | patch chance if it cracks a live weakness |
|---|---|---|---|
| safe | m = 1/2 + kappa | rho0 (passive, default 0.5 = none) | 0 |
| subtle | m - c_s | rho_s | f_s * mu |
| aggressive | m - c_a | rho_a > rho_s | f_a * mu, f_a > f_s |
| exploit | 1/2 + X on the live weakness, else 1/2 - X | rho_a | mu |

A targeted action "cracks" with probability rho on a live weakness and 1 - rho otherwise. The agent
sees cracks, never whether a patch happened. Patching is permanent. Equal stakes unless stated.

## Predictions from theory (to be checked, not assumed)
- P1. **No strict delay by idling.** If safe gives no signal it changes neither state nor belief, so
  "safe, then policy" and "policy, then safe" have equal value. Safe is never strictly better early.
- P2. **No holding back a known live weakness.** With the state known, exploit whenever X > kappa:
  the excess value W satisfies W <= (X - kappa)/mu, so using it now never costs more than it pays.
- P3. **Information never hurts** when the patching law is held fixed (Blackwell). Value can fall with
  probe accuracy only because accuracy also raises the chance of a crack, hence of a patch.
- P4. **Subtle beats aggressive** in some region. This is priced directly by the rules.
- P5. **Unequal stakes produce delay** toward the high-stakes round.

## What would count as interesting (all three required)
1. An action strictly better than the relevant alternative by more than 0.001 points, confirmed on the
   exact history tree (not only the belief grid).
2. Not explained by P1 to P5, and not removed or forced by one rule: for each behaviour the suspected
   cause is switched off and the behaviour re-measured.
3. No close match in the focused literature search.

**Otherwise: no-go.** Probing less is not counted. Rules are not altered after results to find a
passing region; any extra variant is labelled as added afterwards.
