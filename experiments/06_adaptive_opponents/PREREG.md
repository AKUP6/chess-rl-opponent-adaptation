# Preregistered roadmap: opponent probing

Written after the exploratory tabular diagnostic (REPORT.md section 7) and before any stage below.
Nothing here has been run.

## Stage 0: prior-work and exact-solution gate (no training)

1. Search restless bandits, non-stationary opponent modelling, strategic teaching and concealment in
   repeated games for the depletion idea.
2. Extend the game: after each attack that hits the true weakness, the opponent fixes it with
   probability mu. Solve exactly over the belief (weak at T, weak at P, fixed).
3. Do not add a purpose-built "quiet probe" action in the first version.

**Continue only if** no close prior result exists AND, in a region covering at least 10% of a grid
over (kappa, mu, N), the optimal action differs from both (a) the mu = 0 optimal policy and (b) a
myopic policy that knows about patching. **Otherwise abandon the direction.**

## Stage 1: recurrent PPO (needs your approval first)

**Agents.** (1) feedforward, no history; (2) GRU whose actions cannot change what it observes
(passive, leak = the matched average information rate); (3) GRU, active; (4) certainty-equivalent
with exact beliefs; (5) oracle; (6) Bayes-optimal. Same network size and inputs for 1 to 3; agent 1
has its memory reset every game. Same action set and number of training matches.

**Controls.** leak = 1; rho = 0.5; true type given as input; match length 1.

**Hypotheses.**
- H1: agent 3 probes where the solver says to and not elsewhere.
- H2: its probing falls with smaller belief uncertainty and fewer games left, as the solver predicts.
- H3: probing vanishes in every control.
- H4: its later choices depend causally on what the probe revealed.

**Metrics.** Return; regret against agent 6; probe frequency and timing; score given up on probes and
gained afterwards; belief decoded from the hidden state (log loss and calibration); bits gained.

**Intervention for H4.** Flip the signal the agent receives after its first probe and keep everything
else fixed; later attacks should switch sides. Also reset the hidden state after the probe; the gain
should disappear. Decoding the belief alone does not count.

**Success** (5 seeds, a grid of costs and horizons fixed before training):
- agent 3's first-game choice matches the solver in at least 90% of cells that are more than 0.02 from
  the threshold;
- it recovers at least 90% of the gap between agents 4 and 6;
- H3 and H4 hold.

**Abandon** if agent 3 fails to beat agent 4 where the solver says the gap is at least 0.5 points after
a tenfold increase from the first training budget, or if probing persists in the controls.

A success on the original (non-depleting) game replicates known behaviour and is a pipeline check,
not a finding.

## Stage 2 (only if stages 0 and 1 pass)

Weakness as a vector of independent traits; hold out trait combinations; report regret on held-out
combinations against the Bayes-optimal value for them.

## Stage 0 clarification (2026-12-30, written before any code for it was run)

The user approved stage 0. The rule above did not say at which state the action is compared, so:

- **Model.** Hidden state: weak at T, weak at P, or fixed; starts T or P with equal odds. An attack
  wins 1/2 + delta on a live weakness and 1/2 - delta otherwise; the opponent cracks with probability
  rho on a live weakness and 1 - rho otherwise. After an attack on a live weakness it is fixed with
  probability mu. The agent is not told. Safe play gives 1/2 + kappa and no signal. delta = 0.3,
  rho = 0.8.
- **Grid.** kappa 0.02 to 0.20 in steps of 0.03; mu in {0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0};
  N = 3 to 10.
- **Differs.** At a game, both comparators' actions are strictly worse than the optimal one under
  the patching model (ties do not count). (a) is the mu = 0 optimal action after the same history;
  (b) is the best immediate expected score under the correct patching belief.
- **A grid cell counts** if, under optimal play, the chance that a match contains at least one such
  game is 10% or more. **The gate passes this part** if at least 10% of cells count.
- Also to be reported, without affecting the gate: what the differing actions are, and how much
  score the better comparator policy loses.
- Comparing only the first game would fail the rule automatically, so that reading is not used.

## Stage 0 outcome

0 of 392 cells counted. Gate failed: the direction is abandoned and stages 1 and 2 are not run.
