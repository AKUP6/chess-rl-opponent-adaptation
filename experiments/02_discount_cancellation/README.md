# 2. Why dynamic discounting had so little effect

**Question.** Why did changing the discount change so little?

**Status: exploratory diagnosis after study 1, with a mathematical argument. Not preregistered.**

## Findings

1. **The discount cancels in the search** (proof below; the move predicted from an undiscounted
   search matched the real search in 600 of 600 cases).
2. The horizon still reaches the bot through an input to the network, which changed the chosen move in
   about 16% of positions for the deployed model, with no detectable change in move quality.
3. In self-play the random "opponent rating" changed only the discount, never the opponent, so there
   was nothing about opponents to learn.

## Argument

Let every non-terminal leaf be at depth D and let 0 < γ < 1. Negamax backs up
v_k = max(-γ v_{k+1}). Put u_k = v_k / γ^(D-k). Then u_D is the network value and
u_k = max(-u_{k+1}), with no γ in it. Every line that ends at depth D is therefore scaled by the
same γ^D. A terminal loss is larger in size than any network value, and the order of losses at
different depths is the same for every γ < 1, so each max picks the same child.

The root move maximises γ^D L(m) + w log π(m), which is the same as L(m) + (w / γ^D) log π(m).
So γ only rescales the weight w of the policy tie-breaker. With D = 3 and w = 0.05 that weight is
0.0539 at horizon 40 and 0.0504 at horizon 400.

This applies to a fixed-depth search whose leaves are valued by a network. It does not say that
discounting has no effect in training or in searches of unequal depth. We do not claim it is new.

Full analysis: [REPORT.md](REPORT.md). `tests/test_smoke.py` checks the property on the real search.

## Reproducing

```bash
python experiments/02_discount_cancellation/diagnostics/d4.py   # no data needed
python experiments/02_discount_cancellation/diagnostics/d6.py   # no data needed
python experiments/02_discount_cancellation/diagnostics/d2.py   # reads study 1's game records
python experiments/02_discount_cancellation/diagnostics/d3.py   # needs the Lichess file
python experiments/02_discount_cancellation/diagnostics/d1.py   # needs Stockfish and the Lichess file
python experiments/02_discount_cancellation/diagnostics/d5.py   # needs the Lichess file
```

`d1.py` overwrites `d1.json`.
Random seeds are set in each script (0, 3, 7).
