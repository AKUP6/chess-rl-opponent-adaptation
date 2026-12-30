# Does predicting risk as an auxiliary task help a chess value network?

Written before any network was trained.

## Arms (one network, one code path, identical parameter count; only inputs and loss masks differ)

| arm | ratings as input | auxiliary targets |
|---|---|---|
| A plain | no | none |
| B opponent | yes | none |
| C risk | yes | positional volatility, mover's vulnerability, opponent's vulnerability |
| D eval (control) | yes | engine value now, engine value one move on, share of game remaining |
| E eval+risk | yes | all six |

D and E exist because the risk targets are computed by an engine: without them a gain for C could be
borrowed engine knowledge that has nothing to do with risk.

**Targets.** At position t, with Stockfish depth 6 value V(m) for every legal move and Maia-2
probabilities p(m) at the two players' ratings: volatility = p-weighted std of V(m); vulnerability =
p-weighted mean of (best V - V(m)). The opponent's vulnerability is the same quantity at t+1, after
the move actually played. Targets are never inputs.

## Data
Lichess standard rated games, January 2013, blitz or slower, at least 20 plies, both ratings known,
normal or time-forfeit endings. Target: game result (win/draw/loss) for the side to move.
Inputs: the board at t, move number, clock setting, and pre-game ratings. No history, no engine output.

## Splits (by game, fixed by hashes)
- 20% of players are "unseen". Games between two of them: `unseen`. Games with one: discarded.
- Of the rest: average rating below 1300 `low`, 1850 or above `high`, French or Caro-Kann
  (ECO B10-B19, C00-C19) `opening`. None of these are trained on.
- The remainder: `train`, `val` (about 2,500 games), `seen` (about 5,000 games).
- Sample efficiency: all, a quarter and a sixteenth of the training games.

## Training
4 positions per game. AdamW, batch 512, the same step budget for every arm at a given size, the
checkpoint with the best validation value loss. Opponent rating is hidden in 15% of training
positions. Auxiliary weight chosen from {0.25, 1.0} on validation at the middle size, one seed,
separately for C, D and E (equal tuning). 5 seeds, paired across arms (same start, same batches).

## Primary comparisons
Value log loss on `seen` and `unseen` pooled, at the full and the smallest size:
1. C - B (does risk help?)
2. E - D (does risk add anything beyond engine evaluation?)

Intervals: bootstrap over both seeds and games, 98.75% (four tests).

## Decision rule
- **Pursue** only if C beats B *and* E beats D, each by at least 0.003 nats with an interval
  excluding zero, at one or both sizes.
- If C beats B but E does not beat D: engine supervision helps, risk does not. **Abandon** the risk framing.
- Otherwise **abandon.**

Everything else (other test sets, calibration, hidden or noisy opponent rating, auxiliary accuracy)
is secondary and cannot rescue a failed primary comparison. Nothing is added or dropped after results.
