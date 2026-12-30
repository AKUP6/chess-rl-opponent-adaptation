# 1. Dynamic discounting

**Hypothesis.** A bot whose discount horizon depends on the estimated strength of its opponent wins
in fewer moves without scoring less than bots with a fixed horizon.

**Conclusion: not supported.**

## Status of the analyses

| analysis | status |
|---|---|
| Speed test (`duel.py`) | pass rule fixed before the games (see [FINDINGS.md](FINDINGS.md) and `RULE` in `duel.py`) |
| Earlier overnight comparison (`results/overnight/full/`) | pass rule fixed in code |
| Strength ladder (`benchmark.py`), gamma lens (`lens.py`), Elo estimator follow-up | exploratory |

There is no separate preregistration file for this study, and nothing was under version control when
it was run, so "fixed beforehand" rests on the project record and cannot be verified by timestamp.

## Speed test: 2,020 games

One network and search; only the horizon differs. Stockfish 1400, 1600 and 1800 from shared
openings, plus head to head. Pass rule: against each baseline, fewer moves to win (95% interval below
zero) and a score no more than 5 points worse.

![Differences with intervals](../../figures/dynamic_discounting.png)

No score difference was distinguishable from zero and wins were not reliably faster.

## Earlier overnight comparison: 160 games per bot

| bot | score (95% interval) | plies to win |
|---|---|---|
| fixed low | 0.384 [0.313, 0.462] | 81 |
| fixed high | 0.381 [0.310, 0.458] | 85 |
| dynamic | 0.444 [0.369, 0.521] | 75 |
| oracle (told the opponent's rating) | 0.412 [0.339, 0.490] | 79 |

The point estimates favour the dynamic bot, but the intervals overlap, the oracle did no better, and
the opponent-rating regression used here had **no predictive power** (held-out correlation -0.14,
error 259 against 262 for guessing the mean; `results/overnight/fit.done`). The larger speed test
above did not reproduce a reliable advantage.

## Limitations

- About 320 game pairs per comparison; detecting a 3-point difference needs about 3,000.
- The live opponent estimate averaged 1494, 1541 and 1561 against Stockfish 1400, 1600 and 1800.
- A better estimator (error 149 instead of 184 Elo) was built afterwards; the test was not rerun.

## Configuration

`duel.py`: opponents 1400/1600/1800, 20 games per cell, bootstrap seed 0, Stockfish 0.05 s per move.
Engine settings are in `src/engine/helpers.py`.

## Reproducing

Run from the repository root. Needs Stockfish. New output goes to `outputs/`, not over these results.
The exact opening set also depends on the chess.com opening book, which is not included (a small
built-in set of lines is used without it), so game-for-game results will differ.

```bash
python experiments/01_dynamic_discounting/duel.py --hours 3.5
python experiments/01_dynamic_discounting/benchmark.py --games 20
python main.py experiment --games 40
python experiments/01_dynamic_discounting/lens.py      # needs the Lichess file
python scripts/figure_discounting.py                   # redraws the figure only
```
