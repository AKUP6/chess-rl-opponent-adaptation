# Does dynamic discounting win faster without winning less?

**Result (2026-12-28): not supported.** Dynamic discounting did not lose win rate, but it did
not reliably win faster.

## Setup
One network and one search for all bots; only the discount horizon differs. 2,020 games:
Stockfish 1400/1600/1800 (0.05 s per move) from shared openings, plus dynamic head to head
against each other bot (100 games each). The pass rule was written before the games were
played: against each baseline, dynamic must win in fewer moves (95% interval below zero) and
score no more than 5 points worse (95% interval above -0.05).

## Against Stockfish, dynamic minus baseline (paired)

| Baseline | Score difference | Moves to win, both won |
|---|---|---|
| short (H=40) | +4.2 pts [-2.3, +10.6] | +2.0 [-2.0, +5.9] |
| medium (H=150) | +4.2 pts [-2.2, +10.6] | -0.6 [-4.7, +3.5] |
| long (H=400) | +2.5 pts [-3.6, +8.6] | -0.7 [-4.0, +2.6] |
| game ply only | +4.7 pts [-1.7, +10.9] | -4.3 [-8.6, +0.0] |

Head to head, dynamic scored 48.5% to 58% (every interval includes 50%) and its wins were
not shorter than the other bot's wins.

## Why this is a weak test of the idea
- **The opponent estimate barely tells opponents apart.** It averaged 1494, 1541 and 1561
  against Stockfish 1400, 1600 and 1800.
- **The horizon rarely changes the move.** Hasty and patient settings differed in 15% of 300
  positions, almost all through the network's horizon input, not gamma in the search.
- **Sample size.** Score differences of about 4 points need several times more games to
  separate from zero.

## What did work
PPO training took the bot from about 1491 to about 1689 on Stockfish's scale (40 games per
level; other runs put it between roughly 1500 and 1750).

Raw data: `results/duel/games.csv`, `results/duel/analysis.json`. Reproduce: `python duel.py`.

## Follow-up: a better opponent estimate (after the speed test)

Adding Maia-2 (rapid) cut the held-out error from 184 to 149 Elo (correlation 0.55 to 0.73,
1,200 player-games). The speed test above used the 184 estimator and has **not** been rerun,
so whether a sharper estimate changes its result is unknown. The error was measured on human
Lichess games, not on games against Stockfish.

Extra PPO training did not measurably improve the bot (0.96/0.44/0.20 against Stockfish
1320/1600/1900, 40 games each, versus 0.90/0.56/0.26), so `champion.pt` is unchanged.
