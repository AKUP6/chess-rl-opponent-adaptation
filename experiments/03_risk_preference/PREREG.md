# Match pre-registration (written 2026-12-29, before any match game was played)

**Agent.** A 1500-level human model with bounded improvement: it picks among candidate moves with
probability proportional to `Maia1500(m) * exp(15 * U(m))`. It therefore still makes mistakes.

**Arms.** `S = b_opp + b_us` is two-sided vulnerability.

| Arm | U(m) | Knows the opponent? |
|---|---|---|
| ev | v_star | no |
| alpha -1, -0.5, +0.5, +1 | v_star + alpha * S (computed for a 1500 opponent) | no |
| fixed | v_star + b_opp - b_us for a 1500 opponent | no |
| belief | the same, averaged over a posterior on {1100, 1500, 1900} | learns online |
| known | the same, for the true level | yes |

**Opponents.** Maia-2 sampling at 1100, 1500, 1900; Stockfish UCI_Elo 1320 (not in the belief model).

**Games.** Balanced positions from unseen human games; 20 agent moves, then adjudication by
Stockfish depth 14 (win expectation), or the real result if the game ends. Same positions and
random seeds across arms.

**Primary comparisons** (paired, bootstrap over positions, 95% intervals):
1. `known` minus `ev`, pooled over opponents.
2. `belief` minus `fixed`, pooled.
3. Each alpha arm minus `ev`, pooled (four tests: Bonferroni, 98.75% intervals).
4. Does the best alpha differ by opponent? Exploratory only, whatever the sample shows.

**Success for "adaptive risk adds something beyond opponent-conditioned value":** an
opponent-dependent alpha beats `known`. **Stopping:** all games, or 4 hours of running, whichever
comes first. Partial results are balanced by position. No arm is added or dropped after looking.

## Amendment (2026-12-29, written AFTER seeing match 1)

Match 1 ran to completion (768 games). The agent scored about 0.96 in every arm, a ceiling that
hides differences. Match 1 is reported as pre-registered. Match 2 is a follow-up, fixed before
any of its games: the agent is weaker (`BETA=6` instead of 15), 40 positions instead of 24, the
same arms, opponents, primary comparisons and analysis, with a 2.5-hour cap. No further changes
or reruns after its results.
