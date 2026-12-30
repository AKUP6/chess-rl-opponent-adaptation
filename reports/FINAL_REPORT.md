# Chess RL project: final report

30 December 2026. Project closed at this point.

*Publication copy. Drafted by Claude, an AI assistant, and addressed to the author ("you"). "I" refers
to Claude. See the [README](../README.md) for how the work was divided.*

## 1. In one page

The goal was to build a chess bot with reinforcement learning and to test an idea: a bot that changes
how patient it is according to the opponent's strength should **win faster without winning less**.
Later questions grew out of that one.

**The bot works. None of the research ideas produced a new effect worth pursuing.**

| # | question | answer |
|---|---|---|
| 1 | Does dynamic discounting win faster without winning less? | Not supported |
| 2 | Why not? | The search discount cancels out, and training never let opponent strength matter |
| 3 | Does a risk preference help the bot score more? | No bonus beat expected score (matches too small for small effects) |
| 4 | Does learning to predict risk help a value network? | No more than learning plain engine evaluation |
| 5 | Can an agent learn to probe an opponent's hidden weakness? | Yes in principle, and this was already known |
| 6 | Does an opponent who patches weaknesses create new behaviour? | No: the agent just probes less |
| 7 | Is there a strategy in concealing or saving what you know? | Only one small, expected effect |

The answers to 5 to 7 come from tiny solvable games, not from chess.

## 2. The bot

**What was built.** A neural network that first imitated human moves (2.5 million positions from
31,533 Lichess games, players averaging 1500 or more), then improved by self-play PPO for about
2.7 hours, with a 3-ply search. A web app at `http://127.0.0.1:5050` lets you play it and estimates
the Elo each side played at.

**Strength.** About 1491 before PPO and 1689 after, on Stockfish's limited-strength scale (40 games
per level; other runs put it between 1500 and 1750). The overnight target of 1000 was passed; 2000
was not reached. That scale is not the same as a chess.com or FIDE rating.

**Ladder test** (20 games per level, against the bot and against a "control" Stockfish of the same
rating, 1689):

| opponent level | bot score | control score | bot moves to win | control moves to win |
|---|---|---|---|---|
| 200 to 1200 | 100% | 100% | 19 to 33 | 23 to 45 |
| 1400 | 73% | 60% | 42 | 41 |
| 1600 | 25% | 48% | 47 | 67 |
| 1800 | 38% | 45% | 49 | 59 |
| 2000 | 5% | 48% | (no wins) | 80 |

The bot finishes weak opponents in fewer moves than the control does, but it is much weaker against
2000. **This does not show that discounting works:** the control is a different engine with a
different style. Levels under 1320 are approximations made by mixing random moves into Stockfish.

**Elo estimate.** Typical error per player per game, on 1,200 held-out player-games: guessing the
average 222, Stockfish plus imitation network 184, adding Maia-2 149. Maia-2, a published model,
accounts for most of the gain.

## 3. Study 1: dynamic discounting

**Test.** One network and search, differing only in the discount horizon: 2,020 games against
Stockfish 1400 to 1800 and head to head. The pass rule was written first.

| dynamic minus | score difference (points) | moves to win, both won |
|---|---|---|
| short horizon | +4.2 [-2.3, +10.6] | +2.0 [-2.0, +5.9] |
| medium | +4.2 [-2.2, +10.6] | -0.6 [-4.7, +3.5] |
| long | +2.5 [-3.6, +8.6] | -0.7 [-4.0, +2.6] |
| game ply only | +4.7 [-1.7, +10.9] | -4.3 [-8.6, +0.0] |

All score intervals include zero and wins were not reliably faster. **Not supported.** The test was
also weak: about 320 game pairs per comparison, where detecting 3 points needs about 3,000. The test
used the 184-error estimator and was not rerun with the better one.

An earlier overnight comparison (160 games per bot), left out of the first version of this report,
had the dynamic bot ahead on points (0.444 against 0.384 and 0.381) with overlapping intervals, and
its opponent-rating regression had no predictive power. Details:
[study 1](../experiments/01_dynamic_discounting/README.md).

## 4. Study 2: why it failed

- **The discount cancels in the search.** Every searched line has the same depth, so the discount
  multiplies them all equally. Its only remaining effect is on the policy tie-breaker. An
  undiscounted search predicted the chosen move in 600 of 600 cases. This was proved, then checked.
- **The horizon acts only through the value network**, which learned far less discounting than the
  formula asked for. It changes about 16% of moves with no detectable change in quality.
- **Opponent strength could not be learned.** In self-play the random "opponent Elo" changed only the
  discount; the actual opponent was always the same network.
- **Discounting is the wrong tool.** It models a game that may stop before you are paid. A weak
  opponent changes what happens next, which belongs in the opponent model.

Details: [experiments/02_discount_cancellation/REPORT.md](../experiments/02_discount_cancellation/REPORT.md).

## 5. Study 3: risk preference

**Measurements.** A score for who is likely to blunder next predicted real human blunders well
(accuracy measure AUC 0.89, against 0.66 from rating, move number and position value). Outcome
variance added almost nothing beyond expected value. The blunder label and the predictor used the
same shallow engine, and many easy positions raise the figure.

**Matches.** 768 and then 1,280 games. No fixed risk bonus, and no opponent-dependent one, beat
choosing the best expected score. A 7-point loss for cautious play in match 1 did not repeat. A
2-point effect would need about 770 starting positions, and we used 40, so small effects are not
ruled out.

**Math.** If the value estimate is right, adding a risk bonus cannot raise expected score.

Details: [experiments/03_risk_preference/REPORT.md](../experiments/03_risk_preference/REPORT.md).

## 6. Study 4: predicting risk as a side task

**Test.** Five networks of identical size, 5 seeds each, about 34,000 training games. The rule was
fixed first: risk had to help, **and** help beyond plain engine-evaluation side tasks.

- Risk targets improved value prediction: **+0.0061** in log loss (lower loss is better).
- On top of engine-evaluation targets they added **-0.0003**. Nothing.
- A rerun fixing a flaw in my design (added after seeing results) gave +0.0011, still under the bar
  of 0.003.
- Telling the network both players' ratings mattered about ten times more (0.05 to 0.06).

Details: [experiments/04_risk_auxiliary_learning/REPORT.md](../experiments/04_risk_auxiliary_learning/REPORT.md).

## 7. Study 5: probing an opponent

**Game.** A 10-game match against an opponent weak at either tactics or positional play, solved
exactly. Out of 10 points: never adapting 5.50, best possible 7.21, told the weakness 8.00.

**Result.** Paying to find the weakness is simply what maximising reward implies, and an agent doing
this was published in 2016. My follow-up idea, that learning gets scared off probing, showed up with
plain gradient ascent but mostly disappeared with the optimiser PPO uses (10 of 11 cases recovered).
The learners were lookup tables with perfect memory, so a real recurrent network was not tested.

Details: [experiments/05_strategic_probing/REPORT.md](../experiments/05_strategic_probing/REPORT.md).

## 8. Studies 6 and 7: an opponent who adapts

**Patching.** The opponent may fix a weakness once it is attacked. To pass, the best strategy had to
do something that neither of two simple strategies would. It did so in **0 of 392 settings**: it just
probes less. Getting the amount right still matters (the better simple strategy loses up to 0.5
points in 10 games).

**Concealing and saving knowledge** (safe, gentle probe, strong probe, exploit; 2,592 settings):

- One real effect: the best strategy sometimes **probes before an exploit** it would take at once if
  weaknesses were permanent, because the success that reveals a weakness may also destroy it. It
  occurs mostly where exploiting is barely worth it.
- Using a gentler probe is fully explained by the costs I chose.
- Holding back a known weakness pays only if a more important round is coming.
- Idling before acting is never strictly better when all rounds count equally.
- Hiding knowledge itself could not be tested: the opponent only reacts to actions.

Details: [experiments/07_depletable_information/REPORT.md](../experiments/07_depletable_information/REPORT.md).

## 9. Mistakes I caught, so you can judge the rest

- A claim that a risk preference "appeared" was an algebraic artefact. Withdrawn.
- A move listed twice made Stockfish return a false value and inflated blunder predictions. Fixed and
  rerun.
- A recommendation to rerun the speed test with a better Elo estimator was withdrawn once the
  cancellation proof showed it could not matter.
- In the last experiment, grid rounding produced a fake "stop, then act again" behaviour, and one
  comparison was set up wrongly. Both were caught before the final numbers.

## 10. What is worth keeping

- **The web app and the bot**, as something you can play.
- **The cancellation result:** a discount applied in a fixed-depth search does almost nothing. It is
  clean and checkable. I expect experts would find it unsurprising, so do not present it as new.
- **A habit that worked:** write the pass rule before running, and compare against the simplest thing
  that could explain a gain.
- **The lesson that cost the most:** ask what existing theory already predicts before building.

## 11. Limits on all of this

Small compute on one Mac, small samples, 2013 human games, simulated opponents, and literature
searches that were short and often read only abstracts or summaries. Two papers closest to the last
study (Axelrod and Iliev; Berry and Fristedt) could not be opened. "Not found" never means an idea is
unexplored.

One question was raised and **never tested**: whether players of the same rating have different
weaknesses that stay stable over time.

## 12. Files and how to run

See the [README](../README.md).
