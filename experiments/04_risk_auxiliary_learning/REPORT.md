# Risk as an auxiliary prediction task for a chess value network

## Recommendation

**Abandon the risk framing.** Predicting volatility and blunder vulnerability did help the value
network at full data, but no more than predicting plain engine evaluation does, and it added nothing
on top of engine evaluation. Under the decision rule fixed before training (PREREG.md), that is the
"engine supervision helps, risk does not" outcome. No PPO training was launched.

## Question

Not whether risk carries information beyond the full state and the players (it is computed from
them), but whether *asking a finite network to predict it* helps the network learn the value.

## Design

| arm | ratings as input | auxiliary targets |
|---|---|---|
| A plain | no | none |
| B opponent | yes | none |
| C risk | yes | volatility, mover's vulnerability, opponent's vulnerability |
| D eval (control) | yes | engine value now, value one move on, share of game remaining |
| E eval + risk | yes | all six |

- **Why D and E.** Risk targets are computed with an engine, so a gain for C alone could be borrowed
  engine knowledge.
- **Controls.** Same network (540,949 parameters), initial weights and batches per seed, 2,000 steps,
  batch 512. Auxiliary weight tuned on validation from the same two values for C, D and E (all chose 1.0).
- **Data.** Lichess rated games, January 2013, blitz or slower. 34,429 / 8,607 / 2,152 training games
  (full, medium, small), 4 positions each, 5 seeds.
- **Risk labels.** Stockfish depth 6 on every legal move, weighted by Maia-2's move probabilities at
  the players' ratings.
- **Leakage.** Inputs are the board, move number, clock setting and pre-game ratings. No history, no
  engine output, no later move, no result. Splits are by game; "unseen" players never appear in training.
- **Metric.** Log loss of win/draw/loss (lower is better).

## Primary results (seen + unseen players; positive = risk targets help; 98.75% intervals)

| comparison | gain in nats | interval | seeds in favour |
|---|---|---|---|
| C − B, full | **+0.0061** | +0.0041 to +0.0083 | 5 / 5 |
| C − B, small | −0.0046 | −0.0168 to +0.0031 | 2 / 5 |
| E − D, full | −0.0003 | −0.0016 to +0.0010 | 2 / 5 |
| E − D, small | −0.0048 | −0.0326 to +0.0183 | 2 / 5 |

The bar was +0.003 for both C − B and E − D. E − D at full data has its whole interval below the bar,
so this is evidence against an effect of that size in this setup, not only a failure to detect one.

![results](figures/aux_task.png)

## All test sets, full data (log loss)

| arm | seen | unseen players | under 1300 | 1850+ | held-out openings |
|---|---|---|---|---|---|
| A plain | 0.710 | 0.725 | 0.719 | 0.786 | 0.719 |
| B opponent | 0.659 | 0.664 | 0.667 | 0.719 | 0.671 |
| C risk | 0.654 | 0.656 | 0.663 | 0.714 | 0.664 |
| D eval | 0.653 | 0.653 | 0.664 | 0.712 | 0.662 |
| E eval + risk | 0.653 | 0.653 | 0.662 | 0.712 | 0.661 |
| *4-feature logistic (rating gap, material)* | *0.684* | *0.689* | *0.690* | *0.746* | *0.691* |

The logistic row was added after the results, as context only.

## What the secondary results say (95% intervals, not corrected for the many comparisons)

- **Opponent conditioning** is by far the largest effect: B beats A by 0.05 to 0.06 at full data.
- **Generalisation.** C beats B at full data on every test set (+0.004 to +0.008; the under-1300
  interval includes zero). D beats B by a similar or larger amount on most (+0.003 to +0.011).
- **Uncertain opponent strength.** With the opponent's rating hidden or noisy, C − B at full data is
  +0.007 to +0.008, about the same as with the true rating. E − D stays at zero or slightly below.
  No special benefit from risk.
- **Limited data.** No benefit from risk at small or medium size (C − B: −0.005 and +0.001). Engine
  evaluation did help at medium size (D − B: +0.014).
- **Calibration.** Risk targets did not improve it. Expected calibration error at full data:
  B 0.0076, C 0.0085, D 0.0102, E 0.0098.
- **Did the network learn the risk targets?** Partly. Out-of-sample R² at full data: volatility 0.26,
  mover's vulnerability 0.14, opponent's 0.09. Engine targets were learned far better (0.61 to 0.68).

## Limits

- **The limited-data test is weak.** Small and medium networks score worse than a four-number logistic
  baseline. Every small run was best at the first checkpoint (step 100), so it overfit at once. This
  does not show that risk targets cannot help a well-regularised network on little data.
- **Full-data networks had not converged.** Best checkpoints were at steps 1,900 to 2,000 of 2,000.
  The gains are at a fixed budget and could shrink or grow with longer training.
- **E halves the weight of each engine target** relative to D, because the loss is averaged over
  targets in use. See the exploratory check below.
- One network size, one month of 2013 games, shallow (depth 6) labels. I have not checked whether
  Maia-2 was trained on games from that month. Its output enters labels only, never inputs.
- A value-prediction result. Nothing here measures playing strength.

## Exploratory check, added after the results

E was rerun at full data with auxiliary weight 2.0, which restores D's weight on each engine target
(`followup.py`, 5 seeds). E − D became **+0.0011** (95% interval −0.0001 to +0.0023, 4 of 5 seeds).
The handicap may have mattered a little, but the whole interval is still below the +0.003 bar. It is
not part of the pre-registered test and does not change the verdict.

## Prior work, and novelty

Auxiliary tasks to improve representations in RL are well established: UNREAL
([Jaderberg et al. 2016](https://arxiv.org/abs/1611.05397)), analysis of representation dynamics
([Lyle et al. 2021](https://arxiv.org/abs/2102.13089)), the value-improvement path
([Dabney et al. 2020](https://arxiv.org/abs/2006.02243)) and terminal prediction
([Kartal et al. 2019](https://arxiv.org/abs/1907.10827)). In games, [KataGo](https://arxiv.org/abs/1902.10565)
uses auxiliary targets, and [Maia-2](https://arxiv.org/abs/2409.20553) has an auxiliary head for move
and board information. [Maia](https://arxiv.org/abs/2006.01855) predicts blunders with a separate model.

I found no page testing a volatility or blunder-vulnerability head as an auxiliary loss for a value
network. The search was short and mostly read abstracts, so this does not establish novelty.

## If you want to take anything forward

Engine-evaluation targets are the simpler thing to use: one engine call per position instead of one
per legal move plus a human-move model, with equal or better results. That is ordinary distillation,
not a new method.

## Files

`PREREG.md`, `build.py`, `label.py`, `train.py`, `analyze.py`, `results.json`; exploratory:
`followup.py`, `analyze_tools.py`, `followup.json`. Data and runs are in `data/`.
