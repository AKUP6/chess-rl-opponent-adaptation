# Adaptive risk-sensitive RL in chess: what "risk" can and cannot add

Labels: **[D]** follows from the definitions, **[E]** measured here, **[S]** speculation.

## 1. Executive summary

- **[D]** If `Q` is the true expected score against this opponent, no bonus `alpha*C` can raise the
  expected score. A risk term helps only if it corrects an error in `Q`, or if expected score is
  not what you want.
- **[D]** With only win, draw and loss, a time-consistent attitude to risk over results has exactly
  one free number: what a draw is worth.
- **[E]** A measure of *who is likely to blunder next* predicts real human blunders well. Outcome
  variance adds almost nothing beyond expected value.
- **[E]** In two matches (2,048 games) no fixed `alpha` beat expected value, and an opponent-dependent
  `alpha` did not beat opponent-conditioned value. The 7-point loss for `alpha = -1` in match 1 did
  not repeat in match 2. Both matches were too small to detect effects of a few points, so this is
  not evidence of absence.
- **Recommendation:** stop treating risk as a preference to learn. Treat it as **exposure to being
  wrong about the opponent**: maximise expected score under a belief about the opponent, subject to
  a limit on how much objective value you give up, and let that limit depend on how sure you are.
- **Do not start PPO yet.** The cheap next test is whether any risk feature improves outcome
  prediction beyond an opponent-conditioned value model. If it does not, the direction ends there.

## 2. What is risk?

### 2.1 The candidates

For move `a`, opponent reply `o` and our answer `u`, with win expectation `V = 1/(1+10^(-cp/400))`:

| definition | formula | what it says |
|---|---|---|
| Outcome variance | `Var(z) = P_w + P_l - (P_w - P_l)^2` | the result is spread out |
| Positional volatility | `std over (o,u) of V` | the evaluation may swing |
| Vulnerability | `B_opp`, `B_us`: expected value each side gives away; `S = B_opp + B_us`, `D = B_opp - B_us` | someone is likely to err |
| Precision demand | how few replies keep the value | one side must be exact |
| Contempt sensitivity | how much the eval moves when the draw value moves | used by Leela |

`o` follows Maia-2 at the opponent's rating and `u` follows Maia-2 at ours.

### 2.2 Mathematics

**[D] Outcome variance** is largest for a 50/50 win-or-loss and is zero for any sure result, including
a sure loss. It is mostly a function of the mean: a position at 0.95 cannot have high variance.

**[D] The two-ply identity.** `Q2 = V* + B_opp - B_us`, where `V*` is the objective value. Under
expected score only the difference `D` matters. The total `S` cancels. "Sharpness" is `S`;
"practical chances" is `D`. Your `C` mixes them. A risk appetite is exactly a willingness to pay for
`S` beyond what `D` already credits.

**[D] Three different things that all look like risk:**

| | definition | what should be done with it |
|---|---|---|
| strategic risk | both players can go wrong (`S` high) | part of the value, via `D` |
| epistemic uncertainty | *our* estimate may be wrong | gather more information, or be cautious |
| bad move | `V*` well below the best | exclude it |

### 2.3 Measurements

**[E]** 1,698 candidate moves in 300 contested positions from Lichess:

| measure | share explained by objective value (R²) | depth 8 vs depth 12 correlation |
|---|---|---|
| variance | 0.20 | 0.75 |
| volatility | 0.01 | 0.97 |
| vulnerability `S` | 0.01 | 0.91 |

- Volatility and `S` correlate at 0.78. They are close to one concept. Variance is unrelated to both
  (0.07).
- **[E]** In 3,000 human positions (4% draws), 99% of the variation in result variance is explained by
  `1 - E²`. Variance carries almost no separate information there.
- **[E]** `S` and volatility are uncorrelated with how bad the move is (0.00). A bonus on them
  without a soundness filter will buy bad moves as readily as sharp ones.
- **[E]** Our champion network's value differs from depth-12 Stockfish by 0.18 on average, and that
  error barely correlates with `S` (0.06). Model uncertainty is a separate axis and needs its own
  estimate.

![risk against value](figures/risk_vs_value.png)

### 2.4 Which one matches what humans call risky?

**Not established.** I collected no human ratings. A check on 19 textbook moves, labelled by me:

![textbook moves](figures/textbook_moves.png)

- Fits: the King's and Danish Gambits rank high; queen-trade and pawn-exchange simplifications rank low.
- **Failures:** the quiet `d4` in the Fried Liver position ranks riskiest of all. The Evans Gambit
  ranks below the Ruy Exchange. The Poisoned Pawn `Qxb2`, famous for its danger, ranks last.
- **Failure of method:** the Fried Liver sacrifice `Nxf7` showed *zero* risk until I auto-played
  forced replies. It still shows zero volatility and no error by us, although the attack must be
  played accurately later. Two plies cannot see difficulty that lies further ahead.

**[S]** Human "risk" is probably `S` over a longer horizon, plus material given up, plus
irreversibility. To test it, have players of several ratings rank move pairs blind.

## 3. Formulation

### 3.1 Why `U = Q + alpha*C` is not the right object

1. **[D] If `Q` is accurate, `alpha != 0` cannot help.** `argmax Q` maximises expected score. This
   stays true for an unknown opponent: maximise the expected score under your belief, updating the
   belief as you go (a Bayes-adaptive MDP). Opponent uncertainty enters through the belief and the
   value of information. It does not require a risk attitude.
2. **[D] Ratings reward expected score.** The Elo update is linear in the result, so maximising
   expected rating gain is risk-neutral. Risk-seeking is rational only for a different goal, such as
   needing a win to take a match.
3. **[D] That goal needs one number.** Any expected utility over {win, draw, loss} is equivalent to
   `u = (1, δ, -1)`. `δ = -1` means "a draw is as bad as a loss". It is time consistent. Leela's
   contempt settings already work on this.
4. **[D] Mean-variance prefers dominated choices.** With `U = E + alpha*Var` over results {1, 0, -1}:
   at `alpha = -3` a sure draw beats a 50/50 win-or-draw; at `alpha = +3` a 50/50 draw-or-loss beats
   a sure draw. It is also time inconsistent, by the law of total variance.
5. **[D] A per-step risk reward changes the game.** With `gamma = 1` the return becomes
   `z + alpha * Σ C_t`, which grows with game length, so the agent is paid to keep tension. Potential
   based shaping avoids changing the optimal policy, and for that reason cannot create a risk
   preference.

### 3.2 Alternatives compared

| approach | time consistent | gives opponent-dependent behaviour | verdict |
|---|---|---|---|
| per-step risk reward | n/a | yes, but wrong objective | reject |
| bonus `alpha*C` at move selection | no | only if `alpha` is hand-set or fitted | diagnostic only |
| distributional critic + CVaR or distortion | no (static) or ever more pessimistic (nested) | no, without opponent input | not needed for three outcomes |
| draw value `δ` as a goal input | yes | for match situations | use when the goal demands it |
| opponent-conditioned `Q` with a belief | yes | **emerges** | the baseline to beat |
| the same, inside a robustness budget | yes (as a per-move constraint) | emerges, and depends on confidence | **recommended** |

### 3.3 Recommendation

```
allowed(s, b) = { a : V*(s) - V*(s, a) <= ε(b) }
a*            = argmax over allowed(s, b) of  E_{θ ~ b} [ Q_θ(s, a) ]
```

- `Q_θ` is expected score against opponent type `θ`, **including our own future mistakes**.
- `b` is the belief over `θ`. `V*` is the value against strong play.
- `ε(b)` is the most objective value we will stake on the belief. It should shrink when the belief
  is diffuse.

A "calculated risk" is then a move that is worse against perfect play and better against this
opponent. `ε` is the risk tolerance, with a meaning: what you lose if your model of them is wrong.

**[D]** Averaging `Q_θ` over the belief is a shortcut that ignores what future moves will reveal. It
is what my `belief` arm does.

This is close to safe opponent exploitation and restricted Nash responses, so **the constraint is
not new**. What may be worth studying is in section 4.

## 4. Literature and novelty

"Read" means I opened the page or text. "Search only" means I saw a search summary.

| work | what it covers | checked |
|---|---|---|
| [Holdaway and Vul 2021](https://escholarship.org/content/qt403764rd/qt403764rd.pdf) | move riskiness as variance of engine evals over human replies; risk preference varies with both players' skill; about 1.34 billion Lichess games | abstract and methods read |
| [Jiang et al. 2023](https://arxiv.org/abs/2305.11476) | risk-sensitive PPO in population self-play; adapting risk to the opponent raised as future work (per search) | abstract page |
| [Liu and Fang 2023](https://arxiv.org/abs/2303.07850) | dynamic risk-seeking bonus with opponent modelling | abstract page |
| [Di Castro, Tamar, Mannor 2012](https://arxiv.org/abs/1206.6404) | policy gradients with variance criteria | abstract page |
| [Tamar et al. 2015](https://arxiv.org/abs/1502.03919) | policy gradients for coherent risk measures | abstract page |
| [Huang et al. 2019](https://arxiv.org/abs/1901.04882) | risk-sensitive Markov games | abstract page |
| [C51](https://arxiv.org/abs/1707.06887), [IQN](https://arxiv.org/abs/1806.06923) | distributional RL; IQN derives risk-sensitive policies | abstract pages |
| [Maia](https://arxiv.org/abs/2006.01855), [Maia-2](https://arxiv.org/abs/2409.20553) | rating-conditioned human move prediction; Maia includes blunder prediction | abstract pages |
| [Leela contempt](https://lczero.org/blog/2023/07/the-lc0-v0.30.0-wdl-rescale/contempt-implementation), [WCC 2026 analysis](https://lczero.org/blog/2026/11/lczero-live-analysis-for-wcc-2026/) | opponent-rating-aware outcome rescaling; sharpness as sensitivity to contempt, distinct from blunder potential | read |
| [Li and Huang 2026](https://arxiv.org/abs/2607.28520) | confidence-scheduled restricted responses | abstract page |
| Johanson et al. 2007; Ganzfried and Sandholm 2015 | restricted Nash response; safe exploitation | search only |
| Chassy and Gobet 2015, 2020 | risk in chess as outcome spread | search only |
| FlawChess, OpponentModeling (GitHub) | choosing moves by Maia expectimax | search only |

**Already done:** volatility-style risk in human chess; its dependence on skill; risk-sensitive PPO;
opponent-conditioned move prediction; contempt; safe exploitation; engines that pick the "practical"
move.

**Not found in my searches** (which does not prove it is unexplored):
- A test of whether chess risk measures predict outcomes **beyond** opponent-conditioned value.
  Holdaway and Vul describe what people choose, without that control as far as I read.
- Exploitation budgets learned as a function of belief confidence, evaluated in chess.
- Separating strategic risk, epistemic uncertainty and bad moves in one measurement.

**Falsifiable hypotheses**
- **H1.** `S` or volatility improves held-out outcome prediction over a rating-conditioned value
  model. *Refuted if* the log-loss gain is within noise.
- **H2.** The apparent risk preference of strong players disappears once `Q_θ` is controlled for.
- **H3.** A budget `ε` that depends on belief confidence scores more than the best fixed `ε` against
  opponents outside the training set.
- **H4.** After controlling for `D`, humans still choose higher `S` against weaker opponents. This
  would be a preference, not a calculation.

## 5. Experiments

Isolated in this folder. Existing code and checkpoints were not changed.

### 5.1 Do the measures tell candidate moves apart? [E]

Yes. The range across a position's candidates exceeds half the overall standard deviation in 84%
(variance), 95% (volatility) and 96% (`S`) of positions.

### 5.2 Does `alpha` change the chosen move? [E]

![alpha sweep](figures/alpha_sweep.png)

Among sound moves (within 0.05 of best), `alpha = ±1` changes the move in 22-33% of positions; with
no filter, 33-43% (to 57% at `±2`). Almost every nonzero `alpha` *lowers* two-ply value against a
1500 compared with just playing the objectively best move.

**Are the changes strategically interpretable?** Weakly. In 160 positions where `+1` and `-1`
disagree, the cautious choice is a capture 13% of the time and the bold one 8%; checks are about 4%
for both. There is no clear signature. Examples, largest and typical:
[figures/alpha_boards.html](figures/alpha_boards.html).

### 5.3 Do the estimates track opponent strength? [E]

- Mean expected opponent error: 0.097 (1100), 0.084 (1500), 0.077 (1900).
- The two-ply-best move differs between "facing 1100" and "facing 1900" in 18% of positions. The
  average cost of using the wrong one is 0.006, so it rarely matters.
- On real games, in contested positions, predicted blunder rates fall with the mover's rating, but less steeply than the
  observed rates.

![calibration](figures/calibration.png)

Blunder prediction, five-fold: AUC 0.66 from rating, ply and value; **0.89** with vulnerability
added. Caveats: a blunder is defined by the same depth-8 engine used by the predictor; many easy
positions (where no likely move blunders) raise the figure; the games are from January 2013 and I
did not check whether Maia-2 trained on them.

**A result I withdraw.** I reported earlier that a preference for risk "appeared", because the slope
of `Q2 - V*` on `S` was positive (0.36, 0.31, 0.29). **[D]** That slope equals
`(Var B_opp - Var B_us) / Var S` exactly, and the numbers match to three decimals. It says only that
the opponent's error varies more between candidate moves than ours. It is not a preference.

### 5.4 Match 1: does it help to win? [E]

Pre-registered in [PREREG.md](PREREG.md). Agent: Maia-2 1500 plus bounded improvement. 24 starting
positions, 8 arms, 4 opponents (Maia 1100, 1500, 1900; Stockfish limited to 1320), 768 games,
20 moves then engine adjudication, paired.

| arm | 1100 | 1500 | 1900 | SF1320 | all |
|---|---|---|---|---|---|
| ev | .983 | .981 | .915 | .947 | .957 |
| alpha -1 | .956 | .816 | .855 | .919 | .887 |
| alpha -0.5 | .972 | .917 | .903 | .925 | .929 |
| alpha +0.5 | .986 | .928 | .919 | .940 | .943 |
| alpha +1 | .984 | .906 | .928 | .878 | .924 |
| fixed (assumes 1500) | .980 | .956 | .954 | .949 | .960 |
| belief | .981 | .963 | .952 | .935 | .958 |
| known rating | .970 | .957 | .916 | .889 | .933 |

| primary comparison (score points) | estimate | interval |
|---|---|---|
| known − ev | −2.4 | 95%: −5.8 to +1.3 |
| belief − fixed | −0.2 | 95%: −2.4 to +1.9 |
| alpha −1 − ev | −7.0 | 98.75%: −13.6 to −1.1 |
| alpha −0.5 − ev | −2.7 | 98.75%: −7.5 to +1.8 |
| alpha +0.5 − ev | −1.4 | 98.75%: −6.7 to +4.1 |
| alpha +1 − ev | −3.3 | 98.75%: −9.6 to +3.0 |
| best alpha per opponent (cross-fitted) − known | +0.9 | 95%: −2.5 to +4.1 |

![match 1](figures/match.png)

- **The success criterion was not met.**
- The manipulation worked: `alpha = +1` raised `S` from 0.085 to 0.125. It also raised objective
  loss per move from 0.015 to 0.027, and did not score better.
- The belief put 57%, 41% and 54% on the true level after 20 moves (chance is 33%). Twenty moves
  identify a player poorly.
- **The key distinction was not properly tested.** `known` is a two-ply approximation of `Q_θ`, and it
  did no better than `ev`. Beating it would not show that risk adds beyond an *accurate*
  opponent-conditioned value.
- **Power:** detecting a 2-point difference needs about 151 positions, not 24.

### 5.5 Risk against uncertainty and bad moves [E]

See 2.3. `S` is stable under a deeper search (r = 0.91), unrelated to move badness, and nearly
unrelated to our network's error.

### 5.6 Match 2 (designed after seeing match 1)

Weaker agent to remove the ceiling, 40 positions, everything else unchanged.

1,280 games. `ev` scored 0.857, so the ceiling was lower but still high.

| arm | 1100 | 1500 | 1900 | SF1320 | all |
|---|---|---|---|---|---|
| ev | .917 | .873 | .813 | .824 | .857 |
| alpha -1 | .874 | .843 | .813 | .847 | .844 |
| alpha -0.5 | .920 | .845 | .701 | .823 | .822 |
| alpha +0.5 | .916 | .886 | .803 | .839 | .861 |
| alpha +1 | .897 | .831 | .879 | .826 | .858 |
| fixed (assumes 1500) | .958 | .915 | .854 | .848 | .894 |
| belief | .955 | .889 | .868 | .845 | .889 |
| known rating | .931 | .915 | .834 | .826 | .877 |

| primary comparison (score points) | estimate | interval |
|---|---|---|
| known − ev | +2.0 | 95%: −4.0 to +8.3 |
| belief − fixed | −0.5 | 95%: −4.8 to +3.8 |
| alpha −1 − ev | −1.2 | 98.75%: −7.5 to +4.9 |
| alpha −0.5 − ev | −3.5 | 98.75%: −10.8 to +3.4 |
| alpha +0.5 − ev | +0.4 | 98.75%: −4.5 to +5.2 |
| alpha +1 − ev | +0.1 | 98.75%: −8.3 to +9.4 |
| best alpha per opponent (cross-fitted) − known | −2.4 | 95%: −9.0 to +3.8 |

![match 2](figures/match2.png)

- **No primary comparison is distinguishable from zero.** The success criterion was not met again.
- The three opponent-aware arms scored 2-4 points above `ev`, but the intervals are wide and `known`
  was 2 points *below* `ev` in match 1. Treat this as a lead, not a result.
- The best `alpha` per opponent changed between the two halves of the positions for three of the four
  opponents, which is what noise looks like.
- Knowing the true rating did not beat assuming 1500.
- Paired scores were much noisier than in match 1: a 2-point effect needs about **770 positions**.
  Stage 0 of the roadmap has to deal with this, for example by scoring every move with an evaluation
  in addition to the final result.

## 6. Proposed PPO architecture [S]

```
board ──► shared trunk (the existing residual net)
opponent ─► belief b over rating (updated from their moves) ──► FiLM on trunk features
                     │
   ┌─────────────────┼──────────────────────┬─────────────────────┐
 policy π(a|s,b)   WDL head (s, b)     error heads b_opp, b_us    confidence of b
                                       (supervised, auxiliary)
move = π restricted to { a : V*(s) - V*(s,a) <= ε(b) }
```

- **Reward:** game result only, `gamma = 1`. No risk reward. `δ` is an input, fixed at 0 unless the
  goal is a match situation.
- **Opponents:** a population of genuinely different players (several Maia levels, limited engines,
  past selves), with some held out for testing.
- **Advantage estimation:** against a fixed or sampled opponent this is a single-agent problem, so
  returns must **not** flip sign each ply as the current self-play code does.
- **Credit assignment:** with `gamma = 1` and long games, use the WDL head as the bootstrap, and
  adjudicate by engine only in evaluation, never as training reward.
- **Temporal consistency:** expected score is consistent. The `ε` limit is applied per move, so the
  total give-up over a game can accumulate; track it, and cap the cumulative budget if it drifts.
- **Adversarial search:** expectimax over the opponent model, with minimax underneath for `V*`.
- **Main danger:** the agent learns to exploit Maia's quirks, not human weakness. Held-out opponents
  of a different family are the check.

## 7. Roadmap

| stage | work | pass | stop if |
|---|---|---|---|
| 0. Fair test bed | agent and opponents matched so ev scores 0.4-0.7; enough positions for 2-point power | baseline in range | no setting reaches it |
| 1. Accurate `Q_θ` | rating-conditioned WDL model trained on human games (supervised, no PPO) | beats rating + eval logistic on held-out log loss | it does not |
| 2. **Does risk add information? (H1)** | add `S`, volatility to stage 1; no play needed | gain whose 95% interval excludes 0 | it does not: risk features are redundant, end this line |
| 3. Human meaning | blind ranking of move pairs by several players | a measure agrees with them above chance | none does: stop calling it risk |
| 4. Budgeted exploitation (H3) | `ε(b)` against fixed `ε`, matches, held-out opponents | confidence-dependent `ε` wins by 2+ points | it ties the best fixed `ε` |
| 5. PPO (**needs your approval**) | the architecture above | beats stage 4 on held-out opponents | no gain after an agreed compute budget |

Stages 1 and 2 are cheap and decide whether the rest is worth doing.

## Reproduce

```bash
.venv-maia/bin/python research_risk/positions.py
.venv-maia/bin/python research_risk/calibrate.py
.venv/bin/python research_risk/analyze_positions.py
.venv-maia/bin/python research_risk/match.py
.venv/bin/python research_risk/analyze_match.py
BETA=6 TAG=match2 POSITIONS=40 HOURS=2.5 .venv-maia/bin/python research_risk/match.py
.venv/bin/python research_risk/analyze_match.py match2
.venv-maia/bin/python research_risk/epistemic.py
.venv/bin/python research_risk/boards.py
```

Raw numbers are in [results/](results/). The first calibration run was wrong (a move listed twice made
Stockfish return 0.00); it is kept as `results/calibration_rows_buggy.json`. The other experiments never list a move twice.
