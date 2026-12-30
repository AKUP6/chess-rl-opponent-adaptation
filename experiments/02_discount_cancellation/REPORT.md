# Temporal preference, uncertainty and strategy in a chess RL agent

Research report, 29 December 2026. No existing code, checkpoint or result was changed, and no training was run. The only additions are this `research/` folder.

**How to read the labels**

| Label | Meaning |
|---|---|
| **[E]** | Established in published work |
| **[D]** | Measured in this project (diagnostics or your results) |
| **[M]** | My mathematical deduction |
| **[H]** | Speculative hypothesis |

---

## 0. Executive summary

1. **Your search discount does nothing, and this can be proved.** Every searched line has the same depth, so $\gamma$ multiplies all of them by the same number. Its only remaining effect is a tiny change in how much the policy breaks ties. One undiscounted search predicted the chosen move in 600 of 600 cases. **[M][D]**
2. **The horizon acts through the learned value function, and only weakly.** The network was trained on targets $\gamma^{\text{plies left}} z$, where $z$ is the result. Changing the horizon input changes 16% of moves, with no detectable change in move quality. The network learned much less discounting than the formula asks for. **[D]**
3. **Opponent strength could not have been learned.** In training, the random "opponent Elo" changed only $\gamma$. The actual opponent was always the same network. Nothing in the data told the agent that a low number means a weaker opponent. **[M]**
4. **Discounting is the wrong tool for your goal.** It encodes "the game might stop before I get paid". Chess has no such random stop. Opponent strength changes how likely each side is to blunder, which belongs in the transition model. **[M]**
5. **Do not rerun the speed test with the better Elo estimator.** I suggested this earlier and I withdraw it: even a perfect estimate barely moves the search. **[M]**
6. **Recommended direction:** *belief-driven patience*. Model the opponent's and your own blunder rates as competing risks, update a belief about the opponent during the game, and measure how much score adaptive patience is actually worth. A toy version produces your original intuition (patience depends on opponent strength and runs out over time) without any discounting.
7. **An important limit on novelty:** in the simple version the mathematics is textbook optimal stopping. A contribution has to come from measuring it in a real competitive game, not from the formula.

---

## 1. The mathematics from first principles

### 1.1 What a discount factor says

A reward $r$ that arrives $t$ steps from now is worth $\gamma^t r$. One clean justification: if each step the process ends with probability $h$, independently of what you do, you collect the reward with probability $(1-h)^t$. So $\gamma = 1-h$. **[E]**

### 1.2 What it means in chess

The only reward is the result $z\in\{+1,0,-1\}$ at ply $T$. The discounted value is

$$V_\gamma = \mathbb E\big[\gamma^{T} z\big] = P(\text{win})\,\mathbb E[\gamma^T\mid\text{win}] - P(\text{loss})\,\mathbb E[\gamma^T\mid\text{loss}].$$

Three consequences **[M]**:

- A faster win is worth more, and a slower loss is less bad.
- A draw is worth 0 at any speed.
- This is a preference about **time**. It is not a control on **risk** in the sense of win probability. Because $\gamma^T$ is convex in $T$, a winning agent even prefers a gamble on game length over a sure length with the same average.

**Exchange rate.** Differentiating, $\partial \ln V / \partial T = \ln\gamma \approx -1/H$. Saving one ply is worth a fraction $1/H$ of the value. At $H=200$, saving 10 plies is worth giving up about 5% of the value of the position. That is a weak preference.

### 1.3 What your formula is

$$\gamma = 1-\frac1H,\quad H=\max\big(10,\;H_{elo}(1-0.5\min(ply/120,1))\big),\quad H_{elo}=40+360\,\mathrm{clip}\Big(\tfrac{Elo-800}{1600},0,1\Big)$$

$H$ is **not** how far the bot looks ahead. Search depth is always 3 plies. "A stronger opponent means look further ahead" is not something this parameter can do. **[M]**

---

## 2. What exists now

### 2.1 System

| Part | Detail |
|---|---|
| Network | 6 residual blocks, 80 channels, 19 input planes (one is $H/400$), policy over from × to, tanh value |
| Pretraining | Human moves from Lichess; value target $\gamma(H)^{\text{plies left}}z$ with a random Elo per sample |
| PPO | Self-play, 2.7 h, GAE with $\lambda=0.95$ and per-step $\gamma_t$; KL anchor to the pretrained net |
| Search | Policy-guided negamax, widths 14/8/5, frozen $H$, plus $0.05\log\pi$ as a tie-breaker |
| Opponent estimate | Ridge regression on move-quality features; Maia-2 added later |

### 2.2 Results, preserved as they are

| Result | Value |
|---|---|
| Strength before / after PPO (Stockfish scale) | about 1491 / 1689 (40 games per level) |
| Speed test, 2,020 games: score, dynamic minus baselines | +2.5 to +4.7 points, all 95% intervals include 0 |
| Speed test: moves to win, games both won | −4.3 to +2.0, all intervals include 0 |
| Opponent estimate at game end vs SF 1400 / 1600 / 1800 | 1494 / 1541 / 1561 |
| Elo error on human games: before / with Maia-2 | 184 / 149 |

**Pre-registered verdict: conjecture not supported.** That stands.

### 2.3 Exploratory reanalysis of the same games

"Moves to win among wins" conditions on an outcome the treatment can change, so it can mislead. A fairer measure counts every game: moves until a win, with non-wins counted as 100. This was chosen after seeing the data. **[D]**

| Dynamic minus | Moves (lower is better) | 95% interval |
|---|---|---|
| short (H=40) | −2.5 | [−6.7, 2.0] |
| medium (H=150) | −1.8 | [−6.1, 2.4] |
| long (H=400) | −1.2 | [−5.1, 2.8] |
| ply only | −2.3 | [−6.6, 2.0] |

All four point the same way, but they share the same dynamic games, so they are not four independent hints. None is significant.

**Power.** The paired score difference has a standard deviation of about 0.58. Detecting 3 points with 80% power needs about 3,000 pairs per comparison. You had about 320.

---

## 3. Why the hypothesis failed

### 3.1 The search discount cancels

**Claim [M].** Suppose every non-terminal leaf is at depth $D$ and $0<\gamma<1$. If the best line under root move $m$ ends in a non-terminal leaf, its value is $\gamma^D L_m$, where $L_m$ does not depend on $\gamma$.

**Proof.** Let $v_k$ be a node's value at depth $k$ and set $u_k = v_k/\gamma^{D-k}$. At a leaf, $u_D = V_{\text{net}}$. At an internal node $v_k=\max(-\gamma v_{k+1})$, so $u_k = \max(-u_{k+1})$, which contains no $\gamma$. A terminal node at depth $k$ has $u = e\,\gamma^{-(D-k)}$ with $e\in\{-1,0\}$. A loss there is larger in size than any network value, and losses at different depths keep the same order for every $\gamma<1$. So every max picks the same child. ∎

The move chosen is therefore

$$\arg\max_m\;\big[\gamma^{D}L_m + w\log\pi_m\big] \;=\; \arg\max_m\;\Big[L_m + \frac{w}{\gamma^{D}}\log\pi_m\Big].$$

**$\gamma$ in your search is just a rescaling of the policy weight $w$.** With $D=3$ and $w=0.05$: the effective weight is 0.0539 at $H=40$ and 0.0504 at $H=400$.

**Check [D].** On 300 positions at two horizons, the move predicted from one $\gamma=1$ search matched the real search 600/600.

| Search $\gamma$ | Moves differing from $\gamma=1$ |
|---|---|
| 0.9975 (H=400) | 0% |
| 0.975 (H=40) | 2% |
| 0.9 | 5% |
| 0.7 | 12% |
| 0.5 | 15% |

Remove the policy term and search $\gamma$ would have no effect at all, apart from forced terminal lines.

### 3.2 Why the horizon input changes moves

The network learned $V(s,H)\approx\mathbb E[\gamma_H^{L}z\mid s]$, where $L$ is the number of plies left. $L$ depends on the position, so **different leaves get different discounts** and the ranking can change.

| Diagnostic, H=40 vs H=400 (300 positions) **[D]** | Before PPO | Champion |
|---|---|---|
| Policy's top move changes | 3% | 7% |
| Searched move changes (backup $\gamma$ fixed) | 20% | 16% |
| Mean $\lvert V\rvert$ at H=40 | 0.285 | 0.145 |
| Mean $\lvert V\rvert$ at H=400 | 0.377 | 0.236 |

- The dependence was already present after imitation learning. PPO did not create it.
- It is not noise from ties: changing $H$ from 100 to 104 changes only 0.3% of moves.
- **It is not clearly useful either.** On 134 disagreements out of 900 positions, Stockfish (depth 12) rated the H=400 move +1.1 points of win chance better, 95% interval [−1.1, +3.3].

**The network's discounting is much weaker than the formula asks for.** On 3,000 positions from human games not used in pretraining, this is how much $V\cdot z$ grows from H=40 to H=400, against how much $\gamma^{L}$ grows for the same positions: **[D]**

| Plies left in the game | Required growth | Pretrained | Champion |
|---|---|---|---|
| under 20 | 1.27× | 1.26× | 1.47× |
| 20–60 | 2.2× | 1.35× | 1.66× |
| 60 or more | 5.6× | 1.43× | 1.76× |

The network cannot know how long a game will last, so some shortfall is expected, and these are human games rather than self-play. Still, giving the value head the matching $H$ barely improves its error (champion at H=400: 0.654 matched, 0.685 with H=40). So the $H$ input is better described as a mild confidence dial that sometimes reorders moves than as working discounting.

**Lesson.** In a search agent, discounting that matters lives in the value function. Discounting applied in a uniform-depth backup is nearly decorative. I expect experts would regard the second statement as known, so I do not claim it as new.

### 3.3 Does PPO handle dynamic discounting correctly?

The signs are right: the reward to the mover, the flip between players in GAE, and the terminal step all check out. **[D]** The design has four problems **[M]**:

1. **The opponent Elo has no causal effect in training.** One random number sets $\gamma$ for both sides of a self-play game. No behaviour specific to weak opponents can emerge. This is the deepest problem.
2. **The value target is not defined by what the network sees.** PPO bootstraps a product $\prod_k\gamma_k$ of shrinking discounts that depends on ply and Elo. The network sees only the current $H$. Different (Elo, ply) pairs give the same input and different targets.
3. **Pretraining and PPO learn different quantities.** Pretraining uses a constant $\gamma^{L}$; PPO uses the decaying product.
4. **The policy has little reason to use $H$.** Human moves in pretraining are independent of the random $H$, and the KL anchor keeps PPO close to that net.

Smaller points: `LAMBDA = 0.7` in `helpers.py` is not what PPO uses (0.95). Search evaluates leaves at the root's $H$, not at the leaf's ply.

### 3.4 Is discounting the right mechanism for strategic risk?

No. **[M]**

- It encodes termination that is independent of actions. Chess has none, apart from move caps and draw rules.
- A weak opponent changes **what happens next**, not **how much later rewards count**.
- It trades time against value. It has no handle on the variance of the result.
- One legitimate use remains: a lower $\gamma$ can act as regularisation when the model is inaccurate ([Jiang et al.](https://web.eecs.umich.edu/~baveja/Papers/gamma-AAMAS-final.pdf), search only). Then you would pick it by validation, not from opponent Elo. **[E]**

### 3.5 Does the Elo estimator differentiate enough?

Partly, and it does not matter much. **[D][M]**

- Comparing a 1400 game with an 1800 game, the estimate ranks them correctly 71% of the time.
- Putting each game's final estimate into the formula at ply 0 gives a mean $H$ of 196, 207 and 211, with a spread of about 20 within each level.
- A **perfect** estimator would give $H=175$ and $H=265$, so $\gamma^3 = 0.983$ and $0.989$. The search still would not notice.

### 3.6 Other weaknesses of the test

Stockfish was time-limited, so paired games diverge at random. Head-to-head games had many duplicates (66–69 distinct per 100). Four comparisons had no multiplicity correction. The pass rule required all four, which is conservative.

---

## 4. Literature

"Opened" means the abstract or page was fetched and checked. "Search only" means I saw it in search results. Summaries are paraphrases.

### 4.1 Adaptive and state-dependent discounting

| Work | What it already does | Check |
|---|---|---|
| [White, 2017](https://arxiv.org/abs/1609.01995) | Transition-based discounting | Opened |
| [Pitis, 2019](https://arxiv.org/abs/1902.02893) | Axioms that justify state-action dependent discounts | Opened |
| [Xu et al., 2018](https://arxiv.org/abs/1805.09801) | Learns $\gamma$ online by meta-gradient | Opened |
| [Agent57, 2020](https://arxiv.org/abs/2003.13350) | Picks among discount and exploration settings adaptively | Opened |
| [AdaGamma, 2026](https://arxiv.org/abs/2605.06149) | Learns a per-state discount in PPO and SAC | Opened |
| [Samiei et al., 2026](https://arxiv.org/abs/2607.20656) | Selects and mixes several horizons adaptively | Opened |

### 4.2 Horizon-conditioned and multi-timescale values

| Work | What it already does | Check |
|---|---|---|
| [Sherstan et al., Γ-nets, 2020](https://arxiv.org/abs/1911.07794) | **The discount as a network input.** Your $H$ plane is this idea | Opened |
| [Fedus et al., 2019](https://arxiv.org/abs/1902.06865) | Many exponential heads combined into hyperbolic discounting | Opened |
| [Romoff et al., 2019](https://arxiv.org/abs/1902.01883) | Splits values across timescales | Opened |
| [De Asis et al., 2020](https://arxiv.org/abs/1909.03906) | Fixed-horizon value functions | Opened |
| [Tessler & Mannor, 2020](https://arxiv.org/abs/2002.03327) | Reshapes rewards so short-horizon agents optimise total reward | Opened |

### 4.3 Winning faster in games

| Work | What it already does | Check |
|---|---|---|
| [Lc0 contempt and WDL rescaling, 2023](https://lczero.org/blog/2023/07/the-lc0-v0.30.0-wdl-rescale/contempt-implementation) | **Adjusts play using the Elo difference.** The closest engineering precedent to your idea | Opened |
| [Lc0 releases](https://github.com/LeelaChessZero/lc0/releases) | A "moves left" head predicting game length | Search only |
| [Shih et al., 2022](https://arxiv.org/abs/2112.02563) | "Faster to Life": AlphaZero variant that wins sooner | Opened |
| [KataGo](https://arxiv.org/abs/1902.10565) | Adds a score utility to win/loss | Opened |

### 4.4 Opponent modelling

| Work | What it already does | Check |
|---|---|---|
| [Maia-2, 2024](https://arxiv.org/abs/2409.20553) | Human move prediction conditioned on both ratings | Opened |
| [Allie, 2024](https://arxiv.org/abs/2410.03893) | Human-like play with time-aware search | Opened |
| [piKL, 2022](https://arxiv.org/abs/2112.07544) | Search regularised toward human policy | Opened |
| [ChessMimic, 2026](https://arxiv.org/abs/2606.04473) | Per-rating move, clock and outcome models | Opened |
| [Southey et al., Bayes' Bluff](https://www.alphaxiv.org/abs/1207.1411) | Bayesian opponent modelling in poker | Search only |
| [OpponentModeling (GitHub)](https://github.com/Emmennater/OpponentModeling) | Uses Maia probabilities to exploit and win faster | Search only |

### 4.5 Risk, multiple objectives, emergent preferences

| Work | What it already does | Check |
|---|---|---|
| [Noorani et al., exponential criteria](https://arxiv.org/abs/2212.09010) | Risk attitude as a parameter separate from $\gamma$ | Search only |
| [Hayes et al., 2022](https://arxiv.org/abs/2103.09568) | Guide to multi-objective RL | Search only |
| [Skalse et al., 2022](https://arxiv.org/abs/2212.13769) | Lexicographic RL | Search only |
| Sozou, 1998 (Proc. R. Soc. B) | Uncertain hazard gives hyperbolic discounting | **Not opened** (page blocked); known to me through Fedus et al. |
| [Risk-taking in adversarial games](https://escholarship.org/content/qt403764rd/qt403764rd.pdf) | Humans change risk-taking with opponent strength | Search only |

### 4.6 What I did not find

In a limited search I found no work that derives patience in a competitive game from **online belief about opponent blunder rates** and measures its value in chess. That is weak evidence of a gap, not proof. Before claiming novelty, search war-of-attrition and incomplete-information stopping games, and the citing papers of Maia-2.

---

## 5. Connection to your emergent-discounting work

I read your group's guide, *Evolving Patience*, not its code or raw results.

**A correction to the framing.** As the guide describes it, the preferences were not simply learned by agents trained with $\gamma=1$. Each agent had 16 value heads with different hazards; inherited **genes** chose the blend; evolution selected genes by survival-weighted score. Pickaxe World was still running and Craftax had not worked. **[D, from the guide]**

**What does not transfer [M].** An opponent's blunder is not a hazard that ends the game without reward. It is the arrival of a win. Your own blunder is the arrival of a loss. With constant rates $a$ (opponent) and $b$ (you), and $z=\pm1$,

$$P(\text{you benefit eventually}) = \frac{a}{a+b},$$

which does not involve time at all. So **do not turn opponent uncertainty into a discount factor.**

**What does transfer [M].** The engine behind Sozou's argument is that *surviving is evidence about which world you are in*. Here, an opponent who has not blundered for a long time is probably stronger than you assumed.

**The Craftax parallel.** There, the added hazard was swamped by stronger effects. Here, the discount was swamped completely. In both, a cheap "does this knob move anything?" check belongs before the expensive experiment.

---

## 6. Is there a signal to exploit?

Using the 305 games in your Lichess file that already have engine evaluations (no new engine work), counting moves that lose at least 0.2 win chance in contested positions: **[D]**

| Mover's rating | Blunder rate | 95% interval |
|---|---|---|
| under 1300 | 13.3% | [9.7, 17.6] |
| 1300–1500 | 10.4% | [8.7, 12.5] |
| 1500–1700 | 7.3% | [6.4, 8.2] |
| 1700–1900 | 6.0% | [4.8, 7.6] |
| 1900+ | 4.7% | [3.1, 6.3] |

- The rate differs about threefold across ratings and rises after move 15.
- Blunder counts vary 1.59 times more across player-games than rating and ply predict. There is something to learn **during** a game.
- Caveats: games with evaluations are a selected sample; the extra variation could come from position difficulty rather than the player.

---

## 7. Research directions

### Direction A: Belief-driven patience (recommended)

**Question.** Against an opponent of unknown strength, when should an agent stop keeping the tension and cash in, and how much score does getting this right provide?

**Formulation.** At each move you may *simplify*, worth $p$, or *continue*. If you continue, the opponent blunders with probability $a_\theta$ (you win), you blunder with probability $b$ (you lose), otherwise play goes on. $\theta$ is the unknown opponent type with belief $\pi_t$. With $\bar a_t=\mathbb E_{\pi_t}[a_\theta]$, continue while

$$\frac{\bar a_t}{\bar a_t+b} > p .$$

After a quiet move,

$$\pi_{t+1}(\theta) \propto \pi_t(\theta)\,(1-a_\theta-b).$$

**Intuition.** Every move without a blunder makes a strong opponent more likely. $\bar a_t$ falls, and at some point waiting is no longer worth it.

**Why one-step look-ahead is optimal [M].** $\bar a_t$ never rises on quiet moves, so once stopping is best it stays best. This is a monotone stopping problem.

**Toy result [D]** ($a$ = 0.13 weak, 0.047 strong, $b$ = 0.07, $p$ = 0.55; illustrative numbers):

| Prior that opponent is weak | Moves of patience |
|---|---|
| 0.4 | 0 |
| 0.6 | 6 |
| 0.8 | 16 |
| 0.95 | 32 |

This is your original intuition, derived rather than assumed.

**Sobering part [D].** Against a rule that never updates, the largest gain over a grid was **2.6 points** of expected score, and usually much less. Updating the belief and applying the threshold to the mean blunder rate is already exactly optimal here.

**Where a plug-in estimate does fail [M].** If a plan needs $k\ge2$ moves of commitment before it pays, its value involves $(1-a_\theta-b)^k$. This is nonlinear in $a_\theta$, so the value at the average rate differs from the average value. This is the chess version of your pickaxe example. It needs at least two future opponent moves; at one move, averaging is exact if you average the move probabilities (not the Elo).

**State-dependent version.** Learn $a(s,e_{opp})$ and $b(s,e_{us})$: the probability mass Maia-2 puts on moves that Stockfish labels blunders. $b$ is your "positional vulnerability".

**Difference from existing work.** Lc0 contempt applies a fixed Elo difference. Maia-based exploiters use a fixed assumed rating. Here the belief changes during the game, and patience is a measured output. Optimal stopping and Bayesian opponent models are old; the contribution would be the measurement and decomposition in chess.

**Why it avoids your failure.** Opponent strength changes outcome probabilities, so it cannot cancel out of a search.

**Falsifiable hypotheses [H].**
- H1: in at least 5% of positions where the agent is ahead, the choice under a 1100 belief differs from the choice under a 2000 belief.
- H2: online updating beats a fixed initial estimate by at least 2 points of score against opponents of hidden rating.
- H3: the agent's tendency to simplify rises with the number of opponent moves without error, holding the position evaluation fixed.

**Design.**

| Item | Choice |
|---|---|
| Positions | Human middlegames where the side to move is ahead (win chance 0.6–0.9) |
| Decision | Best simplifying move vs best tension-keeping move, expectimax over Maia-2 replies, at least 2 opponent turns |
| Baselines | Stockfish best; fixed-Elo exploiter (contempt-like); plug-in mean; oracle Elo |
| Ablations | No updating; no $b$; averaging Elo vs averaging values; depth 1 vs 2 vs 3 |
| Opponents | Maia-2 at hidden ratings **and** Stockfish-limited, which the belief model never saw |
| Metrics | Score, moves until win (all games), disagreement rate, calibration of the belief |

**Compute (estimate).** Maia-2 ran at roughly a few thousand position evaluations per second on your Mac. Two opponent turns cost a few thousand evaluations plus some Stockfish labelling per move, so seconds per move. The disagreement check on 500 positions is under an hour. A 2,000-game test is several nights at your low-load pacing.

**Failure modes.**
- Disagreements are too rare to affect score (gate 1 catches this).
- Simulated opponents are the same model used for beliefs, which flatters the method. That is why Stockfish-limited opponents are included.
- Maia-2 has coarse bins below 1100 and above 2000, and predicts humans, not engines.
- Labelling "simplify" is subjective; fix a rule in advance.

### Direction B: Duration-aware values

**Question.** Can an agent meet your actual goal, fewest moves subject to a win-rate floor, without any discount?

**Formulation.** Predict the joint distribution $p(z, T\mid s, e_{us}, e_{opp})$. Choose

$$\min_m \mathbb E_m[T\cdot \mathbf 1_{win}] + c\,P_m(\text{no win}) \quad\text{s.t.}\quad P_m(\text{win}) \ge \max_{m'}P_{m'}(\text{win}) - \delta.$$

Any discount, exponential or hyperbolic, can be computed afterwards from $p$.

**Difference.** Little: Lc0's moves-left head, Faster to Life and Γ-nets cover parts. The addition would be a measured win-rate/speed frontier by opponent rating.

**Why it helps.** Differences in duration come from the network at each leaf, so they do not cancel.

**Hypothesis [H].** With $\delta$ = 2 points, mean moves to win falls by at least 10% with score within 2 points of $\delta=0$.

**Design.** Freeze the trunk and train a small head on self-play and human games. Baselines: $\delta=0$; fixed $\gamma$ inside the value target; moves-left tie-break. Ablate opponent conditioning. Sweep $\delta$ and plot the frontier.

**Compute.** Head training takes an hour or two on the Mac; evaluation needs thousands of games.

**Failure modes.** Game length is very noisy; at about 1700 the bot's own blunders dominate; censoring by move caps.

### Direction C: A hidden-hazard adversarial testbed

**Question.** When a two-player game can be cut off at a hidden random rate, what temporal behaviour do optimal and learned players show, including preference reversals?

**Formulation.** Each game draws $h\sim F$; each ply it ends as a draw with probability $h$. Survival is $S(t)=\mathbb E_h[(1-h)^t]$, which is not exponential. Solve a small game (for example a king-and-pawn ending with an $\varepsilon$-blundering defender) **exactly** by dynamic programming with time in the state.

**Difference.** Your course work and Sozou concern a single agent. Here one side wants to hurry and the other to stall. I found no study of this, but did not search deeply.

**Why it helps.** Termination is real, so discounting is mathematically justified. Exact solutions remove value-function noise entirely.

**Hypothesis [H].** Under a mixture of hazards, the winning side's optimal policy switches from the quick-risky line to the slow-safe line as elapsed time grows; under a single known hazard it never does.

**Design.** Exact solver first, then PPO with and without a clock input. Baselines: single hazard with equal mean; $\gamma=1$. Metrics: reversal rate, regret against exact values.

**Compute.** Minutes to hours. By far the cheapest and most rigorous.

**Failure modes.** The result may follow so directly from theory that it is unsurprising. The chosen ending may offer no real quick-versus-safe choice.

### Direction D: Revealed time preferences in human chess

**Question.** In winning positions, how much win probability do players give up to finish sooner, and does this vary with rating and opponent rating?

**Formulation.** A logit choice model over Stockfish's top moves: $P(m)\propto\exp\{\beta(\log P_{win}(m) + \tau\log\gamma\cdot d_m)\}$, where $d_m$ is distance to finish. Estimate $\gamma$ by rating.

**Difference.** I found studies of risk-taking by rating, not of time preference. My search was narrow.

**Why it helps.** It measures a temporal preference instead of imposing one.

**Hypothesis [H].** After controlling for each move's blunder risk, the remaining preference for speed is near zero. Apparent impatience is really risk management.

**Design.** Lichess positions with Stockfish multi-move analysis; control for move naturalness using Maia-2; placebo test on positions where all moves have the same distance.

**Compute.** Tens of hours of light Stockfish analysis, spread over nights.

**Failure modes.** Time preference and error avoidance may not be separable; distance to finish is ill-defined outside forced mates.

---

## 8. Ranking

Scores from 1 (weak) to 5 (strong). These are my judgement, not measurements.

| Direction | Originality | Soundness | Feasibility | Rigor | Significance | Total |
|---|---|---|---|---|---|---|
| C: hidden-hazard testbed | 2 | 5 | 5 | 5 | 3 | 20 |
| A: belief-driven patience | 3 | 4 | 3 | 3 | 4 | 17 |
| B: duration-aware values | 2 | 4 | 4 | 4 | 2 | 16 |
| D: revealed preferences | 4 | 2 | 3 | 2 | 4 | 15 |

C scores highest overall because it is safe. **I still recommend A**, because it is the one that answers your question about uncertainty and strategy in a real competitive game. It has a cheap first gate that can kill it within a day. If it fails there, move to C.

---

## 9. Recommendation and roadmap

**Belief-driven patience.** *Against an unknown opponent, rational patience should depend on the belief about their error rate and shrink as they keep not erring. Does this matter in chess, and by how much?*

**Why it may be novel:** it joins rating-conditioned human models with a stopping rule updated during the game, and reports how much score each ingredient is worth.

**Still unverified:**
- That the choice differs often enough between opponent beliefs.
- That the difference is worth measurable score.
- That Maia-2's blunder probabilities are calibrated position by position.
- That nobody has done this (section 4.6).
- Sozou's paper itself, which I could not open.

### Steps, each with a stop rule

| Step | Work | Time | Continue only if |
|---|---|---|---|
| 1 | Write down the hypotheses, the definition of "simplify", metrics and thresholds | 1 evening | — |
| 2 | Calibrate Maia-2 blunder probability against real blunders by rating | 1 day | Predicted and observed rates agree within a few points per bin |
| 3 | **Gate:** on 500 ahead positions, count choice differences between 1100 and 2000 beliefs | under 1 h compute | At least 5% differ, and the median value gap among them is at least 2 points |
| 4 | Estimate the achievable gain exactly on those positions (no games) | 1 day | Expected gain at least 1 point averaged over all games |
| 5 | Add online belief updating; test calibration on human games | 2 days | Belief beats the starting prior at predicting later blunders |
| 6 | Pre-registered match: all baselines, both opponent families, common random seeds | several nights | — |
| 7 | Write up, whatever the sign | 1 week | — |

Step 6 needs your approval before it runs. If step 3 or 4 fails, the finding is "opponent-adaptive patience is worth almost nothing at this level", which is reportable alongside the cancellation result.

### What to do with the current project

It is a clean negative result with an exact explanation. A short write-up could say: *a horizon parameter in a fixed-depth search agent cannot express opponent-dependent strategy; here is the proof, the check, and where the parameter actually acts.* That is honest and useful, though not a major novelty.

---

## Appendix: reproducing the diagnostics

Scripts are in `research/diagnostics/`, run from the `chess` folder with `.venv`. None of them trains or writes into the project's results.

| Script | What it does |
|---|---|
| `d1.py` | Cancellation check, horizon-input effects, Stockfish quality of disagreements |
| `d2.py` | Reanalysis of `results/duel/games.csv` |
| `d3.py` | Blunder rates from evaluated Lichess games |
| `d4.py`, `d6.py` | Toy stopping problem and baseline comparison |
| `d5.py` | Value calibration against realised discounted results |

Sample sizes are small in places (300–900 positions, 305 evaluated games). Treat single percentages as estimates, not constants.
