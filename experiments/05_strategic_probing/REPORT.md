# Can reward alone teach an agent to probe an opponent?

## 1. Summary and recommendation

**Do not pursue "does probing emerge from competitive reward" as a discovery.** It is what return
maximisation implies when the opponent's type is hidden, and an agent paying reward to gain
information was shown in 2016.

The narrower open-looking angle I tried, *reward-only learning is driven away from probing, and free
passive information rescues it*, **did not survive a cheap test**: the effect appears with plain
gradient ascent and largely disappears with the optimiser PPO actually uses.

**Update, 2026-12-30:** the patching extension below was solved exactly and **failed its gate**
(section 11). I recommend closing this direction.

If you want to continue, the extension I would test is an opponent that **patches a weakness once it
is exploited**, starting with an exact solve and no training (section 10). Its novelty is unchecked.

No neural network was trained. Chess was not used. Earlier projects are untouched.

Labels below: **[deduced]** follows mathematically, **[computed]** comes from the exact solver or the
tabular diagnostic, **[speculative]** is a hypothesis.

## 2. Challenges to the starting assumptions

1. **Emergence is the expected outcome.** A hidden, fixed opponent type makes this a Bayes-adaptive
   MDP. The reward-maximising policy already prices information; no intrinsic bonus is needed
   [deduced]. Whether *optimisation finds it* is the real question.
2. **Against a fixed opponent this is a bandit, not yet a game.** Nothing strategic pushes back.
3. **A recurrent state that classifies the opponent shows nothing about probing.** Probing needs a
   decision where the agent takes something worse right now because of what it will learn.
4. **Chess is a poor first home.** One game gives a weak, confounded signal about a specific weakness
   and matches are short, both of which shrink the region where probing pays [speculative].

## 3. Closest prior work

| work | what it shows | how I checked |
|---|---|---|
| [Wang et al. 2016](https://arxiv.org/abs/1611.05763) | A recurrent A2C agent learns to pull a lower-paying "informative" arm first, then exploit | read the passage |
| [DREAM, Liu et al. 2020](https://arxiv.org/abs/2008.02790) | End-to-end meta-RL gets stuck: exploration and exploitation each wait for the other. Shows an exponential sample-complexity gain from decoupling, in a tabular example | read passages |
| [First-Explore, Norman & Clune](https://arxiv.org/abs/2307.02276) | Names the failure where exploration must give up reward; agents settle on never exploring | read passages |
| [MeLIBA, Zintgraf et al. 2021](https://arxiv.org/abs/2101.03864) | Meta-learns approximately Bayes-optimal behaviour towards unknown other agents, including costly information gathering | read passages |
| [Shen & How](https://arxiv.org/abs/1909.08735) | Hidden opponent type, with an explicit costly "probe" action; reward includes heuristic terms | read passages |
| [Carmel & Markovitch 1997](https://ijcai.org/proceedings/1997/89) | Model-based opponent exploration that sacrifices immediate reward (hand-added exploration rule) | full text |
| [Ray interference, Schaul et al. 2019](https://arxiv.org/abs/1904.11455) | Coupled learning dynamics create plateaus in policy gradient, analysed in small bandits | read passages |
| [VariBAD](https://arxiv.org/abs/1910.08348), [Ortega et al.](https://arxiv.org/abs/1905.03030), [Mikulik et al.](https://arxiv.org/abs/2010.11223) | Meta-trained recurrent agents approximate Bayes-optimal behaviour | abstracts |
| [Klenske & Hennig 2016](https://jmlr.org/papers/v17/15-162.html) | Dual control (Feldbaum's idea) as approximate Bayesian RL | abstract |
| [Keller, Rady & Cripps 2005](https://www.econometricsociety.org/publications/econometrica/2005/01/01/strategic-experimentation-exponential-bandits) | Economics of safe-versus-risky-arm experimentation with belief thresholds | abstract |
| [Albrecht & Stone 2018](https://arxiv.org/abs/1709.08071) | Survey of agents modelling other agents | abstract |
| [He et al. 2016 (DRON)](http://proceedings.mlr.press/v48/he16.pdf) | Learned opponent representation conditioning a Q-network | search summary |
| [Southey et al. 2005](https://arxiv.org/abs/1207.1411) | Bayesian opponent modelling in poker | search summary |
| [Fu et al. 2022](https://proceedings.mlr.press/v162/fu22b.html) | Switch between greedy and conservative play under opponent uncertainty | abstract |
| [StratFormer](https://arxiv.org/abs/2604.25796), [AlphaExploitem](https://arxiv.org/abs/2605.09150) | Recent learned exploitation in poker; a text search found no "probing" or "information gathering" | keyword search only |

**Not reviewed:** bounded-rationality exploitation theory beyond the above, and most of the
opponent-modelling literature. This was a focused search, not a systematic review.

## 4. The environment

A match of N games. The opponent is weak at tactics (T) or positional play (P), 50/50, fixed for the
match. Each game the agent picks:

| action | expected score | information |
|---|---|---|
| safe | 1/2 + κ | a signal only with probability ℓ (free, passive) |
| tactical | 1/2 + δ if T, 1/2 − δ if P | a signal, correct with probability ρ |
| positional | the mirror image | a signal, correct with probability ρ |

The two types have the same score against safe play and the same best response, so **no single
rating can tell them apart**. That is built in, not discovered.

- κ: cost of probing. δ: size of the weakness. ρ: how distinguishable. ℓ: free information. N: horizon.
- Defaults: N = 10, δ = 0.3, ρ = 0.8.
- Nothing is labelled a "probe". Attacking when you do not know the type is one only because of what
  it reveals. The cost does come from the rule that safe play pays κ above a blind attack.
- Scores are not observed during the match, and there is no discounting.

## 5. Mathematics

**Belief.** With b = P(T), a signal y ∈ {T, P} updates it by Bayes' rule:
b' = ρb / (ρb + (1−ρ)(1−b)) for y = T, and b' = (1−ρ)b / ((1−ρ)b + ρ(1−b)) for y = P.
No signal leaves b unchanged. Log-odds move by ±log(ρ/(1−ρ)), so the net signal count is a
sufficient statistic [deduced].

**Bellman equation**, n games left, s(a) = 1 for attacks and ℓ for safe:

V_n(b) = max_a [ r(b,a) + s(a)·E V_{n−1}(b') + (1 − s(a))·V_{n−1}(b) ],  V_0 = 0.

**Splitting the value of an action.** Let VOI_n(b) = E V_{n−1}(b') − V_{n−1}(b), which is ≥ 0 because
V is convex in b. Then

Q(attack) − Q(safe) = [ r(b, attack) − r(b, safe) ] + (1 − ℓ)·VOI_n(b)

**Probe when** (cost of probing right now) < (1 − ℓ)·VOI. The myopic rule attacks only when
δ|2b−1| > κ. Probing is the extra attacking inside |2b−1| ≤ κ/δ [deduced].

**Two games, closed form.** With G = δ(2ρ−1) − κ > 0: safe then best is worth 2(1/2+κ) + ℓG, and
attack then best is worth 2(1/2+κ) − κ + G. So probe exactly when

**κ < κ\* = (1−ℓ)·δ(2ρ−1) / (2−ℓ)**   [deduced; matches the solver]

No probing at all when ℓ = 1 (information is free), ρ = 1/2 (useless) or N = 1 (no later use). The
solver confirms all three controls.

**Dependence** [computed]:

![threshold](figures/threshold.png)

- Longer horizon: probing stays worthwhile at higher cost. For N = 2, 3, 5, 10, 20, 50 the threshold
  is 0.090, 0.134, 0.181, 0.230, 0.262, 0.284 (approaching δ = 0.3).
- Larger weakness and more distinguishable behaviour raise it; free information lowers it.
- Uncertainty: probing happens only near b = 1/2, in the band above.

![region](figures/probe_region.png)

**Exact values** at κ = 0.05, in points over 10 games:

| agent | value |
|---|---|
| no memory (best fixed action) | 5.50 |
| certainty-equivalent (acts on its current belief, ignores information) | 5.50 |
| Bayes-optimal | 7.21 |
| oracle (told the type) | 8.00 |

The certainty-equivalent agent never leaves safe play, so it never learns. The optimal agent gives up
0.05 in game 1 and averages 0.13 to 0.24 above safe play afterwards, with about 1.6 probing games per
match. Comparing passive and active *recurrent networks* (agents 2 and 3 of your list) needs training
and has not been done.

## 6. When reward-only learning is pushed away from probing

Take two games and ℓ = 0. Let p = P(probe) and q = P(act correctly on the signal). Gradient flow on
the two logits α, β gives α' = p(1−p)(q − q\*)·G and β' = q(1−q)·p·G, with q\* = κ/G.

While the agent is bad at using information (q < q\*) probing is punished. But it only learns to use
information when it probes. Dividing the two equations and integrating [deduced]:

α + e^α − F(β) is constant, F(β) = (1−2q\*)β + (1−q\*)e^β + q\*e^(−β)

so the lowest probing probability is fixed by F(β₀) − F(logit q\*). `theory.py` matches this to within
0.0002. It grows exponentially as initial competence q₀ falls:

| q\* | q₀ | lowest p | time to recover (flow units) |
|---|---|---|---|
| 0.5 | 0.33 | 0.47 | 12 |
| 0.5 | 0.10 | 0.067 | 191 |
| 0.5 | 0.05 | 0.0005 | 20,735 |

In this toy the suppression is temporary with exact gradients. With sampled data, a low enough p means
no probes are ever sampled. The general problem is DREAM's and First-Explore's; I only add a closed
form for one two-parameter case, and have not searched whether it is already written down.

## 7. Diagnostic: tabular policy gradient

The learner is a table over (games left, belief): it gets **perfect memory for free** and only has to
learn what to do. 10 games, 12 costs × 6 free-information rates. "Sampled" uses 256 matches per
update, win/loss rewards, Adam, entropy 0.01, and an exact value baseline (kinder than PPO's learned
critic). Exploratory: not preregistered.

![learned](figures/learned_vs_optimal.png)

Orange marks the optimal boundary. Cells where probing is optimal and the learner does it, ℓ = 0:

| learner | cells | mean regret (points per match, ℓ = 0) |
|---|---|---|
| exact gradient | 5 / 11 | 0.105 |
| + entropy bonus | 9 / 11 | 0.029 |
| exact gradient, Adam | 10 / 11 | 0.006 |
| sampled, Adam, entropy | 10 / 11 | 0.008 |

![curves](figures/learning_curves.png)

- At the cost plotted, every learner is first pushed away from probing, as predicted.
- Plain gradient then often fails to return, and a little free information (ℓ = 0.1) rescues it
  (8 of 10 cells).
- **With Adam or sampled training it recovers by itself.** Misses are confined to costs close to the
  threshold, where little is at stake. Free information does not speed the sampled learner up; at
  ℓ = 0.3 the dip is deeper, though that cost is also nearer its threshold, so the two are mixed.

So the proposed failure-and-rescue effect is mostly an optimiser artefact at this level. A recurrent
network must learn memory and probing together, which this does not test.

## 8. Your provisional hypotheses

| hypothesis | status |
|---|---|
| Recurrent memory separates equal-strength weaknesses | untested (memory was given) |
| Reward alone selects informative actions when worth it | true in the tabular case [computed]; known before |
| Less uncertainty, less probing | true of the optimal policy [computed] |
| Shorter horizon, less probing | true of the optimal policy [computed] |
| Learned probing approaches Bayes-optimal | close with Adam, except near the threshold [computed] |
| Generalises to unseen weakness combinations | untested; needs a factored weakness vector |

## 9. Proposed contribution and its limits

**Depletable information** [speculative]. The opponent has a weakness; each time it is successfully
exploited they may fix it. A probe now buys information and uses up some of what the information is
worth. Questions: does the optimal agent delay, probe less, or deliberately choose a weaker signal to
avoid alerting the opponent, and do learned agents find that?

Limits: the obvious outcome is simply "probe less", which would not be interesting. One short search
found nothing on it, which is weak evidence; restless bandits, non-stationary opponent modelling and
strategic-teaching work must be checked before any claim. It is still a single learner against a
scripted opponent.

## 10. Roadmap

See [PREREG.md](PREREG.md): first an exact solve of the depletion game with a stop rule, then, only
with your approval, a small recurrent PPO study.

## 11. Result: the patching opponent (stage 0)

After each attack on a live weakness the opponent fixes it with probability μ, silently. Solved
exactly, over 392 cells (7 costs, 7 values of μ, matches of 3 to 10 games). The solver matches a
brute-force version and, at μ = 0, the original solver. The rule for reading the gate was written
into PREREG.md before the code was run.

**Gate: at least 10% of cells must have optimal play doing something neither comparator would.
Result: 0 of 392 cells; no such move occurs in any match** [computed].

The comparators are the optimal policy that ignores patching, and a myopic player that knows about it.
In five cells I checked each separately: where optimal play departs from the first, it plays safe
(holds back); where it departs from the second, it attacks (probes). It sits between them, which is
the "just probe less" outcome that section 9 named as uninteresting.

The difference in score is not negligible: the better of the two simple policies loses up to 0.50
points in a 10-game match, with the largest losses at μ = 0.1. Knowing *how much* less to probe
matters; there is just no new kind of behaviour.

![patching](figures/patching.png)

Scope: one patching rule (any attack on the weakness, not only a cracked one), δ = 0.3, ρ = 0.8, two
weaknesses, and no quiet-probe action. Two short searches found no match for this exact game, the
nearest being [rotting bandits](https://arxiv.org/abs/1702.07274) (abstract-level). I have not
changed the rules in search of a region where it passes.

## Files

`game.py` solver · `check.py` brute-force and control checks · `theory.py` · `learners.py` ·
`figures.py` · `patching.py` · `results/` · `figures/`
