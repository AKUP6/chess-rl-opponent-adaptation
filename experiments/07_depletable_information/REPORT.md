# Depletable information: toy experiment

## Verdict: no-go

One behaviour is real and caused by patching: **the optimal agent sometimes probes before an exploit
that it would take at once if the opponent could never patch.** It follows from a one-line accounting
identity, appears mostly where exploiting is barely worth it, and is the familiar "check before you
use up the thing" logic. I do not think it supports a research claim.

I recommend abandoning the depletable-information hypothesis. No networks, PPO, engine or data were
used.

## Model

Hidden state: weak at T, weak at P, or patched. Actions: safe, and {subtle probe, aggressive probe,
exploit} against either side. The agent sees whether the opponent "cracked", not whether it patched.
Full rules are in [PREREG.md](PREREG.md), written before the solver.

Belief b = (b_T, b_P, b_patched). For action a and signal y:

b'(s') ∝ Σ_s b(s) · L_a(y | s) · K_{a,y}(s' | s)

K moves a live state to patched with probability f_a·μ, when a targets it and it cracks (f = 0.1
subtle, 0.5 aggressive, 1 exploit). With n rounds left and stake w:

V_n(b) = max_a [ w·r(b,a) + Σ_y P(y | b,a) · V_{n−1}(b') ], V_0 = 0

r(safe) = 1/2 + κ, r(probe) = 1/2 + κ − cost, r(exploit side i) = 1/2 − X + 2X·b_i.

## Theory, then check

| claim | reason | numerical check |
|---|---|---|
| Stopping is never strictly better than doing the same later | safe changes neither state nor belief, so its order is irrelevant | returning from safe is worth ≤ 1e−14 |
| With the state known and equal stakes, never hold back a profitable exploit | excess value W ≤ (X−κ)/λ, λ = patch chance per exploit | oracle never waits (81 cases) |
| Information never hurts, patching law fixed | Blackwell: an extra signal can be ignored | value rises with probe accuracy |
| Without patching, never probe a side before a profitable exploit of it | the exploit pays more and its signal is at least as informative | frequency 0 with μ = 0 |

So "obtaining more information reduces lifetime reward" cannot happen through the information. It can
only happen because the action that gets it also changes the opponent.

## The behaviours you asked about

Shares are the mean fraction of 12-round matches showing the behaviour under optimal play, over a
third of the patching settings.

| rule changed | probe before a profitable exploit | subtle instead of aggressive | switch probe type |
|---|---|---|---|
| as specified | 0.251 | 0.375 | 0.009 |
| subtle patches as much as aggressive | 0.148 | 0.349 | 0.006 |
| probes never patch | 0.543 | 0.385 | 0.052 |
| both probes cost the same | 0.658 | 0.129 | 0.422 |
| same cost and same patching | 0.660 | **0.000** | 0.293 |
| nothing is ever patched | **0.000** | 0.005 | 0.000 |

| behaviour | finding |
|---|---|
| Choose the less informative probe | Entirely priced by the rules: gone when both probes cost and patch the same |
| Know a weakness but not exploit it | Never with equal stakes once it is known to be live. With a 3× round later, yes: the agent waits for it |
| Delay exploitation | Only as "probe first" (below), or for a high-stakes round. Waiting idly is never strictly better |
| Switch probe strategy as the opponent adapts | Rare as specified (under 1% of matches) and needs patching. Changing probe costs moves it a lot, so it mostly reflects the price list |
| More information lowers reward | Only via the patching attached to the action |

Exact-tree rechecks on 6-round matches: probe-before-exploit 60 of 60 sampled states confirmed
(largest margin 0.047 points); less-informative 58 of 60; switching 2 of 2 flagged; "stop then act"
0 of 1.

## The one surviving behaviour

Smallest case: two rounds, weakness known to be at T, still live with probability q. For an action
with accuracy α and patch factor f, the second round is worth, above safe play,

H(α,f) = [2Xqα(1−fμ) − c(X+κ)]⁺ + [2Xq(1−α) − (1−c)(X+κ)]⁺, c = qα + (1−q)(1−α)

Probe first exactly when

**H(ρ_s, f_s) − H(ρ_a, 1) > (2Xq − X − κ) + cost_subtle**

that is, when the future value saved by not risking the patch exceeds the score given up now. The
closed form matches the solver to 5e−16 on 3,000 random cases. The behaviour occurred in only 9 of
those 3,000.

![region](figure.png)

The figure uses a favourable setting (free subtle probe, large X, weak exploit signal). Even there the
region is a strip just above the break-even belief (the dashed line). The 6-round panel is drawn on a
coarser grid.

Intuition: without patching, a successful exploit is the best probe. With patching, the same success
that reveals the weakness may destroy it, so part of what it teaches is worthless.

## Policies compared

Mean score over all 2,592 settings (3 to 20 rounds), by patch probability:

| μ | Bayes-optimal | myopic | assumes permanent | oracle |
|---|---|---|---|---|
| 0 | 7.77 | 7.08 | 7.76 | 8.20 |
| 0.2 | 6.06 | 5.94 | 4.64 | 6.75 |
| 0.5 | 5.79 | 5.77 | 3.50 | 6.21 |
| 1 | 5.78 | 5.77 | 2.95 | 5.94 |

Assuming weaknesses are permanent is very costly. But once patching is fast (μ ≥ 0.5) the myopic
player is within 0.03 of optimal on average, so there is little room for strategic subtlety.

## Concealing knowledge

This model cannot express it. The opponent reacts to what happens, never to what the agent knows. An
opponent that reasons about your knowledge turns this into a repeated game with incomplete
information, where "using information reveals it" is a classic subject (Aumann and Maschler; I did
not re-check that work here). I would not expect an easy gap there either.

## Novelty check (focused, mostly second-hand)

| area | closest work | relation | how checked |
|---|---|---|---|
| Timing an exploit that gets patched | [Axelrod & Iliev 2014](https://public.websites.umich.edu/~axe/PNAS-2014-Axelrod-1298-303.pdf) | hold a resource for high stakes; use it sooner if it is fragile | search summary; PDF timed out |
| Stop versus continue, unequal stakes | [Berry & Fristedt 1979](https://www.projecteuclid.org/journals/annals-of-statistics/volume-7/issue-5/Bernoulli-One-Armed-Bandits--Arbitrary-Discount-Sequences/10.1214/aos/1176344792.full) | never return from the known arm only for regular discount sequences | later papers quoting it |
| Probes that leave the target unchanged, exploits that change it | [POMDPs Make Better Hackers](https://arxiv.org/abs/1307.8182) | the same scan-then-exploit structure | search summary |
| Arms that degrade with use | [Rotting bandits](https://arxiv.org/abs/1702.07274) | depletion, without hidden weakness types | search summary |
| Restless and partially observed arms | [review](https://arxiv.org/abs/2601.13045) | general framework containing this model | search summary |
| Dual control | [Klenske & Hennig 2016](https://jmlr.org/papers/v17/15-162.html) | actions valued for what they reveal and what they do | abstract |
| Probing that affects the other party | [Sadigh et al. 2016](https://people.eecs.berkeley.edu/~anca/papers/IROS16_active.pdf) | active information gathering about a person | search summary |

I did not find this exact model. That is weak evidence, and the decision does not rest on it.

## Errors caught along the way

1. Apparent "stops, then acts again" behaviour on long matches is interpolation error in the belief
   grid; theory rules it out and the exact tree found none.
2. My first test of "delay caused by patching" removed the already-patched possibility from the
   comparison belief. It was corrected to use the same belief before the numbers above were produced.

## Limits

One family of rules, a fixed patch ordering (subtle < aggressive < exploit), one opponent that never
reasons, no forgetting of patches. Sweep values come from an interpolated grid (error under 2e−4
against the exact tree in four checks) and 1,000 simulated matches per setting. The stakes test used
one 3× round.

## Follow-up experiment

None proposed. A learned agent reproducing this would show that reinforcement learning can solve a
small POMDP, which is known.

## Files

`PREREG.md` · `solve.py` · `experiments.py` · `verify.py` · `condition.py` · `results.json` ·
`verify.json` · `figure.png`
