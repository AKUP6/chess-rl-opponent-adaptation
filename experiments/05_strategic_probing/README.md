# 5. Probing an opponent

**Question.** Will an agent give up immediate reward to learn an opponent's hidden weakness from
match reward alone?

**Conclusion: this is what reward maximisation implies, and was shown before (Wang et al. 2016).
No novel claim.**

## Status of the analyses

| analysis | status |
|---|---|
| Exact solution, closed-form threshold, tabular learners | **exploratory** (run before the preregistration was written) |
| [PREREG.md](PREREG.md) | roadmap for the next stages; only stage 0 was run (study 6) |

## Results (10-game match, points out of 10)

| policy | score |
|---|---|
| never adapts | 5.50 |
| Bayes-optimal | 7.21 |
| told the weakness | 8.00 |

A follow-up idea, that learning is driven away from probing, appeared with plain gradient ascent but
largely disappeared with the optimiser used in practice. The learners were tabular; no recurrent
network was trained.

![Where probing is optimal](figures/probe_region.png)

Full report: [REPORT.md](REPORT.md).

## Configuration

10 games, delta 0.3, kappa 0.05, rho 0.8; learner seeds 0 to 4 (`game.py`, `learners.py`).

## Reproducing

```bash
python experiments/05_strategic_probing/check.py
python experiments/05_strategic_probing/theory.py
python experiments/05_strategic_probing/learners.py
python experiments/05_strategic_probing/figures.py
```

`learners.py` takes about seven minutes on an Apple M4 Pro. `learners.py` and `figures.py` overwrite the saved results and figures.
