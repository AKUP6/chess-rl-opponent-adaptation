# 6. An opponent that patches its weakness

**Hypothesis.** If the opponent may fix a weakness after it is attacked, optimal play does something
that neither ignoring the patching nor short-sighted play would do.

**Conclusion: gate failed, 0 of 392 settings. The optimal agent only probes less.**

**Status: preregistered** ([PREREG.md](PREREG.md), stage 0 and its clarification, written before the
code was run). The same file holds study 5's roadmap.

The amount of probing still matters: the better of the two simple policies loses up to 0.50 points in
10 games. Grid: kappa 0.02 to 0.20, patch chance 0.05 to 1, 3 to 10 games, delta 0.3, rho 0.8.

![Patching](figures/patching.png)

Full account: section 11 of [study 5's report](../05_strategic_probing/REPORT.md).

## Reproducing

```bash
python experiments/06_adaptive_opponents/patching.py
```

Deterministic. Overwrites `results/patching.json` and the figure.
