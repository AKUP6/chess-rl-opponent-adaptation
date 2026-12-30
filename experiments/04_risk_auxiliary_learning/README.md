# 4. Predicting risk as an auxiliary task

**Hypothesis.** Asking a value network to predict volatility and blunder vulnerability improves its
value prediction beyond what ordinary engine-evaluation targets give.

**Conclusion: not supported.**

## Status of the analyses

| analysis | status |
|---|---|
| Comparisons C - B and E - D, with the decision rule | preregistered ([PREREG.md](PREREG.md)) |
| Other test sets, calibration, hidden or noisy ratings | secondary, declared in advance |
| Larger auxiliary weight for arm E (`followup.py`) | **exploratory, added after seeing results** |

## Results (log loss gain; positive is better)

- Risk targets over opponent ratings alone, full data: +0.0061.
- Risk targets over engine-evaluation targets: -0.0003.
- Exploratory rerun fixing a weighting flaw in the design: +0.0011, under the preset bar of 0.003.

![Auxiliary task results](figures/aux_task.png)

Five arms, 540,949 parameters each, 5 seeds, up to 34,429 training games. Full-size runs had not
converged, and the smaller networks did worse than a four-feature logistic regression.

Full report: [REPORT.md](REPORT.md). Numbers: `results.json`, `followup.json`, `records/`.

## Reproducing

**Not reproducible from this repository alone.** The samples, engine labels and per-run predictions
(several hundred megabytes) are not included. They can be rebuilt from the Lichess file, which means
labelling and training again (hours). `analyze.py` and `followup.py` need those files.

```bash
.venv-maia/bin/python experiments/04_risk_auxiliary_learning/build.py
.venv-maia/bin/python experiments/04_risk_auxiliary_learning/label.py
python experiments/04_risk_auxiliary_learning/train.py
python experiments/04_risk_auxiliary_learning/analyze.py
python experiments/04_risk_auxiliary_learning/followup.py
```
