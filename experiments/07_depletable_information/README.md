# 7. Depletable information

**Hypothesis.** When using knowledge of a weakness can destroy it, optimal play shows a strategy,
such as concealing or saving information, that standard theory does not already explain.

**Conclusion: no-go.**

**Status: preregistered** predictions and pass rule ([PREREG.md](PREREG.md)). Variants added later are
labelled in the report.

## Results

- One behaviour is caused by patching: probing before an exploit that would otherwise be taken at
  once. It appears mostly where exploiting is barely profitable.
- Preferring a gentle probe follows from the assumed costs.
- Holding back a known weakness pays only when a more important round follows.
- Concealment in the sense of hiding knowledge is not expressible in this model.

![Depletable information](figure.png)

Two errors (a grid-interpolation artefact and a wrongly built comparison) were found and fixed before
the reported numbers. Full report: [REPORT.md](REPORT.md).

## Reproducing

No networks, engine or data. Takes a few minutes. Overwrites the saved results.

```bash
python experiments/07_depletable_information/experiments.py
python experiments/07_depletable_information/verify.py
python experiments/07_depletable_information/condition.py
```
