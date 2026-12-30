# 3. Risk preference

**Hypothesis.** A bonus or penalty for positional risk, possibly depending on the opponent, scores
more than choosing the best expected value.

**Conclusion: no risk bonus beat expected value. The matches were too small to exclude small effects.**

## Status of the analyses

| analysis | status |
|---|---|
| Position measurements, calibration, textbook positions | exploratory |
| Match 1 (768 games) | preregistered ([PREREG.md](PREREG.md)) |
| Match 2 (1,280 games) | follow-up, **designed after seeing match 1**, fixed before its own games |

## Results

- A blunder-risk measure predicted human blunders well (AUC 0.89 against 0.66 from rating, move
  number and value). The label and the predictor used the same shallow engine.
- Match 1: the cautious setting lost 7.0 points against expected value; the agent scored about 0.96
  in every arm, a ceiling.
- Match 2: no primary comparison differed from zero.

![Match 2](figures/match2.png)

## Errors found and kept on record

- A move listed twice made Stockfish report 0.00 and inflated blunder predictions. The first output
  is kept (`results/*_buggy*`).
- An apparent "risk preference" turned out to be an algebraic identity and was withdrawn.

Full report: [REPORT.md](REPORT.md).

## Configuration

Seeds: positions 11, calibration 5, match start positions 23, bootstrap 0. Maia-2 levels 1100, 1500
and 1900; Stockfish limited to 1320; adjudication at depth 14.

## Reproducing

These three recompute tables and figures from the saved results (they overwrite them):

```bash
python experiments/03_risk_preference/analyze_match.py
python experiments/03_risk_preference/analyze_match.py match2
python experiments/03_risk_preference/analyze_positions.py
```

Regenerating the data needs the Maia-2 environment, Stockfish and the Lichess file, and takes hours:

```bash
.venv-maia/bin/python experiments/03_risk_preference/positions.py
.venv-maia/bin/python experiments/03_risk_preference/calibrate.py
.venv-maia/bin/python experiments/03_risk_preference/match.py
```
