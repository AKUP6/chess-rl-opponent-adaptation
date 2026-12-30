"""
Exploratory, added AFTER the results (not part of PREREG.md; cannot change its verdict).

The auxiliary loss is a mean over the targets in use, so arm E gave each engine-eval target half
the weight arm D did. Rerun E at full size with weight 2.0, which restores D's per-target weight.

    .venv/bin/python experiments/04_risk_auxiliary_learning/followup.py
"""

import json


import analyze_tools as A
import train as T

d = T.load()
for seed in range(T.SEEDS):
    T.train(d, "E_both", "full", seed, 2.0)

result = A.compare_runs(d, ("E_both", 2.0), ("D_eval", 1.0))
(T.HERE / "followup.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
