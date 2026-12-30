"""
Experiment 4: separate strategic risk from the judge's own uncertainty. Re-measure a subset with
a deeper Stockfish, and compare with our PPO champion's opinion of the same moves.

    .venv-maia/bin/python experiments/03_risk_preference/epistemic.py
"""

import json
import random
import sys
import time

import chess
import numpy as np
import torch

import common

sys.path.insert(0, str(common.ROOT / "src" / "engine"))
import helpers  # noqa: E402  (the project's own network code, read only)


def champion_value(model, board, move):
    """Champion's win expectation for the mover after `move` (its value is in [-1, 1])."""
    after = board.copy(stack=False)
    after.push(move)
    x = helpers.to_input(torch.from_numpy(helpers.encode_bytes(after))[None],
                         torch.full((1,), 0.375))
    with torch.no_grad():
        return (1 - float(model(x)[1])) / 2


def main(count=60):
    data = json.loads((common.RESULTS / "positions.json").read_text())
    data = random.Random(0).sample(data, count)
    maia, judge = common.Maia(), common.Judge(depth=12)
    model = helpers.load_net(helpers.CHAMPION_PATH)
    rows, began = [], time.time()
    for number, position in enumerate(data):
        board = chess.Board(position["fen"])
        for row in position["rows"]:
            move = chess.Move.from_uci(row["move"])
            deep = common.measure(board, move, board.turn, maia, judge, 1500, 1500)
            shallow = row["by_opp"]["1500"]
            rows.append(dict(position=number, shallow=shallow, deep=deep,
                             champion=champion_value(model, board, move)))
        if number % 15 == 14:
            print(f"  {number + 1}/{count}, {time.time() - began:.0f}s", flush=True)
            time.sleep(10)
    judge.close()
    out = {"moves": len(rows)}
    for name, f in (("value", lambda m: m["v_star"]), ("vulnerability", lambda m: m["b_opp"] + m["b_us"]),
                    ("volatility", lambda m: m["vol"]), ("edge", lambda m: m["b_opp"] - m["b_us"]),
                    ("variance", lambda m: m["var"])):
        a = np.array([f(r["shallow"]) for r in rows])
        b = np.array([f(r["deep"]) for r in rows])
        good = ~np.isnan(a + b)
        out[name] = dict(depth8_vs_depth12_r=float(np.corrcoef(a[good], b[good])[0, 1]),
                         mean_abs_change=float(np.abs(a - b)[good].mean()),
                         sd=float(b[good].std()))
    gap = np.array([abs(r["champion"] - r["deep"]["v_star"]) for r in rows])
    s = np.array([r["deep"]["b_opp"] + r["deep"]["b_us"] for r in rows])
    out["champion"] = dict(mean_abs_error_against_depth12=float(gap.mean()),
                           correlation_of_error_with_vulnerability=float(np.corrcoef(gap, s)[0, 1]))
    (common.RESULTS / "epistemic.json").write_text(json.dumps(out, indent=1))
    print("EPISTEMIC DONE", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
