"""
Risk and control targets for the training positions and 2,000 `seen` test positions. Stockfish runs
in 4 worker processes; Maia-2 runs afterwards. Resumable. Run with .venv-maia at low priority.

    .venv-maia/bin/python experiments/04_risk_auxiliary_learning/label.py
"""

import json
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "03_risk_preference"))
DATA = HERE / "data"
CHUNK = 4000  # samples per saved part
engine = None


def win(score):
    cp = score.score(mate_score=10000)
    return 1 / (1 + 10 ** (-max(-4000, min(4000, cp)) / 400))


def start_engine():
    global engine
    engine = chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish") or "/usr/local/bin/stockfish")
    engine.configure({"Threads": 1, "Hash": 16})


def values(fen):
    """{uci: win expectation for the side to move} over every legal move."""
    board = chess.Board(fen)
    n = board.legal_moves.count()
    if n == 0:
        return {}
    infos = engine.analyse(board, chess.engine.Limit(depth=6), multipv=n)
    return {i["pv"][0].uci(): win(i["score"].pov(board.turn)) for i in infos if "pv" in i}


def risk(board, table, policy):
    """(volatility, vulnerability, best value) of the side to move."""
    if not table:
        return 0.0, 0.0, 0.0 if board.is_checkmate() else 0.5
    moves = list(table)
    v = np.array([table[m] for m in moves])
    p = np.array([policy[chess.Move.from_uci(m)] for m in moves])
    p = p / p.sum()
    mean = p @ v
    return float(np.sqrt(p @ (v - mean) ** 2)), float(p @ (v.max() - v)), float(v.max())


def main():
    samples = [json.loads(line) for line in open(DATA / "samples.jsonl")]
    wanted = [i for i, s in enumerate(samples) if s["split"] == "train"]
    wanted += [i for i, s in enumerate(samples) if s["split"] == "seen"][:2000]
    import common
    maia, began = common.Maia(), time.time()
    with Pool(4, initializer=start_engine) as pool:
        for part, first in enumerate(range(0, len(wanted), CHUNK)):
            path = DATA / f"labels_{part:03d}.npz"
            if path.exists():
                continue
            ids = wanted[first:first + CHUNK]
            fens = [samples[i][k] for i in ids for k in ("fen", "next")]
            tables = pool.map(values, fens, chunksize=16)
            boards = [chess.Board(f) for f in fens]
            # Maia is rating-conditioned; group by rating pair rounded to 100 so it can batch
            groups = {}
            for j, i in enumerate(ids):
                s = samples[i]
                me, them = (int(round(x, -2)) for x in (s["me"], s["them"]))
                groups.setdefault((me, them), []).append(2 * j)
                groups.setdefault((them, me), []).append(2 * j + 1)
            buckets = {}
            for (me, them), rows in groups.items():
                key = (min(max(me, 1000), 2100), min(max(them, 1000), 2100))
                buckets.setdefault(key, []).extend(r for r in rows if tables[r])
            policies = {}
            for (me, them), rows in buckets.items():
                if rows:
                    for r, p in zip(rows, maia.policies([boards[r] for r in rows], me, them)):
                        policies[r] = p
            maia.cache.clear()
            out = np.zeros((len(ids), 6), np.float32)
            for j, i in enumerate(ids):
                vol, mine, best = risk(boards[2 * j], tables[2 * j], policies.get(2 * j))
                _, theirs, reply = risk(boards[2 * j + 1], tables[2 * j + 1], policies.get(2 * j + 1))
                # best value one move on is stated from the original mover's side
                out[j] = vol, mine, theirs, best, 1 - reply, samples[i]["left"]
            np.savez(path, ids=np.array(ids), targets=out)
            done = first + len(ids)
            print(f"  {done}/{len(wanted)} {time.time() - began:.0f}s", flush=True)
            time.sleep(20)  # let the machine cool
    print("LABEL DONE", flush=True)


if __name__ == "__main__":
    main()
