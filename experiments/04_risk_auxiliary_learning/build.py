"""
Parse the games, make the splits and pick positions (see PREREG.md). Run with .venv-maia.

    .venv-maia/bin/python experiments/04_risk_auxiliary_learning/build.py
"""

import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import chess
import chess.pgn

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PGN = HERE.parents[1] / "data" / "lichess_db_standard_rated_2013-01.pgn"
PER_GAME = 4
HELD_OPENINGS = {f"B{n}" for n in range(10, 20)} | {f"C{n:02d}" for n in range(20)}


def bucket(text, salt):
    """A stable number in [0, 1) for a name."""
    return int(hashlib.sha1((salt + text).encode()).hexdigest()[:8], 16) / 16 ** 8


def usable(h):
    """(white rating, black rating, clock seconds) if the headers qualify, else None."""
    try:
        base, increment = map(int, h.get("TimeControl", "-").split("+"))
        white, black = int(h["WhiteElo"]), int(h["BlackElo"])
    except (ValueError, KeyError):
        return None
    if base + 40 * increment < 180 or h.get("Termination") not in ("Normal", "Time forfeit"):
        return None
    if h.get("Result") not in ("1-0", "0-1", "1/2-1/2"):
        return None
    return white, black, base + 40 * increment


def split_of(h, white, black):
    unseen = [bucket(h.get(side, "?"), "player") < .2 for side in ("White", "Black")]
    if all(unseen):
        return "unseen"
    if any(unseen):
        return None
    average = (white + black) / 2
    if average < 1300:
        return "low"
    if average >= 1850:
        return "high"
    if h.get("ECO", "?") in HELD_OPENINGS:
        return "opening"
    draw = bucket(h.get("Site", "?"), "game")
    return "seen" if draw < .14 else "val" if draw < .21 else "train"


def main():
    DATA.mkdir(exist_ok=True)
    began, counts, read = time.time(), Counter(), 0
    with open(PGN) as source, open(DATA / "samples.jsonl", "w") as out:
        while True:
            start = source.tell()
            headers = chess.pgn.read_headers(source)
            if headers is None:
                break
            read += 1
            if read % 20000 == 0:
                print(f"  {read} games, {time.time() - began:.0f}s", flush=True)
            info = usable(headers)
            if info is None:
                continue
            white, black, clock = info
            split = split_of(headers, white, black)
            if split is None:
                counts["discarded (one unseen player)"] += 1
                continue
            # read_headers skipped the moves, so go back and read this game in full
            after = source.tell()
            source.seek(start)
            game = chess.pgn.read_game(source)
            source.seek(after)
            moves = list(game.mainline_moves())
            if len(moves) < 20:
                continue
            counts[split] += 1
            rng = random.Random(headers.get("Site"))
            chosen = set(rng.sample(range(8, len(moves) - 1), min(PER_GAME, len(moves) - 9)))
            result = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}[headers["Result"]]
            board = game.board()
            for ply, move in enumerate(moves):
                if ply in chosen:
                    turn = board.turn
                    z = result if turn else -result
                    later = board.copy(stack=False)
                    later.push(move)
                    out.write(json.dumps(dict(
                        split=split, game=headers["Site"].rsplit("/", 1)[-1], fen=board.fen(),
                        next=later.fen(), ply=ply, left=(len(moves) - ply) / len(moves),
                        me=white if turn else black, them=black if turn else white,
                        clock=clock, z=z)) + "\n")
                board.push(move)
    print("BUILD DONE", json.dumps(counts), f"{time.time() - began:.0f}s", flush=True)
    (DATA / "counts.json").write_text(json.dumps(counts))


if __name__ == "__main__":
    main()
