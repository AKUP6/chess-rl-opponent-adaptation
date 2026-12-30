"""
Experiment 1: do the risk measures tell moves apart, do they depend on the opponent, and do
they say anything expected value does not? Also a set of hand-picked "textbook" moves.

    .venv-maia/bin/python experiments/03_risk_preference/positions.py
"""

import json
import random
import time

import chess
import chess.pgn

import common

LEVELS = [1100, 1500, 1900]
US = 1500

# (label, kind, moves leading to the position, move in question)
BOOK = [
    ("Fried Liver sacrifice Nxf7", "sacrifice", "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Nxd5", "Nxf7"),
    ("Same position, quiet d4", "alternative", "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Nxd5", "d4"),
    ("King's Gambit f4", "gambit", "e4 e5", "f4"),
    ("Same position, Nf3", "quiet", "e4 e5", "Nf3"),
    ("Evans Gambit b4", "gambit", "e4 e5 Nf3 Nc6 Bc4 Bc5", "b4"),
    ("Same position, d3", "quiet", "e4 e5 Nf3 Nc6 Bc4 Bc5", "d3"),
    ("Sicilian English Attack Be3", "sharp", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6", "Be3"),
    ("Sicilian Bg5", "sharp", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6", "Bg5"),
    ("Sicilian quiet h3", "quiet", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6", "h3"),
    ("Ruy Exchange Bxc6", "simplification", "e4 e5 Nf3 Nc6 Bb5 a6", "Bxc6"),
    ("Ruy retreat Ba4", "tension", "e4 e5 Nf3 Nc6 Bb5 a6", "Ba4"),
    ("Berlin queen trade dxe5", "simplification",
     "e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4 d4 Nd6 Bxc6 dxc6", "dxe5"),
    ("Scandinavian, developing Bc4", "quiet", "e4 d5 exd5 Qxd5 Nc3 Qa5 d4 c6 Nf3 Nf6", "Bc4"),
    ("Danish Gambit c3", "gambit", "e4 e5 d4 exd4", "c3"),
    ("Same position, Qxd4", "quiet", "e4 e5 d4 exd4", "Qxd4"),
    ("Queen's Gambit exchange cxd5", "simplification", "d4 d5 c4 e6 Nc3 Nf6", "cxd5"),
    ("Queen's Gambit Bg5", "tension", "d4 d5 c4 e6 Nc3 Nf6", "Bg5"),
    ("Poisoned pawn Qb3 line Qxb2", "precise", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bg5 e6 f4 Qb6 Qd2", "Qxb2"),
    ("Same position, Nc6", "quiet", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bg5 e6 f4 Qb6 Qd2", "Nc6"),
]


def sample(count, seed=11):
    """Contested middlegame positions from human games the other models did not train on."""
    rng, out, qualifying = random.Random(seed), [], 0
    with common.LICHESS.open(encoding="utf-8") as handle:
        while len(out) < count and (game := chess.pgn.read_game(handle)) is not None:
            h = game.headers
            if not (h.get("WhiteElo", "").isdigit() and h.get("BlackElo", "").isdigit()):
                continue
            moves = list(game.mainline_moves())
            if len(moves) < 40 or "Bullet" in h.get("Event", ""):
                continue
            qualifying += 1
            if qualifying <= 45_000 or rng.random() > 0.3:
                continue
            board = game.board()
            for move in moves[:rng.randrange(16, min(len(moves) - 4, 60))]:
                board.push(move)
            if not board.is_game_over() and board.legal_moves.count() >= 8:
                out.append(board.copy(stack=False))
    return out


def rows_for(board, moves, maia, judge):
    us = board.turn
    return [{"move": m.uci(), "san": board.san(m),
             "by_opp": {e: common.measure(board, m, us, maia, judge, US, e) for e in LEVELS}}
            for m in moves]


def main(count=300):
    common.RESULTS.mkdir(exist_ok=True)
    maia, judge = common.Maia(), common.Judge()
    book = []
    for label, kind, line, san in BOOK:
        board = chess.Board()
        try:
            for token in line.split():
                board.push_san(token)
            move = board.parse_san(san)
        except ValueError as error:
            print("skipped", label, error)
            continue
        book.append({"label": label, "kind": kind, "fen": board.fen(),
                     **rows_for(board, [move], maia, judge)[0]})
    (common.RESULTS / "book.json").write_text(json.dumps(book))
    print(len(book), "textbook moves done", flush=True)

    out, began = [], time.time()
    for number, board in enumerate(sample(count * 2), 1):
        value = judge.best(board, board.turn)[0]
        if not 0.2 < value < 0.8:
            continue
        moves = common.candidates(board, board.turn, maia, judge, US, US)
        out.append({"fen": board.fen(), "rows": rows_for(board, moves, maia, judge)})
        if len(out) % 25 == 0:
            (common.RESULTS / "positions.json").write_text(json.dumps(out))
            print(f"  {len(out)} positions, {time.time() - began:.0f}s", flush=True)
            time.sleep(10)
        if len(out) == count:
            break
    (common.RESULTS / "positions.json").write_text(json.dumps(out))
    judge.close()
    print("POSITIONS DONE", len(out), flush=True)


if __name__ == "__main__":
    main()
