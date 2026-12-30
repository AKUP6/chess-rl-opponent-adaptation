"""
The conjecture: discounting set by the opponent's strength and the game ply wins faster
than a fixed horizon, without giving up win rate.

Every bot is the same network with the same search. Only the horizon differs. They are
compared two ways: against the same Stockfish levels from the same openings, and head to
head against the dynamic bot.

The pass rule, fixed before any game is played: against a baseline, dynamic must
  1. win in fewer moves (paired games both won, 95% interval entirely below zero), and
  2. score no more than 5 points worse (95% interval of the difference above -0.05).

    python duel.py --hours 3.5        # results in results/duel, safe to stop and resume
"""

import argparse
import csv
import json
import multiprocessing
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src" / d) for d in ("engine", "training")]

import experiment
import helpers
import rating

OUT = helpers.ROOT / "outputs" / "duel"
FIXED = {"short": 40.0, "medium": 150.0, "long": 400.0}
BOTS = [*FIXED, "ply_only", "dynamic"]
LEVELS = [1400, 1600, 1800]
CELL = 20  # games per matchup per round: 10 openings, both colours
RULE = "faster (paired, CI below 0) and score difference CI above -0.05"


class RatingTracker:
    """Live opponent estimate from the new per-move features, shrunk toward the prior."""

    def __init__(self, engine, network, book, prior=helpers.PRIOR_ELO, k=helpers.PRIOR_K):
        self.engine, self.network, self.book = engine, network, book
        self.prior, self.k, self.rows = prior, k, []

    def observe(self, board, move):
        row = rating.judge_move(board, move, self.engine, self.network)
        if row is not None and not helpers.in_book(self.book, board, move):
            self.rows.append(row)

    @property
    def moves(self):
        return len(self.rows)

    @property
    def elo(self):
        if self.moves < 5:
            return self.prior
        guess = rating.predict(rating.summarise(self.rows))
        return (self.k * self.prior + self.moves * guess) / (self.k + self.moves)


_shared = {}  # per worker process


def shared():
    if not _shared:
        torch.set_num_threads(1)
        _shared["model"] = helpers.load_net(helpers.CHAMPION_PATH, helpers.best_device())
        _shared["engine"], _shared["network"] = rating.open_judges()
        _shared["book"], _ = helpers.load_book()
    return _shared


def make_bot(name):
    s = shared()
    tracker = None
    if name in FIXED:
        horizon = lambda ply: FIXED[name]
    elif name == "ply_only":
        horizon = lambda ply: helpers.dynamic_horizon(helpers.PRIOR_ELO, ply)
    else:
        tracker = RatingTracker(s["engine"], s["network"], s["book"])
        horizon = lambda ply: helpers.dynamic_horizon(tracker.elo, ply)
    return experiment.SearchBot(s["model"], horizon, tracker)


def distinct_openings(book, count, plies=8):
    """The same list every time, with no line repeated: head-to-head bots are deterministic."""
    lines, seen, seed = [], set(), 0
    while len(lines) < count and seed < count * 50:
        line = experiment.openings(book, 1, plies, seed)[0]
        key = tuple(move.uci() for move in line)
        if key not in seen:
            seen.add(key)
            lines.append(line)
        seed += 1
    return lines


def play(white, black, opening):
    """Players are (choose_move, observe). Returns (White's score, plies)."""
    board = chess.Board()
    for move in opening:
        board.push(move)
    while helpers.terminal_value(board) is None and board.ply() < experiment.MAX_GAME_PLIES:
        mover, other = (white, black) if board.turn else (black, white)
        move = mover[0](board)
        other[1](board, move)
        board.push(move)
    if not board.is_checkmate():
        return 0.5, board.ply()
    return (0.0 if board.turn else 1.0), board.ply()


def play_cell(job):
    """job = (bot, opponent, round): opponent is a Stockfish level or another bot's name."""
    name, opponent, number = job
    s = shared()
    lines = distinct_openings(s["book"], (number + 1) * CELL // 2)
    stockfish = experiment.stockfish_at(opponent) if isinstance(opponent, int) else None
    rows = []
    try:
        for game in range(number * CELL, (number + 1) * CELL):
            if game // 2 >= len(lines):
                break
            random.seed(game)
            color = game % 2 == 0
            bot = make_bot(name)
            us = (bot.choose_move, bot.observe)
            if stockfish:
                them = (lambda board: stockfish.play(board, experiment.LIMIT).move,
                        lambda board, move: None)
            else:
                other = make_bot(opponent)
                them = (other.choose_move, other.observe)
            white_score, plies = play(*((us, them) if color else (them, us)), lines[game // 2])
            rows.append({"bot": name, "opponent": opponent, "game": game,
                         "score": white_score if color else 1 - white_score,
                         "moves": (plies + 1) // 2,
                         "elo_hat": round(bot.tracker.elo) if bot.tracker else ""})
    finally:
        if stockfish:
            stockfish.quit()
    return rows


def jobs_for(number):
    against_stockfish = [(bot, level, number) for level in LEVELS for bot in BOTS]
    head_to_head = [("dynamic", bot, number) for bot in BOTS if bot != "dynamic"]
    return against_stockfish + head_to_head


# ---------- analysis ----------

def interval(values, groups=4000, seed=0):
    """Mean and bootstrap 95% interval."""
    values = np.array(values, dtype=float)
    if len(values) < 2:
        return None
    draws = np.random.default_rng(seed).integers(0, len(values), (groups, len(values)))
    means = values[draws].mean(1)
    return [float(values.mean()), float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5))]


def analyse(rows):
    by_key = {(r["bot"], str(r["opponent"]), r["game"]): r for r in rows}
    bots = {}
    for name in BOTS:
        games = [r for r in rows if r["bot"] == name and str(r["opponent"]).isdigit()]
        if games:
            bots[name] = {"games": len(games),
                          "score": interval([r["score"] for r in games]),
                          "moves_to_win": interval([r["moves"] for r in games if r["score"] == 1])}
    paired, head = {}, {}
    for name in BOTS[:-1]:
        pairs = [(r, by_key.get((name, str(r["opponent"]), r["game"]))) for r in rows
                 if r["bot"] == "dynamic" and str(r["opponent"]).isdigit()]
        pairs = [(a, b) for a, b in pairs if b]
        if not pairs:
            continue
        score = interval([a["score"] - b["score"] for a, b in pairs])
        moves = interval([a["moves"] - b["moves"] for a, b in pairs
                          if a["score"] == 1 and b["score"] == 1])
        passed = bool(score and moves and moves[2] < 0 and score[1] > -0.05)
        paired[name] = {"pairs": len(pairs), "score_difference": score,
                        "move_difference_both_won": moves, "passes": passed}
        duel = [r for r in rows if r["bot"] == "dynamic" and r["opponent"] == name]
        if duel:
            head[name] = {"games": len(duel), "dynamic_score": interval([r["score"] for r in duel]),
                          "dynamic_moves_to_win":
                              interval([r["moves"] for r in duel if r["score"] == 1]),
                          "baseline_moves_to_win":
                              interval([r["moves"] for r in duel if r["score"] == 0])}
    return {"rule": RULE, "against_stockfish": bots, "dynamic_minus_baseline": paired,
            "head_to_head": head,
            "conjecture_supported": bool(paired) and all(p["passes"] for p in paired.values())}


def save(rows):
    with (OUT / "games.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "analysis.json").write_text(json.dumps(analyse(rows), indent=2))


def load():
    if not (OUT / "games.csv").exists():
        return []
    with (OUT / "games.csv").open() as handle:
        return [{**r, "game": int(r["game"]), "score": float(r["score"]), "moves": int(r["moves"]),
                 "opponent": int(r["opponent"]) if r["opponent"].isdigit() else r["opponent"]}
                for r in csv.DictReader(handle)]


def run(hours=3.5, workers=2, rounds=10):
    if not rating.MODEL_PATH.exists():
        raise SystemExit("Fit the rating model first: python rating.py")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, start = load(), time.time()
    done = {}
    for r in rows:
        done[(r["bot"], r["opponent"], r["game"] // CELL)] = True
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        for number in range(rounds):
            todo = [job for job in jobs_for(number) if job not in done]
            for first in range(0, len(todo), workers):
                if time.time() - start > hours * 3600:
                    print("DUEL STOPPED AT TIME LIMIT", flush=True)
                    return
                for cell in pool.map(play_cell, todo[first:first + workers]):
                    rows += cell
                save(rows)
                helpers.cool_down(30)
            print(f"round {number + 1} done, {len(rows)} games", flush=True)
            helpers.cool_down(120)
    print("DUEL FINISHED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="does dynamic discounting win faster?")
    parser.add_argument("--hours", type=float, default=3.5)
    run(parser.parse_args().hours)
