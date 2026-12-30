"""
Final benchmark: our best bot and a Stockfish set to the same rating (the control) each play
a ladder of opponents from 200 to 2000 Elo. Reports how often and how fast each one wins.

Stockfish's UCI_Elo stops at 1320. Weaker levels are Stockfish 1320 that plays a random move
with probability p, where p is calibrated rung by rung so that each level scores what the
Elo formula predicts against the one above. Those levels are approximate, and calibration
noise adds up going down.

    python benchmark.py                  # results in results/benchmark
"""

import argparse
import csv
import json
import math
import multiprocessing
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src" / d) for d in ("engine", "training")]

import experiment
import helpers
import implementation

OUT = helpers.ROOT / "outputs" / "benchmark"
LEVELS = list(range(200, 2001, 200))
ANCHOR = 1320  # lowest rating Stockfish can be set to


class Opponent:
    """Stockfish at `elo`, replaced by a random move with probability p."""

    def __init__(self, elo, p=0.0):
        self.engine = experiment.stockfish_at(elo)
        self.p = p

    def __call__(self, board):
        if random.random() < self.p:
            return random.choice(list(board.legal_moves))
        return self.engine.play(board, experiment.LIMIT).move

    def close(self):
        self.engine.quit()


def expected_score(difference):
    """Expected score for a player rated `difference` above the opponent."""
    return 1 / (1 + 10 ** (-difference / 400))


# ---------- calibrating the weak levels ----------

def calibration_game(job):
    """Score of the weaker side (random-move probability p) against the rung above."""
    p, above_p, game = job
    random.seed(game * 7919 + int(p * 10_000))
    weak, strong = Opponent(ANCHOR, p), Opponent(ANCHOR, above_p)
    weak_color = game % 2 == 0
    board = chess.Board()
    try:
        while helpers.terminal_value(board) is None and board.ply() < experiment.MAX_GAME_PLIES:
            board.push((weak if board.turn == weak_color else strong)(board))
    finally:
        weak.close()
        strong.close()
    if not board.is_checkmate():
        return 0.5
    return 0.0 if board.turn == weak_color else 1.0


def calibrate(pool, games=40, rounds=4):
    """{level: p} for every level below the anchor, found by bisection."""
    path = OUT / "ladder.json"
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    ladder, above_elo, above_p = {}, ANCHOR, 0.0
    for level in sorted((e for e in LEVELS if e < ANCHOR), reverse=True):
        target = expected_score(level - above_elo)
        low, high = above_p, 1.0
        for _ in range(rounds):
            p = (low + high) / 2
            jobs = [(p, above_p, game) for game in range(games)]
            score = sum(pool.map(calibration_game, jobs)) / games
            low, high = (p, high) if score > target else (low, p)
            helpers.cool_down(45)
        above_p = ladder[level] = round((low + high) / 2, 4)
        above_elo = level
        print(f"level {level}: random move {above_p:.0%} of the time", flush=True)
    path.write_text(json.dumps(ladder, indent=2))
    return ladder


# ---------- the benchmark ----------

_shared = {}  # per worker process


def benchmark_game(job):
    player, control_elo, level, p, game = job
    if "book" not in _shared:
        torch.set_num_threads(1)
        _shared["book"], _ = helpers.load_book()
    random.seed(level * 1000 + game)
    line = experiment.openings(_shared["book"], game // 2 + 1)[-1]  # same for both players
    color = game % 2 == 0

    if player == "model":
        if "model" not in _shared:
            _shared["model"] = helpers.load_net(helpers.CHAMPION_PATH, helpers.best_device())
            _shared["judge"] = implementation.judge_settings()
            _shared["regression"] = implementation.load_regression()
        tracker = helpers.EloTracker(book=_shared["book"], regression=_shared["regression"],
                                     **_shared["judge"])
        bot = experiment.make_bot("dynamic", _shared["model"], tracker, level,
                                  helpers.H_MIN, helpers.H_MAX)
    else:
        control = Opponent(control_elo)
        bot = experiment.SearchBot.__new__(experiment.SearchBot)  # only needs these three
        bot.tracker, bot.choose_move, bot.observe = None, control, lambda board, move: None

    opponent = Opponent(max(level, ANCHOR), p)
    try:
        score, plies, _ = experiment.play_game(bot, opponent, line, color)
    finally:
        opponent.close()
        if player == "control":
            control.close()
    return {"player": player, "level": level, "game": game,
            "color": "white" if color else "black", "score": score, "plies": plies,
            "moves": (plies + 1) // 2}


def model_rating():
    """The champion's measured rating from the overnight run."""
    ratings = {}
    with (Path(__file__).with_name("results") / "overnight" / "strength.csv").open() as handle:
        for label, _, _, _, rating in csv.reader(handle):
            ratings.setdefault(label, []).append(float(rating))
    finals = [ratings[k] for k in ("before PPO", "after PPO") if k in ratings]
    return round(max(sum(r) / len(r) for r in finals))


def summarize(rows):
    result = experiment.summarize(rows)
    wins = [r["moves"] for r in rows if r["score"] == 1]
    mean = sum(wins) / len(wins) if wins else None
    half = None
    if len(wins) > 1:
        half = 1.96 * math.sqrt(sum((m - mean) ** 2 for m in wins) / (len(wins) - 1) / len(wins))
    del result["avg_win_plies"]
    return {**result, "moves_to_win": mean, "moves_to_win_95": half}


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for player in ("model", "control"):
        rows = [r for r in summary if r["player"] == player]
        x = [r["level"] for r in rows]
        axes[0].errorbar(x, [r["score"] for r in rows], capsize=3, marker="o", label=player,
                         yerr=[[r["score"] - r["low"] for r in rows],
                               [r["high"] - r["score"] for r in rows]])
        won = [r for r in rows if r["moves_to_win"] is not None]
        axes[1].errorbar([r["level"] for r in won], [r["moves_to_win"] for r in won],
                         yerr=[r["moves_to_win_95"] or 0 for r in won],
                         capsize=3, marker="o", label=player)
    axes[0].set_ylabel("score (95% CI)")
    axes[1].set_ylabel("moves to win, wins only (95% CI)")
    for axis in axes:
        axis.set_xlabel("opponent Elo (below 1320 is approximate)")
        axis.legend()
    fig.tight_layout()
    fig.savefig(OUT / "benchmark.png", dpi=150)


def run(games=20, control_elo=None, workers=2):
    if not helpers.CHAMPION_PATH.exists():
        raise SystemExit("No trained champion yet.")
    OUT.mkdir(parents=True, exist_ok=True)
    control_elo = min(max(control_elo or model_rating(), ANCHOR), 3190)
    print(f"control: Stockfish {control_elo}", flush=True)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        ladder = calibrate(pool)
        rows, summary = [], []
        for level in LEVELS:
            for player in ("model", "control"):
                jobs = [(player, control_elo, level, ladder.get(level, 0.0), game)
                        for game in range(games)]
                cell = list(pool.map(benchmark_game, jobs))
                rows += cell
                summary.append({"player": player, "level": level, **summarize(cell)})
                print(summary[-1], flush=True)
                experiment.RESULTS_DIR = OUT
                experiment.write_csv("games.csv", rows)
                experiment.write_csv("summary.csv", summary)
                helpers.cool_down(45)
    plot(summary)
    print("BENCHMARK FINISHED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ladder benchmark against Stockfish")
    parser.add_argument("--games", type=int, default=20, help="games per player per level")
    parser.add_argument("--control-elo", type=int, help="default: the model's measured rating")
    args = parser.parse_args()
    run(args.games, args.control_elo)
