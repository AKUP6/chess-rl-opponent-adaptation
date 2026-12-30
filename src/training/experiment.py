"""Fixed against dynamic gamma, all with the same network and search depth, vs Stockfish."""

import csv
import math
import multiprocessing
import random
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

import chess
import chess.engine
import torch

import helpers
import implementation

RESULTS_DIR = helpers.ROOT / "outputs"
STOCKFISH_ELOS = [1320, 1600, 1900, 2200]  # 1320 is the lowest UCI_Elo Stockfish accepts
BOTS = ["fixed_low", "fixed_high", "dynamic", "oracle"]
MAX_GAME_PLIES = 300
LIMIT = chess.engine.Limit(time=0.05)


class SearchBot:
    """The PPO network with policy-guided negamax. horizon(ply) is asked once per move."""

    def __init__(self, model, horizon, tracker=None):
        self.model, self.horizon, self.tracker = model, horizon, tracker
        self.device = next(model.parameters()).device

    def observe(self, board, move):
        if self.tracker:
            self.tracker.observe(board, move)

    def choose_move(self, board):
        move, _ = helpers.policy_search(self.model, board, self.horizon(board.ply()),
                                        device=self.device)
        return move


def make_bot(name, model, tracker, true_elo, h_min, h_max):
    horizons = {
        "fixed_low": lambda ply: h_min,
        "fixed_high": lambda ply: h_max,
        "dynamic": lambda ply: helpers.dynamic_horizon(tracker.elo, ply, h_min, h_max),
        "oracle": lambda ply: helpers.dynamic_horizon(true_elo, ply, h_min, h_max),
    }
    return SearchBot(model, horizons[name], tracker)


def stockfish_at(elo):
    engine = chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish"))
    engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
    return engine


def openings(book, count, plies=6, seed=0):
    """The same opening lines for every bot."""
    state = random.getstate()
    random.seed(seed)
    lines = []
    for _ in range(count):
        board = chess.Board()
        while board.ply() < plies and (move := helpers.book_move(book, board)):
            board.push(move)
        lines.append(list(board.move_stack))
    random.setstate(state)
    return lines


def play_game(bot, opponent, opening, bot_color):
    """opponent(board) -> move. Returns (score for the bot, plies, elo_hat by bot move)."""
    board = chess.Board()
    for move in opening:
        board.push(move)
    estimates = []
    while helpers.terminal_value(board) is None and board.ply() < MAX_GAME_PLIES:
        if board.turn == bot_color:
            board.push(bot.choose_move(board))
        else:
            move = opponent(board)
            bot.observe(board, move)
            board.push(move)
            if bot.tracker:
                estimates.append((board.fullmove_number, bot.tracker.elo, bot.tracker.moves))
    score = 0.5
    if board.is_checkmate():
        score = 0.0 if board.turn == bot_color else 1.0
    return score, board.ply(), estimates


def summarize(rows):
    """Score with a 95% Wilson interval, which stays wide even if every game ends alike."""
    scores = [r["score"] for r in rows]
    n, z = len(scores), 1.96
    mean = sum(scores) / n
    center = (mean + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    wins = [r["plies"] for r in rows if r["score"] == 1]
    return {
        "games": n, "score": mean, "low": max(0.0, center - half), "high": min(1.0, center + half),
        "wins": len(wins), "draws": scores.count(0.5), "losses": scores.count(0.0),
        "avg_win_plies": sum(wins) / len(wins) if wins else None,
    }


def plot(summary, estimates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    elos = sorted({row["opponent_elo"] for row in summary})
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, name in enumerate(BOTS):
        rows = [r for r in summary if r["bot"] == name]
        x = [elos.index(r["opponent_elo"]) + (offset - 1.5) * 0.12 for r in rows]
        y = [r["score"] for r in rows]
        err = [[r["score"] - r["low"] for r in rows], [r["high"] - r["score"] for r in rows]]
        ax.errorbar(x, y, yerr=err, fmt="o", capsize=3, label=name)
    ax.set_xticks(range(len(elos)), elos)
    ax.set_xlabel("Stockfish UCI_Elo")
    ax.set_ylabel("score (95% CI)")
    ax.legend()
    fig.savefig(RESULTS_DIR / "score.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 5))
    for elo in elos:
        by_move = {}
        for row in estimates:
            if row["opponent_elo"] == elo and row["bot"] == "dynamic":
                by_move.setdefault(row["move"], []).append(row["elo_hat"])
        moves = sorted(by_move)
        line, = ax.plot(moves, [sum(by_move[m]) / len(by_move[m]) for m in moves],
                        label=f"true {elo}")
        ax.axhline(elo, color=line.get_color(), linestyle="--", linewidth=1)
    ax.set_xlabel("move number")
    ax.set_ylabel("elo_hat (dashed: true)")
    ax.legend()
    fig.savefig(RESULTS_DIR / "elo_hat.png", dpi=150)


def write_csv(name, rows):
    with (RESULTS_DIR / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


_shared = {}  # per worker process


def play_cell(job):
    """All games of one bot against one opponent level."""
    name, elo, games, settings = job
    if "model" not in _shared:
        torch.set_num_threads(1)
        _shared["model"] = helpers.load_net(helpers.CHAMPION_PATH, helpers.best_device())
        _shared["judge"] = implementation.judge_settings()
        _shared["book"], _ = helpers.load_book()
    lines = openings(_shared["book"], (games + 1) // 2)
    engine = stockfish_at(elo) if settings["opponent"] == "stockfish" else None
    results, estimates = [], []
    try:
        for game in range(games):
            random.seed(1000 * elo + game)
            color = chess.WHITE if game % 2 == 0 else chess.BLACK
            tracker = helpers.EloTracker(
                book=_shared["book"], regression=settings["regression"],
                prior_elo=settings["prior_elo"], k=settings["k"], **_shared["judge"])
            bot = make_bot(name, _shared["model"], tracker, elo,
                           settings["h_min"], settings["h_max"])
            if engine:
                opponent = lambda board: engine.play(board, LIMIT).move
            else:
                opponent = lambda board: random.choice(list(board.legal_moves))
            score, plies, seen = play_game(bot, opponent, lines[game // 2], color)
            key = {"bot": name, "opponent_elo": elo, "game": game}
            results.append({**key, "color": "white" if color else "black",
                            "score": score, "plies": plies})
            estimates += [{**key, "move": m, "elo_hat": round(e, 1), "counted": n}
                          for m, e, n in seen]
    finally:
        if engine:
            engine.quit()
    return results, estimates


def run(games=20, h_min=helpers.H_MIN, h_max=helpers.H_MAX, prior_elo=helpers.PRIOR_ELO,
        k=helpers.PRIOR_K, elos=STOCKFISH_ELOS, opponent="stockfish", out=None, workers=6):
    """games is per bot per Stockfish level. opponent="random" is for testing without it."""
    global RESULTS_DIR
    RESULTS_DIR = out or RESULTS_DIR
    if opponent == "stockfish" and not shutil.which("stockfish"):
        raise SystemExit("Stockfish is not installed. Run: brew install stockfish")
    if not helpers.CHAMPION_PATH.exists():
        raise SystemExit("No trained PPO bot yet. Run: python main.py overnight")
    settings = {"h_min": h_min, "h_max": h_max, "prior_elo": prior_elo, "k": k,
                "opponent": opponent, "regression": implementation.load_regression()}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(name, elo, games, settings) for elo in elos for name in BOTS]

    results, estimates, summary = [], [], []
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        def paced():
            """A couple of cells at a time, with a break after each group."""
            for start in range(0, len(jobs), workers):
                yield from as_completed(
                    [pool.submit(play_cell, job) for job in jobs[start:start + workers]])
                helpers.cool_down(60)

        for future in paced():
            rows, seen = future.result()
            results += rows
            estimates += seen
            summary.append({"bot": rows[0]["bot"], "opponent_elo": rows[0]["opponent_elo"],
                            **summarize(rows)})
            print(summary[-1], flush=True)
            write_csv("games.csv", results)  # saved as cells finish
            write_csv("elo_hat.csv", estimates)
            write_csv("summary.csv", summary)

    summary.sort(key=lambda r: (r["opponent_elo"], BOTS.index(r["bot"])))
    write_csv("summary.csv", summary)
    plot(summary, estimates)
    return verdict(results)


def verdict(results):
    """Says plainly whether dynamic gamma beat both fixed settings."""
    overall = {name: summarize([r for r in results if r["bot"] == name]) for name in BOTS}
    for name, s in overall.items():
        print(f"{name:11} score {s['score']:.3f}  95% CI [{s['low']:.3f}, {s['high']:.3f}]  "
              f"W/D/L {s['wins']}/{s['draws']}/{s['losses']}")
    dynamic = overall["dynamic"]
    if all(dynamic["low"] > overall[n]["high"] for n in ("fixed_low", "fixed_high")):
        print("Dynamic gamma beat both fixed settings.")
    else:
        print("Dynamic gamma did NOT clearly beat both fixed settings.")
    lines = [f"{n}: {s['score']:.3f} [{s['low']:.3f}, {s['high']:.3f}] "
             f"W/D/L {s['wins']}/{s['draws']}/{s['losses']}, avg win plies {s['avg_win_plies']}"
             for n, s in overall.items()]
    (RESULTS_DIR / "verdict.txt").write_text("\n".join(lines) + "\n")
    return {n: s["score"] for n, s in overall.items()}
