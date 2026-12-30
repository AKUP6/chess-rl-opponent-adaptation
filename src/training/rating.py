"""
Better Elo estimate for one player in one game.

Each move is judged by Stockfish (winning chance lost) and by the imitation network (how
likely a rated human was to play it). A small ridge regression turns those into an Elo on
the Lichess scale of January 2013. It is trained only on games the network never saw.

If Maia-2 is installed in .venv-maia (see maia_rating.py), its view of the moves is added,
which lowers the held-out error.

    python rating.py          # collect features, fit, print held-out error
"""

import json
import math
import multiprocessing
import random
import shutil
import subprocess
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

import helpers
import implementation

LICHESS = helpers.ROOT / "data" / "lichess_db_standard_rated_2013-01.pgn"
FEATURES_PATH = helpers.ROOT / "data" / "rating_features.json"
MODEL_PATH = helpers.ROOT / "data" / "rating_model.json"
MAIA_MODEL_PATH = helpers.ROOT / "data" / "rating_model_maia.json"
MAIA_PYTHON = helpers.ROOT / ".venv-maia" / "bin" / "python"
STOCKFISH = shutil.which("stockfish") or "/usr/local/bin/stockfish"
DEPTH = 8
OPENING_PLIES = 8      # skipped: mostly memorised
PRETRAIN_GAMES = 32_000  # the network's training games come first in the file


def open_judges():
    """(Stockfish engine, imitation network). The engine is closed when the process exits."""
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    engine.configure({"Threads": 1, "Hash": 16})
    # The engine runs a thread that would otherwise keep the process alive forever.
    threading._register_atexit(engine.close)
    return engine, helpers.load_net(helpers.PRETRAINED_PATH)


def evaluate(board, engine):
    """(White's winning chance, the engine's move)."""
    if board.is_game_over():
        return {"1-0": 1.0, "0-1": 0.0}.get(board.result(), 0.5), None
    info = engine.analyse(board, chess.engine.Limit(depth=DEPTH))
    centipawns = info["score"].white().score(mate_score=10_000)
    value = 1 / (1 + 10 ** (-max(min(centipawns, 4000), -4000) / 400))
    return value, info.get("pv", [None])[0]


def judge_move(board, move, engine, model, cache=None):
    """What one move says about its player, or None (opening or forced move)."""
    legal = list(board.legal_moves)
    if board.ply() < OPENING_PLIES or len(legal) < 2:
        return None
    cache = {} if cache is None else cache
    after_board = board.copy(stack=False)
    after_board.push(move)
    for position in (board, after_board):
        if position.fen() not in cache:
            cache[position.fen()] = evaluate(position, engine)
    before, best = cache[board.fen()]
    after = cache[after_board.fen()][0]
    if not board.turn:
        before, after = 1 - before, 1 - after
    x = helpers.to_input(torch.from_numpy(helpers.encode_bytes(board))[None],
                         torch.full((1,), 0.25))
    with torch.no_grad():
        logits = model(x)[0][0]
    logp = torch.log_softmax(logits[[helpers.move_index(m, board.turn) for m in legal]], 0)
    chosen = legal.index(move)
    return (max(0.0, before - after), move == best, float(logp[chosen]),
            int(logp.argmax()) == chosen, 0.15 < before < 0.85, board.ply())


def game_features(moves, engine, model):
    """[White's features, Black's features]; None for a side with under 5 judged moves."""
    board, cache, sides = chess.Board(), {}, {chess.WHITE: [], chess.BLACK: []}
    for move in moves:
        row = judge_move(board, move, engine, model, cache)
        if row is not None:
            sides[board.turn].append(row)
        board.push(move)
    return [summarise(sides[c]) if len(sides[c]) >= 5 else None
            for c in (chess.WHITE, chess.BLACK)]


def summarise(rows):
    loss, matched, logp, top, contested, ply = map(np.array, zip(*rows))
    tight = loss[contested.astype(bool)]
    mean = lambda a: float(a.mean()) if len(a) else float(loss.mean())
    return [
        float(loss.mean()), math.sqrt(float(loss.mean())),
        float((loss > 0.1).mean()), float((loss > 0.2).mean()), float((loss < 0.02).mean()),
        mean(tight), mean(loss[ply < 30]), mean(loss[ply >= 30]),
        float(matched.mean()), float(logp.mean()), float(np.percentile(logp, 20)),
        float(top.mean()), float(len(tight) / len(loss)),
    ]


def predict(features, model=None):
    model = model or json.loads(MODEL_PATH.read_text())
    z = (np.array(features) - model["mean"]) / model["std"]
    elo = model["intercept"] + float(np.clip(z, -3, 3) @ model["weights"])
    return int(round(min(max(elo, 600), 2400)))


_maia = []  # the Maia-2 process, started on first use
_maia_lock = threading.Lock()


def maia_features(moves):
    """[White's, Black's] Maia-2 features, or None if Maia-2 is unavailable."""
    if not MAIA_PYTHON.exists() or not MAIA_MODEL_PATH.exists():
        return None
    with _maia_lock:
        if not _maia or _maia[0].poll() is not None:
            _maia[:] = [subprocess.Popen(
                [str(MAIA_PYTHON), str(Path(__file__).with_name("maia_rating.py")), "serve"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)]
        try:
            _maia[0].stdin.write(json.dumps([m.uci() for m in moves]) + "\n")
            _maia[0].stdin.flush()
            return json.loads(_maia[0].stdout.readline())
        except (OSError, ValueError):
            return None


def rate_moves(moves, engine, network):
    """(white Elo, black Elo, typical error); an Elo is None for a side with too few moves."""
    clues = game_features(moves, engine, network)
    maia = maia_features(moves)
    model = json.loads((MODEL_PATH if maia is None else MAIA_MODEL_PATH).read_text())
    if maia is not None:
        clues = [None if a is None or b is None else a + b for a, b in zip(clues, maia)]
    white, black = (None if f is None else predict(f, model) for f in clues)
    return white, black, model["held_out_mae"]


# ---------- fitting ----------

def unseen_games():
    """Rated games that come after everything the imitation network trained on."""
    qualifying = 0
    for white, black, moves in implementation.rated_games(LICHESS):
        if qualifying >= PRETRAIN_GAMES:
            yield white, black, moves
        elif (white + black) / 2 >= 1500 and len(moves) >= 40:
            qualifying += 1


_judges = []  # per worker process


def _features(game):
    if not _judges:
        torch.set_num_threads(1)
        _judges.extend(open_judges())
    white, black, moves = game
    return [(f, elo) for f, elo in zip(game_features(moves, *_judges), (white, black))]


def collect(games=3000, workers=2, seed=0):
    if FEATURES_PATH.exists():
        return json.loads(FEATURES_PATH.read_text())
    sample, counts = implementation.sample_by_band(unseen_games(), games, seed=seed)
    print(f"{len(sample)} unseen games, per band {counts}", flush=True)
    rows = []
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        for start in range(0, len(sample), 250):
            for number, result in enumerate(pool.map(_features, sample[start:start + 250]), start):
                rows += [[number, elo, f] for f, elo in result if f is not None]
            print(f"  {min(start + 250, len(sample))}/{len(sample)} games", flush=True)
            helpers.cool_down(30)
        # Worker engines exit with their processes.
    FEATURES_PATH.write_text(json.dumps(rows))
    return rows


def ridge(x, y, penalty):
    weights = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ (y - y.mean()))
    return weights, float(y.mean())


def fit(rows):
    """Split by game: 70% fit, 10% to choose the penalty, 20% held out for the report."""
    order = sorted({number for number, _, _ in rows})
    random.Random(1).shuffle(order)
    cut1, cut2 = int(0.7 * len(order)), int(0.8 * len(order))
    parts = [set(order[:cut1]), set(order[cut1:cut2]), set(order[cut2:])]
    (xf, yf), (xv, yv), (xt, yt) = [
        (np.array([f for n, _, f in rows if n in part]),
         np.array([e for n, e, _ in rows if n in part], dtype=float)) for part in parts]
    mean, std = xf.mean(0), xf.std(0) + 1e-9
    scale = lambda x: np.clip((x - mean) / std, -3, 3)

    def error(penalty):
        weights, intercept = ridge(scale(xf), yf, penalty)
        return np.abs(intercept + scale(xv) @ weights - yv).mean()

    penalty = min([1, 10, 30, 100, 300, 1000], key=error)
    weights, intercept = ridge(scale(xf), yf, penalty)
    guess = intercept + scale(xt) @ weights
    model = {
        "mean": mean.tolist(), "std": std.tolist(), "weights": weights.tolist(),
        "intercept": intercept, "penalty": penalty,
        "held_out_mae": float(np.abs(guess - yt).mean()),
        "baseline_mae": float(np.abs(yf.mean() - yt).mean()),
        "held_out_r": float(np.corrcoef(guess, yt)[0, 1]),
        "players_fitted": len(yf), "players_held_out": len(yt),
    }
    MODEL_PATH.write_text(json.dumps(model))
    return model


if __name__ == "__main__":
    model = fit(collect())
    print({k: model[k] for k in ("held_out_mae", "baseline_mae", "held_out_r",
                                 "players_fitted", "players_held_out")})
