"""Main functions: the engine, the chess.com book builder, training, and the web API."""

import io
import json
import math
import os
import random
import ssl
import threading
import urllib.request
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import certifi
import chess
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request, send_from_directory

import helpers

RATED_COUNTRIES = ["US", "IN", "GB", "CA", "DE", "BR", "PH", "AU"]
BOOK_PLAYERS = ["hikaru", "magnuscarlsen", "fabianocaruana", "gukeshdommaraju", "firouzja2003"]


class Engine:
    """Plays from the opening book, then switches to the RL value network."""

    def __init__(self):
        self.book, self.book_source = helpers.load_book()
        self.champion = None
        if helpers.CHAMPION_PATH.exists():  # the PPO bot, once it has been trained
            self.champion = helpers.load_net(helpers.CHAMPION_PATH, helpers.best_device())
            data = torch.load(helpers.CHAMPION_PATH, weights_only=True, map_location="cpu")
            self.games_trained = data.get("games", 0)
            return
        self.model = helpers.ValueNet()
        self.games_trained = helpers.load_checkpoint(self.model)
        self.model.eval()

    def choose_move(self, board):
        """Returns (move, "book" or "rl")."""
        move = helpers.book_move(self.book, board)
        if move is not None:
            return move, "book"
        if self.champion is not None:
            horizon = helpers.dynamic_horizon(helpers.PRIOR_ELO, board.ply())
            move, _ = helpers.policy_search(self.champion, board, horizon,
                                            device=helpers.best_device())
            return move, "rl"
        return helpers.search(self.model, board, depth=2), "rl"


# ---------- opening book from chess.com ----------

def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "chess-rl-book-builder"})
    # python.org builds on macOS ship without root certificates.
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(req, timeout=60, context=context) as response:
        return json.load(response)


def build_book(players=BOOK_PLAYERS, months=3, min_count=3):
    """Builds data/opening_book.json from games in chess.com's public API."""
    book, used = {}, 0
    for player in players:
        try:
            archives = fetch_json(f"https://api.chess.com/pub/player/{player}/games/archives")
            for url in archives["archives"][-months:]:
                for game in fetch_json(url)["games"]:
                    if game.get("rules") != "chess" or game.get("time_class") == "bullet":
                        continue
                    parsed = chess.pgn.read_game(io.StringIO(game.get("pgn", "")))
                    if parsed is None or "FEN" in parsed.headers:
                        continue
                    helpers.add_line(book, list(parsed.mainline_moves()))
                    used += 1
        except (OSError, ValueError, KeyError) as error:
            print(f"  skipped {player}: {error}")
            continue
        print(f"  {player}: {used} games so far")

    # Drop one-off moves so the bot only plays openings seen repeatedly.
    book = {
        key: {move: n for move, n in moves.items() if n >= min_count}
        for key, moves in book.items()
    }
    book = {key: moves for key, moves in book.items() if moves}
    if not book:
        print("No book built; the existing one was left alone.")
        return
    helpers.BOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    helpers.BOOK_PATH.write_text(json.dumps(book))
    print(f"Saved {len(book)} positions from {used} games to {helpers.BOOK_PATH}")


# ---------- Elo estimation ----------

def collect_elo_games(target=12_000, per_player=15, bin_size=200, seed=0):
    """Rated blitz and rapid games from random chess.com members, spread over ratings."""
    rng = random.Random(seed)
    names = []
    for country in RATED_COUNTRIES:
        try:
            players = fetch_json(f"https://api.chess.com/pub/country/{country}/players")["players"]
        except (OSError, ValueError, KeyError) as error:
            print(f"  skipped {country}: {error}")
            continue
        names += rng.sample(players, min(len(players), 300))
    rng.shuffle(names)
    # Strong players are rare among random members, so mix some in.
    for i, name in enumerate(BOOK_PLAYERS):
        names.insert(20 * i, name)

    bins, rows, seen = {}, [], set()
    bin_limit = target // 10
    for player_number, name in enumerate(names):
        if len(rows) >= target:
            break
        try:
            archives = fetch_json(f"https://api.chess.com/pub/player/{name}/games/archives")["archives"]
            if not archives:
                continue
            games = fetch_json(archives[-1])["games"]
        except (OSError, ValueError, KeyError):
            continue
        limit = per_player * 8 if name in BOOK_PLAYERS else per_player
        taken = 0
        for game in rng.sample(games, len(games)):
            if taken >= limit:
                break
            if (game.get("rules") != "chess" or not game.get("rated")
                    or game.get("time_class") not in ("blitz", "rapid")
                    or game.get("url") in seen):
                continue
            white, black = game["white"]["rating"], game["black"]["rating"]
            key = int((white + black) / 2) // bin_size
            if bins.get(key, 0) >= bin_limit:
                continue
            parsed = chess.pgn.read_game(io.StringIO(game.get("pgn", "")))
            if parsed is None or "FEN" in parsed.headers:
                continue
            moves = [m.uci() for m in parsed.mainline_moves()][:helpers.ELO_MAX_PLIES]
            if len(moves) < helpers.ELO_MIN_PLIES:
                continue
            seen.add(game.get("url"))
            bins[key] = bins.get(key, 0) + 1
            # "player" is a running number for the train/test split; no names are stored.
            rows.append({"player": player_number, "white": white, "black": black,
                         "moves": " ".join(moves)})
            taken += 1
        if player_number % 100 == 0:
            print(f"  {player_number} players checked, {len(rows)} games")

    helpers.ELO_GAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    helpers.ELO_GAMES_PATH.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"Saved {len(rows)} games to {helpers.ELO_GAMES_PATH}")
    print("Games per rating band:", {k * bin_size: bins[k] for k in sorted(bins)})


def elo_batch(games, device):
    lengths = torch.tensor([len(g) for g in games], device=device)
    padded = np.zeros((len(games), int(lengths.max()), helpers.ELO_PLANES, 8, 8), dtype=np.uint8)
    for i, game in enumerate(games):
        padded[i, :len(game)] = game
    return torch.from_numpy(padded).to(device).float(), lengths


def train_elo(epochs=12, batch_size=64):
    """Fits the Elo network. Test games come from players it never trained on."""
    if not helpers.ELO_GAMES_PATH.exists():
        raise SystemExit("No rated games yet. Run: python main.py elo-data")
    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rows = [json.loads(line) for line in helpers.ELO_GAMES_PATH.read_text().splitlines()]
    print(f"Encoding {len(rows)} games...")
    games = [helpers.encode_game([chess.Move.from_uci(u) for u in r["moves"].split()])
             for r in rows]
    ratings = np.array([[r["white"], r["black"]] for r in rows], dtype=np.float32)
    targets = (ratings - helpers.ELO_MEAN) / helpers.ELO_SCALE
    test = [i for i, r in enumerate(rows) if r["player"] % 10 == 3]
    fit = [i for i, r in enumerate(rows) if r["player"] % 10 != 3]
    baseline = np.abs(ratings[test] - ratings[fit].mean(axis=0)).mean()
    print(f"{len(fit)} training games, {len(test)} test games, "
          f"guessing the average is off by {baseline:.0f}")

    model = helpers.EloNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(fit)
        for start in range(0, len(fit), batch_size):
            chosen = fit[start:start + batch_size]
            x, lengths = elo_batch([games[i] for i in chosen], device)
            y = torch.from_numpy(targets[chosen]).to(device)
            loss = F.smooth_l1_loss(model(x, lengths), y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        errors = []
        with torch.no_grad():
            for start in range(0, len(test), batch_size):
                chosen = test[start:start + batch_size]
                x, lengths = elo_batch([games[i] for i in chosen], device)
                guess = model(x, lengths).cpu().numpy() * helpers.ELO_SCALE + helpers.ELO_MEAN
                errors.extend(np.abs(guess - ratings[chosen]).ravel())
        error = float(np.mean(errors))
        print(f"epoch {epoch}/{epochs}  average test error {error:.0f} Elo")
        if error < best:
            best = error
            helpers.ELO_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "error": error, "baseline": float(baseline)},
                       helpers.ELO_MODEL_PATH)
    print(f"Best error {best:.0f} Elo, saved to {helpers.ELO_MODEL_PATH}")


def load_elo_model():
    """(network, typical error), or None if it has not been trained."""
    if not helpers.ELO_MODEL_PATH.exists():
        return None
    data = torch.load(helpers.ELO_MODEL_PATH, weights_only=True, map_location="cpu")
    model = helpers.EloNet()
    model.load_state_dict(data["model"])
    return model.eval(), data["error"]


@torch.no_grad()
def estimate_elo(elo_model, moves):
    """(white Elo, black Elo) for one game."""
    x, lengths = elo_batch([helpers.encode_game(moves)], "cpu")
    guess = elo_model(x, lengths)[0] * helpers.ELO_SCALE + helpers.ELO_MEAN
    return tuple(int(v) for v in guess.clamp(100, 3200).round())


_rating_judges = []


def move_quality_rating(moves):
    """
    (white Elo, black Elo, typical error) from rating.py, or None if it is unavailable
    or a side has too few moves to judge.
    """
    import rating  # imported here because rating.py imports this module
    if not rating.MODEL_PATH.exists() or not Path(rating.STOCKFISH).exists():
        return None
    if not _rating_judges:
        _rating_judges.extend(rating.open_judges())
    white, black, error = rating.rate_moves(moves, *_rating_judges)
    if white is None or black is None:
        return None
    return white, black, error


def rate_bot(model, elo_model, book):
    """The bot plays itself as it would against you; the Elo network rates that game."""
    board = chess.Board()
    while helpers.terminal_value(board) is None and board.ply() < helpers.ELO_MAX_PLIES:
        move = helpers.book_move(book, board) if board.ply() < 6 else None
        board.push(move or helpers.search(model, board, depth=2))
    if board.ply() < helpers.ELO_MIN_PLIES:
        return None
    return round(sum(estimate_elo(elo_model, board.move_stack)) / 2)


# ---------- training ----------

def self_play(model, book, gamma, epsilon):
    """One game against itself. Returns (positions, TD targets, finished board)."""
    board = chess.Board()
    # Start from a random book line so games do not all look alike.
    for _ in range(random.randrange(2, helpers.BOOK_MAX_PLIES + 1)):
        move = helpers.book_move(book, board)
        if move is None:
            break
        board.push(move)

    positions, explored = [], []
    plies = 0
    while helpers.terminal_value(board) is None and plies < helpers.MAX_PLIES:
        positions.append(helpers.encode(board))
        random_move = random.random() < epsilon
        explored.append(random_move)
        if random_move:
            board.push(random.choice(list(board.legal_moves)))
        else:
            board.push(helpers.search(model, board, depth=1))
        plies += 1

    final = helpers.terminal_value(board)
    if final is None:
        final = helpers.material_score(board)  # game hit the length limit
    values = helpers.evaluate(model, positions)
    targets = helpers.td_targets(values, final, explored, gamma=gamma)

    # Teach the final position too, so checkmates are learned directly.
    positions.append(helpers.encode(board))
    targets.append(final)
    explored.append(False)
    kept = [i for i, was_random in enumerate(explored) if not was_random]
    return [positions[i] for i in kept], [targets[i] for i in kept], board


def save_game(board, number):
    helpers.GAMES_DIR.mkdir(parents=True, exist_ok=True)
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = f"Self-play {number}"
    (helpers.GAMES_DIR / f"selfplay_{number:06d}.pgn").write_text(str(game) + "\n")


def train(games=1000, gamma=helpers.GAMMA, save_every=25, on_progress=None,
          should_stop=lambda: False):
    """Self-play TD(lambda) training. Resumes from the last checkpoint."""
    if games < 1:
        raise ValueError("games must be at least 1")
    model = helpers.ValueNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=helpers.LEARNING_RATE)
    start = helpers.load_checkpoint(model, optimizer)
    book, _ = helpers.load_book()
    buffer = deque(maxlen=helpers.BUFFER_SIZE)
    judge = load_elo_model()
    if judge is None:
        print("No Elo model, so no Elo estimates. Run: python main.py elo-train")

    for i in range(1, games + 1):
        progress = (i - 1) / max(games - 1, 1)
        epsilon = helpers.EPSILON_START + progress * (helpers.EPSILON_END - helpers.EPSILON_START)

        model.eval()
        positions, targets, board = self_play(model, book, gamma, epsilon)
        buffer.extend(zip(positions, targets))

        model.train()
        losses = []
        if len(buffer) >= helpers.BATCH_SIZE:
            for _ in range(8):
                batch = random.sample(buffer, helpers.BATCH_SIZE)
                x = torch.from_numpy(np.stack([p for p, _ in batch]))
                y = torch.tensor([t for _, t in batch], dtype=torch.float32)
                loss = F.mse_loss(model(x), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
        loss_value = sum(losses) / len(losses) if losses else None

        total = start + i
        elo = None
        stopping = should_stop()
        if judge and (total % helpers.ELO_EVERY == 0 or i == games or stopping):
            model.eval()
            elo = rate_bot(model, judge[0], book)
            if elo is not None:
                helpers.append_elo(total, elo)
        if stopping or i % save_every == 0 or i == games:
            helpers.save_checkpoint(model, optimizer, total)
            save_game(board, total)
        loss_text = "warming up" if loss_value is None else f"{loss_value:.4f}"
        print(f"game {i}/{games}  plies {board.ply()}  result {board.result()}  "
              f"loss {loss_text}  epsilon {epsilon:.2f}"
              + (f"  estimated Elo {elo}" if elo is not None else ""))
        if on_progress:
            on_progress(i, games, loss_value)
        if stopping:
            break


# ---------- dynamic gamma: Elo regression ----------

def is_bullet(headers):
    """Lichess calls a game bullet if base + 40 * increment is under 3 minutes."""
    if "bullet" in headers.get("Event", "").lower():
        return True
    base, _, increment = headers.get("TimeControl", "").partition("+")
    return base.isdigit() and increment.isdigit() and int(base) + 40 * int(increment) < 180


def rated_games(path, min_moves=20):
    """
    Streams (white Elo, black Elo, moves) from a .pgn/.pgn.zst, one game at a time.
    Skips bullet, games under min_moves full moves, and missing ratings.
    """
    path = Path(path).expanduser()
    if path.suffix == ".zst":
        import zstandard
        handle = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(path.open("rb")),
                                  encoding="utf-8")
    else:
        handle = path.open(encoding="utf-8")
    with handle:
        while (game := chess.pgn.read_game(handle)) is not None:
            headers = game.headers
            white, black = headers.get("WhiteElo", ""), headers.get("BlackElo", "")
            if (not (white.isdigit() and black.isdigit()) or is_bullet(headers)
                    or "FEN" in headers or game.errors):
                continue
            moves = list(game.mainline_moves())
            if len(moves) >= 2 * min_moves:
                yield int(white), int(black), moves


def sample_by_band(source, total, bin_size=200, seed=0):
    """
    Up to `total` games spread as evenly as the data allows over rating bands (by the
    game's average rating). Holds at most `total` games per band in memory.
    """
    rng = random.Random(seed)
    bands, seen = {}, {}
    for game in source:
        band = (game[0] + game[1]) // 2 // bin_size * bin_size
        kept = bands.setdefault(band, [])
        seen[band] = seen.get(band, 0) + 1
        if len(kept) < total:
            kept.append(game)
        elif (slot := rng.randrange(seen[band])) < total:
            kept[slot] = game

    # Smallest bands first: what they cannot fill is shared among the larger ones.
    sample, counts = [], {}
    order = sorted(bands, key=lambda band: len(bands[band]))
    for position, band in enumerate(order):
        share = math.ceil((total - len(sample)) / (len(order) - position))
        chosen = rng.sample(bands[band], min(share, len(bands[band])))
        sample += chosen
        counts[band] = len(chosen)
    rng.shuffle(sample)
    return sample, dict(sorted(counts.items()))


_scorer = {}  # per worker process


def judge_settings():
    """
    Keyword arguments for an EloTracker: the PPO critic at depth 1 once it exists,
    otherwise the original value network at depth 2.
    """
    if helpers.CHAMPION_PATH.exists():
        return {"judge": helpers.Critic(helpers.load_net(helpers.CHAMPION_PATH)),
                "encoder": helpers.reference_encoder, "depth": 1}
    judge = helpers.ValueNet()
    helpers.load_checkpoint(judge)
    return {"judge": judge.eval(), "encoder": helpers.encode, "depth": 2}


def _init_scorer():
    torch.set_num_threads(1)  # one core each, the pool provides the parallelism
    _scorer["judge"] = judge_settings()
    _scorer["book"], _ = helpers.load_book()


def _score_game(game):
    """[(average loss, moves counted), ...] for White then Black."""
    _, _, moves = game
    trackers = [helpers.EloTracker(book=_scorer["book"], regression=None, **_scorer["judge"])
                for _ in range(2)]
    board = chess.Board()
    for move in moves:
        trackers[0 if board.turn else 1].observe(board, move)
        board.push(move)
    return [(t.total_loss / max(t.moves, 1), t.moves) for t in trackers]


def fit_elo_regression(path, games=2000, seed=0, workers=None):
    """Least-squares Elo = intercept + slope * average loss, one point per player per game."""
    if not Path(path).expanduser().exists():
        raise SystemExit(f"No file at {path}")
    print(f"Streaming {path} ...", flush=True)
    sample, counts = sample_by_band(rated_games(path), games, seed=seed)
    print(f"Sampled {len(sample)} games. Per rating band: {counts}", flush=True)

    points = []  # (game number, average loss, Elo)
    workers = workers or max((os.cpu_count() or 2) - 2, 1)
    with ProcessPoolExecutor(workers, initializer=_init_scorer) as pool:
        for number, result in enumerate(pool.map(_score_game, sample, chunksize=4)):
            for (loss, counted), elo in zip(result, sample[number][:2]):
                if counted >= 5:
                    points.append((number, loss, elo))
            if (number + 1) % 100 == 0:
                print(f"  scored {number + 1}/{len(sample)} games", flush=True)

    # Split by game, so both players of a game land on the same side.
    held_out = np.array([(loss, elo) for n, loss, elo in points if n % 5 == 0])
    fitted = np.array([(loss, elo) for n, loss, elo in points if n % 5 != 0])
    if len(fitted) < 2 or len(held_out) < 2:
        raise SystemExit("Not enough usable games to fit and test a regression.")
    slope, intercept = np.polyfit(fitted[:, 0], fitted[:, 1], 1)
    error = np.abs(intercept + slope * held_out[:, 0] - held_out[:, 1])
    result = {
        "slope": float(slope), "intercept": float(intercept),
        "held_out_mae": float(error.mean()),
        "held_out_rmse": float(np.sqrt((error ** 2).mean())),
        "baseline_mae": float(np.abs(fitted[:, 1].mean() - held_out[:, 1]).mean()),
        "held_out_r": float(np.corrcoef(held_out[:, 0], held_out[:, 1])[0, 1]),
        "players_fitted": len(fitted), "players_held_out": len(held_out),
        "games_per_band": counts, "source": str(path),
        "judge": "ppo champion" if helpers.CHAMPION_PATH.exists() else "value network",
    }
    helpers.ELO_REGRESSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    helpers.ELO_REGRESSION_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def load_regression():
    if not helpers.ELO_REGRESSION_PATH.exists():
        raise SystemExit("No Elo regression yet. Run: python main.py fit-elo --data <file>")
    return json.loads(helpers.ELO_REGRESSION_PATH.read_text())


# ---------- dynamic gamma: the player ----------

class GammaBot:
    """
    Plays with the horizon-aware network. horizon() is asked once per move, and that one
    value sets both gamma and the network's H input for the whole search.
    """

    def __init__(self, model, horizon, tracker=None, book=None, depth=2,
                 h_min=helpers.H_MIN, h_max=helpers.H_MAX):
        self.model, self.horizon, self.tracker = model, horizon, tracker
        self.book, self.depth = book or {}, depth
        self.h_min, self.h_max = h_min, h_max

    def observe(self, board, move):
        if self.tracker:
            self.tracker.observe(board, move)

    def choose_move(self, board):
        move = helpers.book_move(self.book, board)
        if move is not None:
            return move
        horizon = self.horizon()
        h_norm = helpers.normalize_horizon(horizon, self.h_min, self.h_max)
        q = helpers.negamax_q(
            self.model, board, helpers.gamma_from_horizon(horizon), self.depth,
            encoder=lambda b: helpers.encode_with_horizon(b, h_norm))
        return helpers.best_move(q)


# ---------- dynamic gamma: training ----------

def discounted_targets(plies, final_value, horizons):
    """gamma^(plies left) * z, with z seen by the side to move at each position."""
    return [
        helpers.gamma_from_horizon(h) ** (plies - t) * final_value * (-1) ** (plies - t)
        for t, h in enumerate(horizons)
    ]


def train_dynamic(games=500, h_min=helpers.H_MIN, h_max=helpers.H_MAX, epsilon=0.1):
    """Self-play where every training position gets its own random horizon."""
    model = helpers.dynamic_net()
    optimizer = torch.optim.Adam(model.parameters(), lr=helpers.LEARNING_RATE)
    start = 0
    if helpers.DYNAMIC_CHECKPOINT_PATH.exists():
        data = torch.load(helpers.DYNAMIC_CHECKPOINT_PATH, weights_only=True)
        optimizer.load_state_dict(data["optimizer"])
        start = data["games_played"]
    book, _ = helpers.load_book()
    buffer = deque(maxlen=helpers.BUFFER_SIZE)

    for i in range(1, games + 1):
        model.eval()
        board = chess.Board()
        for _ in range(random.randrange(2, helpers.BOOK_MAX_PLIES + 1)):
            move = helpers.book_move(book, board)
            if move is None:
                break
            board.push(move)
        game_h = random.uniform(h_min, h_max)
        bot = GammaBot(model, lambda: game_h, depth=1, h_min=h_min, h_max=h_max)
        boards = []
        while helpers.terminal_value(board) is None and len(boards) < helpers.MAX_PLIES:
            boards.append(board.copy(stack=False))
            if random.random() < epsilon:
                board.push(random.choice(list(board.legal_moves)))
            else:
                board.push(bot.choose_move(board))
        final = helpers.terminal_value(board)
        if final is None:
            final = helpers.material_score(board)  # game hit the length limit
        boards.append(board.copy(stack=False))

        horizons = [random.uniform(h_min, h_max) for _ in boards]
        targets = discounted_targets(len(boards) - 1, final, horizons)
        for position, horizon, target in zip(boards, horizons, targets):
            h_norm = helpers.normalize_horizon(horizon, h_min, h_max)
            buffer.append((helpers.encode_with_horizon(position, h_norm), target))

        model.train()
        loss_value = None
        if len(buffer) >= helpers.BATCH_SIZE:
            for _ in range(8):
                batch = random.sample(buffer, helpers.BATCH_SIZE)
                x = torch.from_numpy(np.stack([p for p, _ in batch]))
                y = torch.tensor([t for _, t in batch], dtype=torch.float32)
                loss = F.mse_loss(model(x), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_value = loss.item()
        if i % 25 == 0 or i == games:
            helpers.save_checkpoint(model, optimizer, start + i,
                                    path=helpers.DYNAMIC_CHECKPOINT_PATH)
        print(f"game {i}/{games}  plies {board.ply()}  loss {loss_value}")


# ---------- web API ----------

def create_app():
    """Endpoints for playing in the browser and for starting training."""
    app = Flask(__name__, static_folder=None)
    lock = threading.Lock()
    session = {}
    training = {"running": False, "done": 0, "total": 0, "loss": None, "error": None}
    stop_training = threading.Event()

    def new_game(color):
        session.update(
            engine=Engine(),  # reloads the latest checkpoint and book
            board=chess.Board(),
            human=color,
            id=session.get("id", 0) + 1,
            history=[],
            sources=[],
            last=None,
            source=None,
            judge=load_elo_model(),
            rating=None,
        )

    def play(move, source):
        board = session["board"]
        session["history"].append(board.san(move))
        session["sources"].append(source)
        board.push(move)
        session["last"] = move.uci()
        session["source"] = source
        session["rating"] = None  # out of date once another move is made
        if helpers.terminal_value(board) is not None:
            rate_game()

    def rate_game():
        """Like chess.com's game rating: the Elo each side played at in this game."""
        judge, moves = session["judge"], session["board"].move_stack
        if len(moves) >= helpers.ELO_MIN_PLIES:
            better = move_quality_rating(moves)
            if not better and not judge:  # no Stockfish and no Elo network
                return
            white, black = better[:2] if better else estimate_elo(judge[0], moves)
            error = better[2] if better else judge[1]
            session["rating"] = {"white": white, "black": black, "error": round(error)}

    def state():
        board, engine = session["board"], session["engine"]
        over = helpers.terminal_value(board) is not None
        result = None
        if over:
            result = ("Checkmate, " + ("black" if board.turn else "white") + " wins"
                      if board.is_checkmate() else "Draw")
        return jsonify(
            id=session["id"],
            fen=board.fen(),
            turn="white" if board.turn else "black",
            human=session["human"],
            legal=[] if over else [m.uci() for m in board.legal_moves],
            history=session["history"],
            sources=session["sources"],
            last=session["last"],
            source=session["source"],
            result=result,
            check=board.is_check(),
            book=engine.book_source,
            trained=engine.games_trained,
            rating=session["rating"],
        )

    def error(message, code=400):
        return jsonify(error=message), code

    def body():
        # Requiring JSON stops other websites from posting to this local server.
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    new_game("white")

    @app.get("/")
    def index():
        return send_from_directory(helpers.ROOT / "src" / "web" / "static", "index.html")

    @app.get("/<any('style.css', 'app.js'):name>")
    def asset(name):
        return send_from_directory(helpers.ROOT / "src" / "web" / "static", name)

    @app.get("/api/state")
    def get_state():
        with lock:
            return state()

    @app.post("/api/new")
    def post_new():
        data = body()
        if data is None or data.get("color") not in ("white", "black", "none"):
            return error('send JSON {"color": "white" | "black" | "none"}')
        with lock:
            new_game(data["color"])
            return state()

    @app.post("/api/move")
    def post_move():
        data = body()
        if data is None:
            return error('send JSON {"move": "e2e4", "id": game id}')
        with lock:
            board = session["board"]
            if data.get("id") != session["id"]:
                return error("that game is over, reload the page", 409)
            if session["human"] != ("white" if board.turn else "black"):
                return error("not your turn", 409)
            try:
                move = chess.Move.from_uci(str(data.get("move")))
            except ValueError:
                return error("bad move format")
            if move not in board.legal_moves or helpers.terminal_value(board) is not None:
                return error("illegal move")
            play(move, "you")
            return state()

    @app.post("/api/engine-move")
    def post_engine_move():
        data = body()
        if data is None:
            return error('send JSON {"id": game id}')
        with lock:
            board = session["board"]
            if data.get("id") != session["id"]:
                return error("stale game", 409)
            if session["human"] == ("white" if board.turn else "black"):
                return error("it is your turn", 409)
            if helpers.terminal_value(board) is None:
                play(*session["engine"].choose_move(board))
            return state()

    @app.post("/api/rate")
    def post_rate():
        data = body()
        if data is None:
            return error('send JSON {"id": game id}')
        with lock:
            if data.get("id") != session["id"]:
                return error("stale game", 409)
            if len(session["board"].move_stack) < helpers.ELO_MIN_PLIES:
                return error(f"play at least {helpers.ELO_MIN_PLIES // 2} moves each first")
            rate_game()
            if session["rating"] is None:
                return error("no rating yet: play a few more moves (Stockfish is required)")
            return state()

    def run_training(games, gamma):
        def on_progress(done, total, loss):
            training.update(done=done, total=total, loss=loss)

        try:
            train(games=games, gamma=gamma, on_progress=on_progress,
                  should_stop=stop_training.is_set)
        except Exception as exc:  # report it through the API instead of dying silently
            training["error"] = str(exc)
        finally:
            training["running"] = False

    @app.post("/api/train")
    def post_train():
        data = body()
        if data is None:
            return error('send JSON {"games": 100}')
        games, gamma = data.get("games"), data.get("gamma", helpers.GAMMA)
        if not isinstance(games, int) or not 1 <= games <= 100_000:
            return error("games must be a whole number from 1 to 100000")
        if not isinstance(gamma, (int, float)) or not 0 < gamma <= 1:
            return error("gamma must be above 0 and at most 1")
        with lock:
            if training["running"]:
                return error("training is already running", 409)
            stop_training.clear()
            training.update(running=True, done=0, total=games, loss=None, error=None)
        threading.Thread(target=run_training, args=(games, gamma), daemon=True).start()
        return jsonify(training), 202

    @app.get("/api/train")
    def get_train():
        judge = load_elo_model()
        return jsonify(**training, log=helpers.load_elo_log(),
                       elo_error=None if judge is None else round(judge[1]))

    @app.post("/api/train/stop")
    def post_stop():
        if body() is None:
            return error("send JSON {}")
        stop_training.set()  # takes effect after the current game, then saves
        return jsonify(training)

    return app
