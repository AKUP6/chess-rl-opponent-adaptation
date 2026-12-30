"""
The overnight pipeline: imitate human games, improve with PPO, fit the Elo estimate, run the
gamma experiment. Every stage leaves a marker in results/overnight, so rerunning resumes.
"""

import csv
import json
import math
import multiprocessing
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import chess
import chess.engine
import numpy as np
import torch
import torch.nn.functional as F

import experiment
import helpers
import implementation

OUT = helpers.ROOT / "outputs" / "overnight"
LICHESS = helpers.ROOT / "data" / "lichess_db_standard_rated_2013-01.pgn"
LEGAL_SLOTS = 128
# Pacing, to keep a laptop cool: fewer processes, and PPO rests between iterations.
WORKERS = 2
REST = 0.6  # seconds of rest per second of PPO work


def log(message):
    line = f"[{datetime.now():%H:%M:%S}] {message}"
    print(line, flush=True)
    with (OUT / "log.txt").open("a") as handle:
        handle.write(line + "\n")


# ---------- imitation of human games ----------

def human_positions(path, limit, min_elo):
    planes = np.zeros((limit, 18, 8, 8), dtype=np.uint8)
    moves, outcome, left, ply = (np.zeros(limit, dtype=np.int32) for _ in range(4))
    count = games = 0
    for white, black, line, result in result_games(path):
        if (white + black) / 2 < min_elo:
            continue
        board = chess.Board()
        for number, move in enumerate(line):
            if count == limit:
                break
            planes[count] = helpers.encode_bytes(board)
            moves[count] = helpers.move_index(move, board.turn)
            outcome[count] = result if board.turn == chess.WHITE else -result
            left[count], ply[count] = len(line) - number, number
            board.push(move)
            count += 1
        games += 1
        if games % 5000 == 0:
            log(f"  read {games} games, {count} positions")
        if count == limit:
            break
    log(f"{count} positions from {games} games")
    return planes[:count], moves[:count], outcome[:count], left[:count], ply[:count]


def result_games(path):
    """(white Elo, black Elo, moves, result for White) for non-bullet games of 20+ moves."""
    with open(path, encoding="utf-8") as handle:
        while (game := chess.pgn.read_game(handle)) is not None:
            h = game.headers
            white, black = h.get("WhiteElo", ""), h.get("BlackElo", "")
            result = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}.get(h.get("Result"))
            if (result is None or game.errors or not (white.isdigit() and black.isdigit())
                    or implementation.is_bullet(h)):
                continue
            line = list(game.mainline_moves())
            if len(line) >= 40:
                yield int(white), int(black), line, result


def horizons_for(ply, rng):
    """A random opponent Elo for every sample, turned into its horizon."""
    elo = rng.uniform(helpers.ELO_LOW, helpers.ELO_HIGH, len(ply))
    x = (elo - helpers.ELO_LOW) / (helpers.ELO_HIGH - helpers.ELO_LOW)
    h = helpers.H_MIN + (helpers.H_MAX - helpers.H_MIN) * x
    h *= 1 - helpers.PLY_DECAY * np.minimum(ply / helpers.PLY_SCALE, 1)
    return np.maximum(h, helpers.H_FLOOR)


def pretrain(path=LICHESS, limit=2_500_000, min_elo=1500, epochs=5, batch=1024):
    device = helpers.best_device()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    planes, moves, outcome, left, ply = human_positions(path, limit, min_elo)
    held = max(len(moves) // 50, 1)  # the last 2%, from games not trained on
    train_count = len(moves) - held
    model = helpers.PolicyValueNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
    steps = epochs * max(train_count // batch, 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)

    def tensors(index):
        h = horizons_for(ply[index], rng)
        target = (1 - 1 / h) ** left[index] * outcome[index]
        x = helpers.to_input(torch.from_numpy(planes[index]).to(device),
                             torch.tensor(np.minimum(h / helpers.H_MAX, 1),
                                          dtype=torch.float32, device=device))
        return (x, torch.tensor(moves[index], dtype=torch.long, device=device),
                torch.tensor(target, dtype=torch.float32, device=device))

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(train_count)
        for step in range(max(train_count // batch, 1)):
            x, move, target = tensors(order[step * batch:(step + 1) * batch])
            logits, value = model(x)
            loss = F.cross_entropy(logits, move) + F.mse_loss(value, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            if step % 500 == 0:
                log(f"  epoch {epoch} step {step} loss {loss.item():.3f}")
        model.eval()
        with torch.no_grad():
            hits, total = 0, 0
            for start in range(train_count, len(moves), batch):
                x, move, _ = tensors(np.arange(start, min(start + batch, len(moves))))
                hits += (model(x)[0].argmax(1) == move).sum().item()
                total += len(move)
        log(f"epoch {epoch}/{epochs}: picks the human move {100 * hits / total:.1f}% of the time")
        helpers.save_net(model, helpers.PRETRAINED_PATH, games=0)


# ---------- PPO ----------

class Games:
    """Many self-play games stepped together."""

    def __init__(self, count, book):
        self.book = book
        self.boards = [None] * count
        self.elo = np.zeros(count)
        self.finished = self.decisive = self.plies = 0
        for i in range(count):
            self.reset(i)

    def reset(self, i):
        board = chess.Board()
        for _ in range(random.randrange(9)):
            move = helpers.book_move(self.book, board)
            if move is None:
                break
            board.push(move)
        self.boards[i] = board
        self.elo[i] = random.uniform(helpers.ELO_LOW, helpers.ELO_HIGH)

    def observe(self):
        count = len(self.boards)
        planes = np.zeros((count, 18, 8, 8), dtype=np.uint8)
        legal = np.full((count, LEGAL_SLOTS), -1, dtype=np.int64)
        horizon = np.zeros(count, dtype=np.float32)
        moves = []
        for i, board in enumerate(self.boards):
            planes[i] = helpers.encode_bytes(board)
            options = helpers.policy_moves(board)[:LEGAL_SLOTS]
            legal[i, :len(options)] = [helpers.move_index(m, board.turn) for m in options]
            horizon[i] = helpers.dynamic_horizon(self.elo[i], board.ply())
            moves.append(options)
        return planes, legal, horizon, moves

    def step(self, i, move, gamma, max_plies=200):
        """Plays one move. Returns (reward for the mover, game over)."""
        board = self.boards[i]
        board.push(move)
        end = helpers.terminal_value(board)
        if end is None and board.ply() < max_plies:
            return 0.0, False
        if end is None:
            end = helpers.material_score(board)  # too long: score on material
        self.finished += 1
        self.decisive += board.is_checkmate()
        self.plies += board.ply()
        self.reset(i)
        return -gamma * end, True


def masked_log_probs(logits, legal):
    picked = logits.gather(1, legal.clamp(min=0))
    return torch.log_softmax(picked.masked_fill(legal < 0, -1e9), dim=1)


def ppo(hours, envs=384, steps=48, batch=1024, epochs=3, lr=6e-5, clip=0.2,
        entropy_weight=0.005, anchor_weight=0.05, eval_every=3600):
    """Self-play PPO starting from the imitation network."""
    device = helpers.best_device()
    start_path = helpers.PPO_PATH if helpers.PPO_PATH.exists() else helpers.PRETRAINED_PATH
    model = helpers.load_net(start_path, device)
    anchor = helpers.load_net(helpers.PRETRAINED_PATH, device)  # keeps PPO from drifting wildly
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    book, _ = helpers.load_book()
    games = Games(envs, book)
    games_before = torch.load(start_path, weights_only=True, map_location="cpu").get("games", 0)
    began = last_save = last_eval = time.time()
    iteration = 0

    while time.time() - began < hours * 3600:
        iteration += 1
        iteration_began = time.time()
        store = {k: [] for k in ("planes", "legal", "h", "action", "logp", "value",
                                 "reward", "done", "gamma")}
        for _ in range(steps):
            planes, legal, horizon, moves = games.observe()
            h_input = np.minimum(horizon / helpers.H_MAX, 1).astype(np.float32)
            with torch.no_grad():
                logits, value = model(helpers.to_input(
                    torch.from_numpy(planes).to(device), torch.from_numpy(h_input).to(device)))
                log_probs = masked_log_probs(logits, torch.from_numpy(legal).to(device)).cpu()
            action = torch.multinomial(log_probs.exp(), 1).squeeze(1)
            gamma = (1 - 1 / horizon).astype(np.float32)
            reward = np.zeros(envs, dtype=np.float32)
            done = np.zeros(envs, dtype=np.float32)
            for i, choice in enumerate(action.tolist()):
                reward[i], done[i] = games.step(i, moves[i][choice], gamma[i])
            for key, item in (
                    ("planes", planes), ("legal", legal), ("h", h_input),
                    ("action", action.numpy()), ("value", value.cpu().numpy()),
                    ("logp", log_probs.gather(1, action[:, None]).squeeze(1).numpy()),
                    ("reward", reward), ("done", done), ("gamma", gamma)):
                store[key].append(item)

        planes, legal, horizon, _ = games.observe()
        with torch.no_grad():
            h_input = torch.from_numpy(np.minimum(horizon / helpers.H_MAX, 1)).to(device)
            last_value = model(helpers.to_input(
                torch.from_numpy(planes).to(device), h_input))[1].cpu().numpy()
        data = {k: np.stack(v) for k, v in store.items()}
        advantage = helpers.gae(data["reward"], data["value"], data["done"], data["gamma"],
                                last_value)
        returns = advantage + data["value"]
        flat = {k: torch.from_numpy(v.reshape(-1, *v.shape[2:])) for k, v in data.items()}
        advantage = torch.from_numpy(advantage.reshape(-1))
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
        returns = torch.from_numpy(returns.reshape(-1))

        for _ in range(epochs):
            order = torch.randperm(len(returns))
            for first in range(0, len(order), batch):
                index = order[first:first + batch]
                x = helpers.to_input(flat["planes"][index].to(device), flat["h"][index].to(device))
                moves_here = flat["legal"][index].to(device)
                logits, value = model(x)
                log_probs = masked_log_probs(logits, moves_here)
                chosen = log_probs.gather(1, flat["action"][index, None].to(device)).squeeze(1)
                ratio = (chosen - flat["logp"][index].to(device)).exp()
                gain = advantage[index].to(device)
                policy_loss = -torch.min(ratio * gain, ratio.clamp(1 - clip, 1 + clip) * gain).mean()
                value_loss = F.mse_loss(value, returns[index].to(device))
                probs = log_probs.exp()
                entropy = -(probs * log_probs.masked_fill(moves_here < 0, 0)).sum(1).mean()
                with torch.no_grad():
                    anchor_probs = masked_log_probs(anchor(x)[0], moves_here)
                distance = (anchor_probs.exp() * (anchor_probs - log_probs)).masked_fill(
                    moves_here < 0, 0).sum(1).mean()
                loss = (policy_loss + 0.5 * value_loss - entropy_weight * entropy
                        + anchor_weight * distance)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if not math.isfinite(loss.item()):
            raise RuntimeError("PPO loss is not finite")
        total = games_before + games.finished
        if time.time() - last_save > 300 or iteration == 1:
            helpers.save_net(model, helpers.PPO_PATH, games=total)
            last_save = time.time()
        if iteration % 10 == 1:
            n = max(games.finished, 1)
            log(f"ppo {(time.time() - began) / 3600:.2f}h games {total} "
                f"mate rate {games.decisive / n:.2f} plies {games.plies / n:.0f} "
                f"entropy {entropy.item():.2f} value loss {value_loss.item():.3f} "
                f"drift {distance.item():.3f}")
        if time.time() - last_eval > eval_every:
            helpers.save_net(model, helpers.PPO_PATH, games=total)
            measure(helpers.PPO_PATH, f"ppo at {(time.time() - began) / 3600:.1f}h", [1320], 24)
            last_eval = time.time()
        time.sleep(REST * min(time.time() - iteration_began, 60))
    helpers.save_net(model, helpers.PPO_PATH, games=games_before + games.finished)


# ---------- strength ----------

def performance(elo, score, games):
    """The rating that would be expected to score this much against `elo`."""
    score = min(max(score, 0.5 / games), 1 - 0.5 / games)
    return elo - 400 * math.log10(1 / score - 1)


def measure(path, label, elos=(1320, 1600, 1900), games=40, workers=WORKERS):
    """Plays a checkpoint (with search, H fixed by a 1500 prior) against Stockfish."""
    jobs = [(str(path), elo, game) for elo in elos for game in range(games)]
    scores = {elo: [] for elo in elos}
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        for start in range(0, len(jobs), games):  # one level at a time, then a break
            for elo, score in pool.map(_strength_game, jobs[start:start + games]):
                scores[elo].append(score)
            helpers.cool_down(60)
    ratings = []
    for elo in elos:
        mean = sum(scores[elo]) / games
        rating = performance(elo, mean, games)
        ratings.append(rating)
        log(f"{label}: scored {mean:.2f} against Stockfish {elo} -> about {rating:.0f}")
        with (OUT / "strength.csv").open("a", newline="") as handle:
            csv.writer(handle).writerow([label, elo, games, mean, round(rating)])
    return sum(ratings) / len(ratings)


_worker = {}


def _strength_game(job):
    path, elo, game = job
    if path not in _worker:
        torch.set_num_threads(1)
        _worker[path] = helpers.load_net(helpers.Path(path), helpers.best_device())
        _worker["book"], _ = helpers.load_book()
    random.seed(elo * 1000 + game)
    line = experiment.openings(_worker["book"], game // 2 + 1)[-1]
    bot = experiment.SearchBot(_worker[path], lambda ply: helpers.dynamic_horizon(1500, ply))
    engine = experiment.stockfish_at(elo)
    try:
        score, _, _ = experiment.play_game(
            bot, lambda b: engine.play(b, experiment.LIMIT).move, line, game % 2 == 0)
    finally:
        engine.quit()
    return elo, score


# ---------- the whole night ----------

def stage(name, work):
    marker = OUT / f"{name}.done"
    if marker.exists():
        log(f"stage {name}: already done")
        return json.loads(marker.read_text())
    log(f"stage {name}: starting")
    result = work()
    marker.write_text(json.dumps(result))
    log(f"stage {name}: finished, cooling down")
    helpers.cool_down(240)
    return result


def run(hours=5.0, check_games=20, full_games=40):
    OUT.mkdir(parents=True, exist_ok=True)
    if not shutil.which("stockfish"):
        raise SystemExit("Stockfish is not installed.")
    stage("pretrain", lambda: pretrain())
    before = stage("measure_pretrained", lambda: measure(helpers.PRETRAINED_PATH, "before PPO"))
    stage("ppo", lambda: ppo(hours))
    after = stage("measure_ppo", lambda: measure(helpers.PPO_PATH, "after PPO"))
    best = helpers.PPO_PATH if after >= before else helpers.PRETRAINED_PATH
    shutil.copy(best, helpers.CHAMPION_PATH)
    log(f"before PPO about {before:.0f}, after PPO about {after:.0f}; champion is {best.name}")

    # The trained critic now judges opponents' moves, so the Elo fit is redone with it.
    stage("fit", lambda: implementation.fit_elo_regression(LICHESS, games=600, workers=WORKERS))
    stage("check", lambda: experiment.run(check_games, out=OUT / "check", workers=WORKERS))
    stage("full", lambda: experiment.run(full_games, out=OUT / "full", workers=WORKERS))
    log("ALL STAGES FINISHED")
