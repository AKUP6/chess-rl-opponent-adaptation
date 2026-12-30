"""
Does Maia-2 improve the Elo estimate? For each player in the held-out set used by rating.py,
ask how likely their actual moves are if they were rated 1050, 1250, 1550, 1850 or 2050.

    .venv/bin/python src/training/maia_rating.py dump       # the same games rating.py judged
    .venv-maia/bin/python src/training/maia_rating.py score # Maia-2 likelihoods (needs the weights)
    .venv/bin/python src/training/maia_rating.py fit        # compare, and save the combined model

The app starts `serve` in the Maia-2 environment and sends it one game at a time.
"""

import json
import sys
import time
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / d) for d in ("engine", "training")]
GAMES = ROOT / "data" / "maia_games.json"
FEATURES = ROOT / "data" / "maia_features.json"
RESULT = ROOT / "outputs" / "maia_rating.json"
RATINGS = [1050, 1250, 1550, 1850, 2050]
OPENING_PLIES = 8  # same moves as rating.py judges


def dump():
    import implementation
    import rating
    sample, _ = implementation.sample_by_band(rating.unseen_games(), 3000, seed=0)
    GAMES.write_text(json.dumps([[w, b, [m.uci() for m in moves]] for w, b, moves in sample]))
    print(len(sample), "games")


def load_maia():
    import torch
    from maia2 import model as maia_model
    from maia2.utils import create_elo_dict, get_all_possible_moves

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = maia_model.from_pretrained("rapid", device=device,
                                     save_root=str(ROOT / "data" / "maia2_models")).eval()
    index = {m: i for i, m in enumerate(get_all_possible_moves())}
    return net, device, create_elo_dict(), index


def judge(games, loaded, batch=384):
    """Per game, [White's features, Black's]; None for a side with under 5 judged moves."""
    import torch
    from maia2.inference import preprocessing
    from maia2.utils import mirror_move

    net, device, elo_dict, index = loaded
    jobs, owners = [], []  # one job per (position, rating)
    for number, moves in enumerate(games):
        board = chess.Board()
        for uci in moves:
            move = chess.Move.from_uci(uci)
            if board.ply() >= OPENING_PLIES and board.legal_moves.count() >= 2:
                played = uci if board.turn else mirror_move(uci)
                for r, elo in enumerate(RATINGS):
                    x, mine, theirs, legal = preprocessing(board.fen(), elo, elo, elo_dict, index)
                    jobs.append((x, mine, theirs, legal, index[played]))
                    owners.append((number, board.turn, r))
            board.push(move)

    totals = {}
    for i in range(0, len(jobs), batch):
        x, mine, theirs, legal, played = zip(*jobs[i:i + batch])
        with torch.no_grad():
            logits = net(torch.stack(x).to(device), torch.tensor(mine).to(device),
                         torch.tensor(theirs).to(device))[0]
            logits = logits.masked_fill(torch.stack(legal).to(device) == 0, -1e9)
            logp = logits.log_softmax(1)[range(len(played)), list(played)].cpu().tolist()
        for owner, value in zip(owners[i:i + batch], logp):
            totals.setdefault(owner, []).append(value)

    out = []
    for number in range(len(games)):
        sides = []
        for colour in (chess.WHITE, chess.BLACK):
            seen = [totals.get((number, colour, r), []) for r in range(len(RATINGS))]
            if len(seen[0]) < 5:
                sides.append(None)
                continue
            means = [sum(v) / len(v) for v in seen]
            average = sum(means) / len(means)
            sides.append([average] + [m - average for m in means])
        out.append(sides)
    return out


def score(limit=None, pause=4.0):
    loaded = load_maia()
    games = json.loads(GAMES.read_text())[:limit]
    out, start = [], time.time()
    for first in range(0, len(games), 100):
        group = games[first:first + 100]
        for offset, sides in enumerate(judge([g[2] for g in group], loaded)):
            out += [[first + offset, group[offset][side], features]
                    for side, features in enumerate(sides) if features is not None]
        print(f"  {min(first + 100, len(games))}/{len(games)} games, "
              f"{time.time() - start:.0f}s", flush=True)
        time.sleep(pause)
    if limit is None:
        FEATURES.write_text(json.dumps(out))
    return out


def serve():
    """One game per input line (a JSON list of UCI moves), one line of features back."""
    replies, sys.stdout = sys.stdout, sys.stderr  # the library prints; keep replies clean
    loaded = load_maia()
    for line in sys.stdin:
        replies.write(json.dumps(judge([json.loads(line)], loaded)[0]) + "\n")
        replies.flush()


def fit():
    import rating
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(rating.FEATURES_PATH.read_text())
    new = json.loads(FEATURES.read_text())
    assert [r[:2] for r in old] == [r[:2] for r in new], "the two feature sets do not line up"
    saved = rating.MODEL_PATH.read_text()
    results = {}
    try:  # rating.fit writes the app's model file, so put it back afterwards
        for name, rows in (("stockfish clues (current)", old), ("maia only", new),
                           ("both", [[n, e, f + g] for (n, e, f), (_, _, g) in zip(old, new)])):
            model = rating.fit(rows)
            if name == "both":
                rating.MAIA_MODEL_PATH.write_text(json.dumps(model))
            results[name] = {k: model[k] for k in
                             ("held_out_mae", "baseline_mae", "held_out_r", "players_held_out")}
    finally:
        rating.MODEL_PATH.write_text(saved)
    RESULT.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "trial":
        score(limit=20, pause=0)
    else:
        {"dump": dump, "score": score, "fit": fit, "serve": serve}[step]()
