"""
Experiment 2: does "blunder vulnerability" predict what real players did? And is the variance of
the result anything more than a restatement of expected value in human games?

For positions from real games: predict the mover's chance of blundering from Maia-2 (given the
mover's rating) and Stockfish, then look at the move the human actually played.

    .venv-maia/bin/python experiments/03_risk_preference/calibrate.py
"""

import json
import random
import time

import chess
import chess.pgn
import numpy as np
import torch

import common

BLUNDER = 0.15  # win expectation lost


def positions(count, seed=5):
    rng, seen = random.Random(seed), 0
    with common.LICHESS.open(encoding="utf-8") as handle:
        while count and (game := chess.pgn.read_game(handle)) is not None:
            h = game.headers
            if not (h.get("WhiteElo", "").isdigit() and h.get("BlackElo", "").isdigit()):
                continue
            moves = list(game.mainline_moves())
            result = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}.get(h.get("Result"))
            seen += 1
            if (result is None or len(moves) < 24 or "Bullet" in h.get("Event", "")
                    or seen <= 60_000 or rng.random() > 0.4):
                continue
            board = game.board()
            cut = rng.randrange(10, min(len(moves) - 1, 60))
            for move in moves[:cut]:
                board.push(move)
            elos = (int(h["WhiteElo"]), int(h["BlackElo"]))
            me, them = elos if board.turn else elos[::-1]
            count -= 1
            yield board, moves[cut], me, them, result if board.turn else -result


def main(count=3000):
    common.RESULTS.mkdir(exist_ok=True)
    maia, judge = common.Maia(), common.Judge()
    rows, began = [], time.time()
    for board, played, me, them, z in positions(count):
        us = board.turn
        value = judge.best(board, us)[0]
        policy = maia.policies([board], me, them)[0]
        likely = common.likely(policy, 0.95, 8)
        values = judge.moves(board, list(likely) + [played], us)
        top = max(values.values())
        loss = {m: top - values[m] for m in likely}
        rows.append(dict(me=me, them=them, z=z, ply=board.ply(), value=value,
                         p_blunder=sum(p * (loss[m] >= BLUNDER) for m, p in likely.items()),
                         expected_loss=sum(p * loss[m] for m, p in likely.items()),
                         blundered=bool(top - values[played] >= BLUNDER),
                         lost=top - values[played]))
        if len(rows) % 500 == 0:
            (common.RESULTS / "calibration_rows.json").write_text(json.dumps(rows))
            print(f"  {len(rows)} positions, {time.time() - began:.0f}s", flush=True)
            time.sleep(10)
    judge.close()
    (common.RESULTS / "calibration_rows.json").write_text(json.dumps(rows))
    print("CALIBRATION DONE", json.dumps(analyse(rows), indent=1), flush=True)


def auc(score, label):
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score):
        ties = score == v
        ranks[ties] = ranks[ties].mean()
    pos = label.sum()
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * (len(label) - pos)))


def analyse(rows):
    get = lambda k: np.array([r[k] for r in rows])
    pred, seen, me, value = get("p_blunder"), get("blundered").astype(bool), get("me"), get("value")
    out = {"positions": len(rows), "blunder_rate": float(seen.mean()),
           "mean_predicted": float(pred.mean())}

    contested = (value > .2) & (value < .8)
    out["contested"] = dict(n=int(contested.sum()), blunder_rate=float(seen[contested].mean()),
                            mean_predicted=float(pred[contested].mean()), by_rating={})
    for lo, hi in ((0, 1300), (1300, 1500), (1500, 1700), (1700, 1900), (1900, 3000)):
        m = contested & (me >= lo) & (me < hi)
        out["contested"]["by_rating"][f"{lo}-{hi}"] = dict(
            n=int(m.sum()), predicted=float(pred[m].mean()), observed=float(seen[m].mean()))

    out["by_rating"] = {}
    for lo, hi in ((0, 1300), (1300, 1500), (1500, 1700), (1700, 1900), (1900, 3000)):
        m = (me >= lo) & (me < hi)
        out["by_rating"][f"{lo}-{hi}"] = dict(n=int(m.sum()), predicted=float(pred[m].mean()),
                                              observed=float(seen[m].mean()))
    edges = [0, .02, .05, .1, .2, .35, .6, 1.01]
    out["reliability"] = [
        dict(n=int(m.sum()), predicted=float(pred[m].mean()), observed=float(seen[m].mean()))
        for lo, hi in zip(edges, edges[1:]) if (m := (pred >= lo) & (pred < hi)).sum()]

    # Does the position-level number beat knowing only rating, ply and how good the position is?
    x_base = np.stack([me / 400, get("ply") / 40, value, (value - .5) ** 2], 1)
    x_full = np.concatenate([x_base, pred[:, None], get("expected_loss")[:, None]], 1)
    for name, x in (("rating_ply_value", x_base), ("plus_vulnerability", x_full)):
        p = crossval(x, seen.astype(int), 2)[:, 1]
        eps = 1e-6
        out[name] = dict(auc=auc(p, seen), log_loss=float(-np.mean(np.where(
            seen, np.log(p + eps), np.log(1 - p + eps)))))

    # Result variance: a human win/draw/loss model, then how much variance is not explained by E.
    them, z = get("them"), get("z")
    x = np.stack([value, value ** 2, (me - them) / 400, (me + them) / 800, get("ply") / 40], 1)
    probs = crossval(x, (z + 1).astype(int), 3)  # loss, draw, win
    loss_p, draw_p, win_p = probs.T
    mean = win_p - loss_p
    var = win_p + loss_p - mean ** 2
    out["human_outcomes"] = dict(
        draw_rate=float(np.mean(z == 0)),
        r2_variance_from_expectation=float(1 - np.var(var - (1 - mean ** 2)) / np.var(var)))
    (common.RESULTS / "calibration.json").write_text(json.dumps(out, indent=1))
    return out


def crossval(x, y, classes, folds=5):
    """Out-of-fold probabilities from a small logistic regression."""
    x = torch.tensor(x, dtype=torch.float64)
    x = torch.cat([(x - x.mean(0)) / (x.std(0) + 1e-9), torch.ones(len(x), 1)], 1)
    y = torch.tensor(y, dtype=torch.long)
    out = torch.zeros(len(y), classes, dtype=torch.float64)
    fold = torch.tensor(np.random.default_rng(0).integers(0, folds, len(y)))
    for f in range(folds):
        w = torch.zeros(x.shape[1], classes, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(x[fold != f] @ w, y[fold != f]) \
                + 1e-4 * (w ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            out[fold == f] = (x[fold == f] @ w).softmax(1)
    return out.numpy()


if __name__ == "__main__":
    main()
