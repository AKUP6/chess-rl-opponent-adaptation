"""
Shared pieces for the risk study: Stockfish as the objective judge, Maia-2 as rating-conditioned
opponent models, and the per-move risk measures. Run everything with .venv-maia.

Values are win expectation in [0, 1] from the point of view of the player we call "us":
V = 1 / (1 + 10^(-centipawns / 400)).
"""

import math
import shutil
import sys
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # repository root
RESULTS = HERE / "results"
LICHESS = ROOT / "data" / "lichess_db_standard_rated_2013-01.pgn"
DEPTH = 8
torch.set_num_threads(2)


# ---------- Maia-2: what would a player of this rating do? ----------

class Maia:
    def __init__(self):
        from maia2 import model as maia_model
        from maia2.utils import create_elo_dict, get_all_possible_moves

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        stdout, sys.stdout = sys.stdout, sys.stderr
        self.net = maia_model.from_pretrained(
            "rapid", device=self.device, save_root=str(ROOT / "data" / "maia2_models")).eval()
        sys.stdout = stdout
        self.elos = create_elo_dict()
        self.index = {m: i for i, m in enumerate(get_all_possible_moves())}
        self.cache = {}

    def policies(self, boards, self_elo, oppo_elo):
        """One {move: probability} per board, for the side to move."""
        from maia2.inference import preprocessing
        from maia2.utils import mirror_move

        keys = [(b.fen(), self_elo, oppo_elo) for b in boards]
        todo = [(k, b) for k, b in zip(keys, boards) if k not in self.cache]
        for start in range(0, len(todo), 256):
            part = todo[start:start + 256]
            x, mine, theirs, legal = zip(*[preprocessing(b.fen(), self_elo, oppo_elo, self.elos,
                                                         self.index) for _, b in part])
            with torch.no_grad():
                logits = self.net(torch.stack(x).to(self.device), torch.tensor(mine).to(self.device),
                                  torch.tensor(theirs).to(self.device))[0]
                logits = logits.masked_fill(torch.stack(legal).to(self.device) == 0, -1e9)
                probs = logits.softmax(1).cpu().numpy()
            for (key, board), row in zip(part, probs):
                out = {}
                for move in board.legal_moves:
                    uci = move.uci()
                    out[move] = float(row[self.index[uci if board.turn else mirror_move(uci)]])
                total = sum(out.values())
                self.cache[key] = {m: p / total for m, p in out.items()}
        return [self.cache[k] for k in keys]


def likely(policy, mass=0.9, limit=6):
    """The most probable moves up to `mass`, renormalised."""
    moves, total = [], 0.0
    for move, p in sorted(policy.items(), key=lambda kv: -kv[1]):
        moves.append((move, p))
        total += p
        if total >= mass or len(moves) == limit:
            break
    return {m: p / total for m, p in moves}


# ---------- Stockfish: the objective judge ----------

def win(score):
    cp = score.score(mate_score=10_000)
    return 1 / (1 + 10 ** (-max(min(cp, 4000), -4000) / 400))


class Judge:
    def __init__(self, depth=DEPTH):
        self.engine = chess.engine.SimpleEngine.popen_uci(
            shutil.which("stockfish") or "/usr/local/bin/stockfish")
        self.engine.configure({"Threads": 1, "Hash": 64, "UCI_ShowWDL": True})
        self.limit = chess.engine.Limit(depth=depth)
        self.cache = {}

    def close(self):
        self.engine.quit()

    @staticmethod
    def final(board, us):
        if board.is_checkmate():
            return 0.0 if board.turn == us else 1.0
        return 0.5 if board.is_game_over(claim_draw=False) else None

    def best(self, board, us):
        """(value for us, best move, (win, draw, loss) for us) of a position."""
        key = ("best", board.fen(), us)
        if key not in self.cache:
            end = self.final(board, us)
            if end is not None:
                self.cache[key] = (end, None, (float(end == 1), float(end == .5), float(end == 0)))
            else:
                info = self.engine.analyse(board, self.limit)
                wdl = info["wdl"].pov(us) if "wdl" in info else None
                probs = ((wdl.wins / 1000, wdl.draws / 1000, wdl.losses / 1000) if wdl else None)
                self.cache[key] = (win(info["score"].pov(us)), info["pv"][0], probs)
        return self.cache[key]

    def moves(self, board, wanted, us):
        """{move: value for us after it} for the wanted moves (side to move chooses)."""
        key = board.fen()
        known = self.cache.setdefault(("moves", key, us), {})
        if not known:
            infos = self.engine.analyse(board, self.limit,
                                        multipv=min(4, board.legal_moves.count()))
            for info in infos:
                known[info["pv"][0]] = win(info["score"].pov(us))
        # A move listed twice makes Stockfish return a bogus 0.00 line, so keep each once.
        missing = [m for m in dict.fromkeys(wanted) if m not in known]
        if missing:
            infos = self.engine.analyse(board, self.limit, root_moves=missing,
                                        multipv=len(missing))
            for info in infos:
                known[info["pv"][0]] = win(info["score"].pov(us))
        return known


# ---------- the risk measures of one candidate move ----------

# Look-ahead breadth, lowered for the matches to keep them cheap.
MASS, LIMIT = 0.9, 6


def skip_forced(board, us, maia, judge, us_elo, opp_elo, pairs=3, sure=0.85):
    """
    A two-ply look sees no risk in the middle of a forcing line, so first play out reply/answer
    pairs that are all but certain: the rating model gives each side's move over `sure`.
    """
    done = 0
    while done < pairs and judge.final(board, us) is None:
        reply, p = max(maia.policies([board], opp_elo, us_elo)[0].items(), key=lambda kv: kv[1])
        if p < sure or reply != judge.best(board, us)[1]:
            break
        following = board.copy(stack=False)
        following.push(reply)
        if judge.final(following, us) is not None:
            break
        answer, q = max(maia.policies([following], us_elo, opp_elo)[0].items(), key=lambda kv: kv[1])
        if q < sure or answer != judge.best(following, us)[1]:
            break
        following.push(answer)
        board, done = following, done + 1
    return board, done

def measure(board, move, us, maia, judge, us_elo, opp_elo):
    """
    Look two plies past `move` (after any all-but-forced pairs): the opponent replies (Maia at opp_elo), then we answer
    (Maia at us_elo).

      v_star  value if both sides now play the engine's best (objective value of the move)
      b_opp   value the opponent is expected to hand us with their reply
      b_us    value we are expected to hand back with our answer
      q2      expected value after both, = v_star + b_opp - b_us
      vol     standard deviation of the value over those reply/answer pairs
      var     variance of the game result (+1/0/-1) under Stockfish's win/draw/loss
    """
    after = board.copy(stack=False)
    after.push(move)
    after, forced = skip_forced(after, us, maia, judge, us_elo, opp_elo)
    end = judge.final(after, us)
    if end is not None:
        return dict(v_star=end, b_opp=0.0, b_us=0.0, q2=end, vol=0.0, var=0.0,
                    p_opp_blunder=0.0, p_us_blunder=0.0, forced=forced)

    v_engine, best_reply, wdl = judge.best(after, us)
    replies = likely(maia.policies([after], opp_elo, us_elo)[0], MASS, LIMIT)
    if best_reply not in replies:
        replies[best_reply] = maia.policies([after], opp_elo, us_elo)[0].get(best_reply, 0.0)
    total = sum(replies.values())
    replies = {r: p / total for r, p in replies.items()}

    positions = []
    for reply in replies:
        position = after.copy(stack=False)
        position.push(reply)
        positions.append(position)
    live = [p for p in positions if judge.final(p, us) is None]
    ours = dict(zip((p.fen() for p in live), maia.policies(live, us_elo, opp_elo)))

    v1, v2, pairs = [], [], []
    for position, p_reply in zip(positions, replies.values()):
        end = judge.final(position, us)
        if end is not None:
            v1.append(end)
            v2.append(end)
            pairs.append((end, p_reply, 0.0))
            continue
        answers = likely(ours[position.fen()], MASS, LIMIT)
        values = judge.moves(position, list(answers), us)
        top = max(values.values())
        v1.append(top)
        v2.append(sum(p * values[m] for m, p in answers.items()))
        pairs += [(values[m], p_reply * p, top - values[m]) for m, p in answers.items()]

    weight = np.array(list(replies.values()))
    v1, v2 = np.array(v1), np.array(v2)
    v_star = float(min(v1.min(), v_engine))
    value, mass, loss = (np.array(x) for x in zip(*pairs))
    mean = float((value * mass).sum())
    if wdl is None:
        var = float("nan")
    else:
        var = (wdl[0] + wdl[2]) - (wdl[0] - wdl[2]) ** 2
    return dict(
        v_star=v_star,
        b_opp=float(weight @ v1 - v_star),
        b_us=float(weight @ (v1 - v2)),
        q2=float(weight @ v2),
        vol=float(math.sqrt(max((value ** 2 * mass).sum() - mean ** 2, 0.0))),
        var=var,
        p_opp_blunder=float(weight @ ((v1 - v_star) >= 0.15)),
        p_us_blunder=float(mass[loss >= 0.15].sum()),
        forced=forced,
    )


def candidates(board, us, maia, judge, us_elo, opp_elo, count=5):
    """Moves worth considering: the engine's best few plus what a player of our level likes."""
    values = judge.moves(board, [], us)
    engine = sorted(values, key=lambda m: -values[m])[:3]
    human = list(likely(maia.policies([board], us_elo, opp_elo)[0], mass=1.0, limit=count))
    return list(dict.fromkeys(engine + human))[:count + 1]
