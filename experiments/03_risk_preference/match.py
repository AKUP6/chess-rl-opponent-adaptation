"""
Experiment 3: do fixed risk appetites, or opponent-conditioned values, score better against
genuinely different opponents? Design and analysis were fixed in PREREG.md.

    .venv-maia/bin/python experiments/03_risk_preference/match.py
"""

import json
import math
import os
import random
import time

import chess
import chess.engine

import common
import positions as sampling

common.MASS, common.LIMIT = 0.85, 4  # cheaper look-ahead than in the position study
US, BETA, MOVES = 1500, float(os.environ.get("BETA", 15)), 20
LEVELS = [1100, 1500, 1900]
ALPHAS = {"alpha-1": -1.0, "alpha-0.5": -0.5, "alpha+0.5": 0.5, "alpha+1": 1.0}
ARMS = ["ev", *ALPHAS, "fixed", "belief", "known"]
OPPONENTS = ["maia1100", "maia1500", "maia1900", "stockfish1320"]
TAG = os.environ.get("TAG", "match")  # match 2: BETA=6 TAG=match2 POSITIONS=40 HOURS=2.5
OUT = common.RESULTS / f"{TAG}.jsonl"
HOURS = float(os.environ.get("HOURS", 4))


def starts(count, judge):
    out = []
    for board in sampling.sample(count * 30, seed=23):
        if 16 <= board.ply() <= 30 and 0.4 <= judge.best(board, board.turn)[0] <= 0.6:
            out.append(board)
        if len(out) == count:
            break
    return out


def pick(distribution, seed):
    """The same seed gives the same draw from the same distribution in every arm."""
    u, total = random.Random(seed).random(), 0.0
    for move, p in sorted(distribution.items(), key=lambda kv: kv[0].uci()):
        total += p
        if u <= total:
            break
    return move


class Player:
    def __init__(self, maia, judge):
        self.maia, self.judge, self.cache = maia, judge, {}

    def measure(self, board, move, opp):
        key = (board.fen(), move.uci(), opp)
        if key not in self.cache:
            self.cache[key] = common.measure(board, move, board.turn, self.maia, self.judge, US, opp)
        return self.cache[key]

    def choose(self, board, arm, true_level, belief, seed):
        us = board.turn
        moves = common.candidates(board, us, self.maia, self.judge, US, US, count=4)
        prior = self.maia.policies([board], US, US)[0]
        utility, info = {}, {}
        for move in moves:
            if arm == "ev" or arm in ALPHAS:
                m = self.measure(board, move, 1500)
                utility[move] = m["v_star"] + ALPHAS.get(arm, 0.0) * (m["b_opp"] + m["b_us"])
            elif arm == "belief":
                utility[move] = sum(w * self.measure(board, move, e)["q2"]
                                    for e, w in belief.items())
                m = self.measure(board, move, 1500)
            else:
                m = self.measure(board, move, 1500 if arm == "fixed" else true_level)
                utility[move] = m["q2"]
            info[move] = m
        best = max(utility.values())
        weight = {m: max(prior[m], 1e-3) * math.exp(BETA * (utility[m] - best)) for m in moves}
        total = sum(weight.values())
        move = pick({m: w / total for m, w in weight.items()}, seed)
        top = max(info[m]["v_star"] for m in moves)
        return move, dict(S=info[move]["b_opp"] + info[move]["b_us"],
                          regret=top - info[move]["v_star"],
                          forcing=board.is_capture(move) or board.gives_check(move))


def play(player, stockfish, start, number, arm, opponent):
    board = start.copy(stack=False)
    us = board.turn
    level = 1300 if opponent.startswith("stockfish") else int(opponent[4:])
    belief = {e: 1 / len(LEVELS) for e in LEVELS}
    chosen = []
    for turn in range(MOVES):
        if board.is_game_over(claim_draw=True):
            break
        move, info = player.choose(board, arm, level, belief, f"{number}-{turn}-us")
        chosen.append(info)
        board.push(move)
        if board.is_game_over(claim_draw=True):
            break
        if opponent.startswith("stockfish"):
            reply = stockfish.play(board, chess.engine.Limit(time=0.05)).move
        else:
            reply = pick(player.maia.policies([board], level, US)[0], f"{number}-{turn}-them")
        for e in LEVELS:
            belief[e] *= max(player.maia.policies([board], e, US)[0][reply], 1e-3)
        total = sum(belief.values())
        belief = {e: w / total for e, w in belief.items()}
        board.push(reply)

    if board.is_game_over(claim_draw=True):
        result = board.result(claim_draw=True)
        score = 0.5 if result == "1/2-1/2" else float((result == "1-0") == us)
    else:
        info = player.judge.engine.analyse(board, chess.engine.Limit(depth=14))
        score = common.win(info["score"].pov(us))
    n = max(len(chosen), 1)
    return dict(position=number, arm=arm, opponent=opponent, score=score,
                ended=board.is_game_over(claim_draw=True), moves=len(chosen),
                S=sum(c["S"] for c in chosen) / n, regret=sum(c["regret"] for c in chosen) / n,
                forcing=sum(c["forcing"] for c in chosen) / n,
                belief=belief)


def main(count=int(os.environ.get("POSITIONS", 24))):
    common.RESULTS.mkdir(exist_ok=True)
    maia, judge = common.Maia(), common.Judge(depth=6)
    player = Player(maia, judge)
    stockfish = chess.engine.SimpleEngine.popen_uci(common.shutil.which("stockfish"))
    stockfish.configure({"UCI_LimitStrength": True, "UCI_Elo": 1320, "Threads": 1})
    done = set()
    if OUT.exists():
        done = {(r["position"], r["arm"], r["opponent"])
                for r in map(json.loads, OUT.read_text().splitlines())}
    began = time.time()
    boards = starts(count, judge)
    (common.RESULTS / f"{TAG}_starts.json").write_text(json.dumps([b.fen() for b in boards]))
    for number, start in enumerate(boards):
        for opponent in OPPONENTS:
            for arm in ARMS:
                if (number, arm, opponent) in done:
                    continue
                row = play(player, stockfish, start, number, arm, opponent)
                with OUT.open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
        print(f"position {number + 1}/{len(boards)} done, {time.time() - began:.0f}s", flush=True)
        if time.time() - began > HOURS * 3600:
            break
        time.sleep(30)
    stockfish.quit()
    judge.close()
    print("MATCH DONE", flush=True)


if __name__ == "__main__":
    main()
