"""Boards where alpha = +1 and alpha = -1 pick different sound moves. Run with .venv."""

import json
from pathlib import Path

import chess
import chess.pgn
import chess.svg

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "results" / "positions.json").read_text())
S = lambda m: m["b_opp"] + m["b_us"]


def choose(rows, alpha):
    top = max(r["by_opp"]["1500"]["v_star"] for r in rows)
    pool = [r for r in rows if r["by_opp"]["1500"]["v_star"] >= top - 0.05]
    return max(pool, key=lambda r: r["by_opp"]["1500"]["v_star"] + alpha * S(r["by_opp"]["1500"]))


cases, stats = [], {"averse": [0, 0], "seeking": [0, 0]}
for position in data:
    board = chess.Board(position["fen"])
    low, high = choose(position["rows"], -1), choose(position["rows"], 1)
    if low is high:
        continue
    for name, row in (("averse", low), ("seeking", high)):
        move = chess.Move.from_uci(row["move"])
        stats[name][0] += board.is_capture(move)
        stats[name][1] += board.gives_check(move)
    cases.append((S(high["by_opp"]["1500"]) - S(low["by_opp"]["1500"]), board, low, high))
cases.sort(key=lambda c: -c[0])
summary = {"positions_that_differ": len(cases),
           "captures_share": {k: v[0] / len(cases) for k, v in stats.items()},
           "checks_share": {k: v[1] / len(cases) for k, v in stats.items()}}
(HERE / "results" / "alpha_choices.json").write_text(json.dumps(summary, indent=1))


def card(case):
    _, board, low, high = case
    moves = [chess.Move.from_uci(r["move"]) for r in (low, high)]
    picture = chess.svg.board(board, orientation=board.turn, size=330, arrows=[
        chess.pgn.Arrow(m.from_square, m.to_square, color=c)
        for m, c in zip(moves, ("#2a78d6", "#eda100"))])
    lines = "".join(
        f"<div><b style='color:{c}'>{name} {board.san(m)}</b>: value {r['by_opp']['1500']['v_star']:.2f}, "
        f"their error {r['by_opp']['1500']['b_opp']:.2f}, ours {r['by_opp']['1500']['b_us']:.2f}</div>"
        for name, m, r, c in zip(("careful", "bold"), moves, (low, high), ("#2a78d6", "#b07800")))
    return f"<figure>{picture}<figcaption>{'White' if board.turn else 'Black'} to move{lines}</figcaption></figure>"


# The six largest contrasts, and six typical ones from the middle, so the page is not only the best.
middle = len(cases) // 2
html = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>What alpha picks</title>
<style>body{{font:14px system-ui;max-width:1060px;margin:24px auto;padding:0 16px}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:20px}}
figure{{margin:0}}svg{{width:100%;height:auto}}</style>
<h1>What a fixed alpha picks</h1>
<p>Only objectively sound moves (within 0.05 of the best). Blue: alpha = -1. Gold: alpha = +1.
{len(cases)} of {len(data)} positions differ.</p>
<h2>Largest contrasts</h2><div class="g">{"".join(map(card, cases[:6]))}</div>
<h2>Typical cases</h2><div class="g">{"".join(map(card, cases[middle - 3:middle + 3]))}</div></html>"""
(HERE / "figures" / "alpha_boards.html").write_text(html)
print(json.dumps(summary, indent=1))
