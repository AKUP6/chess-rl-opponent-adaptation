"""
Gamma lens: does patience change the move?

Searches the same positions with a short and a long horizon and counts how often the chosen
move differs. Because the horizon reaches the bot two ways (the network's H input, and gamma
in the search backup), each route is also switched on by itself. Writes a page showing
positions where the hasty and the patient bot disagree.

    python lens.py                 # results in results/gamma_lens/index.html
"""

import argparse
import html
import json
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import chess
import chess.pgn
import chess.svg

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src" / d) for d in ("engine", "training")]

import helpers
import implementation

OUT = helpers.ROOT / "outputs" / "gamma_lens"
LICHESS = helpers.ROOT / "data" / "lichess_db_standard_rated_2013-01.pgn"
HASTY, PATIENT = 40.0, 400.0
CURVE = [10.0, 40.0, 100.0, 220.0, 400.0]


def sample_positions(count, seed=1):
    """One middlegame position each from `count` human games."""
    rng = random.Random(seed)
    positions = []
    with LICHESS.open(encoding="utf-8") as handle:
        while len(positions) < count and (game := chess.pgn.read_game(handle)) is not None:
            if implementation.is_bullet(game.headers) or rng.random() > 0.15:
                continue
            moves = list(game.mainline_moves())
            if len(moves) < 30:
                continue
            board = game.board()
            for move in moves[:rng.randrange(16, min(len(moves), 80))]:
                board.push(move)
            if helpers.terminal_value(board) is None and board.legal_moves.count() > 1:
                positions.append(board.copy(stack=False))
    return positions


@contextmanager
def pinned(name, value):
    """Temporarily makes one of the two horizon routes ignore the horizon."""
    original = getattr(helpers, name)
    setattr(helpers, name, lambda horizon: value)
    try:
        yield
    finally:
        setattr(helpers, name, original)


def choose(model, board, horizon, device):
    return helpers.policy_search(model, board, horizon, device=device)


def analyse(model, positions, device):
    middle = 100.0
    fixed_input = helpers.horizon_input(middle)
    fixed_gamma = helpers.gamma_from_horizon(middle)
    rows = []
    for number, board in enumerate(positions, 1):
        curve = {h: choose(model, board, h, device) for h in CURVE}
        row = {"fen": board.fen(),
               "moves": {int(h): move.uci() for h, (move, _) in curve.items()}}
        with pinned("gamma_from_horizon", fixed_gamma):
            row["input_only"] = (choose(model, board, HASTY, device)[0]
                                 != choose(model, board, PATIENT, device)[0])
        with pinned("horizon_input", fixed_input):
            row["discount_only"] = (choose(model, board, HASTY, device)[0]
                                    != choose(model, board, PATIENT, device)[0])
        hasty, patient = curve[HASTY][0], curve[PATIENT][0]
        row["differs"] = hasty != patient
        row["hasty_captures"] = board.is_capture(hasty)
        row["patient_captures"] = board.is_capture(patient)
        row["best_q"] = max(curve[middle][1].values())
        rows.append(row)
        if number % 25 == 0:
            print(f"  {number}/{len(positions)} positions", flush=True)
            helpers.cool_down(20)
    return rows


def share(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def summarise(rows):
    changed = [r for r in rows if r["differs"]]
    return {
        "positions": len(rows),
        "move_changes": share(rows, "differs"),
        "from_h_input_alone": share(rows, "input_only"),
        "from_discount_alone": share(rows, "discount_only"),
        "change_by_horizon_vs_40": {
            h: sum(r["moves"][h] != r["moves"][40] for r in rows) / len(rows)
            for h in (int(x) for x in CURVE)},
        "captures_when_they_differ": {
            "hasty": share(changed, "hasty_captures") if changed else None,
            "patient": share(changed, "patient_captures") if changed else None},
        "changes_when_winning_or_losing": share_where(rows, lambda r: abs(r["best_q"]) > 0.5),
        "changes_when_balanced": share_where(rows, lambda r: abs(r["best_q"]) <= 0.5),
    }


def share_where(rows, keep):
    chosen = [r for r in rows if keep(r)]
    return share(chosen, "differs") if chosen else None


def card(row):
    board = chess.Board(row["fen"])
    hasty = chess.Move.from_uci(row["moves"][int(HASTY)])
    patient = chess.Move.from_uci(row["moves"][int(PATIENT)])
    picture = chess.svg.board(
        board, orientation=board.turn, size=320,
        arrows=[chess.pgn.Arrow(hasty.from_square, hasty.to_square, color="#e8862e"),
                chess.pgn.Arrow(patient.from_square, patient.to_square, color="#2f7de0")])
    side = "White" if board.turn else "Black"
    return (f"<figure>{picture}<figcaption>{side} to move. "
            f"<b class=h>Hasty: {html.escape(board.san(hasty))}</b> · "
            f"<b class=p>Patient: {html.escape(board.san(patient))}</b></figcaption></figure>")


def page(rows, summary):
    percent = lambda x: "n/a" if x is None else f"{x:.0%}"
    changed = [r for r in rows if r["differs"]][:12]
    captures = summary["captures_when_they_differ"]
    stats = [
        ("Move changes, hasty vs patient", summary["move_changes"]),
        ("From the network's H input alone", summary["from_h_input_alone"]),
        ("From gamma in the search alone", summary["from_discount_alone"]),
        ("Changes in lopsided positions", summary["changes_when_winning_or_losing"]),
        ("Changes in balanced positions", summary["changes_when_balanced"]),
        ("Hasty move is a capture (when they differ)", captures["hasty"]),
        ("Patient move is a capture (when they differ)", captures["patient"]),
    ]
    body = "".join(f"<tr><td>{name}</td><td>{percent(value)}</td></tr>" for name, value in stats)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Gamma lens</title><style>
body {{ font: 15px system-ui, sans-serif; margin: 24px auto; max-width: 1040px; padding: 0 16px; }}
td {{ padding: 4px 16px 4px 0; border-bottom: 1px solid #ddd; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; }}
figure {{ margin: 0; }} svg {{ width: 100%; height: auto; }}
.h {{ color: #b45f10; }} .p {{ color: #1d5fb8; }}
</style></head><body>
<h1>Gamma lens: does patience change the move?</h1>
<p>{summary["positions"]} middlegame positions from human games, searched with a short horizon
(H = {int(HASTY)}, orange) and a long one (H = {int(PATIENT)}, blue). A difference in move
does not show that either move is better.</p>
<table>{body}</table>
<h2>Where they disagree</h2>
<div class="grid">{"".join(card(r) for r in changed) or "<p>They never disagreed.</p>"}</div>
</body></html>
"""


def run(count=300):
    if not helpers.CHAMPION_PATH.exists():
        raise SystemExit("No trained champion yet.")
    OUT.mkdir(parents=True, exist_ok=True)
    device = helpers.best_device()
    model = helpers.load_net(helpers.CHAMPION_PATH, device)
    rows = analyse(model, sample_positions(count), device)
    summary = summarise(rows)
    (OUT / "positions.json").write_text(json.dumps(rows))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "index.html").write_text(page(rows, summary))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="does the horizon change the move?")
    parser.add_argument("--positions", type=int, default=300)
    run(parser.parse_args().positions)
