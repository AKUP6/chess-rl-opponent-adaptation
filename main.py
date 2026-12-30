"""
python main.py                     play in the browser
python main.py train --games 500   train, then offer to play
python main.py book                download openings from chess.com
python main.py elo-data            download rated games for the Elo estimator
python main.py elo-train           train the Elo estimator

Dynamic gamma:
python main.py fit-elo --data games.pgn         fit average loss to Elo
python main.py train-dynamic --games 500        train the horizon-aware network
python main.py experiment --games 20            compare fixed and dynamic gamma vs Stockfish
python main.py overnight --hours 5              imitate, PPO, fit, experiment (resumable)
"""

import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent / "src" / d) for d in ("engine", "training")]

import experiment
import helpers
import implementation
import overnight


def play(port):
    print(f"Open http://127.0.0.1:{port}  (Ctrl+C to stop)")
    implementation.create_app().run(host="127.0.0.1", port=port)


def main():
    parser = argparse.ArgumentParser(description="RL chess bot")
    parser.add_argument("command", nargs="?", default="play", choices=["play", "train", "book", "elo-data", "elo-train",
                                 "fit-elo", "train-dynamic", "experiment", "overnight"])
    parser.add_argument("--games", type=int, help="training games (500), per matchup (20) or to fit (2000)")
    parser.add_argument("--data", help="rated games for fit-elo (.pgn, .pgn.zst or .jsonl)")
    parser.add_argument("--h-min", type=float, default=helpers.H_MIN)
    parser.add_argument("--h-max", type=float, default=helpers.H_MAX)
    parser.add_argument("--prior-elo", type=float, default=helpers.PRIOR_ELO)
    parser.add_argument("--k", type=float, default=helpers.PRIOR_K)
    parser.add_argument("--gamma", type=float, default=helpers.GAMMA, help="discount per half-move")
    parser.add_argument("--hours", type=float, default=5.0, help="PPO time for overnight")
    parser.add_argument("--port", type=int, default=5050)
    args = parser.parse_args()

    games = args.games or (20 if args.command == "experiment" else 500)

    if args.command == "fit-elo":
        if not args.data:
            parser.error("fit-elo needs --data <file of rated games>")
        implementation.fit_elo_regression(args.data, games=args.games or 2000)
    elif args.command == "train-dynamic":
        implementation.train_dynamic(games, h_min=args.h_min, h_max=args.h_max)
    elif args.command == "experiment":
        experiment.run(games, h_min=args.h_min, h_max=args.h_max,
                       prior_elo=args.prior_elo, k=args.k)
    elif args.command == "overnight":
        overnight.run(args.hours)
    elif args.command == "book":
        implementation.build_book()
    elif args.command == "elo-data":
        implementation.collect_elo_games()
    elif args.command == "elo-train":
        implementation.train_elo()
    elif args.command == "train":
        implementation.train(games=games, gamma=args.gamma)
        if input("Training done. Play against it now? [y/N] ").strip().lower() == "y":
            play(args.port)
    else:
        play(args.port)


if __name__ == "__main__":
    main()
