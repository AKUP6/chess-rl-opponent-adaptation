"""python -m unittest discover -s tests"""

import sys
import unittest
from pathlib import Path

import chess
import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src" / d) for d in ("engine", "training")]

import helpers
import implementation


class Flat:
    """A stand-in network that calls every position even."""

    def __call__(self, x):
        return torch.zeros(len(x))


MATE_IN_ONE = {
    "white": ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8"),
    "black": ("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", "a8a1"),
}
MATE_IN_TWO = "7k/8/8/8/8/8/R7/1R4K1 w - - 0 1"
FIT = {"intercept": 2200.0, "slope": -6000.0}


class DynamicGammaTests(unittest.TestCase):
    def test_gamma_asked_once_and_constant_within_a_search(self):
        calls = []

        def horizon():
            calls.append(len(calls))
            return 40.0 + 100 * len(calls)  # would differ if asked twice

        implementation.GammaBot(Flat(), horizon).choose_move(chess.Board())
        self.assertEqual(len(calls), 1)

    def test_mate_in_one_for_both_colors(self):
        for name, (fen, mate) in MATE_IN_ONE.items():
            board = chess.Board(fen)
            for depth in (1, 2):
                q = helpers.negamax_q(Flat(), board, 0.975, depth)
                best = max(q, key=q.get)
                self.assertEqual(best.uci(), mate, name)
                self.assertAlmostEqual(q[best], 0.975)

    def test_faster_win_scores_higher(self):
        gamma = 0.975
        fast = helpers.negamax_q(Flat(), chess.Board(MATE_IN_ONE["white"][0]), gamma, 3)
        slow = helpers.negamax_q(Flat(), chess.Board(MATE_IN_TWO), gamma, 3)
        self.assertAlmostEqual(max(slow.values()), gamma ** 3)
        self.assertGreater(max(fast.values()), max(slow.values()))

    def test_training_targets(self):
        # Side to move at the end is mated (-1), so the player one ply earlier is winning.
        h = [100.0] * 4
        targets = implementation.discounted_targets(3, -1.0, h)
        for got, want in zip(targets, [0.99 ** 3, -(0.99 ** 2), 0.99, -1.0]):
            self.assertAlmostEqual(got, want)

    def test_gamma_from_elo(self):
        self.assertEqual(helpers.horizon_from_elo(500), 40)
        self.assertEqual(helpers.horizon_from_elo(1600), 220)
        self.assertEqual(helpers.horizon_from_elo(3000), 400)

    def test_elo_hat_follows_play(self):
        strong = helpers.EloTracker(Flat(), {}, FIT)
        weak = helpers.EloTracker(Flat(), {}, FIT)
        self.assertEqual(strong.elo, 1500)
        for _ in range(10):
            strong.add_loss(0.0)
            weak.add_loss(0.2)
        self.assertEqual(strong.elo, (10 * 1500 + 10 * 2200) / 20)
        self.assertEqual(weak.elo, (10 * 1500 + 10 * 1000) / 20)

    def test_tracker_charges_blunders_and_skips_uninformative_moves(self):
        board = chess.Board(MATE_IN_ONE["white"][0])
        tracker = helpers.EloTracker(Flat(), {}, FIT)
        self.assertEqual(tracker.move_loss(board, chess.Move.from_uci("a1a8")), 0.0)
        self.assertGreater(tracker.move_loss(board, chess.Move.from_uci("g1f1")), 0.4)
        book = {helpers.book_key(board): {"g1f1": 1}}
        self.assertIsNone(helpers.EloTracker(Flat(), book, FIT).move_loss(
            board, chess.Move.from_uci("g1f1")))
        forced = chess.Board("7k/8/8/8/8/8/6q1/7K w - - 0 1")
        self.assertEqual(forced.legal_moves.count(), 1)
        self.assertIsNone(tracker.move_loss(forced, next(iter(forced.legal_moves))))

    def test_warm_started_network_matches_the_fixed_one(self):
        if not helpers.CHECKPOINT_PATH.exists() or helpers.DYNAMIC_CHECKPOINT_PATH.exists():
            self.skipTest("needs a fixed checkpoint and no dynamic one")
        fixed = helpers.ValueNet()
        helpers.load_checkpoint(fixed)
        fixed.eval()
        board = chess.Board()
        for h_norm in (0.0, 1.0):
            with torch.no_grad():
                a = helpers.evaluate(fixed, [helpers.encode(board)])[0]
                b = helpers.evaluate(helpers.dynamic_net(),
                                     [helpers.encode_with_horizon(board, h_norm)])[0]
            self.assertAlmostEqual(a, b, places=5)


class PPOTests(unittest.TestCase):
    def test_horizon_grows_with_elo_and_shrinks_with_ply(self):
        self.assertLess(helpers.dynamic_horizon(900, 0), helpers.dynamic_horizon(2000, 0))
        self.assertGreater(helpers.dynamic_horizon(1600, 0), helpers.dynamic_horizon(1600, 100))
        self.assertGreaterEqual(helpers.dynamic_horizon(0, 500), helpers.H_FLOOR)

    def test_search_finds_mate_for_both_colors(self):
        torch.manual_seed(0)
        model = helpers.PolicyValueNet().eval()
        for name, (fen, mate) in MATE_IN_ONE.items():
            move, q = helpers.policy_search(model, chess.Board(fen), 40.0)
            self.assertEqual(move.uci(), mate, name)
            self.assertAlmostEqual(q[move], helpers.gamma_from_horizon(40.0))

    def test_advantage_signs(self):
        # Two plies: the second mover mates, so the first mover's advantage is negative.
        zero = np.zeros((2, 1), dtype=np.float32)
        rewards = np.array([[0.0], [0.99]], dtype=np.float32)
        dones = np.array([[0.0], [1.0]], dtype=np.float32)
        gammas = np.full((2, 1), 0.99, dtype=np.float32)
        adv = helpers.gae(rewards, zero, dones, gammas, np.zeros(1, dtype=np.float32), lam=1.0)
        self.assertAlmostEqual(float(adv[1, 0]), 0.99, places=5)
        self.assertAlmostEqual(float(adv[0, 0]), -(0.99 ** 2), places=5)

    def test_moves_are_seen_from_the_mover(self):
        white = helpers.move_index(chess.Move.from_uci("e2e4"), chess.WHITE)
        black = helpers.move_index(chess.Move.from_uci("e7e5"), chess.BLACK)
        self.assertEqual(white, black)


if __name__ == "__main__":
    unittest.main()
