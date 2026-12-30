"""Fast checks that the repository is wired together. No training, data or engines needed."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import chess
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / d) for d in ("engine", "training")]
sys.path.insert(0, str(ROOT / "experiments" / "05_strategic_probing"))

import game  # noqa: E402
import helpers  # noqa: E402
import implementation  # noqa: E402


class SmokeTests(unittest.TestCase):
    def test_web_app_serves_page_and_plays_a_move(self):
        client = implementation.create_app().test_client()
        with client.get("/") as page:
            self.assertEqual(page.status_code, 200)
        with client.get("/app.js") as page:
            self.assertEqual(page.status_code, 200)
        with client.get("/style.css") as page:
            self.assertEqual(page.status_code, 200)
        state = client.get("/api/state").get_json()
        state = client.post("/api/move", json={"move": "e2e4", "id": state["id"]}).get_json()
        state = client.post("/api/engine-move", json={"id": state["id"]}).get_json()
        self.assertEqual(len(state["history"]), 2)

    def test_discount_cancels_in_uniform_depth_search(self):
        """With a flat policy, gamma must not change the move chosen by the real search."""

        class Fixed:  # arbitrary but repeatable values, identical preference for every move
            def __call__(self, x):
                weights = torch.linspace(-1, 1, x[0].numel()).sin()
                values = torch.tanh(x.flatten(1) @ weights)
                return torch.zeros(len(x), 4096), values

        board = chess.Board()
        board.push_uci("e2e4")
        chosen = []
        for gamma in (1.0, 0.99, 0.9):
            with mock.patch.object(helpers, "gamma_from_horizon", return_value=gamma):
                chosen.append(helpers.policy_search(Fixed(), board, 100.0)[0])
        self.assertEqual(len(set(chosen)), 1)

    def test_engine_returns_a_legal_move(self):
        board = chess.Board()
        move, _ = implementation.Engine().choose_move(board)
        self.assertIn(move, board.legal_moves)

    def test_repository_root(self):
        self.assertEqual(helpers.ROOT, ROOT)

    def test_probing_solver_matches_reported_values(self):
        value, _ = game.solve(game.Game())
        start = game.Game().n  # belief index for an even prior
        self.assertAlmostEqual(float(value[-1][start]), 7.21, places=2)


if __name__ == "__main__":
    unittest.main()
