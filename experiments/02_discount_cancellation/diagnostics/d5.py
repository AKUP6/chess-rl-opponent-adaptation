"""Does the value head actually discount? Compare V(s, H) with realised gamma(H)^left * z."""
import sys, numpy as np, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / p) for p in ("src/engine", "src/training", "experiments/01_dynamic_discounting")]; sys.dont_write_bytecode = True
import chess, helpers, overnight
torch.set_num_threads(2); dev = helpers.best_device()
rng = np.random.default_rng(3)
rows, q = [], 0
for n, (w, b, line, result) in enumerate(overnight.result_games(overnight.LICHESS)):
    if (w + b) / 2 >= 1500: q += 1
    if q <= 40000: continue          # well past the pretraining games
    cut = int(rng.integers(8, len(line) - 2)); board = chess.Board()
    for m in line[:cut]: board.push(m)
    z = result if board.turn else -result
    rows.append((helpers.encode_bytes(board), z, len(line) - cut))
    if len(rows) == 3000: break
planes = torch.from_numpy(np.stack([r[0] for r in rows])); z = np.array([r[1] for r in rows], float)
left = np.array([r[2] for r in rows], float)
for name, path in (("pretrained", helpers.PRETRAINED_PATH), ("champion", helpers.CHAMPION_PATH)):
    model = helpers.load_net(path, dev); V = {}
    for H in (40, 100, 200, 400):
        out = []
        with torch.no_grad():
            for i in range(0, len(z), 500):
                x = helpers.to_input(planes[i:i+500].to(dev), torch.full((len(z[i:i+500]),), H / 400, device=dev))
                out += model(x)[1].cpu().tolist()
        V[H] = np.array(out)
    for H, v in V.items():
        target = (1 - 1 / H) ** left * z
        mse = {G: float(np.mean((V[G] - target) ** 2)) for G in V}
        print(name, f"target H={H}: mse by input H", {k: round(x, 3) for k, x in mse.items()},
              "| mean|V| %.3f vs mean|target| %.3f" % (np.abs(v).mean(), np.abs(target).mean()))
    for lo, hi in ((0, 20), (20, 60), (60, 400)):
        m = (left >= lo) & (left < hi)
        print(name, f"plies left {lo}-{hi} (n={m.sum()}): mean V*z by H", {H: round(float((V[H][m] * z[m]).mean()), 3) for H in V},
              "| ideal", {H: round(float(((1 - 1 / H) ** left[m] * np.abs(z[m])).mean()), 2) for H in V})
