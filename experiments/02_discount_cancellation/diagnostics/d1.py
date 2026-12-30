"""Read-only diagnostics on the champion: does gamma cancel, and what does the H input do?"""
import json, sys, time
import numpy as np, torch, chess, chess.engine
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / p) for p in ("src/engine", "src/training", "experiments/01_dynamic_discounting")]
sys.dont_write_bytecode = True
import helpers, lens, rating
torch.set_num_threads(2)
dev = helpers.best_device()
champ = helpers.load_net(helpers.CHAMPION_PATH, dev)
pre = helpers.load_net(helpers.PRETRAINED_PATH, dev)
out = {}
w = helpers.PRIOR_WEIGHT
positions = lens.sample_positions(900, seed=7)

def search(model, b, h_in, h_gamma):
    """policy_search with the network input horizon and the backup gamma set separately."""
    a, g = helpers.horizon_input, helpers.gamma_from_horizon
    helpers.horizon_input = lambda _: min(h_in / helpers.H_MAX, 1.0)
    helpers.gamma_from_horizon = lambda _: g(h_gamma) if h_gamma != "one" else 1.0
    try:
        captured = {}
        move, q = helpers.policy_search(model, b, 100.0, device=dev)
    finally:
        helpers.horizon_input, helpers.gamma_from_horizon = a, g
    return move, q

def priors(model, b, h_in):
    with torch.no_grad():
        x = helpers.to_input(torch.from_numpy(helpers.encode_bytes(b))[None].to(dev),
                             torch.tensor([h_in / helpers.H_MAX], dtype=torch.float32, device=dev))
        logits, v = model(x)
    moves = helpers.policy_moves(b)
    sc = logits[0].cpu()[[helpers.move_index(m, b.turn) for m in moves]]
    return moves, torch.log_softmax(sc, 0), float(v)

# 1. Cancellation: predict the H=40 and H=400 discounts from one undiscounted search.
match = total = 0; flips = {}
extreme = [0.999999, 0.9975, 0.975, 0.9, 0.7, 0.5]
gaps = []
for i, b in enumerate(positions[:300]):
    _, q1 = search(champ, b, 100.0, "one")
    moves, lp, _ = priors(champ, b, 100.0)
    lp = {m: float(lp[moves.index(m)]) for m in q1}
    for h in (40.0, 400.0):
        g = 1 - 1 / h
        # forced outcomes (|q| == 0 or 1) keep their own power of gamma; the rest scale by g**3
        pred = max(q1, key=lambda m: g ** 3 * q1[m] + w * lp[m])
        real, _ = search(champ, b, 100.0, h)
        match += pred == real; total += 1
    base = max(q1, key=lambda m: q1[m] + w * lp[m])
    for g in extreme:
        flips[g] = flips.get(g, 0) + (max(q1, key=lambda m: g ** 3 * q1[m] + w * lp[m]) != base)
    s = sorted((q1[m] + w * lp[m] for m in q1), reverse=True)
    if len(s) > 1: gaps.append(s[0] - s[1])
    if i % 50 == 49: time.sleep(8)
out["cancellation"] = {"predicted_equals_actual": match, "searches": total,
    "effective_prior_weight_H40": w / (1 - 1/40) ** 3, "effective_prior_weight_H400": w / (1 - 1/400) ** 3,
    "moves_changed_vs_gamma1_by_gamma": {str(k): v / 300 for k, v in flips.items()},
    "top2_score_gap_quantiles_10_25_50": [float(np.quantile(gaps, q)) for q in (.1, .25, .5)]}
print("1", out["cancellation"], flush=True)

# 2. What the H input changes, before and after PPO.
for name, model in (("pretrained", pre), ("champion", champ)):
    top = 0; kl = []; v = {h: [] for h in (40, 100, 200, 400)}; search_diff = 0; tiny = 0
    for i, b in enumerate(positions[:300]):
        m40, p40, _ = priors(model, b, 40); m400, p400, _ = priors(model, b, 400)
        top += int(p40.argmax()) != int(p400.argmax())
        kl.append(float((p400.exp() * (p400 - p40)).sum()))
        for h in v: v[h].append(priors(model, b, h)[2])
        a = search(model, b, 40, 100)[0]; c = search(model, b, 400, 100)[0]
        search_diff += a != c
        tiny += search(model, b, 100, 100)[0] != search(model, b, 104, 100)[0]
        if i % 50 == 49: time.sleep(8)
    out[name] = {"policy_top1_changes_40_vs_400": top / 300, "mean_policy_KL": float(np.mean(kl)),
        "mean_abs_value_by_H": {h: float(np.mean(np.abs(x))) for h, x in v.items()},
        "search_move_changes_40_vs_400": search_diff / 300,
        "search_move_changes_100_vs_104": tiny / 300}
    print("2", name, out[name], flush=True)

json.dump(out, open(__file__.replace("d1.py", "d1.json"), "w"), indent=1)

# 3. When H changes the move, is either choice better? Stockfish depth 12, one thread.
diff = []
for i, b in enumerate(positions):
    a = search(champ, b, 40, 40)[0]; c = search(champ, b, 400, 400)[0]
    if a != c: diff.append((b, a, c))
    if i % 100 == 99: print("searched", i + 1, "differ", len(diff), flush=True); time.sleep(15)
sf = chess.engine.SimpleEngine.popen_uci(rating.STOCKFISH); sf.configure({"Threads": 1, "Hash": 64})
def after(b, m):
    n = b.copy(); n.push(m)
    if n.is_checkmate(): return 1.0
    if n.is_game_over(): return 0.5
    cp = sf.analyse(n, chess.engine.Limit(depth=12))["score"].pov(b.turn).score(mate_score=10000)
    return 1 / (1 + 10 ** (-max(min(cp, 4000), -4000) / 400))
rows = []
for i, (b, a, c) in enumerate(diff):
    rows.append((after(b, a), after(b, c), b.gives_check(a) or b.is_capture(a), b.gives_check(c) or b.is_capture(c)))
    if i % 25 == 24: time.sleep(15)
sf.quit()
r = np.array(rows, float); d = r[:, 1] - r[:, 0]
rng = np.random.default_rng(0)
boot = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
out["quality"] = {"positions": len(positions), "disagreements": len(diff),
    "win_chance_after_H40_move": float(r[:, 0].mean()), "win_chance_after_H400_move": float(r[:, 1].mean()),
    "H400_minus_H40": [float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
    "forcing_share_H40": float(r[:, 2].mean()), "forcing_share_H400": float(r[:, 3].mean())}
print("3", out["quality"], flush=True)
json.dump(out, open(__file__.replace("d1.py", "d1.json"), "w"), indent=1)
