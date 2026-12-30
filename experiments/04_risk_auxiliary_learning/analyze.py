"""The pre-registered comparisons, secondary tables and figures. Run with .venv."""

import json

import chess
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import train as T

FIGURES = T.HERE / "figures"
samples = [json.loads(line) for line in open(T.DATA / "samples.jsonl")]
split = np.array([s["split"] for s in samples])
ids = {name: np.flatnonzero(split == name) for name in ("train", "val") + T.TESTS}
truth = np.array([1 - s["z"] for s in samples])
weights = json.loads((T.DATA / "weights.json").read_text())
rng = np.random.default_rng(0)


def run(arm, size, seed):
    return np.load(T.RUNS / f"{arm}_{size}_{seed}_{weights.get(arm, 0.0)}.npz")


def games_of(names):
    rows = np.concatenate([ids[n] for n in names])
    _, index = np.unique([samples[i]["game"] for i in rows], return_inverse=True)
    return rows, index


def per_game_loss(arm, size, names, condition="true"):
    """[seed, game] mean log loss."""
    rows, index = games_of(names)
    if arm == "A_plain":
        condition = "true"
    out = []
    for seed in range(T.SEEDS):
        r = run(arm, size, seed)
        p = np.concatenate([r[f"{n}_{condition}"] for n in names])
        loss = -np.log(np.clip(p[np.arange(len(rows)), truth[rows]], 1e-7, 1))
        out.append(np.bincount(index, loss) / np.bincount(index))
    return np.array(out)


def compare(first, second, size, names, condition="true", level=98.75, draws=4000):
    """Mean of loss(second) - loss(first), so positive means `first` is better."""
    d = per_game_loss(second, size, names, condition) - per_game_loss(first, size, names, condition)
    seeds, games = d.shape
    boot = np.empty(draws)
    for b in range(draws):
        boot[b] = d[rng.integers(0, seeds, seeds)].mean(0)[rng.integers(0, games, games)].mean()
    tail = (100 - level) / 2
    return dict(gain=float(d.mean()), low=float(np.percentile(boot, tail)),
                high=float(np.percentile(boot, 100 - tail)),
                seeds_in_favour=int((d.mean(1) > 0).sum()))


def calibration_error(arm, size, names):
    """Expected calibration error of the expected score (win + half draw), 15 bins."""
    rows, _ = games_of(names)
    actual = np.array([1, .5, 0])[truth[rows]]
    errors = []
    for seed in range(T.SEEDS):
        r = run(arm, size, seed)
        p = np.concatenate([r[f"{n}_true"] for n in names])
        e = p[:, 0] + .5 * p[:, 1]
        bins = np.minimum((e * 15).astype(int), 14)
        errors.append(sum(abs(e[bins == b].sum() - actual[bins == b].sum()) for b in range(15)) / len(e))
    return float(np.mean(errors))


main_sets = ["seen", "unseen"]
out = {"weights": weights, "games": {n: int(len(np.unique([samples[i]["game"] for i in ids[n]])))
                                     for n in ids}}
out["primary"] = {f"{name} @ {size}": compare(a, b, size, main_sets)
                  for name, a, b in (("C - B", "C_risk", "B_opp"), ("E - D", "E_both", "D_eval"))
                  for size in ("small", "full")}
out["log_loss"] = {size: {names: {arm: float(per_game_loss(arm, size, [names]).mean())
                                  for arm in T.ARMS} for names in T.TESTS} for size in T.FRACTIONS}
out["calibration_error"] = {size: {arm: calibration_error(arm, size, main_sets) for arm in T.ARMS}
                            for size in T.FRACTIONS}
out["secondary (95%)"] = {
    f"{name} @ {size}, {label}": compare(a, b, size, names, condition, level=95)
    for name, a, b in (("B - A", "B_opp", "A_plain"), ("C - B", "C_risk", "B_opp"),
                       ("D - B", "D_eval", "B_opp"), ("E - D", "E_both", "D_eval"))
    for size in T.FRACTIONS
    for label, names, condition in [(n, [n], "true") for n in T.TESTS] +
                                   [("opponent hidden", main_sets, "hidden"),
                                    ("opponent noisy", main_sets, "noisy")]
    if not (a == "B_opp" and b == "A_plain" and condition != "true")}
out["aux_r2"] = {size: {arm: np.mean([run(arm, size, s)["aux_r2"] for s in range(T.SEEDS)], 0).round(3).tolist()
                        for arm, (_, mask) in T.ARMS.items() if any(mask)} for size in T.FRACTIONS}
out["best_step"] = {size: {arm: [int(run(arm, size, s)["best_step"]) for s in range(T.SEEDS)]
                           for arm in T.ARMS} for size in T.FRACTIONS}


# ---------- reference baselines: logistic regression ----------
def features(rows, engine=None):
    values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    out = []
    for i in rows:
        s = samples[i]
        board = chess.Board(s["fen"])
        material = sum(v * (len(board.pieces(p, board.turn)) - len(board.pieces(p, not board.turn)))
                       for p, v in values.items())
        row = [(s["me"] - s["them"]) / 200, material / 3, material * s["ply"] / 300, 1]
        if engine is not None:
            v = engine[i]
            row += [v - .5, (v - .5) * (s["me"] + s["them"] - 3200) / 400]
        out.append(row)
    return torch.tensor(out, dtype=torch.float64)


def logistic(train_rows, test_rows, engine=None):
    x, y = features(train_rows, engine), torch.from_numpy(truth[train_rows])
    w = torch.zeros(x.shape[1], 3, dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        loss = torch.nn.functional.cross_entropy(x @ w, y) + 1e-5 * (w ** 2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    with torch.no_grad():
        return torch.nn.functional.cross_entropy(features(test_rows, engine) @ w,
                                                 torch.from_numpy(truth[test_rows])).item()


engine = {}
for path in sorted(T.DATA.glob("labels_*.npz")):
    part = np.load(path)
    engine.update(zip(part["ids"].tolist(), part["targets"][:, 3].tolist()))
labelled = np.array([i for i in ids["seen"] if i in engine])
rows, index = games_of(["seen"])
keep = np.isin(rows, labelled)
out["baselines_on_labelled_seen"] = {
    "logistic: rating gap + material": logistic(ids["train"], labelled),
    "logistic: + engine eval (not available to the networks)": logistic(ids["train"], labelled, engine),
    **{f"network {arm}": float(np.mean([
        -np.log(run(arm, "full", s)["seen_true"][keep][np.arange(keep.sum()), truth[rows][keep]]).mean()
        for s in range(T.SEEDS)])) for arm in T.ARMS}}

(T.HERE / "results.json").write_text(json.dumps(out, indent=1))

# ---------- figure ----------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
colours = {"A_plain": "#8a8984", "B_opp": "#2a78d6", "C_risk": "#eda100", "D_eval": "#1baf7a",
           "E_both": "#d6456b"}
names = {"A_plain": "A plain", "B_opp": "B opponent", "C_risk": "C risk", "D_eval": "D eval control",
         "E_both": "E eval + risk"}
sizes = [len(T.training_ids({"ids": ids, "game": np.array([s["game"] for s in samples])}, f)) // 4
         for f in T.FRACTIONS.values()]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for arm in T.ARMS:
    axes[0].plot(sizes, [per_game_loss(arm, s, main_sets).mean() for s in T.FRACTIONS], marker="o",
                 lw=2, ms=4, color=colours[arm], label=names[arm])
axes[0].set_xscale("log")
axes[0].set_xticks(sizes, [f"{n:,}" for n in sizes])
axes[0].minorticks_off()
axes[0].set_xlabel("training games")
axes[0].set_ylabel("value log loss, held-out games")
axes[0].legend(frameon=False)
for k, (key, value) in enumerate(out["primary"].items()):
    axes[1].errorbar(value["gain"], k, xerr=[[value["gain"] - value["low"]],
                                             [value["high"] - value["gain"]]],
                     fmt="o", color="#2a78d6", capsize=3)
axes[1].set_yticks(range(len(out["primary"])), list(out["primary"]))
axes[1].invert_yaxis()
axes[1].axvline(0, color="#8a8984", lw=.8)
axes[1].axvline(.003, color="#8a8984", lw=.8, ls="--")
axes[1].set_xlabel("log-loss gain from the risk targets (dashed: the bar set in advance)")
fig.tight_layout()
fig.savefig(FIGURES / "aux_task.png", dpi=170)
print(json.dumps(out, indent=1))
