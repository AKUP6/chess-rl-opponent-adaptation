"""
Train the five arms (see PREREG.md) and save their test predictions. Resumable.

    .venv/bin/python experiments/04_risk_auxiliary_learning/train.py          # tune aux weight, then all runs
"""

import json
import time
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
DATA, RUNS = HERE / "data", HERE / "data" / "runs"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
ARMS = {"A_plain": (False, [0, 0, 0, 0, 0, 0]), "B_opp": (True, [0, 0, 0, 0, 0, 0]),
        "C_risk": (True, [1, 1, 1, 0, 0, 0]), "D_eval": (True, [0, 0, 0, 1, 1, 1]),
        "E_both": (True, [1, 1, 1, 1, 1, 1])}
FRACTIONS = {"small": 1 / 16, "medium": 1 / 4, "full": 1.0}
TESTS = ("seen", "unseen", "low", "high", "opening")
SEEDS, STEPS, BATCH, EVERY, HIDE = 5, 2000, 512, 100, .15


# ---------- data ----------
def planes(fen):
    """17 binary planes seen from the side to move: pieces, castling rights, en passant."""
    board = chess.Board(fen)
    if not board.turn:
        board = board.mirror()
    out = np.zeros((17, 8, 8), np.uint8)
    for square, piece in board.piece_map().items():
        out[(piece.piece_type - 1) + (0 if piece.color else 6), square // 8, square % 8] = 1
    rights = (board.has_kingside_castling_rights(True), board.has_queenside_castling_rights(True),
              board.has_kingside_castling_rights(False), board.has_queenside_castling_rights(False))
    for i, has in enumerate(rights):
        out[12 + i] = has
    if board.ep_square is not None:
        out[16, board.ep_square // 8, board.ep_square % 8] = 1
    return out


def load():
    samples = [json.loads(line) for line in open(DATA / "samples.jsonl")]
    cache = DATA / "planes.npy"
    if not cache.exists():
        np.save(cache, np.stack([planes(s["fen"]) for s in samples]))
    d = {"x": torch.from_numpy(np.load(cache)).to(DEVICE)}
    # scalars: ply, clock, my rating, their rating, my rating known, their rating known
    d["s"] = torch.tensor([[s["ply"] / 100, np.log(s["clock"]) / 8, (s["me"] - 1600) / 200,
                            (s["them"] - 1600) / 200, 1, 1] for s in samples],
                          dtype=torch.float32, device=DEVICE)
    d["y"] = torch.tensor([1 - s["z"] for s in samples], device=DEVICE)  # 0 win, 1 draw, 2 loss
    aux = np.full((len(samples), 6), np.nan, np.float32)
    for path in sorted(DATA.glob("labels_*.npz")):
        part = np.load(path)
        aux[part["ids"]] = part["targets"]
    d["aux"] = torch.from_numpy(aux).to(DEVICE)
    split = np.array([s["split"] for s in samples])
    d["ids"] = {name: np.flatnonzero(split == name) for name in ("train", "val") + TESTS}
    d["game"] = np.array([s["game"] for s in samples])
    assert not np.isnan(aux[d["ids"]["train"]]).any(), "labelling is not finished"
    return d


def training_ids(d, fraction):
    """A fixed subset of whole games; smaller sizes are contained in larger ones."""
    ids = d["ids"]["train"]
    games = np.unique(d["game"][ids])
    np.random.default_rng(0).shuffle(games)
    keep = set(games[:int(round(len(games) * fraction))])
    return ids[np.array([g in keep for g in d["game"][ids]])]


# ---------- network ----------
class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width))

    def forward(self, x):
        return F.relu(x + self.net(x))


def head(width, channels, hidden, out):
    return nn.Sequential(nn.Conv2d(width, channels, 1), nn.ReLU(), nn.Flatten(),
                         nn.Linear(channels * 64, hidden), nn.ReLU(), nn.Linear(hidden, out))


class Net(nn.Module):
    def __init__(self, width=64, blocks=6):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(17 + 6, width, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(width), nn.ReLU())
        self.trunk = nn.Sequential(*[Block(width) for _ in range(blocks)])
        self.value = head(width, 8, 128, 3)
        self.aux = head(width, 4, 64, 6)

    def forward(self, x, s):
        h = self.trunk(self.stem(torch.cat([x.float(), s[:, :, None, None].expand(-1, -1, 8, 8)], 1)))
        return self.value(h), self.aux(h)


def hide(s, me=False, them=False):
    """Replace a rating by 'unknown' (value 0, flag 0) wherever the mask says."""
    s = s.clone()
    for mask, value, flag in ((me, 2, 4), (them, 3, 5)):
        if mask is not False:
            s[mask, value] = 0
            s[mask, flag] = 0
    return s


@torch.no_grad()
def predict(net, d, ids, ratings, condition="true"):
    net.eval()
    logits, aux = [], []
    noise = np.random.default_rng(1).normal(0, 1, len(ids)).astype(np.float32)  # sd 200 rating points
    for start in range(0, len(ids), 2048):
        k = torch.from_numpy(ids[start:start + 2048]).to(DEVICE)
        s = d["s"][k]
        if not ratings:
            s = hide(s, me=slice(None), them=slice(None))
        elif condition == "hidden":
            s = hide(s, them=slice(None))
        elif condition == "noisy":
            s = s.clone()
            s[:, 3] += torch.from_numpy(noise[start:start + 2048]).to(DEVICE)
        value, extra = net(d["x"][k], s)
        logits.append(value.cpu())
        aux.append(extra.cpu())
    return torch.cat(logits), torch.cat(aux)


def train(d, arm, size, seed, weight):
    name = f"{arm}_{size}_{seed}_{weight}"
    out = RUNS / f"{name}.npz"
    if out.exists():
        return float(np.load(out)["val"])
    ratings, mask = ARMS[arm]
    began = time.time()
    torch.manual_seed(seed)
    net = Net().to(DEVICE)
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, STEPS)
    ids = training_ids(d, FRACTIONS[size])
    pool = torch.from_numpy(ids).to(DEVICE)
    mean, std = d["aux"][pool].mean(0), d["aux"][pool].std(0) + 1e-6
    mask_t = torch.tensor(mask, dtype=torch.float32, device=DEVICE)
    rng = np.random.default_rng(seed)  # same batches and hidden ratings for every arm
    val = d["ids"]["val"]
    truth_val = d["y"][torch.from_numpy(val).to(DEVICE)].cpu()
    best, best_step, state = 1e9, 0, None
    order = np.empty(0, int)
    for step in range(1, STEPS + 1):
        if len(order) < BATCH:
            order = np.concatenate([order, rng.permutation(len(ids))])
        take, order = order[:BATCH], order[BATCH:]
        hidden = torch.from_numpy(rng.random(BATCH) < HIDE).to(DEVICE)
        k = pool[torch.from_numpy(take).to(DEVICE)]
        s = d["s"][k]
        s = hide(s, them=hidden) if ratings else hide(s, me=slice(None), them=slice(None))
        net.train()
        value, extra = net(d["x"][k], s)
        loss = F.cross_entropy(value, d["y"][k])
        if any(mask):
            error = F.huber_loss(extra, (d["aux"][k] - mean) / std, reduction="none")
            loss = loss + weight * (error * mask_t).sum(1).mean() / mask_t.sum()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
        if step % EVERY == 0:
            score = F.cross_entropy(predict(net, d, val, ratings)[0], truth_val).item()
            if score < best:
                best, best_step = score, step
                state = {k_: v.detach().clone() for k_, v in net.state_dict().items()}
    net.load_state_dict(state)
    save = dict(val=best, best_step=best_step)
    for split in TESTS:
        for condition in (("true", "hidden", "noisy") if ratings else ("true",)):
            logits, extra = predict(net, d, d["ids"][split], ratings, condition)
            save[f"{split}_{condition}"] = logits.softmax(1).numpy().astype(np.float32)
            if split == "seen" and condition == "true":
                k = torch.from_numpy(d["ids"]["seen"]).to(DEVICE)
                target = d["aux"][k].cpu()
                have = ~torch.isnan(target[:, 0])
                guess = extra[have] * std.cpu() + mean.cpu()
                target = target[have]
                save["aux_r2"] = (1 - ((guess - target) ** 2).mean(0) / target.var(0)).numpy()
    np.savez(out, **save)
    print(f"{name}: val {best:.4f} at step {best_step}, {time.time() - began:.0f}s", flush=True)
    time.sleep(4)  # cool down between runs
    return best


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    d = load()
    print({k: len(v) for k, v in d["ids"].items()}, "parameters",
          sum(p.numel() for p in Net().parameters()), flush=True)
    weights = {}
    for arm in ("C_risk", "D_eval", "E_both"):
        scores = {w: train(d, arm, "medium", 100, w) for w in (.25, 1.0)}
        weights[arm] = min(scores, key=scores.get)
    print("chosen weights", weights, flush=True)
    (DATA / "weights.json").write_text(json.dumps(weights))
    # seeds outermost: if interrupted, every arm and size has the same number of seeds
    for seed in range(SEEDS):
        for size in FRACTIONS:
            for arm in ARMS:
                train(d, arm, size, seed, weights.get(arm, 0.0))
    print("TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
