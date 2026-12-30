"""Building blocks: settings, board encoding, network, search, book, TD targets, files."""

import json
import math
import os
import random
import time
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]  # repository root
CHECKPOINT_PATH = ROOT / "checkpoints" / "value_net.pt"
BOOK_PATH = ROOT / "data" / "opening_book.json"
GAMES_DIR = ROOT / "games"
ELO_LOG_PATH = ROOT / "data" / "elo_log.json"
ELO_LOG_SIZE = 100  # most recent rated games kept
ELO_GAMES_PATH = ROOT / "data" / "elo_games.jsonl"  # rated human games
ELO_MODEL_PATH = ROOT / "checkpoints" / "elo_net.pt"
ELO_EVERY = 5  # rate the bot after this many training games
ELO_MAX_PLIES = 80  # the Elo network watches at most this much of a game
ELO_MIN_PLIES = 10
ELO_PLANES = 17  # everything but the fifty-move counter, all 0/1
ELO_MEAN, ELO_SCALE = 1400.0, 500.0

# Dynamic gamma: the opponent's estimated Elo sets the horizon H (in plies), gamma = 1 - 1/H.
DYNAMIC_CHECKPOINT_PATH = ROOT / "checkpoints" / "value_net_h.pt"
ELO_REGRESSION_PATH = ROOT / "data" / "elo_regression.json"
H_MIN, H_MAX = 40.0, 400.0
ELO_LOW, ELO_HIGH = 800.0, 2400.0
PRIOR_ELO = 1500.0
PRIOR_K = 10.0  # the prior counts as this many observed moves
REFERENCE_GAMMA = 0.99  # the Elo tracker always judges with this, never the dynamic one

# PPO actor-critic. The horizon shrinks as the game goes on:
#   H(elo, ply) = H_elo(elo) * (1 - PLY_DECAY * min(ply / PLY_SCALE, 1)),  never below H_FLOOR
PPO_DIR = ROOT / "checkpoints"
PRETRAINED_PATH = PPO_DIR / "pretrained.pt"  # imitation of human games, before any RL
PPO_PATH = PPO_DIR / "ppo.pt"                # latest PPO weights
CHAMPION_PATH = PPO_DIR / "champion.pt"      # whichever of the two measured stronger
PLY_DECAY, PLY_SCALE, H_FLOOR = 0.5, 120.0, 10.0
SEARCH_WIDTHS = (14, 8, 5)  # policy moves kept at each ply, plus all captures
PRIOR_WEIGHT = 0.05         # how much the policy breaks ties between similar Q values

# Reinforcement learning settings.
# GAMMA is applied once per half-move. Chess games often run 80-150 half-moves and the
# only true reward is at the end: 0.99 keeps 45% of it 80 half-moves back, 0.95 keeps 2%.
# 0.99 still prefers faster wins. This is a starting value, not a measured optimum.
GAMMA = 0.99
LAMBDA = 0.7  # TD(lambda): mix of bootstrapped value (0) and final outcome (1)
LEARNING_RATE = 3e-4
EPSILON_START = 0.25
EPSILON_END = 0.05
BATCH_SIZE = 128
BUFFER_SIZE = 50_000
MAX_PLIES = 160  # training games longer than this are scored on material

BOOK_MAX_PLIES = 16  # how deep the opening book goes
MATE_SCORE = 10.0  # outside the network's [-1, 1] range, so real mates always win
NUM_PLANES = 18
PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}

# Used only until a chess.com book has been downloaded.
FALLBACK_LINES = [
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7",
    "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6",
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6",
    "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7",
    "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5",
    "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O",
    "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4",
    "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O",
    "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O",
    "c4 e5 Nc3 Nf6 Nf3 Nc6",
    "Nf3 d5 g3 Nf6 Bg2 e6 O-O Be7",
]


# ---------- network ----------

class ValueNet(nn.Module):
    """Scores a position in [-1, 1] from the point of view of the side to move."""

    def __init__(self, channels=64, planes=NUM_PLANES):
        super().__init__()
        layers = [nn.Conv2d(planes, channels, 3, padding=1), nn.ReLU()]
        for _ in range(3):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Conv2d(channels, 8, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(8 * 64, 128), nn.ReLU(),
            nn.Linear(128, 1), nn.Tanh(),
        )

    def forward(self, x):
        return self.head(self.body(x)).squeeze(-1)


def encode(board):
    """Board -> (18, 8, 8) array, always seen from the side to move."""
    b = board if board.turn == chess.WHITE else board.mirror()
    planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    masks = [
        b.pieces_mask(piece, color)
        for color in (chess.WHITE, chess.BLACK)
        for piece in chess.PIECE_TYPES
    ]
    bits = np.unpackbits(np.array(masks, dtype="<u8").view(np.uint8), bitorder="little")
    planes[:12] = bits.reshape(12, 8, 8)
    rights = (
        b.has_kingside_castling_rights(chess.WHITE),
        b.has_queenside_castling_rights(chess.WHITE),
        b.has_kingside_castling_rights(chess.BLACK),
        b.has_queenside_castling_rights(chess.BLACK),
    )
    for i, has_right in enumerate(rights):
        if has_right:
            planes[12 + i] = 1.0
    if b.ep_square is not None:
        planes[16][divmod(b.ep_square, 8)] = 1.0
    planes[17] = b.halfmove_clock / 100.0
    return planes


@torch.no_grad()
def evaluate(model, encoded):
    """Values for a list of encoded positions."""
    if not encoded:
        return []
    return model(torch.from_numpy(np.stack(encoded))).tolist()


class EloNet(nn.Module):
    """Watches a game position by position and guesses both players' ratings."""

    def __init__(self):
        super().__init__()
        self.position = nn.Sequential(
            nn.Conv2d(ELO_PLANES, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 2 * 2, 64), nn.ReLU(),
        )
        self.game = nn.GRU(64, 96, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(96, 2))

    def forward(self, positions, lengths):
        """positions: (games, plies, 17, 8, 8), zero padded. Returns (games, 2)."""
        games, plies = positions.shape[:2]
        x = self.position(positions.flatten(0, 1)).view(games, plies, -1)
        x, _ = self.game(x)
        mask = (torch.arange(plies, device=x.device)[None] < lengths[:, None]).unsqueeze(-1)
        return self.head((x * mask).sum(1) / lengths[:, None])  # average over real plies


def encode_game(moves):
    """Positions after each move, as a (plies, 17, 8, 8) array of 0/1 bytes."""
    board, positions = chess.Board(), []
    for move in moves[:ELO_MAX_PLIES]:
        board.push(move)
        # Always from White's side, so the two outputs keep their meaning.
        view = board.copy(stack=False)
        view.turn = chess.WHITE
        view.ep_square = None
        planes = encode(view)[:ELO_PLANES]
        planes[16] = float(board.turn)  # whose move it is
        positions.append(planes.astype(np.uint8))
    return np.stack(positions)


# ---------- game rules and search ----------

def terminal_value(board):
    """-1 if the side to move is checkmated, 0 for a draw, None if the game goes on."""
    if board.is_checkmate():
        return -1.0
    if (board.is_stalemate() or board.is_insufficient_material()
            or board.is_fifty_moves() or board.is_repetition(3)):
        return 0.0
    return None


def material_score(board):
    """Material balance for the side to move, squashed into (-1, 1)."""
    diff = sum(
        value * (len(board.pieces(p, board.turn)) - len(board.pieces(p, not board.turn)))
        for p, value in PIECE_VALUES.items()
    )
    return math.tanh(diff / 5.0)


def search(model, board, depth=2):
    """Best move by 1- or 2-ply minimax over the value network."""
    board = board.copy()
    moves = list(board.legal_moves)
    random.shuffle(moves)  # break ties randomly

    # Every outcome is a (leaf index, fixed score) pair scored for the side moving now.
    leaves = []  # encoded positions waiting for the network
    plans = []   # per move: the outcomes the opponent can choose between
    for move in moves:
        board.push(move)
        end = terminal_value(board)
        if end is not None:
            plans.append([(None, -end * MATE_SCORE)])
        elif depth == 1:
            plans.append([(len(leaves), None)])
            leaves.append(encode(board))
        else:
            replies = []
            for reply in list(board.legal_moves):
                board.push(reply)
                reply_end = terminal_value(board)
                if reply_end is not None:
                    replies.append((None, reply_end * MATE_SCORE))
                else:
                    replies.append((len(leaves), None))
                    leaves.append(encode(board))
                board.pop()
            plans.append(replies)
        board.pop()

    values = evaluate(model, leaves)
    # At depth 1 a leaf is the opponent's turn, so its value flips sign.
    sign = -1.0 if depth == 1 else 1.0
    scores = [
        min(fixed if i is None else sign * values[i] for i, fixed in plan)
        for plan in plans
    ]
    return moves[int(np.argmax(scores))]


# ---------- dynamic gamma ----------

def horizon_from_elo(elo, h_min=H_MIN, h_max=H_MAX, elo_low=ELO_LOW, elo_high=ELO_HIGH):
    x = min(max((elo - elo_low) / (elo_high - elo_low), 0.0), 1.0)
    return h_min + (h_max - h_min) * x


def gamma_from_horizon(horizon):
    return 1.0 - 1.0 / horizon


def normalize_horizon(horizon, h_min=H_MIN, h_max=H_MAX):
    return (horizon - h_min) / (h_max - h_min) if h_max > h_min else 0.0


def encode_with_horizon(board, h_norm):
    """The usual planes plus one filled with the normalized horizon."""
    extra = np.full((1, 8, 8), h_norm, dtype=np.float32)
    return np.concatenate([encode(board), extra])


def dynamic_net(warm_start=CHECKPOINT_PATH):
    """
    The horizon-aware network. Loads its own checkpoint if there is one, otherwise copies
    the fixed-gamma weights with a zero weight on H, so it starts out playing the same.
    """
    model = ValueNet(planes=NUM_PLANES + 1)
    if DYNAMIC_CHECKPOINT_PATH.exists():
        model.load_state_dict(torch.load(DYNAMIC_CHECKPOINT_PATH, weights_only=True)["model"])
    elif warm_start.exists():
        state = torch.load(warm_start, weights_only=True)["model"]
        first = state["body.0.weight"]
        state["body.0.weight"] = torch.cat([first, torch.zeros_like(first[:, :1])], dim=1)
        model.load_state_dict(state)
    return model.eval()


def negamax_q(model, board, gamma, depth=2, encoder=encode):
    """
    {move: Q} with Q(s, a) = -gamma * V(s'). gamma is a plain argument, so it cannot change
    during a search. V is -1 or 0 at the end of the game, the network at the depth limit,
    and the best Q in between.
    """
    board = board.copy()
    leaves = []

    def expand():
        """A node is a fixed value, a leaf index, or a list of (move, child)."""
        children = []
        for move in list(board.legal_moves):
            board.push(move)
            end = terminal_value(board)
            if end is not None:
                child = float(end)
            elif len(board.move_stack) - root_ply >= depth:
                child = len(leaves)
                leaves.append(encoder(board))
            else:
                child = expand()
            board.pop()
            children.append((move, child))
        return children

    root_ply = len(board.move_stack)
    tree = expand()
    values = evaluate(model, leaves)

    def value(node):
        if isinstance(node, float):
            return node
        if isinstance(node, int):
            return values[node]
        return max(-gamma * value(child) for _, child in node)

    return {move: -gamma * value(child) for move, child in tree}


def best_move(q):
    top = max(q.values())
    return random.choice([move for move, value in q.items() if value == top])


def win_prob(q_value):
    return (q_value + 1.0) / 2.0


def in_book(book, board, move):
    return move.uci() in book.get(book_key(board), {})


class EloTracker:
    """Live estimate of the opponent's Elo from how much winning chance their moves lose."""

    def __init__(self, judge, book, regression, prior_elo=PRIOR_ELO, k=PRIOR_K, depth=2,
                 encoder=encode):
        self.judge, self.book, self.regression = judge, book, regression
        self.encoder = encoder
        self.prior_elo, self.k, self.depth = prior_elo, k, depth
        self.total_loss, self.moves = 0.0, 0

    def move_loss(self, board, move):
        """Loss for the mover, or None if the move says nothing about their strength."""
        if board.legal_moves.count() < 2 or in_book(self.book, board, move):
            return None
        q = negamax_q(self.judge, board, REFERENCE_GAMMA, self.depth, self.encoder)
        return max(0.0, win_prob(max(q.values())) - win_prob(q[move]))

    def observe(self, board, move):
        """Call with the position before the opponent's move."""
        loss = self.move_loss(board, move)
        if loss is not None:
            self.add_loss(loss)

    def add_loss(self, loss):
        self.total_loss += loss
        self.moves += 1

    @property
    def elo(self):
        if not self.moves:
            return self.prior_elo
        fit = self.regression
        from_loss = fit["intercept"] + fit["slope"] * self.total_loss / self.moves
        from_loss = min(max(from_loss, 100.0), 3200.0)
        return (self.k * self.prior_elo + self.moves * from_loss) / (self.k + self.moves)


# ---------- PPO actor-critic ----------

def dynamic_horizon(elo, ply, h_min=H_MIN, h_max=H_MAX, decay=PLY_DECAY):
    """Stronger opponent: look further ahead. Later in the game: less far."""
    horizon = horizon_from_elo(elo, h_min, h_max)
    return max(H_FLOOR, horizon * (1.0 - decay * min(ply / PLY_SCALE, 1.0)))


def horizon_input(horizon):
    return min(horizon / H_MAX, 1.0)


def encode_bytes(board):
    """Like encode(), but compact: 0/1 bytes, with the fifty-move counter in plane 17."""
    planes = encode(board)
    planes[17] = min(board.halfmove_clock, 100)
    return planes.astype(np.uint8)


def to_input(planes, h_inputs):
    """(n, 18, 8, 8) bytes and (n,) horizon inputs -> the network's (n, 19, 8, 8)."""
    x = planes.float()
    x[:, 17] /= 100.0
    h = h_inputs.view(-1, 1, 1, 1).expand(-1, 1, 8, 8)
    return torch.cat([x, h], dim=1)


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.GroupNorm(8, channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.GroupNorm(8, channels))

    def forward(self, x):
        return torch.relu(x + self.body(x))


class PolicyValueNet(nn.Module):
    """Actor (which move, as from-square x to-square) and critic (value for side to move)."""

    def __init__(self, channels=80, blocks=6, size=48):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_PLANES + 1, channels, 3, padding=1), nn.GroupNorm(8, channels), nn.ReLU())
        self.body = nn.Sequential(*[Residual(channels) for _ in range(blocks)])
        self.from_head = nn.Conv2d(channels, size, 1)
        self.to_head = nn.Conv2d(channels, size, 1)
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 8, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(8 * 64, 128), nn.ReLU(), nn.Linear(128, 1), nn.Tanh())

    def forward(self, x):
        x = self.body(self.stem(x))
        source = self.from_head(x).flatten(2)
        target = self.to_head(x).flatten(2)
        logits = torch.einsum("bcf,bct->bft", source, target).flatten(1) / source.shape[1] ** 0.5
        return logits, self.value_head(x).squeeze(-1)


def move_index(move, turn):
    flip = 0 if turn == chess.WHITE else 56  # the board is always seen by the mover
    return (move.from_square ^ flip) * 64 + (move.to_square ^ flip)


def policy_moves(board):
    """Legal moves the policy can express: promotions are always to a queen."""
    return [m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)]


def best_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def save_net(model, path, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, **extra}, tmp)
    tmp.replace(path)


def load_net(path, device="cpu"):
    data = torch.load(path, weights_only=True, map_location="cpu")
    model = PolicyValueNet()
    model.load_state_dict(data["model"])
    return model.to(device).eval()


class Critic:
    """The value head alone, on CPU or GPU, for the Elo tracker."""

    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device

    def __call__(self, x):
        return self.model(x.to(self.device))[1].cpu()


def reference_encoder(board):
    """The Elo tracker always uses H = 100, whatever horizon the bot is playing with."""
    return encode_with_horizon(board, horizon_input(1.0 / (1.0 - REFERENCE_GAMMA)))


@torch.no_grad()
def forward_boards(model, boards, horizon, device):
    planes = torch.from_numpy(np.stack([encode_bytes(b) for b in boards])).to(device)
    h = torch.full((len(boards),), horizon_input(horizon), device=device)
    logits, values = model(to_input(planes, h))
    return logits.cpu(), values.cpu()


def policy_search(model, board, horizon, widths=SEARCH_WIDTHS, device="cpu"):
    """
    Negamax over the moves the policy likes (plus captures, and checks at the root), one
    network batch per ply. gamma comes from `horizon` once and is frozen for the search.
    Returns (best move, {move: Q}).
    """
    gamma = gamma_from_horizon(horizon)
    root = {"board": board.copy(), "children": [], "value": None}
    frontier = [root]
    priors = {}
    for ply, width in enumerate(widths):
        if not frontier:
            break
        logits, _ = forward_boards(model, [n["board"] for n in frontier], horizon, device)
        following = []
        for node, row in zip(frontier, logits):
            position = node["board"]
            moves = policy_moves(position)
            scores = row[[move_index(m, position.turn) for m in moves]]
            order = torch.argsort(scores, descending=True).tolist()
            keep = set(order[:width])
            for i, move in enumerate(moves):
                if position.is_capture(move) or (ply == 0 and position.gives_check(move)):
                    keep.add(i)
            if ply == 0:
                log_probs = torch.log_softmax(scores, 0).tolist()
                priors = {moves[i]: log_probs[i] for i in keep}
            for i in sorted(keep):
                child = position.copy()
                child.push(moves[i])
                end = terminal_value(child)
                entry = {"board": child, "children": [], "value": end}
                node["children"].append((moves[i], entry))
                if end is None:
                    following.append(entry)
        frontier = following
    if frontier:
        _, values = forward_boards(model, [n["board"] for n in frontier], horizon, device)
        for node, value in zip(frontier, values.tolist()):
            node["value"] = value

    def value(node):
        if not node["children"]:
            return node["value"]
        return max(-gamma * value(child) for _, child in node["children"])

    q = {move: -gamma * value(child) for move, child in root["children"]}
    return max(q, key=lambda m: q[m] + PRIOR_WEIGHT * priors[m]), q


def gae(rewards, values, dones, gammas, last_value, lam=0.95):
    """
    Advantages for self-play, where the next position belongs to the opponent, so its
    value counts against the mover. All arguments are (steps, games) arrays.
    """
    advantages = np.zeros_like(rewards)
    following, running = last_value, np.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        alive = 1.0 - dones[t]
        delta = rewards[t] - gammas[t] * following * alive - values[t]
        running = delta - gammas[t] * lam * alive * running
        advantages[t] = running
        following = values[t]
    return advantages


# ---------- TD(lambda) ----------

def td_targets(values, final_value, explored, gamma=GAMMA, lam=LAMBDA):
    """
    Training targets for positions s_0..s_{T-1}.
    values[t]   network value of s_t (side to move)
    final_value value of the last position s_T (side to move there)
    explored[t] True if the move played from s_t was random
    Sides alternate, so every step back flips the sign.
    """
    targets = [0.0] * len(values)
    next_value = next_return = final_value
    for t in reversed(range(len(values))):
        if explored[t]:
            targets[t] = values[t]  # a random move says nothing about s_t
        else:
            targets[t] = -gamma * ((1 - lam) * next_value + lam * next_return)
        next_value, next_return = values[t], targets[t]
    return targets


# ---------- opening book ----------

def book_key(board):
    return board.epd()  # ignores move counters, so transpositions match


def add_line(book, moves, max_plies=BOOK_MAX_PLIES):
    """Counts each (position, move) pair from one game's list of moves."""
    board = chess.Board()
    for move in moves[:max_plies]:
        entry = book.setdefault(book_key(board), {})
        entry[move.uci()] = entry.get(move.uci(), 0) + 1
        board.push(move)


def san_to_moves(line):
    board = chess.Board()
    return [board.push_san(san) for san in line.split()]


def load_book():
    """The chess.com book if it has been built, otherwise the small fallback."""
    if BOOK_PATH.exists():
        return json.loads(BOOK_PATH.read_text()), "chess.com"
    book = {}
    for line in FALLBACK_LINES:
        add_line(book, san_to_moves(line))
    return book, "built-in fallback"


def book_move(book, board):
    """A book move weighted by popularity, or None when out of book."""
    entry = book.get(book_key(board), {})
    legal = [(chess.Move.from_uci(u), n) for u, n in entry.items()]
    legal = [(m, n) for m, n in legal if m in board.legal_moves]
    if not legal:
        return None
    moves, counts = zip(*legal)
    return random.choices(moves, counts)[0]


# ---------- files ----------

def cool_down(seconds):
    """Idle for a while so a laptop can shed heat. COOL_SCALE=0 turns the breaks off."""
    time.sleep(seconds * float(os.environ.get("COOL_SCALE", "1")))



def load_elo_log():
    """[{"game": n, "elo": x}, ...], oldest first."""
    if not ELO_LOG_PATH.exists():
        return []
    return json.loads(ELO_LOG_PATH.read_text())


def append_elo(game, elo):
    # Entries at or past this game number belong to a discarded model.
    log = [entry for entry in load_elo_log() if entry["game"] < game]
    log.append({"game": game, "elo": elo})
    ELO_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = ELO_LOG_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(log[-ELO_LOG_SIZE:]))
    tmp.replace(ELO_LOG_PATH)


def save_checkpoint(model, optimizer, games_played, path=CHECKPOINT_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
         "games_played": games_played},
        tmp,
    )
    tmp.replace(path)  # never leaves a half-written checkpoint


def load_checkpoint(model, optimizer=None, path=CHECKPOINT_PATH):
    """Loads weights if a checkpoint exists. Returns games trained so far."""
    if not path.exists():
        return 0
    data = torch.load(path, weights_only=True)
    model.load_state_dict(data["model"])
    if optimizer is not None:
        optimizer.load_state_dict(data["optimizer"])
    return data["games_played"]
