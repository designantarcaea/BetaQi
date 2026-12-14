"""
al1s.py - AL-1S, BetaQi's MCTS AI, built the same way as AlphaZero.

How AL-1S chooses a move
  * A neural network looks at a position and gives
        p   a probability for every legal move: how promising it looks
        v   a value from -1 (sure loss) to +1 (sure win) for the side to move
  * Monte Carlo Tree Search (MCTS) with AlphaZero's PUCT rule grows a tree
    of positions. Each simulation walks down the tree, at every node taking
    the move with the highest  Q + U :
        Q = average value of the move so far             (exploitation)
        U = c * P * sqrt(N_parent) / (1 + N_move)        (exploration)
    At a position that is new to the tree it asks the network for p and v
    (there are no random playouts), then adds v to every move on the way
    back up, flipping the sign at each ply because the players alternate.
  * When the time is up it plays the move that was visited most.
  * One shortcut before the search: a move that wins at once (the opponent
    is left without a legal move) is played straight away. In a won
    position the network rates almost every move close to +1, so the
    search alone would not always pick the quickest win.
  * Game rules in the tree: a repeated position ends the game there (lost
    for a side that kept giving check, perpetual check 长将, otherwise a
    draw), and so do 60 moves each without a capture and no attacking
    pieces left (draws). At the root the exact repetition rules of
    xiangqi.py (with mate threats and chases) are checked too: a move that
    wins by them is played at once, and one that loses by them is not played.
  * Finishing endgames. The network rates almost every move of a won
    endgame close to +1, so on its own the search has no reason to hurry,
    and wandering about ends in a draw by the 60-move rule. Two helps:
      - fading: a value from the network counts less the longer nobody has
        captured (x (1 - plies without capture / 240), half at the limit), so
        captures and quick wins look better than marking time;
      - mate check: in an endgame (little attacking material left) a quarter
        of the time first goes to a short alpha-beta search for a forced
        mate, with A.R.O.N.A.'s engine; a mate it finds is played, anything
        else is left to the MCTS. (The real cure is the network learning
        endgames: train_al1s_gpu.py --endgames.)
  * Endgame tablebases (tablebase.py, if built): a game position that is in
    a table is played perfectly from the table (fastest mate, longest
    defence). In the tree a position in a table is not given to the network:
    its exact result (+1 win, 0 draw, -1 loss) ends the simulation there, so
    captures into won or drawn endgames are valued exactly. In a drawn
    endgame the moves that would lose are left out and the search decides
    among the others without the tables, so that it still plays for chances.
  * The tree is kept between moves: after the opponent replies, the part of
    the tree below that reply becomes the new tree.

The network (its weights are in al1s_weights.npz)
  Both kinds below see the same input and give the same output:
      input   14 planes of 10 x 9 squares, 1 where a piece stands: 7 piece
              kinds for each side. The board is always seen from the side to
              move (for Black it is turned round), so one network plays both
              colours.
      output  one logit per move in MOVES (every from-to pair a piece could
              ever make), softmaxed over the legal ones; and the value, tanh

  ResNetwork - the bigger network, like AlphaZero's: a residual tower of
      3x3 convolutions (8 blocks x 96 channels by default) with a policy
      head and a value head. Trained with PyTorch on a GPU by
      train_al1s_gpu.py; here it runs with plain numpy, so playing needs no
      deep-learning library.
  Network - the first, small network: a multilayer perceptron with two
      hidden layers, trained with numpy by train_al1s.py (a warm start that
      copies A.R.O.N.A., then self-play).

  The file says which kind it holds; load_network() picks the right class.
  al1s_weights.npz holds the bigger network; the small one is kept in
  al1s_weights_mlp.npz.

The board, move generation and rules come from arona.Board (checked against
xiangqi.py in test_ai.py).

Thinking intensity (LEVELS): BASIC, ADVANCED, EXPERT, MASTER and RE:MASTER
give AL-1S more time, so more simulations; BASIC also picks its move at
random among the well-visited ones.

CPU or GPU (AL1S.device, a switch in the window): on the CPU the network
runs with numpy, one position at a time. On the GPU (needs PyTorch with
CUDA, and the bigger network) the search collects 16 new positions at a
time, using a "virtual loss" so they differ, and the GPU evaluates them
together (TorchNetwork) - many more simulations in the same time.
"""

import math
import os
import sys
import threading
import time
from array import array

import numpy as np

import xiangqi as xq
import arona
from arona import Board, RED, BLACK, SQUARES, move_from_tuple, move_to_tuple, rule_verdicts

WEIGHTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'al1s_weights.npz')

# Network size
NUM_FEATURES = 14 * SQUARES     # (7 kinds x 2 sides) x 90 squares
HIDDEN1 = 384
HIDDEN2 = 192
HIDDEN_V = 64

# PUCT constants from the AlphaZero paper: c grows slowly with the visits.
C_INIT = 1.25
C_BASE = 19652
FPU_REDUCTION = 0.25            # an unvisited move counts as (parent value - this)
NO_CAPTURE_DRAW = xq.NO_CAPTURE_DRAW_PLIES
# Mate check: with at most this much attacking material left (Chariot 2, Horse
# and Cannon 1 each, both sides together), this share of the thinking time goes
# to a short alpha-beta search (A.R.O.N.A.'s engine) for a forced mate first.
MATE_CHECK_PHASE = 6
MATE_CHECK_SHARE = 0.25
# Draw offers: a short MCTS (at most DRAW_THINK seconds); the offer is declined
# when AL-1S's value of its own position is above DRAW_MARGIN.
DRAW_THINK = 2.0
DRAW_MARGIN = 0.1
GPU_BATCH = 16                  # positions per GPU call when AL-1S thinks on the GPU

# Thinking intensity. time = seconds per move, sims = maximum simulations
# (None = until the time is up), temperature 0 = always the most visited move.
LEVELS = {
    'BASIC':     {'time': 0.5,  'sims': 200,  'temperature': 1.0, 'note': 'beginner'},
    'ADVANCED':  {'time': 1.5,  'sims': None, 'temperature': 0,   'note': 'club player'},
    'EXPERT':    {'time': 4.0,  'sims': None, 'temperature': 0,   'note': 'strong'},
    'MASTER':    {'time': 10.0, 'sims': None, 'temperature': 0,   'note': 'very strong'},
    'RE:MASTER': {'time': 25.0, 'sims': None, 'temperature': 0,   'note': 'strongest'},
}
DEFAULT_LEVEL = 'EXPERT'


# ----------------------------------------------------------------------------
# Encoding positions and moves for the network
# ----------------------------------------------------------------------------
def _own_square(side, s):
    """Square as seen by `side`: Black's board is turned round (180 degrees)."""
    return s if side == RED else SQUARES - 1 - s


def _all_moves():
    """Every from-to pair that some piece of the side to move could make,
    seen from that side (its pieces start on rows 5..9)."""
    pairs = set()
    for s in range(SQUARES):
        r, c = divmod(s, 9)
        for t in range(SQUARES):                    # Chariot, Cannon, General, Soldier
            if t != s and (t // 9 == r or t % 9 == c):
                pairs.add((s, t))
        for dr, dc in xq.HORSE:
            if xq.in_board(r + dr, c + dc):
                pairs.add((s, (r + dr) * 9 + c + dc))
        for dr, dc in xq.DIAG:
            if xq.in_palace(xq.RED, r, c) and xq.in_palace(xq.RED, r + dr, c + dc):
                pairs.add((s, (r + dr) * 9 + c + dc))                       # Advisor
            if r >= 5 and r + 2 * dr >= 5 and xq.in_board(r + 2 * dr, c + 2 * dc):
                pairs.add((s, (r + 2 * dr) * 9 + c + 2 * dc))               # Elephant
    return sorted(pairs)


MOVES = _all_moves()                                # index -> (from, to), own view
NUM_MOVES = len(MOVES)
# MOVE_INDEX[side][engine move] -> network output index
MOVE_INDEX = [{}, {}]
for _i, (_f, _t) in enumerate(MOVES):
    for _side in (RED, BLACK):
        MOVE_INDEX[_side][_own_square(_side, _f) << 7 | _own_square(_side, _t)] = _i

# FEATURE[side][piece * 90 + square] -> input index, for the side to move.
FEATURE = [[0] * (16 * SQUARES) for _ in (RED, BLACK)]
for _side in (RED, BLACK):
    for _p in range(16):
        _kind, _owner = _p & 7, _p >> 3
        if not 1 <= _kind <= 7:
            continue
        _plane = _kind - 1 if _owner == _side else _kind + 6
        for _s in range(SQUARES):
            FEATURE[_side][_p * SQUARES + _s] = _plane * SQUARES + _own_square(_side, _s)

# Left-right mirror images (the rules are symmetric), used to double the
# training data in train_al1s.py.
MIRROR_SQUARE = [(s // 9) * 9 + 8 - s % 9 for s in range(SQUARES)]
MIRROR_FEATURE = np.array([(i // SQUARES) * SQUARES + MIRROR_SQUARE[i % SQUARES]
                           for i in range(NUM_FEATURES)], dtype=np.int64)
_pair_index = {pair: i for i, pair in enumerate(MOVES)}
MIRROR_MOVE = np.array([_pair_index[(MIRROR_SQUARE[f], MIRROR_SQUARE[t])] for f, t in MOVES],
                       dtype=np.int64)


def _move_type(f, t):
    """The bigger network's policy head gives, on every square, a logit for
    each of 52 move types (like AlphaZero's 73 'move planes' in chess):
        0-35   straight: 4 directions (up, down, left, right) x 1..9 squares
        36-43  Horse jumps, in the order of xq.HORSE
        44-47  one square diagonally (Advisor), in the order of xq.DIAG
        48-51  two squares diagonally (Elephant), in the order of xq.DIAG
    A move is then (from square, type)."""
    dr, dc = t // 9 - f // 9, t % 9 - f % 9
    if dr == 0 or dc == 0:
        direction = (0 if dr < 0 else 1) if dc == 0 else (2 if dc < 0 else 3)
        return direction * 9 + abs(dr) + abs(dc) - 1
    if (dr, dc) in xq.HORSE:
        return 36 + xq.HORSE.index((dr, dc))
    if abs(dr) == abs(dc) == 1:
        return 44 + xq.DIAG.index((dr, dc))
    return 48 + xq.DIAG.index((dr // 2, dc // 2))


NUM_MOVE_TYPES = 52
INPUT_PLANES = 15                       # 14 piece planes + 1 plane of ones (shows the board edge)
MOVE_FROM = np.array([f for f, _ in MOVES], dtype=np.int64)
MOVE_TYPE = np.array([_move_type(f, t) for f, t in MOVES], dtype=np.int64)


def features(board):
    """Indices of the inputs that are 1 (one per piece on the board)."""
    table = FEATURE[board.side]
    sq = board.sq
    return ([table[sq[s] * SQUARES + s] for s in board.pieces[0]]
            + [table[sq[s] * SQUARES + s] for s in board.pieces[1]])


def move_indices(moves, side):
    index = MOVE_INDEX[side]
    return [index[m] for m in moves]


# ----------------------------------------------------------------------------
# The network
# ----------------------------------------------------------------------------
PARAM_NAMES = ('W1', 'b1', 'W2', 'b2', 'Wp', 'bp', 'Wv1', 'bv1', 'wv2', 'bv2')


def init_params(seed=0):
    """Random starting weights (He initialisation). The policy and value
    outputs start near zero: every move equally likely, value about 0."""
    rng = np.random.default_rng(seed)
    f32 = np.float32
    return {
        # About 32 inputs are 1 at a time, so W1 is scaled for 32, not 1260.
        'W1': (rng.standard_normal((NUM_FEATURES, HIDDEN1)) * math.sqrt(2 / 32)).astype(f32),
        'b1': np.zeros(HIDDEN1, f32),
        'W2': (rng.standard_normal((HIDDEN1, HIDDEN2)) * math.sqrt(2 / HIDDEN1)).astype(f32),
        'b2': np.zeros(HIDDEN2, f32),
        'Wp': (rng.standard_normal((NUM_MOVES, HIDDEN2)) * 0.01).astype(f32),
        'bp': np.zeros(NUM_MOVES, f32),
        'Wv1': (rng.standard_normal((HIDDEN2, HIDDEN_V)) * math.sqrt(2 / HIDDEN2)).astype(f32),
        'bv1': np.zeros(HIDDEN_V, f32),
        'wv2': (rng.standard_normal(HIDDEN_V) * 0.01).astype(f32),
        'bv2': np.zeros(1, f32),
    }


def load_network(path=WEIGHTS_FILE):
    """The network in `path`: a ResNetwork if the file says so, else the
    small Network."""
    with np.load(path) as data:
        params = {name: data[name] for name in data.files}
    if 'kind' in params and str(params['kind']) == 'resnet':
        return ResNetwork(params)
    return Network({name: params[name].astype(np.float32) for name in PARAM_NAMES})


class Network:
    """The small policy-value network (MLP), for one position at a time."""

    kind = 'mlp'

    def __init__(self, params, trained=True):
        self.params = params
        self.trained = trained
        for name in PARAM_NAMES:
            setattr(self, name, params[name])

    @classmethod
    def load(cls, path=WEIGHTS_FILE):
        return load_network(path)

    @classmethod
    def untrained(cls):
        return cls(init_params(), trained=False)

    def save(self, path):
        np.savez(path, **self.params)

    def evaluate(self, board, moves):
        """Prior probabilities for `moves` (legal moves of `board`) and the
        value of the position for the side to move."""
        return self.evaluate_encoded(features(board), move_indices(moves, board.side))

    def evaluate_encoded(self, feats, idx):
        """The same, from features(board) and move_indices(moves, side)."""
        h1 = self.W1[feats].sum(axis=0)
        h1 += self.b1
        np.maximum(h1, 0, out=h1)
        h2 = h1 @ self.W2
        h2 += self.b2
        np.maximum(h2, 0, out=h2)
        logits = self.Wp[idx] @ h2 + self.bp[idx]
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        hv = h2 @ self.Wv1
        hv += self.bv1
        np.maximum(hv, 0, out=hv)
        v = math.tanh(float(hv @ self.wv2) + float(self.bv2[0]))
        return p, v


# Weights of a ResNetwork, as train_al1s_gpu.py exports them (batch
# normalisation already folded into the convolutions). Arrays are
# "channels last": a board is (10, 9, channels); a 3x3 convolution's weight is
# (9 * in_channels, out_channels), rows ordered (dy, dx, in_channel).
RESNET_KEYS = ('stem_w', 'stem_b', 'res_w', 'res_b', 'pol_w', 'pol_b', 'pol_out_w',
               'pol_out_b', 'val_w', 'val_b', 'val_fc1_w', 'val_fc1_b', 'val_fc2_w', 'val_fc2_b')


class ResNetwork:
    """The bigger network, like AlphaZero's, run with numpy:

        input planes (10 x 9 x 15)
        -> 3x3 convolution + ReLU                         ("stem")
        -> residual blocks: 3x3 conv, ReLU, 3x3 conv, add the block's input, ReLU
        -> policy head: 3x3 conv + ReLU, then 52 move-type logits per square
        -> value head: 1x1 conv to 4 planes + ReLU, 128 hidden + ReLU, tanh
    """

    kind = 'resnet'

    def __init__(self, params, trained=True):
        self.trained = trained
        self.blocks = int(params['blocks'])
        self.channels = int(params['channels'])
        f = {k: np.ascontiguousarray(params[k], dtype=np.float32) for k in RESNET_KEYS}
        self.stem = (f['stem_w'], f['stem_b'])
        self.res = [(f['res_w'][k], f['res_b'][k]) for k in range(2 * self.blocks)]
        self.pol = (f['pol_w'], f['pol_b'])
        self.pol_out_wT = np.ascontiguousarray(f['pol_out_w'].T)     # (52, channels)
        self.pol_out_b = f['pol_out_b']
        self.val = (f['val_w'], f['val_b'])
        self.fc1 = (f['val_fc1_w'], f['val_fc1_b'])
        self.fc2 = (f['val_fc2_w'], float(f['val_fc2_b'][0]))

    @staticmethod
    def _conv(x, w, b):
        """3x3 convolution with zero padding: x is (10, 9, c), w is (9c, c_out).
        The 9 neighbours of every square are put side by side ("im2col"),
        then one matrix product does all 90 squares at once."""
        c = x.shape[-1]
        pad = np.zeros((12, 11, c), np.float32)
        pad[1:11, 1:10] = x
        cols = np.concatenate([pad[dy:dy + 10, dx:dx + 9] for dy in range(3) for dx in range(3)],
                              axis=-1)
        out = cols.reshape(90, 9 * c) @ w
        out += b
        return out.reshape(10, 9, -1)

    def evaluate(self, board, moves):
        return self.evaluate_encoded(features(board), move_indices(moves, board.side))

    def evaluate_encoded(self, feats, idx):
        feats = np.asarray(feats)
        x = np.zeros((SQUARES, INPUT_PLANES), np.float32)
        x[feats % SQUARES, feats // SQUARES] = 1
        x[:, 14] = 1
        h = self._conv(x.reshape(10, 9, INPUT_PLANES), *self.stem)
        np.maximum(h, 0, out=h)
        for k in range(0, len(self.res), 2):
            y = self._conv(h, *self.res[k])
            np.maximum(y, 0, out=y)
            y = self._conv(y, *self.res[k + 1])
            h += y
            np.maximum(h, 0, out=h)
        # policy: only the logits of the legal moves are needed
        ph = self._conv(h, *self.pol).reshape(SQUARES, -1)
        np.maximum(ph, 0, out=ph)
        idx = np.asarray(idx)
        types = MOVE_TYPE[idx]
        logits = np.einsum('ij,ij->i', ph[MOVE_FROM[idx]], self.pol_out_wT[types])
        logits += self.pol_out_b[types]
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        # value
        hv = h.reshape(SQUARES, -1) @ self.val[0]
        hv += self.val[1]
        np.maximum(hv, 0, out=hv)
        hv = hv.reshape(-1) @ self.fc1[0]
        hv += self.fc1[1]
        np.maximum(hv, 0, out=hv)
        v = math.tanh(float(hv @ self.fc2[0]) + self.fc2[1])
        return p, v


# ----------------------------------------------------------------------------
# The same ResNetwork on an NVIDIA GPU (optional: needs PyTorch with CUDA)
# ----------------------------------------------------------------------------
_gpu_lock = threading.Lock()
_gpu_result = None


def gpu_check():
    """(True, GPU name) if PyTorch can use an NVIDIA GPU, else (False, why).
    The first call imports PyTorch, which takes a few seconds."""
    global _gpu_result
    with _gpu_lock:
        if _gpu_result is None:
            try:
                import torch
                if torch.cuda.is_available():
                    _gpu_result = (True, torch.cuda.get_device_name(0))
                else:
                    _gpu_result = (False, 'no CUDA GPU found')
            except Exception:                       # PyTorch not installed, or broken
                _gpu_result = (False, 'not in the .exe (it has no PyTorch)'
                               if getattr(sys, 'frozen', False) else 'PyTorch is not installed')
        return _gpu_result


class TorchNetwork:
    """A ResNetwork's weights run with PyTorch, normally on the GPU. It
    evaluates many positions in one call (evaluate_batch), which is what
    makes a GPU fast; MCTS.run_batched feeds it."""

    kind = 'resnet'
    trained = True

    def __init__(self, net, device='cuda'):
        import torch
        import torch.nn.functional as F
        self.torch, self.F = torch, F
        self.device = dev = torch.device(device)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)

        def conv3(w):            # numpy (9 * c_in, c_out), rows (dy, dx, c_in) -> torch (c_out, c_in, 3, 3)
            return t(w.reshape(3, 3, w.shape[0] // 9, w.shape[1]).transpose(3, 2, 0, 1))

        self.stem = (conv3(net.stem[0]), t(net.stem[1]))
        self.res = [(conv3(w), t(b)) for w, b in net.res]
        self.pol = (conv3(net.pol[0]), t(net.pol[1]))
        self.pol_out = (t(net.pol_out_wT[:, :, None, None]), t(net.pol_out_b))
        self.val = (t(net.val[0].T[:, :, None, None]), t(net.val[1]))
        self.fc1 = (t(net.fc1[0].T), t(net.fc1[1]))
        self.fc2 = (t(net.fc2[0][None, :]), t(np.array([net.fc2[1]])))
        self.gather = torch.from_numpy(MOVE_TYPE * 90 + MOVE_FROM).to(dev)
        self.half = dev.type == 'cuda'              # float16 on the GPU: faster, precise enough

    def _forward(self, x14):
        torch, F = self.torch, self.F
        x = torch.cat([x14, torch.ones_like(x14[:, :1])], dim=1)
        h = F.relu(F.conv2d(x, *self.stem, padding=1))
        for k in range(0, len(self.res), 2):
            y = F.relu(F.conv2d(h, *self.res[k], padding=1))
            h = F.relu(h + F.conv2d(y, *self.res[k + 1], padding=1))
        p = F.relu(F.conv2d(h, *self.pol, padding=1))
        logits = F.conv2d(p, *self.pol_out).flatten(1)[:, self.gather]
        v = F.relu(F.conv2d(h, *self.val))                     # (batch, 4, 10, 9)
        v = v.permute(0, 2, 3, 1).reshape(len(v), -1)          # numpy's order: (square, plane)
        v = torch.tanh(F.linear(F.relu(F.linear(v, *self.fc1)), *self.fc2)).squeeze(1)
        return logits, v

    def evaluate_batch(self, leaves):
        """leaves: [(.., .., .., features, move indices, ..), ...] as from
        MCTS.descend; returns [(p, v), ...]."""
        torch = self.torch
        n = len(leaves)
        feats = [np.asarray(leaf[3], np.int64) for leaf in leaves]
        idx = [leaf[4] for leaf in leaves]
        lens = [len(i) for i in idx]
        pad = np.zeros((n, max(lens)), np.int64)
        for k, i in enumerate(idx):
            pad[k, :len(i)] = i
        x = np.zeros((n, NUM_FEATURES), np.float32)
        x[np.repeat(np.arange(n), [len(f) for f in feats]), np.concatenate(feats)] = 1
        with torch.inference_mode():
            xt = torch.from_numpy(x).to(self.device).view(n, 14, 10, 9)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.half):
                logits, v = self._forward(xt)
            g = logits.gather(1, torch.from_numpy(pad).to(self.device)).float().cpu().numpy()
            v = v.float().cpu().numpy()
        out = []
        for k in range(n):
            l = g[k, :lens[k]]
            l = np.exp(l - l.max())
            out.append((l / l.sum(), float(v[k])))
        return out

    def evaluate_encoded(self, feats, idx):
        return self.evaluate_batch([(None, None, None, feats, idx)])[0]

    def evaluate(self, board, moves):
        return self.evaluate_encoded(features(board), move_indices(moves, board.side))


# ----------------------------------------------------------------------------
# Monte Carlo Tree Search
# ----------------------------------------------------------------------------
def rule_end(b):
    """If the game is over here by a rule, its value for the side to move:
    a repeated position (perpetual check loses, otherwise a draw; see
    arona.Board.repetition_value), 60 moves each without a capture, or no
    attacking pieces left (draws). Otherwise None."""
    value = b.repetition_value()
    if value is not None:
        return float(value)
    if b.clock >= NO_CAPTURE_DRAW or b.dead_draw():
        return 0.0
    return None


def repetition_result(b):
    """For self-play games, when the position on board b has come up for the
    third time: (winner as RED/BLACK or None, reason). Perpetual check loses;
    other repetitions are draws (chases are left to the exact rules of the
    real game)."""
    value = b.repetition_value()
    if value:
        return (b.side if value > 0 else b.side ^ 1), 'perpetual check'
    return None, 'repetition'


class Node:
    """A position in the search tree. Its statistics are kept per move:
    P = prior from the network, N = visits, W = total value. Q = W / N is
    seen from the side to move at this node."""

    __slots__ = ('moves', 'P', 'N', 'W', 'children', 'visits', 'terminal', 'pending')

    def __init__(self):
        self.moves = None         # legal moves (an array of ints), once the node is expanded
        self.P = None
        self.N = None             # created when a move is first chosen here
        self.W = None
        self.children = None
        self.visits = 0
        self.terminal = None      # game over here: value for the side to move
        self.pending = False      # waiting for the network (batched search on the GPU)


COLLISION = 'collision'           # descend() reached a leaf that is already waiting


class MCTS:
    """PUCT search from the position on `board`. `root` may be a subtree
    kept from the previous move."""

    def __init__(self, net, board, root=None, fpu_reduction=FPU_REDUCTION, expand_root=True,
                 fading=True, tables=None):
        self.net = net
        self.board = board
        self.fpu_reduction = fpu_reduction
        self.tables = tables       # a tablebase.Tablebase: exact values for endgames in a table
        self.table_hits = 0
        # fading: the network's value counts less the longer nobody has captured
        # (half at the 60-move limit), so wandering about in a won position looks
        # worse than making progress. Off in self-play: the network cannot see
        # the move counter, so its training targets should not depend on it.
        self.fading = fading
        self.simulations = 0
        self.max_depth = 0
        if root is None or root.moves is None or root.terminal is not None:
            root = Node()
            if expand_root:        # (False: the first descend() returns the root itself)
                self._expand(root, at_root=True)
        self.root = root

    def _expand(self, node, at_root=False):
        """Ask the network about a new position. Returns its value."""
        b = self.board
        if not at_root:
            value = rule_end(b)
            if value is not None:                  # game over by a rule (repetition, draw)
                node.terminal = value
                return value
        moves = b.legal_moves()
        if not moves:
            node.terminal = -1.0                   # no legal move: the side to move loses
            return -1.0
        node.P, value = self.net.evaluate(b, moves)
        node.moves = array('H', moves)             # 2 bytes per move: a big tree fits in memory
        return value

    def _select(self, node):
        """The move with the highest Q + U."""
        if node.N is None:
            n_moves = len(node.moves)
            node.N = np.zeros(n_moves)
            node.W = np.zeros(n_moves)
            node.children = [None] * n_moves
        N, n = node.N, node.visits
        c = C_INIT + math.log((n + C_BASE + 1) / C_BASE)
        fpu = (node.W.sum() / n if n else 0.0) - self.fpu_reduction
        q = np.where(N > 0, node.W / np.maximum(N, 1), fpu)
        u = node.P * (c * math.sqrt(max(n, 1))) / (1 + N)
        return int(np.argmax(q + u))

    def simulate(self):
        """One simulation: walk down, expand one new position, back up."""
        leaf = self.descend()
        if leaf is not None:
            p, value = self.net.evaluate_encoded(leaf[3], leaf[4])
            self.finish(leaf, p, value)

    def descend(self, virtual_loss=False):
        """First half of a simulation: walk down the tree, taking the move
        with the highest Q + U, to a position that is new to the tree.
        Returns that leaf as (path, node, moves, features, move indices,
        virtual_loss, fade) for the network, with the board back at the root; or
        None if the walk ended where the game is over (that result is
        already backed up). train_al1s_gpu.py calls this for many games, then
        lets the GPU evaluate all their leaves at once and calls finish().

        virtual_loss (for run_batched): every move on the way down counts at
        once as a visit that was lost, so the next walk prefers other
        moves and one batch collects different leaves. finish() replaces the
        loss by the real value. If a walk still ends at a leaf that is
        already waiting, it is undone and COLLISION is returned."""
        b = self.board
        node = self.root
        path = []
        while True:
            if node.terminal is not None:
                value = node.terminal
                break
            if node.moves is None:
                if node.pending:                       # already in this batch
                    for parent, i in path:
                        parent.N[i] -= 1
                        parent.W[i] += 1
                        parent.visits -= 1
                        b.unmake()
                    return COLLISION
                value = rule_end(b) if path else None
                if value is None and path and self.tables is not None and b.phase <= 2:
                    value = self._table_value(b)       # an endgame in a table: exact
                if value is not None:                  # game over by a rule, or known exactly
                    node.terminal = value
                    break
                moves = b.legal_moves()
                if not moves:
                    node.terminal = value = -1.0       # no legal move: the side to move loses
                    break
                fade = 1.0 - b.clock / (2.0 * NO_CAPTURE_DRAW) if self.fading else 1.0
                leaf = (path, node, moves, features(b), move_indices(moves, b.side), virtual_loss,
                        fade)
                node.pending = virtual_loss
                for _ in path:
                    b.unmake()
                return leaf
            i = self._select(node)
            path.append((node, i))
            if virtual_loss:
                node.N[i] += 1
                node.W[i] -= 1
                node.visits += 1
            b.make(node.moves[i])
            child = node.children[i]
            if child is None:
                child = node.children[i] = Node()
            node = child
        self._backup(path, value, unmake=True, virtual=virtual_loss)
        return None

    def _table_value(self, b):
        """+1 / 0 / -1 for the side to move if the position is in a table (and
        a mate there comes before the 60-move rule), else None."""
        hit = self.tables.probe_board(b)
        if hit is None:
            return None
        result, plies = hit
        if result and b.clock + plies >= NO_CAPTURE_DRAW:
            return None
        self.table_hits += 1
        return float(result)

    def finish(self, leaf, p, value):
        """Second half: store the network's answer at the leaf, back up."""
        path, node, moves = leaf[0], leaf[1], leaf[2]
        node.P = p
        node.moves = array('H', moves)             # 2 bytes per move: a big tree fits in memory
        node.pending = False
        if len(leaf) > 6:
            value *= leaf[6]                       # the fading (see __init__)
        self._backup(path, value, unmake=False, virtual=len(leaf) > 5 and leaf[5])

    def _backup(self, path, value, unmake, virtual=False):
        """Add the leaf's value to every move on the path, flipping the sign
        at each ply because the players alternate. (With a virtual loss the
        visit is already counted; the loss of -1 is replaced by the value.)"""
        if len(path) > self.max_depth:
            self.max_depth = len(path)
        b = self.board
        for node, i in reversed(path):
            value = -value                         # the parent's point of view
            if virtual:
                node.W[i] += value + 1
            else:
                node.N[i] += 1
                node.W[i] += value
                node.visits += 1
            if unmake:
                b.unmake()
        self.simulations += 1

    def run_batched(self, evaluate_batch, batch=16, sims=None, seconds=None, control=None):
        """Like run(), but collects up to `batch` leaves (with virtual loss)
        and lets evaluate_batch(leaves) -> [(p, v), ...] do them in one go:
        how a GPU is used well."""
        start = time.perf_counter()
        deadline = start + seconds if seconds is not None else None
        done = 0
        while True:
            leaves = []
            while len(leaves) < batch and (sims is None or done + len(leaves) < sims):
                leaf = self.descend(virtual_loss=True)
                if leaf is COLLISION:
                    break
                if leaf is None:
                    done += 1                      # the game ends there: nothing to evaluate
                else:
                    leaves.append(leaf)
            if leaves:
                for leaf, (p, v) in zip(leaves, evaluate_batch(leaves)):
                    self.finish(leaf, p, v)
                done += len(leaves)
            if sims is not None and done >= sims:
                break
            if control is not None and control.cancelled:
                break
            if deadline is not None:
                now = time.perf_counter()
                if now >= deadline:
                    break
                if done >= 256 and self.decided(done / (now - start) * (deadline - now)):
                    break

    def add_noise(self, alpha=0.3, fraction=0.25, rng=None):
        """Dirichlet noise on the root priors (self-play only), so that
        training games try moves the network does not like yet."""
        rng = rng or np.random.default_rng()
        noise = rng.dirichlet([alpha] * len(self.root.moves))
        self.root.P = (1 - fraction) * self.root.P + fraction * noise

    def run(self, sims=None, seconds=None, control=None):
        """Simulate until `sims` simulations, `seconds` seconds, or cancel.
        Stops early when the most visited move can no longer be caught up."""
        start = time.perf_counter()
        deadline = start + seconds if seconds is not None else None
        done = 0
        while True:
            self.simulate()
            done += 1
            if sims is not None and done >= sims:
                break
            if done & 31 == 0:
                if control is not None and control.cancelled:
                    break
                if deadline is not None:
                    now = time.perf_counter()
                    if now >= deadline:
                        break
                    if done & 511 == 0 and self.decided(done / (now - start) * (deadline - now)):
                        break

    def decided(self, sims_left):
        """True if no other move can overtake the most visited one."""
        N = self.root.N
        if N is None or len(N) < 2:
            return True
        top2 = np.partition(N, -2)[-2:]
        return top2[1] - top2[0] > sims_left

    def visit_counts(self):
        root = self.root
        return root.N if root.N is not None else np.zeros(len(root.moves))

    def best_index(self, temperature=0, rng=None, avoid=()):
        """The move to play: the most visited (ties: the higher Q), or with a
        temperature a random move with probability ~ N^(1/temperature).
        Moves in `avoid` (they lose by the repetition rules) are not played
        unless every move is in it."""
        N = self.visit_counts().astype(float)
        if avoid:
            allowed = np.array([m not in avoid for m in self.root.moves])
            if allowed.any():
                N = np.where(allowed, N, -1.0)
                if temperature and N.max() <= 0:      # nothing allowed visited yet
                    N = allowed.astype(float)
        if temperature and N.max() > 0:
            N = np.maximum(N, 0.0)
            p = N ** (1 / temperature)
            p /= p.sum()
            rng = rng or np.random.default_rng()
            return int(rng.choice(len(N), p=p))
        q = self.root.W / np.maximum(N, 1) if self.root.W is not None else np.zeros(len(N))
        return int(np.lexsort((q, N))[-1])

    def move_value(self, i):
        """Q of root move i for the side to move at the root."""
        n = self.root.N[i] if self.root.N is not None else 0
        return float(self.root.W[i] / n) if n else 0.0

    def child(self, i):
        children = self.root.children
        return children[i] if children is not None else None


def winning_move(board):
    """A legal move after which the opponent has no legal move (checkmate,
    or stalemate, which also loses in Xiangqi); None if there is none."""
    for m in board.legal_moves():
        board.make(m)
        lost = not board.legal_moves()
        board.unmake()
        if lost:
            return m
    return None


# ----------------------------------------------------------------------------
# The model shown in the window
# ----------------------------------------------------------------------------
class AL1S:
    """The AL-1S model as it appears in the AI model list."""

    name = 'AL-1S'
    description = 'AlphaZero-style MCTS'
    uses_levels = True
    levels = tuple(LEVELS)
    devices = ('CPU', 'GPU')             # where the network runs; the window has a switch

    def __init__(self, weights=WEIGHTS_FILE, time_limit=None, keep_tree=True, tables=True):
        self.weights = weights
        self.time_limit = time_limit     # if set, overrides the level's time (tests)
        self.keep_tree = keep_tree
        self.tables = tables             # endgame tablebases: True = tablebases/ if built
        self.device = 'CPU'
        self.gpu_device = 'cuda'         # what 'GPU' means for PyTorch (tests use 'cpu')
        self.gpu_state = None            # (usable, text) once gpu_status() has run
        self._net = None
        self._gpu_net = None
        self._lock = threading.Lock()
        self._tree = None                # (position hash, plies played, Node) after our last move

    def network(self):
        with self._lock:
            if self._net is None:
                if self.weights and os.path.exists(self.weights):
                    self._net = load_network(self.weights)
                else:
                    self._net = Network.untrained()
            return self._net

    def gpu_status(self):
        """(usable, text) for the CPU/GPU switch. The GPU helps only the bigger
        network (ResNetwork); the small one is fastest on the CPU. The first
        call imports PyTorch, which takes a few seconds, so the window calls
        it in a background thread and meanwhile reads gpu_state (None)."""
        if self.gpu_device == 'cuda':
            ok, text = gpu_check()
        else:
            ok, text = True, f'PyTorch on {self.gpu_device}'
        if ok and self.network().kind != 'resnet':
            ok, text = False, 'only for the bigger network'
        self.gpu_state = (ok, text)
        return self.gpu_state

    def gpu_network(self):
        """The network as a TorchNetwork (made the first time it is needed)."""
        net = self.network()
        with self._lock:
            if self._gpu_net is None:
                self._gpu_net = TorchNetwork(net, self.gpu_device)
            return self._gpu_net

    def level_note(self, level):
        s = LEVELS[level]
        return f'~{s["time"]:g} s per move · {s["note"]}'

    def _take_tree(self, board, game):
        """The subtree for the current position, if the game went on from
        the position after our last move by exactly one opponent move."""
        with self._lock:
            kept, self._tree = self._tree, None
        if kept is None:
            return None
        position_hash, plies, node = kept
        if len(game.history) == plies and board.hash == position_hash:
            return node                    # the same position (AL-1S playing itself)
        if (len(game.history) != plies + 1 or board.past[-1] != position_hash
                or node.moves is None or node.children is None):
            return None
        reply = move_from_tuple(game.history[-1][0])
        try:
            return node.children[node.moves.index(reply)]
        except ValueError:
            return None

    def device_network(self):
        """(network, on the GPU?, text for the info line) for the device chosen
        in the window."""
        net = self.network()
        if self.device == 'GPU':
            usable, why = self.gpu_state or self.gpu_status()
            if usable:
                return self.gpu_network(), True, ' · GPU'
            return net, False, f' · CPU · GPU not used: {why}'
        return net, False, ' · CPU'

    def quick_move(self, board, game, device_text=''):
        """Moves that need no search. Returns (found, avoid, tables, prefix):
        found = (move, info) of a move that wins at once, wins by the exact
        repetition rules, or is perfect by the endgame tables, else None;
        avoid = moves not to play (they lose by the repetition rules, or give
        away a drawn table endgame); tables = the tablebases to use in the
        search; prefix = start of the info line."""
        win = winning_move(board)
        rule_win, avoid = rule_verdicts(game)      # the exact repetition rules
        if win is not None:
            return (move_to_tuple(win), 'a move that wins at once' + device_text), avoid, None, ''
        if rule_win is not None:
            return (rule_win[0], rule_win[1] + device_text), avoid, None, ''
        tables = arona.endgame_tables(self.tables)
        known = arona.table_move(tables, board, avoid) if tables is not None else None
        if known is not None:
            if known[0] != 0:                        # a won or lost endgame: perfect play
                return (known[2], known[3]), avoid, tables, ''
            # A drawn endgame: leave out the moves that would lose, and search
            # without the tables (they rate every other move 0).
            return None, avoid | known[4], None, known[3] + ' · '
        return None, avoid, tables, ''

    @staticmethod
    def run_tree(tree, net, on_gpu, sims, seconds, control):
        """Let the MCTS think, on the GPU (batched) or the CPU."""
        if on_gpu:
            tree.run_batched(net.evaluate_batch, GPU_BATCH, sims=sims, seconds=seconds,
                             control=control)
        else:
            tree.run(sims=sims, seconds=seconds, control=control)

    def keep_subtree(self, tree, i, board, game):
        """Keep the tree below root move i for the next move (see _take_tree)."""
        if not self.keep_tree:
            return
        child = tree.child(i)
        board.make(tree.root.moves[i])
        if child is not None and child.moves is not None:
            with self._lock:
                self._tree = (board.hash, len(game.history) + 1, child)
        board.unmake()

    def forget_tree(self):
        with self._lock:
            self._tree = None

    def consider_draw(self, game, control=None):
        """The opponent (to move) offers a draw: (accept?, info). A short MCTS
        from the opponent's side; AL-1S's value is the root value turned round."""
        level = getattr(control, 'level', None) or DEFAULT_LEVEL
        s = LEVELS.get(level, LEVELS[DEFAULT_LEVEL])
        seconds = min(self.time_limit if self.time_limit is not None else s['time'], DRAW_THINK)
        net, on_gpu, device_text = self.device_network()
        board = Board(game)
        tree = MCTS(net, board, tables=arona.endgame_tables(self.tables))
        root = tree.root
        if root.moves is None:                       # (the offerer has no move: game over)
            return True, 'accepts the draw' + device_text
        self.run_tree(tree, net, on_gpu, None, seconds, control)
        if root.visits:
            mine = -float(root.W.sum() / root.visits)
        else:
            mine = -net.evaluate(board, list(root.moves))[1]
        accept = mine <= DRAW_MARGIN
        return accept, f'{"accepts" if accept else "declines"} the draw (its value {mine:+.2f}){device_text}'

    def choose_move(self, game, control=None):
        level = getattr(control, 'level', None) or DEFAULT_LEVEL
        s = LEVELS.get(level, LEVELS[DEFAULT_LEVEL])
        seconds = self.time_limit if self.time_limit is not None else s['time']
        net, on_gpu, device_text = self.device_network()
        board = Board(game)
        start = time.perf_counter()
        found, avoid, tables, prefix = self.quick_move(board, game, device_text)
        if found is not None:                        # no search needed
            self.forget_tree()
            if control is not None:
                control.info = found[1]
            return found[0]
        if board.phase <= MATE_CHECK_PHASE:          # an endgame: look for a forced mate first
            search = arona.Search(game, max(0.2, seconds * MATE_CHECK_SHARE),
                                  control=control, avoid=avoid, tables=tables)
            move, found = search.run()
            if search.score is not None and search.score >= arona.MATE_BOUND:
                self.forget_tree()
                if control is not None:
                    control.info = f'forced mate found by the mate check ({found})' + device_text
                return move
            seconds = max(0.1, seconds - (time.perf_counter() - start))
        tree = MCTS(net, board, self._take_tree(board, game) if self.keep_tree else None,
                    tables=tables)
        root = tree.root
        if root.moves is None:
            return None
        reused = root.visits
        if len(root.moves) == 1:
            i, info = 0, 'only one legal move'
        else:
            self.run_tree(tree, net, on_gpu, s['sims'], seconds, control)
            i = tree.best_index(s['temperature'], avoid=avoid)
            info = (f'{tree.simulations:,} simulations · {time.perf_counter() - start:.1f} s'
                    f' · value {tree.move_value(i):+.2f}')
            if reused:
                info += f' · {reused:,} kept'
            if tree.table_hits:
                info += f' · {tree.table_hits:,} tablebase hits'
        info = prefix + info + device_text
        if not net.trained:
            info += ' · untrained network (al1s_weights.npz missing)'
        if control is not None:
            control.info = info
            if control.cancelled:
                return move_to_tuple(root.moves[i])
        self.keep_subtree(tree, i, board, game)
        return move_to_tuple(root.moves[i])


class _DemoControl:
    info, level, cancelled = '', 'EXPERT', False


def _demo():
    """Let AL-1S play a few moves against itself: python al1s.py"""
    game = xq.GameState()
    model = AL1S(time_limit=2.0)
    for _ in range(6):
        control = _DemoControl()
        move = model.choose_move(game, control)
        print(move, control.info)
        game.make_move(move)
    print(game)


if __name__ == '__main__':
    _demo()
