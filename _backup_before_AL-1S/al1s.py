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
  * The tree is kept between moves: after the opponent replies, the part of
    the tree below that reply becomes the new tree.

The network
  A small multilayer perceptron written in plain numpy, so no deep-learning
  library is needed:
      input   14 x 90 = 1260 numbers, 1 where a piece stands: 7 piece kinds
              for each side, on 90 squares. The board is always seen from the
              side to move (for Black it is turned round), so one network
              plays both colours.
      hidden  two layers with ReLU
      output  one logit per move in MOVES (every from-to pair a piece could
              ever make), softmaxed over the legal ones; and the value, tanh
  Its weights are in al1s_weights.npz, made by train_al1s.py: first a warm
  start that copies A.R.O.N.A.'s moves and scores (like the first AlphaGo,
  which first learned from human games), then self-play training as in
  AlphaZero.

The board, move generation and rules come from arona.Board (checked against
xiangqi.py in test_ai.py).

Thinking intensity (LEVELS): BASIC, ADVANCED, EXPERT, MASTER and RE:MASTER
give AL-1S more time, so more simulations; BASIC also picks its move at
random among the well-visited ones.
"""

import math
import os
import threading
import time

import numpy as np

import xiangqi as xq
from arona import Board, RED, BLACK, SQUARES, move_from_tuple, move_to_tuple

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


class Network:
    """The policy-value network, for one position at a time."""

    def __init__(self, params, trained=True):
        self.params = params
        self.trained = trained
        for name in PARAM_NAMES:
            setattr(self, name, params[name])

    @classmethod
    def load(cls, path=WEIGHTS_FILE):
        with np.load(path) as data:
            return cls({name: data[name].astype(np.float32) for name in PARAM_NAMES})

    @classmethod
    def untrained(cls):
        return cls(init_params(), trained=False)

    def save(self, path):
        np.savez(path, **self.params)

    def evaluate(self, board, moves):
        """Prior probabilities for `moves` (legal moves of `board`) and the
        value of the position for the side to move."""
        h1 = self.W1[features(board)].sum(axis=0)
        h1 += self.b1
        np.maximum(h1, 0, out=h1)
        h2 = h1 @ self.W2
        h2 += self.b2
        np.maximum(h2, 0, out=h2)
        idx = move_indices(moves, board.side)
        logits = self.Wp[idx] @ h2 + self.bp[idx]
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        hv = h2 @ self.Wv1
        hv += self.bv1
        np.maximum(hv, 0, out=hv)
        v = math.tanh(float(hv @ self.wv2) + float(self.bv2[0]))
        return p, v


# ----------------------------------------------------------------------------
# Monte Carlo Tree Search
# ----------------------------------------------------------------------------
class Node:
    """A position in the search tree. Its statistics are kept per move:
    P = prior from the network, N = visits, W = total value. Q = W / N is
    seen from the side to move at this node."""

    __slots__ = ('moves', 'P', 'N', 'W', 'children', 'visits', 'terminal')

    def __init__(self):
        self.moves = None         # legal moves, once the node is expanded
        self.P = None
        self.N = None             # created when a move is first chosen here
        self.W = None
        self.children = None
        self.visits = 0
        self.terminal = None      # game over here: value for the side to move


class MCTS:
    """PUCT search from the position on `board`. `root` may be a subtree
    kept from the previous move."""

    def __init__(self, net, board, root=None, fpu_reduction=FPU_REDUCTION):
        self.net = net
        self.board = board
        self.fpu_reduction = fpu_reduction
        self.simulations = 0
        self.max_depth = 0
        if root is None or root.moves is None or root.terminal is not None:
            root = Node()
            self._expand(root, at_root=True)
        self.root = root

    def _expand(self, node, at_root=False):
        """Ask the network about a new position. Returns its value."""
        b = self.board
        if not at_root and (b.clock >= NO_CAPTURE_DRAW or b.is_repetition()):
            node.terminal = 0.0                    # draw
            return 0.0
        moves = b.legal_moves()
        if not moves:
            node.terminal = -1.0                   # no legal move: the side to move loses
            return -1.0
        node.P, value = self.net.evaluate(b, moves)
        node.moves = moves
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
        b = self.board
        node = self.root
        path = []
        while True:
            if node.terminal is not None:
                value = node.terminal
                break
            if node.moves is None:
                value = self._expand(node)
                break
            i = self._select(node)
            path.append((node, i))
            b.make(node.moves[i])
            child = node.children[i]
            if child is None:
                child = node.children[i] = Node()
            node = child
        if len(path) > self.max_depth:
            self.max_depth = len(path)
        for node, i in reversed(path):
            value = -value                         # the parent's point of view
            node.N[i] += 1
            node.W[i] += value
            node.visits += 1
            b.unmake()
        self.simulations += 1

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

    def best_index(self, temperature=0, rng=None):
        """The move to play: the most visited (ties: the higher Q), or with a
        temperature a random move with probability ~ N^(1/temperature)."""
        N = self.visit_counts()
        if temperature and N.sum() > 0:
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


# ----------------------------------------------------------------------------
# The model shown in the window
# ----------------------------------------------------------------------------
class AL1S:
    """The AL-1S model as it appears in the AI model list."""

    name = 'AL-1S'
    description = 'AlphaZero-style MCTS + neural network'
    uses_levels = True
    levels = tuple(LEVELS)

    def __init__(self, weights=WEIGHTS_FILE, time_limit=None, keep_tree=True):
        self.weights = weights
        self.time_limit = time_limit     # if set, overrides the level's time (tests)
        self.keep_tree = keep_tree
        self._net = None
        self._lock = threading.Lock()
        self._tree = None                # (position hash, plies played, Node) after our last move

    def network(self):
        with self._lock:
            if self._net is None:
                if self.weights and os.path.exists(self.weights):
                    self._net = Network.load(self.weights)
                else:
                    self._net = Network.untrained()
            return self._net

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

    def choose_move(self, game, control=None):
        level = getattr(control, 'level', None) or DEFAULT_LEVEL
        s = LEVELS.get(level, LEVELS[DEFAULT_LEVEL])
        seconds = self.time_limit if self.time_limit is not None else s['time']
        net = self.network()
        board = Board(game)
        start = time.perf_counter()
        tree = MCTS(net, board, self._take_tree(board, game) if self.keep_tree else None)
        root = tree.root
        if root.moves is None:
            return None
        reused = root.visits
        if len(root.moves) == 1:
            i, info = 0, 'only one legal move'
        else:
            tree.run(sims=s['sims'], seconds=seconds, control=control)
            i = tree.best_index(s['temperature'])
            info = (f'{tree.simulations:,} simulations · {time.perf_counter() - start:.1f} s'
                    f' · value {tree.move_value(i):+.2f}')
            if reused:
                info += f' · {reused:,} kept'
        if not net.trained:
            info += ' · untrained network (al1s_weights.npz missing)'
        if control is not None:
            control.info = info
            if control.cancelled:
                return move_to_tuple(root.moves[i])
        if self.keep_tree:
            child = tree.child(i)
            board.make(root.moves[i])
            if child is not None and child.moves is not None:
                with self._lock:
                    self._tree = (board.hash, len(game.history) + 1, child)
            board.unmake()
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
