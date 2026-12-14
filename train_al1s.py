"""
train_al1s.py - trains the neural network of AL-1S (al1s_weights.npz).

    python train_al1s.py all --warm 50 --selfplay 100     # everything, times in minutes
    python train_al1s.py warmstart --minutes 50           # step 1 only
    python train_al1s.py selfplay --minutes 100           # step 2 only (continues training)
    python train_al1s.py match --a A.npz --b B.npz        # network A against network B
    python train_al1s.py arona --level BASIC --games 10   # AL-1S against A.R.O.N.A.

Step 1, warm start. A.R.O.N.A. plays practice games. In every position it
scores all legal moves (3 plies deep); the network learns
    policy target  softmax(score / 80)      the better a move, the likelier
    value target   tanh(best score / 500)   e.g. +1 Chariot ahead -> about +0.95
This gives AL-1S a sensible start, the way the first AlphaGo learned from
human games before it played itself. (AlphaZero itself started from random
weights, which needs far more computing power than one PC has.)

Step 2, self-play, as in AlphaZero. AL-1S plays itself with MCTS (Dirichlet
noise at the root, the first 20 moves picked in proportion to the visits).
Each position gives a training example
    policy target  pi = visit counts of the root moves, normalised
    value target   (z + q) / 2,  z = the game's result for the side to move
                   (+1 win, 0 draw, -1 loss), q = the search's own estimate
and the network is trained on the newest games, then plays again.

Loss, as in the AlphaZero paper:  (z - v)^2 - pi . log p  (+ weight decay).

Everything runs on the CPU with numpy; several processes play games in
parallel. Data, checkpoints and a log go to al1s_training/ (only
al1s_weights.npz is needed to play, the folder can be deleted).
"""

import argparse
import glob
import math
import multiprocessing as mp
import os
import random
import shutil
import time

import numpy as np

import al1s
import arona
import xiangqi as xq
from al1s import MCTS, NUM_FEATURES, NUM_MOVES, Network, features, move_indices
from arona import Board, INF, MATE_BOUND, RED, BLACK, move_to_tuple

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'al1s_training')
WEIGHTS = al1s.WEIGHTS_FILE
WARM_WEIGHTS = os.path.join(OUT_DIR, 'net_warm.npz')

MAX_GAME_PLIES = 300          # longer games count as draws
SCORE_SCALE = 500             # value target = tanh(A.R.O.N.A. score / 500)
POLICY_TEMP_CP = 50           # policy target = softmax(A.R.O.N.A. score / 50)
WARM_DEPTH = 3                # A.R.O.N.A. search depth for the warm-start labels
SELFPLAY_SIMS = 400           # simulations per self-play move
TEMP_PLIES = 20               # self-play: moves picked at random by visits before this
RESIGN_VALUE = -0.92          # self-play: resign below this value, twice in a row
NO_RESIGN_SHARE = 0.2         # ... except in this share of games (to check it is safe)
BATCH = 512
WEIGHT_DECAY = 1e-4


def log(*parts):
    line = time.strftime('%H:%M:%S ') + ' '.join(str(p) for p in parts)
    print(line, flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, 'log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


# ----------------------------------------------------------------------------
# Training examples
# ----------------------------------------------------------------------------
class Recorder:
    """Collects training examples: active inputs, legal move indices, policy
    target over those moves, value target."""

    def __init__(self):
        self.feats, self.moves, self.pis, self.values = [], [], [], []

    def add(self, feats, moves, pi, value):
        self.feats.append(feats)
        self.moves.append(moves)
        self.pis.append(pi)
        self.values.append(value)

    def __len__(self):
        return len(self.values)

    def save(self, path):
        np.savez_compressed(
            path,
            f_flat=np.array([x for f in self.feats for x in f], np.int16),
            f_len=np.array([len(f) for f in self.feats], np.int16),
            m_flat=np.array([x for m in self.moves for x in m], np.int16),
            m_len=np.array([len(m) for m in self.moves], np.int16),
            pi=np.concatenate([np.asarray(p, np.float32) for p in self.pis]).astype(np.float16),
            value=np.array(self.values, np.float32))


def _gather(starts, lens):
    """Row number and flat position of every element of the chosen samples."""
    rows = np.repeat(np.arange(len(lens)), lens)
    first = np.repeat(np.cumsum(lens) - lens, lens)
    pos = np.arange(lens.sum()) - first + np.repeat(starts, lens)
    return rows, pos


class Dataset:
    def __init__(self, files):
        parts = [dict(np.load(f)) for f in files]
        cat = lambda key, dtype: np.concatenate([p[key] for p in parts]).astype(dtype)
        self.f_flat = cat('f_flat', np.int64)
        self.f_len = cat('f_len', np.int64)
        self.m_flat = cat('m_flat', np.int64)
        self.m_len = cat('m_len', np.int64)
        self.pi = cat('pi', np.float32)
        self.value = cat('value', np.float32)
        self.f_off = np.cumsum(self.f_len) - self.f_len
        self.m_off = np.cumsum(self.m_len) - self.m_len
        self.n = len(self.value)

    def batch(self, idx, rng, mirror=True):
        """Dense arrays for the samples idx; each one left-right mirrored at
        random (the rules are symmetric, so this doubles the data)."""
        b = len(idx)
        flip = rng.random(b) < 0.5 if mirror else np.zeros(b, bool)
        rows, pos = _gather(self.f_off[idx], self.f_len[idx])
        cols = self.f_flat[pos]
        cols = np.where(flip[rows], al1s.MIRROR_FEATURE[cols], cols)
        x = np.zeros((b, NUM_FEATURES), np.float32)
        x[rows, cols] = 1
        rows, pos = _gather(self.m_off[idx], self.m_len[idx])
        cols = self.m_flat[pos]
        cols = np.where(flip[rows], al1s.MIRROR_MOVE[cols], cols)
        mask = np.zeros((b, NUM_MOVES), bool)
        mask[rows, cols] = True
        target = np.zeros((b, NUM_MOVES), np.float32)
        target[rows, cols] = self.pi[pos]
        target /= target.sum(axis=1, keepdims=True)
        return x, mask, target, self.value[idx]


# ----------------------------------------------------------------------------
# The network, many positions at once: forward pass and backpropagation
# ----------------------------------------------------------------------------
def loss_and_grads(P, x, mask, target, z):
    """AlphaZero's loss (z - v)^2 - pi . log p, averaged over the batch, and
    its gradient for every weight (the chain rule, layer by layer)."""
    b = len(z)
    a1 = x @ P['W1'] + P['b1']
    h1 = np.maximum(a1, 0)
    a2 = h1 @ P['W2'] + P['b2']
    h2 = np.maximum(a2, 0)
    logits = np.where(mask, h2 @ P['Wp'].T + P['bp'], -1e30)
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    p = e / e.sum(axis=1, keepdims=True)
    av = h2 @ P['Wv1'] + P['bv1']
    hv = np.maximum(av, 0)
    v = np.tanh(hv @ P['wv2'] + P['bv2'][0])

    logp = np.log(np.where(target > 0, p, 1.0))
    policy_loss = -float((target * logp).sum()) / b
    value_loss = float(((v - z) ** 2).mean())

    g = {}
    d_logits = (p - target) / b                      # softmax + cross-entropy
    g['Wp'] = d_logits.T @ h2
    g['bp'] = d_logits.sum(axis=0)
    d_h2 = d_logits @ P['Wp']
    d_out = 2 * (v - z) / b * (1 - v * v)            # squared error through tanh
    g['wv2'] = hv.T @ d_out
    g['bv2'] = np.array([d_out.sum()], np.float32)
    d_av = np.outer(d_out, P['wv2']) * (av > 0)
    g['Wv1'] = h2.T @ d_av
    g['bv1'] = d_av.sum(axis=0)
    d_h2 += d_av @ P['Wv1'].T
    d_a2 = d_h2 * (a2 > 0)
    g['W2'] = h1.T @ d_a2
    g['b2'] = d_a2.sum(axis=0)
    d_a1 = (d_a2 @ P['W2'].T) * (a1 > 0)
    g['W1'] = x.T @ d_a1
    g['b1'] = d_a1.sum(axis=0)
    return policy_loss, value_loss, g


class Trainer:
    """Adam with decoupled weight decay (AdamW)."""

    def __init__(self, params):
        self.P = {k: np.array(v, np.float32) for k, v in params.items()}
        self.m = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.t = 0

    def step(self, x, mask, target, z, lr):
        policy_loss, value_loss, g = loss_and_grads(self.P, x, mask, target, z)
        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        for k, grad in g.items():
            m, v = self.m[k], self.v[k]
            m *= 0.9
            m += 0.1 * grad
            v *= 0.999
            v += 0.001 * grad * grad
            if k[0] in 'Ww':
                self.P[k] *= 1 - lr * WEIGHT_DECAY
            self.P[k] -= (lr / c1) * m / (np.sqrt(v / c2) + 1e-8)
        return policy_loss, value_loss

    def losses(self, data, idx):
        """Average losses on samples idx, without training (no mirroring), and
        the entropy of the policy targets: the lowest possible policy loss."""
        rng = np.random.default_rng(0)
        pl = vl = h = 0.0
        for k in range(0, len(idx), 2048):
            part = idx[k:k + 2048]
            x, mask, target, z = data.batch(part, rng, mirror=False)
            p, v, _ = loss_and_grads(self.P, x, mask, target, z)
            pl += p * len(part)
            vl += v * len(part)
            h -= float((target * np.log(np.where(target > 0, target, 1.0))).sum())
        return pl / len(idx), vl / len(idx), h / len(idx)

    def save(self, path):
        """Write the network to `path`; True if it worked.

        On Windows another program (virus scanner, file indexer, the game)
        may hold the old file open for a moment, so replacing it is retried
        for about a minute before giving up (the network then stays in the
        .tmp.npz file and training goes on).
        """
        tmp = path + '.tmp.npz'
        np.savez(tmp, **self.P)
        for _ in range(30):
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                time.sleep(2)
        log(f'could not replace {path} (file in use); the network is in {tmp}')
        return False


# ----------------------------------------------------------------------------
# Playing games
# ----------------------------------------------------------------------------
def _descend(node, move):
    """The child of `node` after `move`, if the tree has it."""
    if node is None or node.moves is None or node.children is None:
        return None
    try:
        return node.children[node.moves.index(move)]
    except ValueError:
        return None


def play_game(nets, sims, rng, record=None, noise=False, temp_plies=0, resign=None,
              opening_plies=0):
    """One game between nets[RED] and nets[BLACK] (may be the same network).
    Returns (winner or None, reason, plies). With `record`, every position is
    appended as (side, inputs, move indices, visit distribution, root value)."""
    b = Board(xq.GameState())
    counts = {b.hash: 1}
    kept = [None, None]            # each side's tree after its own move
    low = [0, 0]
    last = None
    same = nets[RED] is nets[BLACK]
    for ply in range(MAX_GAME_PLIES):
        side = b.side
        if ply < opening_plies:                       # random opening, for variety
            moves = b.legal_moves()
            if not moves:
                return side ^ 1, 'no legal move', ply
            last = moves[rng.integers(len(moves))]
            b.make(last)
            counts[b.hash] = counts.get(b.hash, 0) + 1
            continue
        root = kept[side ^ 1] if same else _descend(kept[side], last)
        tree = MCTS(nets[side], b, root, fading=False)
        if tree.root.moves is None:
            return side ^ 1, 'no legal move', ply
        if b.clock >= al1s.NO_CAPTURE_DRAW:
            return None, '60 moves without capture', ply
        if counts[b.hash] >= 3:
            return al1s.repetition_result(b) + (ply,)
        if b.dead_draw():
            return None, 'no attacking pieces', ply
        if noise:
            tree.add_noise(rng=rng)
        tree.run(sims=max(sims - tree.root.visits, sims // 4))
        n = tree.visit_counts()
        i = tree.best_index(1.0 if ply < temp_plies else 0, rng=rng)
        best = tree.best_index(0)
        if record is not None:
            root_value = float(tree.root.W.sum() / tree.root.visits)
            record.append((side, features(b), move_indices(tree.root.moves, side),
                           n / n.sum(), root_value))
        if resign is not None:
            low[side] = low[side] + 1 if tree.move_value(best) < resign else 0
            if low[side] >= 2:
                return side ^ 1, 'resigned', ply
        last = tree.root.moves[i]
        kept[side] = tree.child(i)
        b.make(last)
        counts[b.hash] = counts.get(b.hash, 0) + 1
    return None, 'move limit', MAX_GAME_PLIES


def _worker_setup(seed):
    random.seed(seed)
    return np.random.default_rng(seed)


def warm_worker(args):
    """A.R.O.N.A. plays practice games and labels every position."""
    wid, seconds, depth, out_prefix, seed = args
    rng = _worker_setup(seed)
    deadline = time.time() + seconds
    rec, files, games, chunk = Recorder(), [], 0, 0
    while time.time() < deadline:
        game = xq.GameState()
        for ply in range(MAX_GAME_PLIES):
            if time.time() > deadline:
                break
            search = arona.Search(game, 1e9, depth)
            b = search.board
            moves = b.legal_moves()
            if (not moves or game.no_capture_plies >= xq.NO_CAPTURE_DRAW_PLIES
                    or game.position_counts.get(game.position_key(), 0) >= 3):
                break
            side = b.side
            scores = []
            for m in moves:
                b.make(m)
                scores.append(-search.search(depth - 1, -INF, INF, 1, b.in_check(side ^ 1)))
                b.unmake()
            s = np.clip(np.array(scores, np.float64), -3000, 3000)
            pi = np.exp((s - s.max()) / POLICY_TEMP_CP)
            pi /= pi.sum()
            best = max(scores)
            value = 1.0 if best >= MATE_BOUND else -1.0 if best <= -MATE_BOUND else \
                math.tanh(best / SCORE_SCALE)
            rec.add(features(b), move_indices(moves, side), pi, value)
            # Next move: mostly good ones, sometimes a weaker or random one.
            if rng.random() < 0.03:
                k = int(rng.integers(len(moves)))
            else:
                w = pi ** (1.0 if ply < 10 else 2.5)
                k = int(rng.choice(len(moves), p=w / w.sum()))
            game.make_move(move_to_tuple(moves[k]))
            if len(rec) >= 2000:
                files.append(f'{out_prefix}_{wid}_{chunk}.npz')
                rec.save(files[-1])
                rec, chunk = Recorder(), chunk + 1
        games += 1
    if len(rec):
        files.append(f'{out_prefix}_{wid}_{chunk}.npz')
        rec.save(files[-1])
    return files, games


def selfplay_worker(args):
    """AL-1S plays itself, AlphaZero style, and records every position."""
    wid, seconds, weights, sims, out_path, seed = args
    rng = _worker_setup(seed)
    net = Network.load(weights)
    deadline = time.time() + seconds
    rec = Recorder()
    stats = {'games': 0, 'red': 0, 'black': 0, 'draw': 0, 'plies': 0, 'resigned': 0}
    while time.time() < deadline:
        positions = []
        resign = None if rng.random() < NO_RESIGN_SHARE else RESIGN_VALUE
        winner, reason, plies = play_game((net, net), sims, rng, record=positions, noise=True,
                                          temp_plies=TEMP_PLIES, resign=resign)
        for side, feats, moves, pi, q in positions:
            z = 0.0 if winner is None else (1.0 if winner == side else -1.0)
            rec.add(feats, moves, pi, 0.5 * z + 0.5 * q)
        stats['games'] += 1
        stats['plies'] += plies
        stats['resigned'] += reason == 'resigned'
        stats['draw' if winner is None else ('red' if winner == RED else 'black')] += 1
    if len(rec):
        rec.save(out_path)
    return (out_path if len(rec) else None), stats


def match_worker(args):
    """Network A against network B; returns A's points (win 1, draw 0.5)."""
    game_ids, path_a, path_b, sims, seed = args
    rng = _worker_setup(seed)
    net_a, net_b = Network.load(path_a), Network.load(path_b)
    points = []
    for g in game_ids:
        a_side = RED if g % 2 == 0 else BLACK
        nets = (net_a, net_b) if a_side == RED else (net_b, net_a)
        opening = np.random.default_rng(1000 + g // 2)      # same opening for both colours
        winner, reason, plies = play_game(nets, sims, opening, temp_plies=0, opening_plies=2)
        points.append(0.5 if winner is None else float(winner == a_side))
    return points


class _Control:
    def __init__(self, level):
        self.level, self.info, self.cancelled = level, '', False


def arona_worker(args):
    """AL-1S against A.R.O.N.A.; returns AL-1S's points per game."""
    game_ids, weights, seconds, level, seed = args
    _worker_setup(seed)
    model = al1s.AL1S(weights, time_limit=seconds)
    opponent = arona.Arona()
    points = []
    for g in game_ids:
        al1s_side = xq.RED if g % 2 == 0 else xq.BLACK
        game = xq.GameState()
        opening = random.Random(1000 + g // 2)
        for _ in range(2):
            game.make_move(opening.choice(game.legal_moves()))
        while game.outcome() is None and len(game.history) < MAX_GAME_PLIES:
            if game.turn == al1s_side:      # full strength, `seconds` per move
                move = model.choose_move(game.copy(), _Control('EXPERT'))
            else:
                move = opponent.choose_move(game.copy(), _Control(level))
            game.make_move(move)
        result = game.outcome()
        winner = result.winner if result is not None else None
        points.append(0.5 if winner is None else float(winner == al1s_side))
    return points


# ----------------------------------------------------------------------------
# The training steps
# ----------------------------------------------------------------------------
def _pool(workers):
    # One BLAS thread per worker process: the workers already fill the CPU.
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    return mp.Pool(workers)


def warmstart(minutes, workers, depth=WARM_DEPTH, max_epochs=30):
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log(f'warm start: A.R.O.N.A. labels positions for {minutes} min with {workers} workers')
    with _pool(workers) as pool:
        jobs = [(w, minutes * 60, depth, os.path.join(OUT_DIR, f'warm_{stamp}'), 7919 * w + 1)
                for w in range(workers)]
        results = pool.map(warm_worker, jobs)
    log('games played:', sum(r[1] for r in results))
    files = sorted(glob.glob(os.path.join(OUT_DIR, 'warm_*.npz')))
    data = Dataset(files)
    log(f'{data.n:,} labelled positions in {len(files)} files')

    rng = np.random.default_rng(1)
    order = rng.permutation(data.n)
    n_val = max(1000, data.n // 30)
    val, train = order[:n_val], order[n_val:]
    trainer = Trainer(al1s.init_params(seed=1))
    best, best_params, bad = None, None, 0
    steps_per_epoch = max(1, len(train) // BATCH)
    for epoch in range(1, max_epochs + 1):
        lr = 1e-3 if epoch <= 10 else 5e-4 if epoch <= 20 else 2.5e-4
        perm = rng.permutation(train)
        for s in range(steps_per_epoch):
            idx = perm[s * BATCH:(s + 1) * BATCH]
            trainer.step(*data.batch(idx, rng), lr)
        pl, vl, h = trainer.losses(data, val)
        log(f'epoch {epoch}: validation policy loss {pl:.3f} (lowest possible {h:.3f}), '
            f'value loss {vl:.4f}')
        total = pl + vl
        if best is None or total < best - 1e-3:
            best, bad = total, 0
            best_params = {k: v.copy() for k, v in trainer.P.items()}
        else:
            bad += 1
            if bad >= 3:
                break
    trainer.P = best_params
    trainer.save(WARM_WEIGHTS)
    trainer.save(WEIGHTS)
    log('warm-start network saved to', WEIGHTS)


def selfplay(minutes, workers, gen_minutes=10, sims=SELFPLAY_SIMS, window=300_000,
             warm_share=0.25):
    os.makedirs(OUT_DIR, exist_ok=True)
    end = time.time() + minutes * 60
    net = Network.load(WEIGHTS)
    if net.kind != 'mlp':
        raise SystemExit('al1s_weights.npz holds the bigger network: train it with train_al1s_gpu.py')
    trainer = Trainer(net.params)
    warm_files = sorted(glob.glob(os.path.join(OUT_DIR, 'warm_*.npz')))
    warm = Dataset(warm_files) if warm_files else None
    rng = np.random.default_rng(int(time.time()))
    generation = len(glob.glob(os.path.join(OUT_DIR, 'net_gen_*.npz')))
    current = WEIGHTS                # the newest network; the workers play with it
    while time.time() + 120 < end:
        generation += 1
        play_seconds = min(gen_minutes * 60, end - time.time() - 90)
        with _pool(workers) as pool:
            jobs = [(w, play_seconds, current, sims,
                     os.path.join(OUT_DIR, f'sp_{generation:03d}_{w}.npz'),
                     generation * 101 + w) for w in range(workers)]
            results = pool.map(selfplay_worker, jobs)
        st = {k: sum(r[1][k] for r in results) for k in results[0][1]}
        log(f'generation {generation}: {st["games"]} games, red {st["red"]}, black '
            f'{st["black"]}, draw {st["draw"]}, resigned {st["resigned"]}, '
            f'average {st["plies"] / max(1, st["games"]):.0f} plies')

        # Train on the newest self-play positions (plus some warm-start ones).
        files = sorted(glob.glob(os.path.join(OUT_DIR, 'sp_*.npz')), reverse=True)
        chosen, total = [], 0
        for f in files:
            if total >= window:
                break
            n = len(np.load(f)['value'])
            chosen.append(f)
            total += n
        data = Dataset(chosen)
        new = sum(len(np.load(r[0])['value']) for r in results if r[0])
        steps = max(200, min(2000, 4 * new // BATCH))
        sp_batch = BATCH if warm is None else int(BATCH * (1 - warm_share))
        pl = vl = 0.0
        for s in range(steps):
            trainer_step = data.batch(rng.integers(data.n, size=sp_batch), rng)
            if warm is not None:
                w = warm.batch(rng.integers(warm.n, size=BATCH - sp_batch), rng)
                trainer_step = tuple(np.concatenate(pair) for pair in zip(trainer_step, w))
            p, v = trainer.step(*trainer_step, 3e-4)
            pl, vl = pl + p, vl + v
        log(f'  trained {steps} steps on {data.n:,} self-play positions ({new:,} new): '
            f'policy loss {pl / steps:.3f}, value loss {vl / steps:.4f}')
        checkpoint = os.path.join(OUT_DIR, f'net_gen_{generation:03d}.npz')
        if trainer.save(checkpoint):
            current = checkpoint
        trainer.save(WEIGHTS)


def match(path_a, path_b, games, sims, workers):
    ids = list(range(games))
    with _pool(workers) as pool:
        parts = pool.map(match_worker, [(ids[w::workers], path_a, path_b, sims, w)
                                        for w in range(workers)])
    points = [p for part in parts for p in part]
    score = sum(points) / len(points)
    log(f'match {os.path.basename(path_a)} vs {os.path.basename(path_b)}, {sims} simulations: '
        f'{points.count(1.0)} wins, {points.count(0.5)} draws, {points.count(0.0)} losses '
        f'-> {score:.0%}')
    return score


def vs_arona(level, games, seconds, workers, weights=WEIGHTS):
    ids = list(range(games))
    with _pool(workers) as pool:
        parts = pool.map(arona_worker, [(ids[w::workers], weights, seconds, level, w)
                                        for w in range(workers)])
    points = [p for part in parts for p in part]
    log(f'AL-1S ({seconds:g} s per move) vs A.R.O.N.A. {level}: {points.count(1.0)} wins, '
        f'{points.count(0.5)} draws, {points.count(0.0)} losses -> '
        f'{sum(points) / len(points):.0%}')


def main():
    ap = argparse.ArgumentParser(description='Train the AL-1S network.')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('all')
    a.add_argument('--warm', type=float, default=50)
    a.add_argument('--selfplay', type=float, default=100)
    w = sub.add_parser('warmstart')
    w.add_argument('--minutes', type=float, default=50)
    w.add_argument('--depth', type=int, default=WARM_DEPTH)
    s = sub.add_parser('selfplay')
    s.add_argument('--minutes', type=float, default=100)
    s.add_argument('--sims', type=int, default=SELFPLAY_SIMS)
    s.add_argument('--gen-minutes', type=float, default=10)
    m = sub.add_parser('match')
    m.add_argument('--a', default=WEIGHTS)
    m.add_argument('--b', default=WARM_WEIGHTS)
    m.add_argument('--games', type=int, default=40)
    m.add_argument('--sims', type=int, default=400)
    r = sub.add_parser('arona')
    r.add_argument('--level', default='BASIC', choices=list(arona.LEVELS))
    r.add_argument('--games', type=int, default=10)
    r.add_argument('--seconds', type=float, default=0.5)
    args = ap.parse_args()

    if args.cmd == 'warmstart':
        warmstart(args.minutes, args.workers, args.depth)
    elif args.cmd == 'selfplay':
        selfplay(args.minutes, args.workers, args.gen_minutes, args.sims)
    elif args.cmd == 'match':
        match(args.a, args.b, args.games, args.sims, args.workers)
    elif args.cmd == 'arona':
        vs_arona(args.level, args.games, args.seconds, args.workers)
    else:
        warmstart(args.warm, args.workers)
        selfplay(args.selfplay, args.workers)
        # Keep the self-play network only if it is not weaker than the warm start.
        score = match(WEIGHTS, WARM_WEIGHTS, 40, 400, args.workers)
        if score < 0.45:
            shutil.copyfile(WARM_WEIGHTS, WEIGHTS)
            log('self-play network was weaker; kept the warm-start network')
        else:
            log('kept the self-play network')


if __name__ == '__main__':
    main()
