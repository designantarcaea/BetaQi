"""
train_al1s_gpu.py - trains AL-1S's bigger network on an NVIDIA GPU with PyTorch.

Run it on the PC with the GPU, in the BetaQi folder:

    python train_al1s_gpu.py speed                   # 2-minute test: is the GPU used? how fast?
    python train_al1s_gpu.py all --until 08:00       # everything: pretrain, self-play until 08:00, test
    python train_al1s_gpu.py pretrain                # step 1 only
    python train_al1s_gpu.py selfplay --until 08:00  # step 2 only (goes on from the last checkpoint)
    python train_al1s_gpu.py match --a A.npz --b B.npz   # two networks play each other (CPU)

If it stops (Ctrl+C, sleep, power cut), run the same command again: it goes
on from the last checkpoint and loses at most the current generation.

Learning rate (--lr, self-play only; default 2e-4). When newer networks stop
beating older ones, lower it, for example
    python train_al1s_gpu.py all --until 06:50 --lr 5e-5
Smaller steps let the network settle closer to the best weights instead of
jumping around them; AlphaZero lowered its learning rate three times, by 10x
each time. Each run's learning rate is written in log.txt.

Endgames (--endgames, self-play only; default 0 = off since 2026-12-09).
Games from the start position rarely reach simple endgames, so the network
once did not know how to finish them (for example 炮仕 against a bare
General). With --endgames 0.25 a quarter of the self-play games starts
instead from a random legal endgame from ENDGAMES: known wins (车 vs 士象,
马/兵/炮仕 vs a bare General, 双车/车马/车炮 vs 士象全, ...) and known draws, so
it learns which is which and, with the 60-move rule, that wandering about
ends in a draw. Generations 102-141 were trained that way. It is off now:
the endgame tablebases and 名もなき神々の王女 (A.R.O.N.A. in the endgame) take
care of endgames, so all self-play time goes to the opening and middlegame.

Endgame tablebases (--tablebase, self-play only; default: the tablebases/
folder, if tablebase.py has built tables there). As in Leela Chess Zero, a
self-play game ends as soon as it reaches a position that is in a table,
with the table's exact result: a won endgame counts as won even when the
network would not yet know how to finish it, so the positions before it
learn the right value. From that position the table's perfect play (to the
mate in a won endgame; only the position itself in a drawn one) is added to
the training data, with the perfect moves as the policy target and the exact
result as the value, so the network also learns those endgames themselves.
Use --tablebase none for the old behaviour.

Setting up the GPU PC (once)
    1. Python 3.12 from python.org (tick "Add python.exe to PATH").
    2. python -m pip install numpy
    3. PyTorch with CUDA: copy the command from https://pytorch.org/get-started/locally/
       (Stable, Windows, Pip, Python, the newest CUDA). RTX 50-series GPUs need
       CUDA 12.8 or newer, for example
           python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    4. Check:
           python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
       must print True and the GPU's name.
    5. Run "speed" first. "all processes together about N simulations/s" should be
       far above the 7,000 of the small network on 2 CPU cores. More processes
       (--workers) help until the GPU or the CPU is full.

The network (AlphaZero's design, made smaller to fit one laptop)
    input   15 planes of 10 x 9: 14 piece planes, seen from the side to move,
            and one plane of ones (so the convolutions can see the board edge)
    tower   a 3x3 convolution, then 8 residual blocks of two 3x3 convolutions
            with 96 channels, batch normalisation and ReLU
    policy  a 3x3 convolution, then on every square a logit for each of 52
            move types (al1s.MOVE_TYPE), like AlphaZero's 73 move planes
    value   a 1x1 convolution to 4 planes, 128 hidden units, tanh

Step 1, pretraining. The network first learns from the games that already
exist in al1s_training/ (made by train_al1s.py): A.R.O.N.A.'s scored positions
and about 16,000 self-play games of the small network. This replaces a slow
start from random play.

Step 2, self-play, as in AlphaZero. Several processes play many games at the
same time, all night without a break; whenever every game has walked down
its search tree to a new position, the GPU evaluates all those positions in
one batch. Every move gets SIMS simulations; Dirichlet noise at the root;
the first 20 moves are chosen in proportion to the visits; hopeless games
are resigned (except a share of them, to check that resigning is safe).
Every 10 minutes (a "generation") the processes hand over the games they
finished, and the network trains on the newest positions while they go on
playing; then they switch to the new network:
    loss = (target value - v)^2 - pi . log p      (+ weight decay)
with pi = the visit counts of the search, target value = (z + q) / 2,
z = the game result, q = the search's own estimate.

Files (in al1s_training_gpu/)
    log.txt          what happened, with losses and speed
    checkpoint.pt    network + optimiser, for going on later
    al1s_v2.npz      the newest network in the game's numpy format
    net_gen_XXX.npz  the network after each generation
    sp_XXX_W.npz     self-play data
al1s_v2.npz is not installed automatically. Copy it over al1s_weights.npz
only after it has proved stronger than the network in use.
"""

import argparse
import datetime
import gc
import glob
import math
import multiprocessing as mp
import os
import queue
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import al1s
import tablebase
import train_al1s
import xiangqi as xq
from al1s import MCTS, MOVE_FROM, MOVE_TYPE, NUM_MOVE_TYPES, features, move_indices
from arona import Board, RED
from train_al1s import Dataset, Recorder

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_DIR = os.path.join(HERE, 'al1s_training')        # games of the small network (step 1 data)
OUT_DIR = os.path.join(HERE, 'al1s_training_gpu')    # may be changed with --out

BLOCKS = 8
CHANNELS = 96
SIMS = 400                    # simulations per self-play move
TEMP_PLIES = 20               # moves picked at random by visit count before this ply
RESIGN_VALUE = -0.92          # resign when the best move is worth less, twice in a row
NO_RESIGN_SHARE = 0.2         # ... except in this share of games
MAX_GAME_PLIES = train_al1s.MAX_GAME_PLIES
BATCH = 1024                  # training batch
WINDOW = 1_500_000            # train on the newest this many self-play positions
SAMPLE_RATIO = 4              # each new position is used about this often in training
GEN_MINUTES = 10
LR_PRETRAIN = 1e-3
LR_SELFPLAY = 2e-4            # default of --lr
WEIGHT_DECAY = 1e-2
ENDGAME_SHARE = 0.0           # default of --endgames: self-play games that start in an endgame
ENDGAME_TEMP_PLIES = 4        # an endgame game picks moves by visit count only this long
# Endgames for self-play: (pieces of the stronger side, pieces of the weaker
# side), Generals not written. Known wins and known draws are both here, so the
# network learns which is which, and how to win the won ones within the
# 60-move rule. The stronger side also gets some of its own Advisors/Elephants.
ENDGAMES = [
    ('R', ''), ('R', 'AA'), ('R', 'BB'), ('R', 'N'), ('R', 'C'), ('R', 'AB'), ('R', 'AABB'),
    ('N', ''), ('P', ''), ('CA', ''), ('C', 'A'), ('N', 'AA'), ('N', 'BB'), ('P', 'A'),
    ('PP', 'AA'), ('PP', 'AABB'), ('PPP', 'AABB'), ('NP', 'AB'), ('NP', 'AABB'), ('CP', 'AA'),
    ('CP', 'AABB'), ('RR', 'AABB'), ('RN', 'AABB'), ('RC', 'AABB'), ('RP', 'AABB'),
    ('RPP', 'AABB'), ('NN', 'AABB'), ('NC', 'AABB'), ('CC', 'AABB'), ('R', 'NAABB'),
    ('R', 'CAABB'), ('R', 'PAABB'), ('RN', 'RAABB'), ('RC', 'RAABB'), ('RP', 'RAABB'),
    ('RN', 'NAABB'), ('RC', 'CAABB'), ('NC', 'NAABB'),
]


def out(name):
    return os.path.join(OUT_DIR, name)


def log(*parts):
    line = time.strftime('%H:%M:%S ') + ' '.join(str(p) for p in parts)
    print(line, flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out('log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def replace_file(tmp, path):
    """os.replace, retried for a while: on Windows a virus scanner or the
    game may hold the old file open for a moment."""
    for _ in range(30):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:
            time.sleep(2)
    log(f'could not replace {path} (file in use); the new file is {tmp}')
    return False


# ----------------------------------------------------------------------------
# The network
# ----------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class AL1SNet(nn.Module):
    """Input (batch, 14, 10, 9) piece planes; output the 2138 move logits
    (al1s.MOVES order) and the value in [-1, 1]."""

    def __init__(self, blocks=BLOCKS, channels=CHANNELS):
        super().__init__()
        self.blocks, self.channels = blocks, channels
        c = channels
        self.stem = nn.Conv2d(al1s.INPUT_PLANES, c, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(c)
        self.tower = nn.Sequential(*[ResBlock(c) for _ in range(blocks)])
        self.pol_conv = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.pol_bn = nn.BatchNorm2d(c)
        self.pol_out = nn.Conv2d(c, NUM_MOVE_TYPES, 1)
        self.val_conv = nn.Conv2d(c, 4, 1, bias=False)
        self.val_bn = nn.BatchNorm2d(4)
        self.val_fc1 = nn.Linear(4 * 90, 128)
        self.val_fc2 = nn.Linear(128, 1)
        # the logit of move i is plane MOVE_TYPE[i] at square MOVE_FROM[i]
        self.register_buffer('gather', torch.from_numpy(MOVE_TYPE * 90 + MOVE_FROM), persistent=False)
        self.channels_last = False

    def forward(self, x14):
        ones = torch.ones_like(x14[:, :1])
        x = torch.cat([x14, ones], dim=1)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        h = F.relu(self.stem_bn(self.stem(x)))
        h = self.tower(h)
        p = F.relu(self.pol_bn(self.pol_conv(h)))
        logits = self.pol_out(p).flatten(1)[:, self.gather]
        v = F.relu(self.val_bn(self.val_conv(h))).flatten(1)
        v = torch.tanh(self.val_fc2(F.relu(self.val_fc1(v)))).squeeze(1)
        return logits, v


def new_optimizer(model, lr):
    """AdamW; no weight decay on biases and batch-norm parameters."""
    decay = [p for n, p in model.named_parameters() if p.dim() > 1]
    rest = [p for n, p in model.named_parameters() if p.dim() <= 1]
    return torch.optim.AdamW([{'params': decay, 'weight_decay': WEIGHT_DECAY},
                              {'params': rest, 'weight_decay': 0.0}], lr=lr)


def export_npz(model, path):
    """Save the network in the format al1s.ResNetwork reads: batch
    normalisation folded into the convolutions, arrays channels last."""
    m = AL1SNet(model.blocks, model.channels)
    m.load_state_dict({k: v.detach().float().cpu() for k, v in model.state_dict().items()})
    m.eval()

    def fold(conv, bn):
        scale = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
        w = conv.weight.detach().double() * scale[:, None, None, None]
        b = bn.bias.detach().double() - bn.running_mean.double() * scale
        return w, b

    def conv3(w):            # (out, in, 3, 3) -> (9 * in, out), rows (dy, dx, in)
        return w.permute(2, 3, 1, 0).reshape(-1, w.shape[0]).numpy().astype(np.float32)

    arrays = {'kind': np.array('resnet'), 'blocks': np.array(m.blocks),
              'channels': np.array(m.channels)}
    w, b = fold(m.stem, m.stem_bn)
    arrays['stem_w'], arrays['stem_b'] = conv3(w), b.numpy().astype(np.float32)
    res_w, res_b = [], []
    for block in m.tower:
        for conv, bn in ((block.conv1, block.bn1), (block.conv2, block.bn2)):
            w, b = fold(conv, bn)
            res_w.append(conv3(w))
            res_b.append(b.numpy().astype(np.float32))
    arrays['res_w'], arrays['res_b'] = np.stack(res_w), np.stack(res_b)
    w, b = fold(m.pol_conv, m.pol_bn)
    arrays['pol_w'], arrays['pol_b'] = conv3(w), b.numpy().astype(np.float32)
    arrays['pol_out_w'] = m.pol_out.weight.detach()[:, :, 0, 0].T.numpy().astype(np.float32)
    arrays['pol_out_b'] = m.pol_out.bias.detach().numpy().astype(np.float32)
    w, b = fold(m.val_conv, m.val_bn)
    arrays['val_w'] = w[:, :, 0, 0].T.numpy().astype(np.float32)          # (channels, 4)
    arrays['val_b'] = b.numpy().astype(np.float32)
    # torch flattens the 4 value planes as (plane, square), numpy as (square, plane)
    fc1 = m.val_fc1.weight.detach().view(128, 4, 90).permute(2, 1, 0).reshape(360, 128)
    arrays['val_fc1_w'] = fc1.numpy().astype(np.float32)
    arrays['val_fc1_b'] = m.val_fc1.bias.detach().numpy().astype(np.float32)
    arrays['val_fc2_w'] = m.val_fc2.weight.detach()[0].numpy().astype(np.float32)
    arrays['val_fc2_b'] = m.val_fc2.bias.detach().numpy().astype(np.float32)
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arrays)
    return replace_file(tmp, path)


def check_export(model, path, data, n=64):
    """Largest difference between PyTorch and the exported numpy network on
    n positions (should be about 1e-5)."""
    net = al1s.load_network(path)
    rng = np.random.default_rng(1)
    idx = rng.choice(data.n, size=min(n, data.n), replace=False)
    x, mask, _, _ = data.batch(idx, rng, mirror=False)
    m = AL1SNet(model.blocks, model.channels)
    m.load_state_dict({k: v.detach().float().cpu() for k, v in model.state_dict().items()})
    m.eval()
    with torch.no_grad():
        logits, v = m(torch.from_numpy(x).view(-1, 14, 10, 9))
    worst = 0.0
    for k in range(len(idx)):
        feats = np.flatnonzero(x[k])
        moves = np.flatnonzero(mask[k])
        p_np, v_np = net.evaluate_encoded(feats, moves)
        p_t = torch.softmax(logits[k, moves], 0).numpy()
        worst = max(worst, float(np.abs(p_np - p_t).max()), abs(v_np - float(v[k])))
    return worst


# ----------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------
def save_checkpoint(model, opt, generation, extra=None):
    state = {'blocks': model.blocks, 'channels': model.channels, 'model': model.state_dict(),
             'optimizer': opt.state_dict(), 'generation': generation}
    state.update(extra or {})
    tmp = out('checkpoint.pt.tmp')
    torch.save(state, tmp)
    replace_file(tmp, out('checkpoint.pt'))


def load_checkpoint(device):
    """(model, optimizer, generation) from checkpoint.pt, or None."""
    if not os.path.exists(out('checkpoint.pt')):
        return None
    state = torch.load(out('checkpoint.pt'), map_location=device, weights_only=False)
    model = AL1SNet(state['blocks'], state['channels']).to(device)
    model.load_state_dict(state['model'])
    opt = new_optimizer(model, LR_SELFPLAY)
    opt.load_state_dict(state['optimizer'])
    return model, opt, state['generation']


def save_for_workers(model, path):
    tmp = path + '.tmp'
    torch.save({'blocks': model.blocks, 'channels': model.channels,
                'model': {k: v.detach().cpu() for k, v in model.state_dict().items()}}, tmp)
    replace_file(tmp, path)


# ----------------------------------------------------------------------------
# Training on a GPU
# ----------------------------------------------------------------------------
def train_dtype(device):
    if device.type == 'cuda' and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


def losses(model, batch, device, dtype):
    x, mask, target, z = (torch.from_numpy(a).to(device, non_blocking=True) for a in batch)
    with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
        logits, v = model(x.view(-1, 14, 10, 9))
    logits = logits.float().masked_fill(~mask, -1e9)
    logp = F.log_softmax(logits, dim=1)
    policy = -(target * logp).sum(1).mean()
    value = F.mse_loss(v.float(), z)
    correct = (logits.argmax(1) == target.argmax(1)).float().mean()
    return policy, value, correct


def train_steps(model, opt, data, steps, lr_at, device, rng):
    """`steps` training steps on random batches of `data`; lr_at(step) gives
    the learning rate. Returns the average policy and value loss."""
    model.train()
    dtype = train_dtype(device)
    pl = vl = 0.0
    for s in range(steps):
        for group in opt.param_groups:
            group['lr'] = lr_at(s)
        batch = data.batch(rng.integers(data.n, size=BATCH), rng)
        policy, value, _ = losses(model, batch, device, dtype)
        opt.zero_grad(set_to_none=True)
        (policy + value).backward()
        opt.step()
        pl += policy.detach().item()
        vl += value.detach().item()
    model.eval()
    return pl / max(steps, 1), vl / max(steps, 1)


def evaluate(model, data, idx, device):
    """Policy loss, value loss and how often the network's favourite move is
    the target's favourite, on samples idx (no training)."""
    model.eval()
    rng = np.random.default_rng(0)
    pl = vl = acc = 0.0
    with torch.no_grad():
        for k in range(0, len(idx), BATCH):
            part = idx[k:k + BATCH]
            policy, value, correct = losses(model, data.batch(part, rng, mirror=False), device,
                                            train_dtype(device))
            pl += float(policy) * len(part)
            vl += float(value) * len(part)
            acc += float(correct) * len(part)
    return pl / len(idx), vl / len(idx), acc / len(idx)


def pretrain(device, epochs, max_positions=None):
    files = (sorted(glob.glob(os.path.join(OLD_DIR, 'warm_*.npz')))
             + sorted(glob.glob(os.path.join(OLD_DIR, 'sp_*.npz'))))
    model = AL1SNet(ARGS.blocks, ARGS.channels).to(device)
    opt = new_optimizer(model, LR_PRETRAIN)
    if not files:
        log(f'no earlier games in {OLD_DIR}: self-play starts from random weights')
        save_checkpoint(model, opt, 0, {'pretrained': False})
        return
    log(f'pretraining on the games in {OLD_DIR} ({len(files)} files)')
    data = Dataset(files)
    rng = np.random.default_rng(0)
    order = rng.permutation(data.n)
    if max_positions:
        order = order[:max_positions]
    n_val = max(256, len(order) // 50)
    val, train = order[:n_val], order[n_val:]
    log(f'{data.n:,} positions; {len(train):,} for training, {n_val:,} for checking')
    steps_per_epoch = max(1, len(train) // BATCH)
    total = epochs * steps_per_epoch
    lr_at = lambda s: LR_PRETRAIN * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / total)))
    done = 0
    for epoch in range(1, epochs + 1):
        model.train()
        dtype = train_dtype(device)
        pl = vl = 0.0
        perm = rng.permutation(train)
        for s in range(steps_per_epoch):
            for group in opt.param_groups:
                group['lr'] = lr_at(done)
            batch = data.batch(perm[s * BATCH:(s + 1) * BATCH], rng)
            policy, value, _ = losses(model, batch, device, dtype)
            opt.zero_grad(set_to_none=True)
            (policy + value).backward()
            opt.step()
            pl += policy.detach().item()
            vl += value.detach().item()
            done += 1
        vp, vv, acc = evaluate(model, data, val, device)
        log(f'epoch {epoch}/{epochs}: training policy loss {pl / steps_per_epoch:.3f}, '
            f'value loss {vl / steps_per_epoch:.4f} | checking: policy loss {vp:.3f}, '
            f'value loss {vv:.4f}, same favourite move {acc:.0%}')
    save_checkpoint(model, opt, 0, {'pretrained': True})
    export_npz(model, out('net_pretrained.npz'))
    export_npz(model, out('al1s_v2.npz'))
    log(f'pretrained network saved; numpy copy differs from PyTorch by at most '
        f'{check_export(model, out("al1s_v2.npz"), data):.1e}')


# ----------------------------------------------------------------------------
# Self-play: many games per process, their positions evaluated in batches
# ----------------------------------------------------------------------------
def random_endgame(rng, tries=1000):
    """A random legal endgame position from ENDGAMES (either colour may be the
    stronger side, and either may be to move), as an xq.GameState."""
    strong_pieces, weak_pieces = ENDGAMES[rng.integers(len(ENDGAMES))]
    strong_pieces += ''.join(k for k in 'AABB' if rng.random() < 0.6)
    for _ in range(tries):
        strong = xq.RED if rng.random() < 0.5 else xq.BLACK
        weak = xq.opponent(strong)
        board = [[None] * xq.COLS for _ in range(xq.ROWS)]
        ok = True
        for side, pieces in ((strong, 'K' + strong_pieces), (weak, 'K' + weak_pieces)):
            for kind in pieces:
                piece = side + kind
                points = [(r, c) for r in range(xq.ROWS) for c in range(xq.COLS)
                          if board[r][c] is None and xq.can_stand(piece, r, c)
                          and xq.placement_problem(board, piece, r, c) is None]
                if not points:
                    ok = False
                    break
                r, c = points[rng.integers(len(points))]
                board[r][c] = piece
            if not ok:
                break
        if not ok:
            continue
        turn = xq.RED if rng.random() < 0.5 else xq.BLACK
        if xq.setup_problems(board, turn):
            continue
        game = xq.GameState(board, turn)
        if game.outcome() is None:
            return game
    return xq.GameState()                # (never seen: fall back to the normal start)


class SelfPlayGame:
    """One self-play game, played one simulation at a time; from the start
    position, or from `start` (an xq.GameState, e.g. a random endgame).
    tables: a tablebase.Tablebase to end the game with (or None)."""

    def __init__(self, rng, sims, start=None, tables=None):
        self.rng = rng
        self.sims = sims
        self.tables = tables
        self.table_positions = 0         # training examples from the tables
        self.endgame = start is not None
        self.temp_plies = ENDGAME_TEMP_PLIES if self.endgame else TEMP_PLIES
        self.board = Board(start if start is not None else xq.GameState())
        self.counts = {self.board.hash: 1}
        self.kept = None                 # the tree below the last move (the same network plays both sides)
        self.low = [0, 0]
        self.resign = None if rng.random() < NO_RESIGN_SHARE else RESIGN_VALUE
        self.positions = []              # (side, inputs, move indices, visit distribution, root value)
        self.ply = 0
        self.tree = None
        self.result = None               # (winner or None, reason) once the game is over

    def start_move(self):
        b = self.board
        if self.ply >= MAX_GAME_PLIES:
            self.result = (None, 'move limit')
        elif b.clock >= al1s.NO_CAPTURE_DRAW:
            self.result = (None, 'no capture')
        elif self.counts[b.hash] >= 3:
            self.result = al1s.repetition_result(b)       # perpetual check loses
        elif b.dead_draw():
            self.result = (None, 'no attacking pieces')
        elif self.tables is not None and self.adjudicate():
            pass                                          # the tables know the result
        else:
            self.tree = MCTS(None, b, self.kept, expand_root=False, fading=False)
            self.target = max(self.sims - self.tree.root.visits, self.sims // 4)
            self.done = 0
            self.noised = False
            if self.tree.root.moves is not None:     # a kept tree: noise right away
                self.tree.add_noise(rng=self.rng)
                self.noised = True

    def adjudicate(self):
        """If the position is in an endgame table (and a mate there comes
        before the 60-move rule), end the game with the table's result and
        add the table's perfect play from here as training examples: the
        perfect moves share the policy target, the value is the exact result.
        In a won endgame both sides play on perfectly to the mate; in a drawn
        one only this position is added. Returns True if the game ended."""
        b = self.board
        if b.phase > 2:                                   # more than one attacking piece
            return False
        hit = self.tables.probe_board(b)
        if hit is None or (hit[0] != tablebase.DRAW and b.clock + hit[1] >= al1s.NO_CAPTURE_DRAW):
            return False
        result, plies = hit
        winner = (None if result == tablebase.DRAW
                  else b.side if result == tablebase.WIN else b.side ^ 1)
        self.result = (winner, 'tablebase')
        for _ in range(plies + 1):
            scored = self.tables.move_scores(b)
            if not scored:
                break                                     # mated (or a table is missing)
            top = max(s for s, _ in scored)
            best = [m for s, m in scored if s == top]
            side = b.side
            z = 0.0 if winner is None else (1.0 if winner == side else -1.0)
            pi = np.array([s == top for s, _ in scored], np.float32) / len(best)
            self.positions.append((side, features(b), move_indices([m for _, m in scored], side),
                                   pi, z))                # (value target = (z + z) / 2 = z)
            self.table_positions += 1
            if winner is None:
                break
            b.make(best[self.rng.integers(len(best))])
        return True

    def after_simulation(self):
        t = self.tree
        root = t.root
        if root.terminal is not None:            # no legal move at the root: lost
            self.result = (self.board.side ^ 1, 'no legal move')
            return
        if not self.noised and root.moves is not None:
            t.add_noise(rng=self.rng)            # Dirichlet noise, once the root is expanded
            self.noised = True
        self.done += 1
        if self.done >= self.target and root.N is not None:
            self.play_move()

    def play_move(self):
        t, b = self.tree, self.board
        side = b.side
        n = t.visit_counts()
        i = t.best_index(1.0 if self.ply < self.temp_plies else 0, rng=self.rng)
        best = t.best_index(0)
        root_value = float(t.root.W.sum() / t.root.visits)
        self.positions.append((side, features(b), move_indices(t.root.moves, side),
                               n / n.sum(), root_value))
        if self.resign is not None:
            self.low[side] = self.low[side] + 1 if t.move_value(best) < self.resign else 0
            if self.low[side] >= 2:
                self.result = (side ^ 1, 'resigned')
                return
        move = t.root.moves[i]
        self.kept = t.child(i)
        b.make(move)
        self.counts[b.hash] = self.counts.get(b.hash, 0) + 1
        self.ply += 1
        self.tree = None


class BatchEvaluator:
    """Evaluates the leaves of many games in one network call. The batch is
    always padded to the same size, so cuDNN tunes itself only once."""

    def __init__(self, model, device, size):
        self.model, self.device, self.size = model, device, size
        with torch.inference_mode():
            self.x = torch.zeros((size, 14 * 90), device=device)
        self.half = device.type == 'cuda'

    def __call__(self, leaves):
        n = len(leaves)
        feats = [leaf[3] for leaf in leaves]
        idx = [leaf[4] for leaf in leaves]
        rows = np.repeat(np.arange(n), [len(f) for f in feats])
        cols = np.concatenate([np.asarray(f, np.int64) for f in feats])
        lens = [len(i) for i in idx]
        pad = np.zeros((n, max(lens)), np.int64)
        for k, i in enumerate(idx):
            pad[k, :len(i)] = i
        dev = self.device
        with torch.inference_mode():
            self.x.zero_()
            self.x[torch.from_numpy(rows).to(dev), torch.from_numpy(cols).to(dev)] = 1
            with torch.autocast(dev.type, dtype=torch.float16, enabled=self.half):
                logits, v = self.model(self.x.view(self.size, 14, 10, 9))
            g = logits[:n].gather(1, torch.from_numpy(pad).to(dev)).float().cpu().numpy()
            v = v[:n].float().cpu().numpy()
        results = []
        for k in range(n):
            l = g[k, :lens[k]]
            l = np.exp(l - l.max())
            results.append((l / l.sum(), float(v[k])))
        return results


def load_model(path, device):
    state = torch.load(path, map_location='cpu', weights_only=False)
    model = AL1SNet(state['blocks'], state['channels'])
    model.load_state_dict(state['model'])
    model.to(device).eval()
    if device.type == 'cuda':
        model.to(memory_format=torch.channels_last)
        model.channels_last = True
    return model


def new_stats():
    return {'games': 0, 'red': 0, 'black': 0, 'draw': 0, 'plies': 0, 'resigned': 0,
            'endgames': 0, 'endgame_draws': 0, 'tablebase': 0, 'table_positions': 0,
            'sims': 0, 'evals': 0, 'calls': 0}


def selfplay_worker(wid, seed, net_path, sims, games, device_str, workers, out_dir, prefix,
                    flush_gen, net_version, stop, results, endgame_share=0.0, tables_dir=None):
    """One self-play process. It plays `games` games at a time without a
    break until `stop` is set, so a game may go on across generations
    (as in AlphaZero, where self-play never waits for training).
    When the main process raises flush_gen, it saves the games finished
    since the last time to PREFIX_GEN_WID.npz and reports on `results`;
    when net_version changes, it loads the newest network from net_path.
    tables_dir: endgame tablebases that end games (see adjudicate), or None."""
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)
    random.seed(seed)
    device = torch.device(device_str)
    model = load_model(net_path, device)
    version = net_version.value
    evaluator = BatchEvaluator(model, device, games)
    tables = tablebase.Tablebase(tables_dir) if tables_dir else None
    rec, stats = Recorder(), new_stats()
    done_gen = flush_gen.value
    last_flush = time.time()
    next_report = last_flush + 60
    def new_game():
        start = random_endgame(rng) if rng.random() < endgame_share else None
        return SelfPlayGame(rng, sims, start, tables)

    slots = [new_game() for _ in range(games)]
    tick = 0
    while True:
        tick += 1
        if tick % 10 == 0:
            if stop.is_set():
                return
            if flush_gen.value != done_gen:
                done_gen = flush_gen.value
                path = os.path.join(out_dir, f'{prefix}_{done_gen:03d}_{wid}.npz')
                if len(rec):
                    rec.save(path)
                else:
                    path = None
                stats['seconds'] = time.time() - last_flush
                results.put((wid, done_gen, path, stats))
                rec, stats, last_flush = Recorder(), new_stats(), time.time()
            if net_version.value != version:
                version = net_version.value
                state = torch.load(net_path, map_location='cpu', weights_only=False)
                model.load_state_dict(state['model'])
            if wid == 0 and time.time() > next_report:
                rate = stats['sims'] / max(1e-9, time.time() - last_flush)
                print(f'{time.strftime("%H:%M:%S")}   worker 0: {stats["games"]} games finished '
                      f'this generation, {rate:,.0f} simulations/s (all {workers} processes '
                      f'together about {rate * workers:,.0f})', flush=True)
                next_report = time.time() + 60
        # every game walks down its tree to a new position; the GPU evaluates them together
        pending, owners = [], []
        for g in slots:
            if g.tree is None:
                g.start_move()
                if g.result is not None:
                    continue
            leaf = g.tree.descend()
            if leaf is None:
                stats['sims'] += 1
                g.after_simulation()
            else:
                pending.append(leaf)
                owners.append(g)
        if pending:
            for g, leaf, (p, v) in zip(owners, pending, evaluator(pending)):
                g.tree.finish(leaf, p, v)
                g.after_simulation()
            stats['sims'] += len(pending)
            stats['evals'] += len(pending)
            stats['calls'] += 1
        for k, g in enumerate(slots):
            if g.result is None:
                continue
            winner, reason = g.result
            for side, feats, moves, pi, q in g.positions:
                z = 0.0 if winner is None else (1.0 if winner == side else -1.0)
                rec.add(feats, moves, pi, 0.5 * z + 0.5 * q)
            stats['games'] += 1
            stats['plies'] += g.ply
            stats['resigned'] += reason == 'resigned'
            stats['tablebase'] += reason == 'tablebase'
            stats['table_positions'] += g.table_positions
            stats['draw' if winner is None else ('red' if winner == RED else 'black')] += 1
            stats['endgames'] += g.endgame
            stats['endgame_draws'] += g.endgame and winner is None
            slots[k] = new_game()                       # a new game in its place


class Workers:
    """The self-play processes, running until stop()."""

    def __init__(self, model, generation, device, prefix='sp'):
        self.net_path = out('net_current.pt')
        save_for_workers(model, self.net_path)
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        ctx = mp.get_context('spawn')
        self.flush_gen = ctx.Value('i', generation)
        self.net_version = ctx.Value('i', 0)
        self.stop_event = ctx.Event()
        self.results = ctx.Queue()
        seed = int(time.time()) & 0xFFFFFF
        self.procs = [ctx.Process(target=selfplay_worker, daemon=True, args=(
            w, seed + 1009 * w, self.net_path, ARGS.sims, ARGS.games, str(device), ARGS.workers,
            OUT_DIR, prefix, self.flush_gen, self.net_version, self.stop_event, self.results,
            ARGS.endgames, TABLES_DIR))
            for w in range(ARGS.workers)]
        for p in self.procs:
            p.start()

    def check(self):
        if not all(p.is_alive() for p in self.procs):
            raise RuntimeError('a self-play process stopped (see the error above)')

    def wait_until(self, t):
        while time.time() < t:
            time.sleep(max(0.0, min(10.0, t - time.time())))
            self.check()

    def collect(self, generation):
        """Every process saves its finished games as `generation`; returns
        (files, summed statistics)."""
        with self.flush_gen.get_lock():
            self.flush_gen.value = generation
        got, give_up = [], time.time() + 900
        while len(got) < len(self.procs):
            try:
                msg = self.results.get(timeout=10)
            except queue.Empty:
                self.check()
                if time.time() > give_up:
                    raise RuntimeError('the self-play processes do not answer')
                continue
            if msg[1] == generation:
                got.append(msg)
        files = [m[2] for m in got if m[2]]
        st = {k: sum(m[3][k] for m in got) for k in got[0][3]}
        st['seconds'] = max(m[3]['seconds'] for m in got)
        return files, st

    def new_network(self, model):
        save_for_workers(model, self.net_path)
        with self.net_version.get_lock():
            self.net_version.value += 1

    def stop(self):
        self.stop_event.set()
        for p in self.procs:
            p.join(timeout=60)
        for p in self.procs:
            if p.is_alive():
                p.terminate()


def describe(st):
    g = max(1, st['games'])
    endgames = (f', {st["endgames"]} from endgames ({st["endgame_draws"]} drawn)'
                if st.get('endgames') else '')
    tables = (f', {st["tablebase"]} ended by the tablebases (+{st["table_positions"]:,} '
              f'positions of perfect play)' if st.get('tablebase') else '')
    return (f'{st["games"]} games (red {st["red"]}, black {st["black"]}, draw {st["draw"]}, '
            f'resigned {st["resigned"]}{endgames}{tables}), average {st["plies"] / g:.0f} plies; '
            f'{st["sims"] / st["seconds"]:,.0f} simulations/s, '
            f'{st["evals"] / max(1, st["calls"]):.0f} positions per GPU call')


def selfplay(device, end_time):
    loaded = load_checkpoint(device)
    if loaded is None:
        log('no checkpoint yet: run "pretrain" or "all" first')
        return
    model, opt, generation = loaded
    model.eval()
    rng = np.random.default_rng(int(time.time()))
    lr = ARGS.lr
    log(f'self-play until {time.strftime("%H:%M", time.localtime(end_time))} with '
        f'{ARGS.workers} processes x {ARGS.games} games, {ARGS.sims} simulations per move, '
        f'learning rate {lr:g} (games go on across generations; the network is updated every '
        f'{ARGS.gen_minutes:g} minutes); '
        + (f'{ARGS.endgames:.0%} of the games start in an endgame' if ARGS.endgames > 0
           else 'no games start in an endgame') + f'; {TABLES_NOTE}')
    workers = Workers(model, generation, device)
    try:
        while end_time - time.time() > 4 * 60:
            workers.wait_until(min(time.time() + ARGS.gen_minutes * 60, end_time - 3 * 60))
            generation += 1
            files, st = workers.collect(generation)
            log(f'generation {generation}: {describe(st)}')
            if not files:
                continue
            # the newest self-play positions; at first also the small network's games
            chosen, total = [], 0
            for f in (sorted(glob.glob(out('sp_*.npz')), reverse=True)
                      + sorted(glob.glob(os.path.join(OLD_DIR, 'sp_*.npz')), reverse=True)):
                if total >= WINDOW:
                    break
                with np.load(f) as d:
                    total += len(d['value'])
                chosen.append(f)
            data = Dataset(chosen)
            new = 0
            for f in files:
                with np.load(f) as d:
                    new += len(d['value'])
            steps = max(50, min(4000, SAMPLE_RATIO * new // BATCH))
            pl, vl = train_steps(model, opt, data, steps, lambda s: lr, device, rng)
            log(f'  trained {steps} steps on {data.n:,} positions ({new:,} new): '
                f'policy loss {pl:.3f}, value loss {vl:.4f}')
            del data                     # free its memory before the next generation loads its own
            gc.collect()
            save_checkpoint(model, opt, generation)
            export_npz(model, out(f'net_gen_{generation:03d}.npz'))
            export_npz(model, out('al1s_v2.npz'))
            workers.new_network(model)
    finally:
        workers.stop()
    log('self-play finished; the newest network is', out('al1s_v2.npz'))


def speed_test(device, seconds=90):
    loaded = load_checkpoint(device)
    model = loaded[0] if loaded else AL1SNet(ARGS.blocks, ARGS.channels).to(device)
    log(f'speed test: {ARGS.workers} processes x {ARGS.games} games, {ARGS.sims} simulations '
        f'per move, {seconds} seconds on {device_name(device)}')
    workers = Workers(model, 0, device, prefix='speedtest')
    try:
        workers.wait_until(time.time() + seconds)
        files, st = workers.collect(1)
        if device.type == 'cuda':
            free, total = torch.cuda.mem_get_info()
            memory = f'; GPU memory in use {(total - free) / 2**30:.1f} of {total / 2**30:.1f} GB'
        else:
            memory = ''
    finally:
        workers.stop()
    for f in files:
        os.remove(f)
    log(f'speed test: {st["sims"] / st["seconds"]:,.0f} simulations/s, '
        f'{st["evals"] / max(1, st["calls"]):.0f} positions per GPU call{memory} '
        f'({st["games"]} games finished: a game takes several minutes, so few end in a test)')


# ----------------------------------------------------------------------------
# Matches (numpy networks on the CPU, as in the game)
# ----------------------------------------------------------------------------
def match(path_a, path_b, games, sims):
    workers = max(1, min(os.cpu_count() or 1, games))
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    ids = list(range(games))
    with mp.get_context('spawn').Pool(workers) as pool:
        parts = pool.map(train_al1s.match_worker, [(ids[w::workers], path_a, path_b, sims, w)
                                                   for w in range(workers)])
    points = [p for part in parts for p in part]
    score = sum(points) / len(points)
    log(f'match {os.path.basename(path_a)} vs {os.path.basename(path_b)}, {sims} simulations '
        f'each: {points.count(1.0)} wins, {points.count(0.5)} draws, {points.count(0.0)} losses '
        f'-> {score:.0%}')
    return score


# ----------------------------------------------------------------------------
def device_name(device):
    if device.type == 'cuda':
        return torch.cuda.get_device_name(device)
    return 'the CPU'


def pick_device(name):
    if name == 'auto':
        if not torch.cuda.is_available():
            raise SystemExit(
                'No CUDA GPU found. Training on the CPU would be very slow.\n'
                'Check that PyTorch with CUDA is installed:\n'
                '    python -c "import torch; print(torch.cuda.is_available())"\n'
                'should print True. (To run on the CPU anyway, add --device cpu.)')
        name = 'cuda'
    return torch.device(name)


def end_time_of(until, minutes):
    if minutes is not None:
        return time.time() + minutes * 60
    hh, mm = (int(x) for x in until.split(':'))
    now = datetime.datetime.now()
    end = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if end <= now:
        end += datetime.timedelta(days=1)
    return end.timestamp()


ARGS = None
TABLES_DIR = None                 # endgame tablebases for self-play (--tablebase), or None
TABLES_NOTE = ''


def main():
    global ARGS, OUT_DIR, TABLES_DIR, TABLES_NOTE
    cpu = os.cpu_count() or 2
    p = argparse.ArgumentParser(description='Train AL-1S\'s bigger network on a GPU.')
    p.add_argument('command', choices=['all', 'pretrain', 'selfplay', 'speed', 'match'])
    p.add_argument('--until', default='08:00', help='stop self-play at this time (HH:MM)')
    p.add_argument('--minutes', type=float, help='or: self-play for this many minutes')
    p.add_argument('--workers', type=int, default=max(1, min(12, cpu // 2)),
                   help='self-play processes (default: half the CPU threads, at most 12)')
    p.add_argument('--games', type=int, default=128, help='games played at once per process')
    p.add_argument('--sims', type=int, default=SIMS, help='simulations per self-play move')
    p.add_argument('--gen-minutes', type=float, default=GEN_MINUTES)
    p.add_argument('--lr', type=float, default=LR_SELFPLAY,
                   help='self-play learning rate (default 2e-4; lower it, e.g. 5e-5, '
                        'when newer networks stop beating older ones)')
    p.add_argument('--endgames', type=float, default=ENDGAME_SHARE,
                   help='share of self-play games that start in a random endgame (default 0: '
                        'all from the start position; 0.25 was used for generations 102-141)')
    p.add_argument('--tablebase', default=tablebase.DEFAULT_DIR,
                   help='folder of endgame tablebases that end self-play games '
                        '(default: tablebases/; "none" = do not use them)')
    p.add_argument('--epochs', type=int, default=8, help='pretraining passes over the old games')
    p.add_argument('--max-positions', type=int, help='pretrain on at most this many (for tests)')
    p.add_argument('--blocks', type=int, default=BLOCKS)
    p.add_argument('--channels', type=int, default=CHANNELS)
    p.add_argument('--device', default='auto', help='auto, cuda or cpu')
    p.add_argument('--out', default=OUT_DIR, help='folder for checkpoints, data and log')
    p.add_argument('--a', help='match: first network (.npz)')
    p.add_argument('--b', default=al1s.WEIGHTS_FILE, help='match: second network (.npz)')
    p.add_argument('--match-games', type=int, default=40)
    p.add_argument('--match-sims', type=int, default=400)
    ARGS = p.parse_args()
    OUT_DIR = os.path.abspath(ARGS.out)
    os.makedirs(OUT_DIR, exist_ok=True)
    TABLES_DIR = None
    if ARGS.tablebase.lower() != 'none':
        found = tablebase.Tablebase(ARGS.tablebase)
        if found.keys:
            TABLES_DIR = os.path.abspath(ARGS.tablebase)
            TABLES_NOTE = f'{len(found.keys)} endgame tables end games that reach them'
        else:
            TABLES_NOTE = f'no endgame tables in {ARGS.tablebase}: games are not ended by them'
    else:
        TABLES_NOTE = 'endgame tables not used (--tablebase none)'

    if ARGS.command == 'match':
        match(ARGS.a or out('al1s_v2.npz'), ARGS.b, ARGS.match_games, ARGS.match_sims)
        return
    device = pick_device(ARGS.device)
    torch.backends.cudnn.benchmark = True
    log(f'--- {ARGS.command} on {device_name(device)} (PyTorch {torch.__version__})')
    if ARGS.command == 'speed':
        speed_test(device)
    elif ARGS.command == 'pretrain':
        pretrain(device, ARGS.epochs, ARGS.max_positions)
    elif ARGS.command == 'selfplay':
        selfplay(device, end_time_of(ARGS.until, ARGS.minutes))
    elif ARGS.command == 'all':
        end = end_time_of(ARGS.until, ARGS.minutes)
        if not os.path.exists(out('checkpoint.pt')):
            pretrain(device, ARGS.epochs, ARGS.max_positions)
        else:
            log('checkpoint found: going on from it')
        selfplay(device, end)
        if os.path.exists(al1s.WEIGHTS_FILE) and os.path.exists(out('al1s_v2.npz')):
            log('test: the new network against the one in al1s_weights.npz')
            match(out('al1s_v2.npz'), al1s.WEIGHTS_FILE, ARGS.match_games, ARGS.match_sims)
        log('done. Tell Claude, or test it yourself; al1s_v2.npz is not installed yet.')


if __name__ == '__main__':
    main()
