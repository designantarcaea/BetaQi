"""Endgame tablebases (残局库) for BetaQi, built by retrograde analysis.

A tablebase holds every legal position of one fixed set of pieces (its
"material"), with either side to move, and the exact result with best play:
win, draw or loss for the side to move, and how many plies until mate (the
distance to mate, DTM). With a table, an AI plays that endgame perfectly:
it wins every won position by the fastest mate and defends lost ones as
long as possible.

Which endgames
  Every endgame where one side has exactly ONE piece that can attack (a
  Chariot, Horse, Cannon or Soldier) and the other side only its General,
  Advisors and Elephants, with any Advisors and Elephants on both sides:
  324 tables, about 7.5 billion positions in all (all_keys()). Names give
  the strong side first, as Red, e.g. 'KRAA-KBB' = General, Chariot and 2
  Advisors against General and 2 Elephants. Positions with Black as the
  strong side are looked up with the board turned round.
  Bigger endgames (two attacking pieces, or a defender with a piece) would
  need tens of billions of positions per table: they are left to the search.

Rules
  The weak side has only its General, Advisors and Elephants, so it can
  never give check: the perpetual-check rule that makes Xiangqi tables
  hard (Fang, Hsu & Hsu) cannot come up. A WIN in a table is always a real
  win. A DRAW is a position where the defender can avoid mate forever; under
  the full rules a few of them might still be won (a defender that can only
  hold by chasing a piece for ever must stop), so the tables are on the
  safe side there. The 60-moves-without-capture rule is checked: every
  table records its longest mate, and a warning is written if one is longer
  than 120 plies.

How it is built
  1. Moves (in parallel, `--workers` processes): every position is set up
     and its legal moves generated with A.R.O.N.A.'s board. A move to a
     position of the same table is stored (its index); a capture leads into
     a smaller table that is already built, so its result is known at once.
     The work is cut into chunks that are saved in tablebases/tmp_<name>/ as
     they finish: a stopped build goes on where it was.
  2. Solving (retrograde analysis, level by level): positions without a
     legal move are lost (mate or stalemate). Then for n = 1, 2, 3, ...: a
     position is a WIN in n plies if a move reaches a LOSS in n - 1; it is a
     LOSS in n if every move reaches a WIN, the longest in n - 1. What is
     never resolved is a DRAW. Going level by level makes every distance the
     fastest win and the longest defence.
  3. The result is saved as tablebases/<name>.npy, one byte per position
     (see encode()), with <name>.json holding the counts and timings.
  Left-right mirror images have the same result, so only positions with the
  strong General on the left half (files 0-4) are stored.

How the AIs use it (step 3)
  A.R.O.N.A. and AL-1S take shared() (the tables in tablebases/, if any are
  built). When the game position is in a table they play its perfect move
  (Tablebase.root). Inside their searches every position in a table gets its
  exact result (Tablebase.probe_board), so they see which captures lead to
  won or drawn endgames.

Usage (on the laptop, with all cores: about 7.5 GB of tables)
    py -3.12 tablebase.py speed --workers 18     time a sample table, estimate the total
    py -3.12 tablebase.py build --workers 18     build every table not built yet (can stop and go on)
    py -3.12 tablebase.py list                   what is built, with results
    py -3.12 tablebase.py build --only KR-KBB    one table (and the smaller ones it needs)
"""

import argparse
import ctypes
import itertools
import json
import math
import mmap
import multiprocessing as mp
import os
import queue
import shutil
import sys
import threading
import time
from array import array

import numpy as np

import xiangqi as xq
import arona
from arona import K, A, B, N, R, C, P, RED, BLACK, SQUARES

HERE = os.path.dirname(os.path.abspath(__file__))
# BetaQi.exe (made with PyInstaller, sys.frozen) does not carry the 7 GB of
# tables inside: it uses a tablebases folder put next to the .exe, if there is one.
DEFAULT_DIR = os.path.join(os.path.dirname(sys.executable) if getattr(sys, 'frozen', False)
                           else HERE, 'tablebases')
VERSION = 1

LETTERS = 'KRNCPAB'                  # order of the piece groups inside a side
KIND = {'K': K, 'A': A, 'B': B, 'N': N, 'R': R, 'C': C, 'P': P}
ATTACKERS = set('RNCP')              # pieces that can cross the river
DEFENDERS = ['', 'A', 'B', 'AA', 'AB', 'BB', 'AAB', 'ABB', 'AABB']
WIN, DRAW, LOSS = 1, 0, -1
CHUNK = 200_000                      # placements per unit of work (x2 positions)
MAX_DTM = 252                        # what one byte can hold (see encode)
NO_CAPTURE_PLIES = xq.NO_CAPTURE_DRAW_PLIES

MIRROR = [(s // 9) * 9 + 8 - s % 9 for s in range(SQUARES)]     # file c -> 8 - c
TURN = [(9 - s // 9) * 9 + s % 9 for s in range(SQUARES)]      # row r -> 9 - r


# ----------------------------------------------------------------------------
# Materials and tables
# ----------------------------------------------------------------------------
def normal(part):
    return ''.join(sorted(part, key=LETTERS.index))


def make_key(red, black):
    return normal(red) + '-' + normal(black)


def dead(key):
    """Nobody has a piece that can attack: a draw by the rules."""
    return not (set(key) & ATTACKERS)


def all_keys():
    """The tables to build, smallest first (a table needs the smaller ones
    that its captures lead into)."""
    keys = {make_key('K' + x + own, 'K' + theirs)
            for x in 'RNCP' for own in DEFENDERS for theirs in DEFENDERS}
    return sorted(keys, key=lambda k: (Table(k).size, k))


def needed(key):
    """key and every table its captures can lead into, smallest first."""
    seen, todo = set(), [key]
    while todo:
        k = todo.pop()
        if k in seen or dead(k):
            continue
        seen.add(k)
        t = Table(k)
        todo += [t.sub_key(g) for g in range(len(t.groups)) if t.groups[g][1] != 'K']
    return sorted(seen, key=lambda k: (Table(k).size, k))


def stand_squares(side, letter):
    piece = (xq.RED if side == RED else xq.BLACK) + letter
    return [s for s in range(SQUARES) if xq.can_stand(piece, s // 9, s % 9)]


class Table:
    """The layout of one table: groups of identical pieces, each placed on a
    set of squares; index = mixed-radix number of the groups' placements,
    times 2, plus the side to move."""

    def __init__(self, key):
        self.key = key
        self.groups = []             # (side, letter, piece code, placements, rank of placement)
        for side, part in zip((RED, BLACK), key.split('-')):
            for letter in LETTERS:
                n = part.count(letter)
                if not n:
                    continue
                squares = stand_squares(side, letter)
                if side == RED and letter == 'K':
                    squares = [s for s in squares if s % 9 <= 4]   # mirror images are stored once
                pl = list(itertools.combinations(squares, n))
                self.groups.append((side, letter, KIND[letter] + 8 * side, pl,
                                    {p: i for i, p in enumerate(pl)}))
        self.radix = [len(g[3]) for g in self.groups]
        self.placements = math.prod(self.radix)
        self.size = 2 * self.placements

    def placement(self, di):
        out = [None] * len(self.groups)
        for g in range(len(self.groups) - 1, -1, -1):
            di, d = divmod(di, self.radix[g])
            out[g] = self.groups[g][3][d]
        return out

    def index(self, placement, stm):
        """Index of a placement (one sorted tuple of squares per group)."""
        if placement[0][0] % 9 > 4:                  # Red General on the right: use the mirror image
            placement = [tuple(sorted(MIRROR[s] for s in p)) for p in placement]
        i = 0
        for g, p in zip(self.groups, placement):
            i = i * len(g[3]) + g[4][p]
        return 2 * i + stm

    def sub_key(self, g):
        """The material after the piece of group g is captured."""
        red, black = self.key.split('-')
        side, letter = self.groups[g][0], self.groups[g][1]
        if side == RED:
            red = red.replace(letter, '', 1)
        else:
            black = black.replace(letter, '', 1)
        return red + '-' + black


def encode(val):
    """Solver values (+n: WIN in n plies, -(n+1): LOSS in n, 0: draw) as one
    byte: 0 = draw (or an impossible position), 1..127 = WIN in 2v - 1 plies,
    128..254 = LOSS in 2(v - 128) plies."""
    out = np.zeros(val.shape, np.uint8)
    win = val > 0
    out[win] = (val[win].astype(np.int32) + 1) // 2
    loss = val < 0
    out[loss] = 128 + (-val[loss].astype(np.int32) - 1) // 2
    return out


def decode(v):
    v = int(v)
    if v == 0:
        return DRAW, 0
    if v < 128:
        return WIN, 2 * v - 1
    return LOSS, 2 * (v - 128)


def table_path(directory, key):
    return os.path.join(directory, key + '.npy')


# ----------------------------------------------------------------------------
# Step 1: moves (runs in the worker processes)
# ----------------------------------------------------------------------------
_tables, _arrays = {}, {}


def _table(key):
    if key not in _tables:
        _tables[key] = Table(key)
    return _tables[key]


def _array(directory, key):
    if key not in _arrays:
        _arrays[key] = np.load(table_path(directory, key), mmap_mode='r')
    return _arrays[key]


def _empty_board():
    b = arona.Board(xq.GameState())
    b.sq = [0] * SQUARES
    b.pieces = [set(), set()]
    b.count = [0] * 16
    b.past, b.checks, b.undo_stack = [], [], []
    return b


def _chunk_files(tmp, lo):
    return os.path.join(tmp, f'c{lo:010d}_dst.npy'), os.path.join(tmp, f'c{lo:010d}_meta.npz')


def gen_chunk(job):
    """Positions of placements lo..hi-1: legal or not, number of legal moves,
    moves into the same table (their indices), and what the captures lead to.
    Saved to two files in tmp; the meta file is written last (it marks the
    chunk as done)."""
    directory, key, lo, hi, tmp = job
    start = time.time()
    t = _table(key)
    groups = t.groups
    ng = len(groups)
    side_of = [g[0] for g in groups]
    code_of = [g[2] for g in groups]
    n = 2 * (hi - lo)
    legal = np.zeros(n, bool)
    nmoves = np.zeros(n, np.uint8)
    n_same = np.zeros(n, np.uint8)
    cap_win = np.zeros(n, np.uint8)       # fastest win by a capture: level (0 = none)
    cap_max = np.zeros(n, np.uint8)       # slowest opponent win after a capture (0 = none)
    cap_block = np.zeros(n, bool)         # some capture reaches a draw: this can never be lost
    dst = array('i')
    b = _empty_board()
    sq, pieces, count, king = b.sq, b.pieces, b.count, b.king
    index = t.index
    for di in range(lo, hi):
        placement = t.placement(di)
        flat = [s for p in placement for s in p]
        if len(set(flat)) != len(flat):
            continue
        for g in range(ng):
            code, side = code_of[g], side_of[g]
            for s in placement[g]:
                sq[s] = code
                pieces[side].add(s)
                count[code] += 1
                if code & 7 == K:
                    king[side] = s
        for stm in (RED, BLACK):
            if b.in_check(stm ^ 1):            # the side that has just moved is in check: impossible
                continue
            j = 2 * (di - lo) + stm
            legal[j] = True
            b.side = stm
            moves = b.legal_moves()
            nmoves[j] = len(moves)
            same = cw = cm = 0
            block = False
            for m in moves:
                frm, to = m >> 7, m & 127
                cap = sq[to]
                child = list(placement)
                for g in range(ng):
                    if side_of[g] == stm and frm in child[g]:
                        child[g] = tuple(sorted(to if s == frm else s for s in child[g]))
                        break
                if not cap:
                    dst.append(index(child, stm ^ 1))
                    same += 1
                    continue
                for g in range(ng):
                    if side_of[g] != stm and code_of[g] == cap and to in child[g]:
                        child[g] = tuple(s for s in child[g] if s != to)
                        break
                sub = t.sub_key(g)
                if dead(sub):
                    w, d = DRAW, 0
                else:
                    st = _table(sub)
                    w, d = decode(_array(directory, sub)[st.index([p for p in child if p], stm ^ 1)])
                if w == LOSS:                    # the capture leaves the opponent lost in d
                    if cw == 0 or d + 1 < cw:
                        cw = d + 1
                elif w == WIN:                   # the opponent then wins in d
                    cm = max(cm, d)
                else:
                    block = True
            n_same[j] = same
            cap_win[j] = cw
            cap_max[j] = cm
            cap_block[j] = block
        for s in flat:
            count[sq[s]] -= 1
            sq[s] = 0
        pieces[0].clear()
        pieces[1].clear()
    dst_path, meta_path = _chunk_files(tmp, lo)
    with open(dst_path + '.part', 'wb') as f:
        np.save(f, np.frombuffer(dst, np.int32))
    os.replace(dst_path + '.part', dst_path)
    with open(meta_path + '.part', 'wb') as f:
        np.savez(f, legal=legal, nmoves=nmoves, n_same=n_same, cap_win=cap_win,
                 cap_max=cap_max, cap_block=cap_block)
    os.replace(meta_path + '.part', meta_path)
    return lo, hi, int(legal.sum()), len(dst), time.time() - start


# ----------------------------------------------------------------------------
# Step 2: solving
# ----------------------------------------------------------------------------
def available_memory():
    """Free physical memory in bytes (Windows), or a guess."""
    try:
        class Status(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                        ('total', ctypes.c_ulonglong), ('avail', ctypes.c_ulonglong),
                        ('total_page', ctypes.c_ulonglong), ('avail_page', ctypes.c_ulonglong),
                        ('total_virtual', ctypes.c_ulonglong), ('avail_virtual', ctypes.c_ulonglong),
                        ('avail_extended', ctypes.c_ulonglong)]
        st = Status()
        st.length = ctypes.sizeof(st)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return int(st.avail)
    except Exception:
        return 4 << 30


def _segment_sums(flag, starts):
    cs = np.zeros(flag.size + 1, np.int64)
    np.cumsum(flag, out=cs[1:])
    return cs[starts[1:]] - cs[starts[:-1]]


def solve(t, jobs, tmp, memory_bytes, log):
    """Results of every position (solver values, see encode) from the chunks."""
    size = t.size
    legal = np.zeros(size, bool)
    nmoves = np.zeros(size, np.uint8)
    n_same = np.zeros(size, np.uint8)
    cap_win = np.zeros(size, np.uint8)
    cap_max = np.zeros(size, np.uint8)
    cap_block = np.zeros(size, bool)
    dst_paths = [_chunk_files(tmp, job[2])[0] for job in jobs]
    total_edges = sum(np.load(p, mmap_mode='r').shape[0] for p in dst_paths)
    in_ram = total_edges * 4 <= memory_bytes
    chunks = []
    for job, dst_path in zip(jobs, dst_paths):
        lo, hi = job[2], job[3]
        s0, s1 = 2 * lo, 2 * hi
        with np.load(_chunk_files(tmp, lo)[1]) as meta:
            legal[s0:s1] = meta['legal']
            nmoves[s0:s1] = meta['nmoves']
            n_same[s0:s1] = meta['n_same']
            cap_win[s0:s1] = meta['cap_win']
            cap_max[s0:s1] = meta['cap_max']
            cap_block[s0:s1] = meta['cap_block']
        dst = np.load(dst_path, mmap_mode=None if in_ram else 'r')
        counts = n_same[s0:s1].astype(np.int64)
        # [first slot, open slots (local), their move counts, their moves, moves not yet
        #  known to reach a WIN, moves held in memory]
        chunks.append([s0, np.arange(s1 - s0, dtype=np.int64), counts, dst, counts.copy(), in_ram])
    if not in_ram:
        log(f'  {total_edges * 4 / 2**30:.1f} GB of moves read from disk at first '
            f'(more than the {memory_bytes / 2**30:.1f} GB memory budget)')
    val = np.zeros(size, np.int16)
    val[legal & (nmoves == 0)] = -1                       # no legal move: lost now
    last = max(int(cap_win.max()), int(cap_max.max()) + 1)
    ram = 0                                               # bytes of moves copied into memory
    n = quiet = 0
    while True:
        n += 1
        changed = 0
        for ch in chunks:
            s0, slots, lens, edges, need, held = ch
            if slots.size == 0:
                continue
            g = s0 + slots
            open_ = legal[g] & (val[g] == 0)
            cv = val[edges]
            starts = np.zeros(lens.size + 1, np.int64)
            np.cumsum(lens, out=starts[1:])
            if n % 2:                                     # WIN level: some move reaches a LOSS in n - 1
                hit = _segment_sums((cv < 0) & (cv >= -n), starts) > 0
                cw = cap_win[g]
                new = open_ & (hit | ((cw > 0) & (cw <= n)))
                val[g[new]] = n
            else:                                         # LOSS level: every move reaches a WIN in < n
                wins = _segment_sums((cv > 0) & (cv <= n - 1), starts)
                new = (open_ & (wins == need) & ~cap_block[g] & (cap_max[g] <= n - 1)
                       & (nmoves[g] > 0))
                val[g[new]] = -(n + 1)
            changed += int(new.sum())
            # Shrink the work: positions now decided, and moves into positions already
            # won by the opponent (counted off `need`), are left out from now on.
            keep_slot = open_ & ~new
            child_won = cv > 0
            dropped_slots = slots.size - int(np.count_nonzero(keep_slot))
            estimate = int(np.count_nonzero(child_won)) + int(lens[~keep_slot].sum())
            if estimate < 0.3 * edges.size and dropped_slots < 0.3 * slots.size:
                continue                                  # not worth it yet
            keep_edge = np.repeat(keep_slot, lens) & ~child_won
            kept = int(np.count_nonzero(keep_edge))
            if not held and ram + 4 * kept > memory_bytes:
                continue
            ch[4] = (need - _segment_sums(child_won, starts))[keep_slot]
            ch[2] = _segment_sums(keep_edge, starts)[keep_slot]
            ch[3] = np.ascontiguousarray(edges[keep_edge])
            ch[1] = slots[keep_slot]
            if not held:
                ram += 4 * kept
                ch[5] = True
        quiet = quiet + 1 if changed == 0 else 0
        if quiet >= 2 and n > last:
            break
        if n > MAX_DTM:
            raise ValueError(f'{t.key}: mates longer than {MAX_DTM} plies do not fit in one byte')
    return val, legal, total_edges


# ----------------------------------------------------------------------------
# Building
# ----------------------------------------------------------------------------
class Log:
    def __init__(self, directory, quiet=False):
        self.path = os.path.join(directory, 'log.txt')
        self.quiet = quiet

    def __call__(self, *parts):
        line = time.strftime('%H:%M:%S ') + ' '.join(str(p) for p in parts)
        if not self.quiet:
            print(line, flush=True)
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def _chunk_jobs(directory, key):
    t = Table(key)
    tmp = os.path.join(directory, 'tmp_' + key)
    return tmp, [(directory, key, lo, min(lo + CHUNK, t.placements), tmp)
                 for lo in range(0, t.placements, CHUNK)]


def _direct_needs(key):
    t = Table(key)
    subs = (t.sub_key(g) for g in range(len(t.groups)) if t.groups[g][1] != 'K')
    return {s for s in subs if not dead(s)}


def solve_table(job):
    """Solve a table whose chunks are all done, save it and remove its chunks.
    Runs in a worker process. Returns (key, stats, notes)."""
    directory, key, memory_bytes, move_secs = job
    start = time.time()
    t = Table(key)
    tmp, jobs = _chunk_jobs(directory, key)
    notes = []
    val, legal, edges = solve(t, jobs, tmp, memory_bytes, lambda *p: notes.append(' '.join(map(str, p))))
    final = table_path(directory, key)
    with open(final + '.part', 'wb') as f:
        np.save(f, encode(val))
    os.replace(final + '.part', final)
    red = val[0::2][legal[0::2]]
    stats = {
        'key': key, 'version': VERSION, 'slots': t.size, 'legal': int(legal.sum()), 'moves': edges,
        'red_to_move': {'win': int((red > 0).sum()), 'draw': int((red == 0).sum()),
                        'loss': int((red < 0).sum())},
        'longest_mate': int(max(int(val.max()), int(-val.min()) - 1)),
        'seconds': {'moves': round(move_secs, 1), 'solve': round(time.time() - start, 1)},
    }
    with open(os.path.join(directory, key + '.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=1)
    del val, legal, red
    shutil.rmtree(tmp, ignore_errors=True)
    return key, stats, notes


def _report(log, stats, prefix=''):
    r = stats['red_to_move']
    sec = stats['seconds']
    log(f'{prefix}{stats["key"]}: {stats["legal"]:,} positions; strong side to move: '
        f'{r["win"]:,} win, {r["draw"]:,} draw, {r["loss"]:,} loss; longest mate '
        f'{stats["longest_mate"]} plies; {sec["moves"]:.0f} s moves (all processes) + '
        f'{sec["solve"]:.0f} s solving')
    if stats['longest_mate'] > NO_CAPTURE_PLIES:
        log(f'  WARNING {stats["key"]}: a mate takes {stats["longest_mate"]} plies, longer than '
            f'the {NO_CAPTURE_PLIES}-ply rule allows without a capture')


def _start_chunks(directory, key, log):
    """The chunk jobs of `key` still to do (a stopped build left the others)."""
    tmp, jobs = _chunk_jobs(directory, key)
    os.makedirs(tmp, exist_ok=True)
    left = [j for j in jobs if not os.path.exists(_chunk_files(tmp, j[2])[1])]
    if len(left) < len(jobs):
        log(f'{key}: going on, {len(jobs) - len(left)} of {len(jobs)} chunks already done')
    return jobs, left


def build(keys, directory=DEFAULT_DIR, workers=1, memory_gb=None, quiet=False, solvers=2):
    """Build `keys` and the smaller tables they need, skipping finished ones.

    With several processes the work is scheduled as it becomes possible: the
    moves of every table whose smaller tables are done are made by `workers`
    processes, and finished tables are solved by `solvers` more processes at
    the same time, as many as the memory budget allows."""
    os.makedirs(directory, exist_ok=True)
    log = Log(directory, quiet)
    order = sorted({k for key in keys for k in needed(key)}, key=lambda k: (Table(k).size, k))
    todo = [k for k in order if not os.path.exists(table_path(directory, k))]
    sizes = {k: Table(k).size for k in todo}
    total = sum(sizes.values())
    budget = int(memory_gb * 2**30) if memory_gb else int(available_memory() * 0.6)
    log(f'--- build {len(todo)} of {len(order)} tables ({total / 1e6:,.0f} M positions) with '
        f'{workers} process{"es" if workers > 1 else ""}, memory budget {budget / 2**30:.1f} GB')
    if workers <= 1:
        for key in todo:
            jobs, left = _start_chunks(directory, key, log)
            secs = sum(gen_chunk(j)[4] for j in left)
            _report(log, solve_table((directory, key, budget, secs))[1])
        log('--- all done')
        return

    events = queue.Queue()
    gen_pool, solve_pool = mp.Pool(workers), mp.Pool(solvers)
    deps = {k: _direct_needs(k) for k in todo}
    done = set(order) - set(todo)
    pending = list(todo)
    chunks_left, move_secs, waiting, solving, need = {}, {}, [], {}, {}
    used = finished = generated = 0
    remaining = total
    start = last_note = time.time()
    try:
        while True:
            for k in [k for k in pending if deps[k] <= done]:        # tables that can start
                pending.remove(k)
                jobs, left = _start_chunks(directory, k, log)
                remaining -= 2 * sum(j[3] - j[2] for j in jobs if j not in left)
                chunks_left[k], move_secs[k] = len(left), 0.0
                if not left:
                    del chunks_left[k]
                    waiting.append(k)
                for j in left:
                    gen_pool.apply_async(gen_chunk, (j,),
                                         callback=lambda r, k=k: events.put(('chunk', k, r)),
                                         error_callback=lambda e, k=k: events.put(('error', k, e)))
            for k in list(waiting):                                   # solves that fit in memory
                if k not in need:
                    tmp, jobs = _chunk_jobs(directory, k)
                    edges = sum(np.load(_chunk_files(tmp, j[2])[0], mmap_mode='r').shape[0]
                                for j in jobs)
                    need[k] = 8 * sizes[k] + 8 * edges               # positions + moves (x2 while shrinking)
                if used + need[k] <= budget or not solving:
                    waiting.remove(k)
                    room = max(budget - used - 8 * sizes[k], 0)       # memory left for its moves
                    solving[k] = need[k]
                    used += need[k]
                    solve_pool.apply_async(solve_table, ((directory, k, room, move_secs[k]),),
                                           callback=lambda r: events.put(('solved', r[0], r)),
                                           error_callback=lambda e, k=k: events.put(('error', k, e)))
            if not (pending or chunks_left or waiting or solving):
                break
            kind, k, r = events.get()
            if kind == 'error':
                raise RuntimeError(f'{k}: {r!r}')
            if kind == 'chunk':
                lo, hi, _, _, secs = r
                move_secs[k] += secs
                generated += 2 * (hi - lo)
                remaining -= 2 * (hi - lo)
                chunks_left[k] -= 1
                if chunks_left[k] == 0:
                    del chunks_left[k]
                    waiting.append(k)
                if time.time() - last_note > 60:
                    rate = generated / (time.time() - start)
                    log(f'  moves {1 - remaining / total:.1%} done, {rate:,.0f} positions/s, about '
                        f'{remaining / rate / 3600:.1f} h of moves left; solving: '
                        f'{", ".join(solving) or "-"}')
                    last_note = time.time()
            else:
                _, stats, notes = r
                used -= solving.pop(k)
                done.add(k)
                finished += 1
                for line in notes:
                    log('  ' + line)
                _report(log, stats, f'[{finished}/{len(todo)}] ')
    except BaseException:
        gen_pool.terminate()
        solve_pool.terminate()
        raise
    gen_pool.close()
    solve_pool.close()
    gen_pool.join()
    solve_pool.join()
    secs = time.time() - start
    log(f'--- all done in ' + (f'{secs / 3600:.1f} h' if secs > 3600 else f'{secs / 60:.0f} min'))


# ----------------------------------------------------------------------------
# Looking positions up
# ----------------------------------------------------------------------------
def material_of(game):
    red, black = [], []
    for row in game.board:
        for p in row:
            if p:
                (red if p[0] == xq.RED else black).append(p[1])
    return make_key(''.join(red), ''.join(black))


def key_of_counts(count):
    """Table name for an arona.Board's piece counts (count[piece code])."""
    return (''.join(x * count[KIND[x]] for x in LETTERS) + '-'
            + ''.join(x * count[8 + KIND[x]] for x in LETTERS))


def describe(result, plies):
    """A table result for the window's info line."""
    if result == WIN:
        return f'endgame tablebase: mate in {(plies + 1) // 2}'
    if result == LOSS:
        return f'endgame tablebase: lost, mated in {plies // 2}'
    return 'endgame tablebase: draw'


_MISSING = object()


class Tablebase:
    """The built tables in `directory`, for looking up positions. A table is
    opened the first time it is needed, memory-mapped: only the parts that are
    read come into memory. Safe to use from several threads."""

    def __init__(self, directory=DEFAULT_DIR):
        self.directory = directory
        self.keys = set()
        if os.path.isdir(directory):
            self.keys = {f[:-4] for f in os.listdir(directory) if f.endswith('.npy')}
        self._open = {}              # piece counts -> (groups, mmap, offset, turned), or None
        self._lock = threading.Lock()

    def close(self):
        """Let go of the table files (Windows cannot delete open files)."""
        with self._lock:
            for entry in self._open.values():
                if entry is not None:
                    entry[1].close()
            self._open.clear()
        _arrays.clear()

    def orientation(self, key):
        """(table name, turned) for a material, or None if no table has it."""
        if key in self.keys:
            return key, False
        red, black = key.split('-')
        if black + '-' + red in self.keys:
            return black + '-' + red, True
        return None

    def _entry(self, counts):
        """The open table for these piece counts, or None if there is none."""
        with self._lock:
            entry = self._open.get(counts, _MISSING)
            if entry is not _MISSING:
                return entry
            entry = None
            found = self.orientation(key_of_counts(counts))
            if found is not None:
                key, turned = found
                t = Table(key)
                try:
                    with open(table_path(self.directory, key), 'rb') as f:
                        version = np.lib.format.read_magic(f)
                        header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                                  else np.lib.format.read_array_header_2_0)
                        shape, _, dtype = header(f)
                        offset = f.tell()
                        if (shape == (t.size,) and dtype == np.uint8
                                and os.fstat(f.fileno()).st_size == offset + t.size):
                            data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                            entry = ([(g[2], len(g[3]), g[4]) for g in t.groups], data, offset,
                                     turned)
                except (OSError, ValueError):
                    entry = None                   # unreadable: as if it were not built
            self._open[counts] = entry
            return entry

    def _lookup(self, counts, where, side):
        """where: piece code -> its squares; side: RED or BLACK to move."""
        entry = self._open.get(counts, _MISSING)
        if entry is _MISSING:
            entry = self._entry(counts)
        if entry is None:
            return None
        groups, data, offset, turned = entry
        if turned:                                 # Black is the strong side: turn the board
            where = {p ^ 8: [TURN[s] for s in sqs] for p, sqs in where.items()}
        if where[K][0] % 9 > 4:                    # Red General on the right: the mirror image
            where = {p: [MIRROR[s] for s in sqs] for p, sqs in where.items()}
        i = 0
        for code, radix, rank in groups:
            sqs = where[code]
            i = i * radix + rank[tuple(sorted(sqs)) if len(sqs) > 1 else (sqs[0],)]
        return decode(data[offset + 2 * i + (side ^ turned)])

    def probe(self, game):
        """(WIN/DRAW/LOSS for the side to move, plies to mate), or None if no
        table covers the position."""
        counts = [0] * 16
        where = {}
        for r in range(10):
            for c in range(9):
                p = game.board[r][c]
                if p:
                    code = KIND[p[1]] + (8 if p[0] == xq.BLACK else 0)
                    counts[code] += 1
                    where.setdefault(code, []).append(r * 9 + c)
        if sum(counts[k] + counts[8 + k] for k in (R, N, C, P)) != 1:
            return None
        return self._lookup(tuple(counts), where, RED if game.turn == xq.RED else BLACK)

    def probe_board(self, b):
        """The same for the position on an arona.Board: fast enough to be used
        at every position of a search."""
        c = b.count
        if c[R] + c[N] + c[C] + c[P] + c[8 + R] + c[8 + N] + c[8 + C] + c[8 + P] != 1:
            return None                            # only endgames with one attacking piece
        sq = b.sq
        where = {}
        for mine in b.pieces:
            for s in mine:
                p = sq[s]
                if p in where:
                    where[p].append(s)
                else:
                    where[p] = [s]
        return self._lookup(tuple(c), where, b.side)

    def root(self, b, avoid=()):
        """For the position on arona.Board b, if the tables have it and every
        position its moves lead to: (result, plies, best move, worse moves).
        The best move wins by the fastest mate, defends a lost position the
        longest, or keeps a draw; `worse` are the moves that give away a win
        or a draw. Moves in `avoid` (they lose by the repetition rules) are
        chosen only if all moves are in it. None if the tables cannot say."""
        here = self.probe_board(b)
        if here is None:
            return None
        scored = self.move_scores(b)
        if not scored:
            return None
        allowed = [x for x in scored if x[1] not in avoid] or scored
        best = max(allowed, key=lambda x: x[0])
        worse = {m for s, m in scored if (s > 0) - (s < 0) < here[0]}
        return here[0], here[1], best[1], worse

    def move_scores(self, b):
        """[(score, move)] for every legal move on arona.Board b, the score
        for the side that moves: 10000 - d if the opponent is then lost in d
        plies, 0 for a draw, -10000 + d if the opponent then wins in d (so
        the highest score is the perfect move). [] if there is no legal move;
        None if a move leads into a table that is not built."""
        scored = []
        for m in b.legal_moves():
            b.make(m, False)
            child = (DRAW, 0) if b.dead_draw() else self.probe_board(b)
            b.unmake()
            if child is None:
                return None
            w, d = child
            scored.append(({LOSS: 10_000 - d, DRAW: 0, WIN: -10_000 + d}[w], m))
        return scored

    def best_move(self, game):
        """(result, plies to mate, move) with perfect play, or None. A won
        position is won by the fastest mate, a lost one defended longest."""
        here = self.probe(game)
        if here is None:
            return None
        best = None
        for mv in game.legal_moves():
            child = game.copy()
            child.make_move(mv)
            if dead(material_of(child)):
                w, d = DRAW, 0
            else:
                w, d = self.probe(child) or (DRAW, 0)
            score = {LOSS: 10_000 - d, DRAW: 0, WIN: -10_000 + d}[w]   # for the mover
            if best is None or score > best[0]:
                best = (score, mv)
        return here[0], here[1], best[1] if best else None


_shared = {}
_shared_lock = threading.Lock()


def shared(directory=DEFAULT_DIR):
    """The tables in `directory` as one Tablebase for the whole program (the
    AIs use this), or None if no table is built there."""
    with _shared_lock:
        if directory not in _shared:
            base = Tablebase(directory)
            _shared[directory] = base if base.keys else None
        return _shared[directory]


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def cmd_list(args):
    keys = all_keys()
    built = 0
    for k in keys:
        js = os.path.join(args.dir, k + '.json')
        if os.path.exists(js):
            built += 1
            with open(js, encoding='utf-8') as f:
                st = json.load(f)
            r = st['red_to_move']
            print(f'{k:16} {st["legal"]:>13,} positions  win {r["win"]:>11,}  draw {r["draw"]:>11,}  '
                  f'loss {r["loss"]:>6,}  longest mate {st["longest_mate"]:3} plies')
        elif args.all:
            print(f'{k:16} {Table(k).size:>13,} positions  (not built)')
    total = sum(Table(k).size for k in keys)
    print(f'{built} of {len(keys)} tables built; all tables together: {total / 1e9:.1f} billion positions')


def cmd_speed(args):
    """Build one middle-sized table in a scratch folder and estimate the total time."""
    scratch = os.path.join(args.dir, 'speed_test')
    shutil.rmtree(scratch, ignore_errors=True)
    key = 'KRA-KAB'
    sizes = sum(Table(k).size for k in needed(key))
    start = time.time()
    build([key], scratch, args.workers, args.memory, quiet=True, solvers=args.solvers)
    secs = time.time() - start
    shutil.rmtree(scratch, ignore_errors=True)
    rate = sizes / secs
    total = sum(Table(k).size for k in all_keys())
    print(f'speed test: {sizes:,} positions in {secs:.0f} s with {args.workers} processes '
          f'= {rate:,.0f} positions/s')
    print(f'all {len(all_keys())} tables: {total / 1e9:.1f} billion positions, about '
          f'{total / rate / 3600:.1f} hours (big tables solve a little slower), '
          f'{total / 2**30:.1f} GB on disk')


def main():
    ap = argparse.ArgumentParser(description='Endgame tablebases for BetaQi')
    ap.add_argument('command', choices=['build', 'speed', 'list'])
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--only', nargs='+', help='table names, e.g. KR-KBB (default: all)')
    ap.add_argument('--solvers', type=int, default=2,
                    help='processes that solve finished tables at the same time (default 2)')
    ap.add_argument('--memory', type=float, help='GB of memory the solving may use '
                                                  '(default: 60%% of what is free)')
    ap.add_argument('--dir', default=DEFAULT_DIR)
    ap.add_argument('--all', action='store_true', help='list: also tables not built yet')
    args = ap.parse_args()
    if args.command == 'list':
        cmd_list(args)
    elif args.command == 'speed':
        cmd_speed(args)
    else:
        build(args.only or all_keys(), args.dir, args.workers, args.memory, solvers=args.solvers)


if __name__ == '__main__':
    main()
