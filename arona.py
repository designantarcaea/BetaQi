"""
arona.py - A.R.O.N.A., BetaQi's non-MCTS AI.

A.R.O.N.A. uses classic game-tree search, the way chess engines worked
before MCTS and neural networks. While thinking it keeps its own compact
copy of the board (a flat list of 90 numbers plus precomputed move tables),
which is several times faster than xiangqi.GameState. The rules are the
same; test_ai.py checks that both always agree on the legal moves.

Search
  * Negamax with alpha-beta pruning and Principal Variation Search (PVS):
    the best-looking move gets a full search, the others only a quick
    "can it be better?" test, and are searched fully only if it can.
  * Iterative deepening with aspiration windows.
  * Transposition table with Zobrist hashing.
  * Null-move pruning: if we are still winning after passing our turn,
    the position is good enough that it need not be searched fully.
  * Late move reductions: quiet moves sorted late are searched less deeply.
  * Check extension: positions in check are searched one ply deeper, so
    mating attacks are seen further ahead.
  * Quiescence search (captures only) with delta pruning, skipping
    captures that obviously lose material.
  * Move ordering: transposition-table move, captures (most valuable
    victim first), killer moves, history heuristic.
  * Game rules inside the search: a repeated position counts as the end of
    the game, lost for a side that gave check with every move of the
    repetition (perpetual check, 长将) and drawn otherwise; 60 moves each
    without a capture, or no attacking pieces left, is a draw.
  * At the root the exact repetition rules of xiangqi.py (with mate threats
    and chases) are used: a move that wins by them is played at once, and
    moves that lose by them are left out.
  * Endgame tablebases (tablebase.py, if built): a game position that is in
    a table is played perfectly from the table. Inside the search every
    position in a table gets its exact score (mate in so many plies, or a
    draw), so captures into won or drawn endgames are judged exactly.
  * Draw offers (draw_verdict): a short search (2 s at most); accepted
    unless A.R.O.N.A. finds itself better by more than half a Soldier.

Evaluation (from Red's point of view)
  * Material, blended between middlegame and endgame values: horses grow
    stronger and cannons weaker as the board empties.
  * Piece-square tables: bonuses for good squares.
  * General safety: missing Advisors / Elephants cost more while the
    opponent still has Chariots, Horses and Cannons.
  * A side with nothing left that can attack cannot win.

Thinking intensity (LEVELS): BASIC, ADVANCED, EXPERT and MASTER differ in
thinking time, maximum depth, and a little randomness on the easy levels.
"""

import random
import time

import xiangqi as xq

# ----------------------------------------------------------------------------
# Pieces inside the engine: kind + 8 * side (Red = 0, Black = 1); 0 = empty.
# ----------------------------------------------------------------------------
K, A, B, N, R, C, P = 1, 2, 3, 4, 5, 6, 7
KIND_OF_LETTER = {'K': K, 'A': A, 'B': B, 'N': N, 'R': R, 'C': C, 'P': P}
RED, BLACK = 0, 1
SQUARES = 90                      # square = row * 9 + col

#            -  K   A    B    N    R    C    P
VALUE_MG = [0, 0, 200, 200, 400, 900, 460, 100]   # middlegame
VALUE_EG = [0, 0, 180, 180, 450, 950, 420, 140]   # endgame
VALUE = VALUE_MG                                   # for move ordering
PHASE_WEIGHT = [0, 0, 0, 0, 1, 2, 1, 0]            # Chariots count double
MAX_PHASE = 16                                     # all Chariots, Horses, Cannons

MATE = 100_000
MATE_BOUND = MATE - 1000          # a score beyond this means "forced mate"
INF = MATE + 1
NO_CAPTURE_DRAW_PLIES = xq.NO_CAPTURE_DRAW_PLIES
MAX_PLY = 100
TEMPO = 10                        # small bonus for having the move
ASPIRATION = 50                   # half-width of the aspiration window
DELTA_MARGIN = 200                # quiescence delta pruning margin
TT_LIMIT = 600_000                # transposition-table entries before clearing
EXACT, LOWER, UPPER = 0, 1, 2

# Thinking intensity. time = seconds per move, depth = maximum plies,
# noise = random centipawns added to each root move (easy levels only).
LEVELS = {
    'BASIC':    {'time': 0.5,  'depth': 2,  'noise': 60, 'note': 'beginner'},
    'ADVANCED': {'time': 1.5,  'depth': 4,  'noise': 15, 'note': 'club player'},
    'EXPERT':   {'time': 4.0,  'depth': 64, 'noise': 0,  'note': 'strong'},
    'MASTER':   {'time': 10.0, 'depth': 64, 'noise': 0,  'note': 'strongest'},
}
DEFAULT_LEVEL = 'EXPERT'


# ----------------------------------------------------------------------------
# Piece-square tables, seen from Red: row 0 is Black's back line, row 9 Red's.
# Black uses the same tables upside down.
# ----------------------------------------------------------------------------
PST_P = [
    [10, 15, 20, 30, 35, 30, 20, 15, 10],    # on the last line it can only go sideways
    [60, 80, 95, 110, 130, 110, 95, 80, 60],  # next to the enemy palace
    [55, 70, 85, 100, 110, 100, 85, 70, 55],
    [50, 60, 70, 80, 85, 80, 70, 60, 50],
    [40, 48, 56, 60, 62, 60, 56, 48, 40],    # just across the river
    [2, 0, 8, 0, 8, 0, 8, 0, 2],
    [0, 0, -2, 0, 4, 0, -2, 0, 0],           # starting row
    [0] * 9, [0] * 9, [0] * 9,
]
PST_N = [
    [4, 8, 16, 12, 4, 12, 16, 8, 4],
    [4, 10, 28, 16, 8, 16, 28, 10, 4],
    [12, 14, 16, 20, 18, 20, 16, 14, 12],
    [8, 24, 18, 24, 20, 24, 18, 24, 8],
    [6, 16, 14, 18, 16, 18, 14, 16, 6],
    [4, 12, 16, 14, 12, 14, 16, 12, 4],
    [2, 6, 8, 6, 10, 6, 8, 6, 2],
    [4, 2, 8, 8, 4, 8, 8, 2, 4],
    [0, 2, 4, 4, -2, 4, 4, 2, 0],
    [0, -4, 0, 0, 0, 0, 0, -4, 0],           # undeveloped horses
]
PST_R = [
    [14, 14, 12, 18, 16, 18, 12, 14, 14],
    [16, 20, 18, 24, 26, 24, 18, 20, 16],
    [12, 12, 12, 18, 18, 18, 12, 12, 12],
    [12, 18, 16, 22, 22, 22, 16, 18, 12],
    [12, 14, 12, 18, 18, 18, 12, 14, 12],
    [12, 16, 14, 20, 20, 20, 14, 16, 12],
    [6, 10, 8, 14, 14, 14, 8, 10, 6],
    [4, 8, 6, 14, 12, 14, 6, 8, 4],
    [8, 4, 8, 16, 8, 16, 8, 4, 8],
    [-2, 10, 6, 14, 12, 14, 6, 10, -2],      # corner chariot not developed yet
]
PST_C = [
    [6, 4, 0, -10, -12, -10, 0, 4, 6],
    [2, 2, 0, -4, -14, -4, 0, 2, 2],
    [2, 2, 0, -10, -8, -10, 0, 2, 2],
    [0, 0, -2, 4, 10, 4, -2, 0, 0],
    [0, 0, 0, 2, 8, 2, 0, 0, 0],
    [-2, 0, 4, 2, 6, 2, 4, 0, -2],
    [0, 0, 0, 2, 4, 2, 0, 0, 0],
    [4, 0, 8, 6, 10, 6, 8, 0, 4],            # (7,4) = the "central cannon"
    [0, 2, 4, 6, 6, 6, 4, 2, 0],
    [0, 0, 2, 6, 6, 6, 2, 0, 0],
]


def _table(entries):
    t = [[0] * 9 for _ in range(10)]
    for (r, c), v in entries.items():
        t[r][c] = v
    return t


PST_A = _table({(8, 4): 3})
PST_B = _table({(7, 4): 3, (7, 0): -2, (7, 8): -2, (5, 2): -2, (5, 6): -2})
PST_K = _table({(9, 3): -4, (9, 5): -4, (8, 4): -8, (8, 3): -10, (8, 5): -10,
                (7, 4): -15, (7, 3): -18, (7, 5): -18})
PST = {K: PST_K, A: PST_A, B: PST_B, N: PST_N, R: PST_R, C: PST_C, P: PST_P}

# MGS / EGS[piece][square]: value + bonus, positive for Red and negative for
# Black, so the board's score is simply the sum over all pieces.
MGS = [[0] * SQUARES for _ in range(16)]
EGS = [[0] * SQUARES for _ in range(16)]
for _side in (RED, BLACK):
    _sign = 1 if _side == RED else -1
    for _kind, _tab in PST.items():
        _p = _kind + 8 * _side
        for _r in range(10):
            for _c in range(9):
                _bonus = _tab[_r if _side == RED else 9 - _r][_c]
                MGS[_p][_r * 9 + _c] = _sign * (VALUE_MG[_kind] + _bonus)
                EGS[_p][_r * 9 + _c] = _sign * (VALUE_EG[_kind] + _bonus)

_rng = random.Random(20261204)
ZOBRIST = [[_rng.getrandbits(64) for _ in range(SQUARES)] for _ in range(16)]
ZOBRIST_SIDE = _rng.getrandbits(64)


# ----------------------------------------------------------------------------
# Precomputed move tables (built once from the rules in xiangqi.py)
# ----------------------------------------------------------------------------
def _walk(r, c, dr, dc):
    r, c = r + dr, c + dc
    while xq.in_board(r, c):
        yield r * 9 + c
        r, c = r + dr, c + dc


RAYS = []                                   # RAYS[s] = (up, down, left, right)
KNIGHT = []                                 # KNIGHT[s] = [(to, leg)]
KNIGHT_FROM = [[] for _ in range(SQUARES)]  # horses that can jump onto s: [(from, leg)]
KING_MOVES, ADVISOR_MOVES, ELEPHANT_MOVES, PAWN_MOVES = [], [], [], []
KING_FROM, ADVISOR_FROM, ELEPHANT_FROM, PAWN_FROM = [], [], [], []

for _s in range(SQUARES):
    _r, _c = divmod(_s, 9)
    RAYS.append(tuple(tuple(_walk(_r, _c, dr, dc)) for dr, dc in xq.ORTHO))
    _moves = []
    for dr, dc in xq.HORSE:
        tr, tc = _r + dr, _c + dc
        if xq.in_board(tr, tc):
            leg = (_r + dr // 2) * 9 + _c if abs(dr) == 2 else _r * 9 + _c + dc // 2
            _moves.append((tr * 9 + tc, leg))
    KNIGHT.append(_moves)
for _s in range(SQUARES):
    for _to, _leg in KNIGHT[_s]:
        KNIGHT_FROM[_to].append((_s, _leg))

for _side in (RED, BLACK):
    xs = xq.RED if _side == RED else xq.BLACK
    kings, advisors, elephants, pawns = [], [], [], []
    for _s in range(SQUARES):
        _r, _c = divmod(_s, 9)
        kings.append([(_r + dr) * 9 + _c + dc for dr, dc in xq.ORTHO
                      if xq.in_palace(xs, _r + dr, _c + dc)])
        advisors.append([(_r + dr) * 9 + _c + dc for dr, dc in xq.DIAG
                         if xq.in_palace(xs, _r + dr, _c + dc)])
        elephants.append([((_r + 2 * dr) * 9 + _c + 2 * dc, (_r + dr) * 9 + _c + dc)
                          for dr, dc in xq.DIAG
                          if xq.in_board(_r + 2 * dr, _c + 2 * dc)
                          and xq.on_own_side(xs, _r + 2 * dr)])
        targets = [(_r + xq.FORWARD[xs], _c)]
        if xq.crossed_river(xs, _r):
            targets += [(_r, _c - 1), (_r, _c + 1)]
        pawns.append([tr * 9 + tc for tr, tc in targets if xq.in_board(tr, tc)])
    KING_MOVES.append(kings)
    ADVISOR_MOVES.append(advisors)
    ELEPHANT_MOVES.append(elephants)
    PAWN_MOVES.append(pawns)
    # Reverse tables: which squares attack a given square (for capture safety).
    king_from = [[] for _ in range(SQUARES)]
    advisor_from = [[] for _ in range(SQUARES)]
    elephant_from = [[] for _ in range(SQUARES)]
    pawn_from = [[] for _ in range(SQUARES)]
    for _s in range(SQUARES):
        _r, _c = divmod(_s, 9)
        if xq.in_palace(xs, _r, _c):
            for _to in kings[_s]:
                king_from[_to].append(_s)
            for _to in advisors[_s]:
                advisor_from[_to].append(_s)
        if xq.on_own_side(xs, _r):
            for _to, _eye in elephants[_s]:
                elephant_from[_to].append((_s, _eye))
        for _to in pawns[_s]:
            pawn_from[_to].append(_s)
    KING_FROM.append(king_from)
    ADVISOR_FROM.append(advisor_from)
    ELEPHANT_FROM.append(elephant_from)
    PAWN_FROM.append(pawn_from)


def _piece_code(code):
    return KIND_OF_LETTER[code[1]] + (8 if code[0] == xq.BLACK else 0)


def _hash_of(game):
    h = ZOBRIST_SIDE if game.turn == xq.BLACK else 0
    for r in range(10):
        row = game.board[r]
        for c in range(9):
            if row[c] is not None:
                h ^= ZOBRIST[_piece_code(row[c])][r * 9 + c]
    return h


def _past_hashes(game):
    """Hashes of the positions before each move of the game so far, and
    whether each of those moves gave check."""
    g = game.copy()
    moves = []
    while g.history:
        moves.append(g.undo())
    hashes, checks = [], []
    for m in reversed(moves):
        hashes.append(_hash_of(g))
        g.make_move(m)
        checks.append(g.in_check())
    return hashes, checks


def move_to_tuple(m):
    frm, to = m >> 7, m & 127
    return frm // 9, frm % 9, to // 9, to % 9


def move_from_tuple(move):
    fr, fc, tr, tc = move
    return (fr * 9 + fc) << 7 | (tr * 9 + tc)


def _to_tt(score, ply):
    """Mate scores are stored relative to the position, not to the root."""
    if score >= MATE_BOUND:
        return score + ply
    if score <= -MATE_BOUND:
        return score - ply
    return score


def _from_tt(score, ply):
    if score >= MATE_BOUND:
        return score - ply
    if score <= -MATE_BOUND:
        return score + ply
    return score


def describe_score(score):
    if score >= MATE_BOUND:
        return f'mate in {(MATE - score + 1) // 2}'
    if score <= -MATE_BOUND:
        return f'mated in {(MATE + score) // 2}'
    return f'{score / 100:+.1f}'


def endgame_tables(tables=True):
    """The endgame tablebases an AI should use: for True the shared ones in
    tablebases/ (None if none are built), a Tablebase as it is, else None."""
    if tables is True:
        import tablebase          # (here: tablebase.py imports this module)
        return tablebase.shared()
    return tables or None


def table_score(hit, ply, clock):
    """A table result (WIN 1 / DRAW 0 / LOSS -1 for the side to move, plies
    to mate) as a search score at `ply`; None if the 60-move rule might end
    the game first (the table does not count those moves)."""
    result, plies = hit
    if result == 0:
        return 0
    if clock + plies >= NO_CAPTURE_DRAW_PLIES:
        return None
    return MATE - ply - plies if result > 0 else -MATE + ply + plies


# ----------------------------------------------------------------------------
# The engine's board
# ----------------------------------------------------------------------------
class Board:
    """Fast board for searching. A move is one int: from_square << 7 | to_square."""

    def __init__(self, game):
        self.sq = [0] * SQUARES
        self.pieces = [set(), set()]     # squares occupied by each side
        self.king = [0, 0]
        self.count = [0] * 16            # how many of each piece code
        self.mg = self.eg = self.phase = 0
        for r in range(10):
            for c in range(9):
                code = game.board[r][c]
                if code is None:
                    continue
                p = _piece_code(code)
                s = r * 9 + c
                self.sq[s] = p
                self.pieces[p >> 3].add(s)
                self.count[p] += 1
                self.mg += MGS[p][s]
                self.eg += EGS[p][s]
                self.phase += PHASE_WEIGHT[p & 7]
                if p & 7 == K:
                    self.king[p >> 3] = s
        self.side = RED if game.turn == xq.RED else BLACK
        self.hash = _hash_of(game)
        # for the repetition rules: the hash before each move, and whether the move gave check
        self.past, self.checks = _past_hashes(game)
        self.clock = game.no_capture_plies
        self.undo_stack = []

    # ----- moves -----
    def make(self, m, find_check=True):
        """Play move m. find_check=False skips finding out whether it gives
        check (recorded as no check): for moves that are taken back at once,
        or captures, which no repetition can go back past."""
        frm, to = m >> 7, m & 127
        sq = self.sq
        p, cap = sq[frm], sq[to]
        side = self.side
        self.undo_stack.append((m, cap, self.hash, self.mg, self.eg, self.clock))
        self.past.append(self.hash)
        sq[to] = p
        sq[frm] = 0
        mine = self.pieces[side]
        mine.discard(frm)
        mine.add(to)
        h = self.hash ^ ZOBRIST[p][frm] ^ ZOBRIST[p][to] ^ ZOBRIST_SIDE
        mgp, egp = MGS[p], EGS[p]
        mg = self.mg + mgp[to] - mgp[frm]
        eg = self.eg + egp[to] - egp[frm]
        if cap:
            self.pieces[side ^ 1].discard(to)
            h ^= ZOBRIST[cap][to]
            mg -= MGS[cap][to]
            eg -= EGS[cap][to]
            self.phase -= PHASE_WEIGHT[cap & 7]
            self.count[cap] -= 1
            self.clock = 0
        else:
            self.clock += 1
        if p & 7 == K:
            self.king[side] = to
        self.hash, self.mg, self.eg = h, mg, eg
        self.side = side ^ 1
        self.checks.append(find_check and self.in_check(side ^ 1))

    def unmake(self):
        m, cap, self.hash, self.mg, self.eg, self.clock = self.undo_stack.pop()
        self.past.pop()
        self.checks.pop()
        frm, to = m >> 7, m & 127
        side = self.side ^ 1             # the side that made the move
        self.side = side
        sq = self.sq
        p = sq[to]
        sq[frm] = p
        sq[to] = cap
        mine = self.pieces[side]
        mine.discard(to)
        mine.add(frm)
        if cap:
            self.pieces[side ^ 1].add(to)
            self.phase += PHASE_WEIGHT[cap & 7]
            self.count[cap] += 1
        if p & 7 == K:
            self.king[side] = frm

    def make_null(self):
        """Pass the turn (used by null-move pruning)."""
        self.undo_stack.append((0, 0, self.hash, self.mg, self.eg, self.clock))
        self.past.append(self.hash)
        self.checks.append(False)
        self.hash ^= ZOBRIST_SIDE
        self.side ^= 1
        self.clock = 0

    def unmake_null(self):
        _, _, self.hash, self.mg, self.eg, self.clock = self.undo_stack.pop()
        self.past.pop()
        self.checks.pop()
        self.side ^= 1

    def gen(self, captures_only=False):
        """Moves that follow the piece rules (the own General may still be in check)."""
        sq = self.sq
        side = self.side
        moves = []
        add = moves.append
        for frm in self.pieces[side]:
            kind = sq[frm] & 7
            base = frm << 7
            if kind == R:
                for ray in RAYS[frm]:
                    for to in ray:
                        t = sq[to]
                        if t == 0:
                            if not captures_only:
                                add(base | to)
                        else:
                            if t >> 3 != side:
                                add(base | to)
                            break
            elif kind == C:
                for ray in RAYS[frm]:
                    jumped = False
                    for to in ray:
                        t = sq[to]
                        if not jumped:
                            if t == 0:
                                if not captures_only:
                                    add(base | to)
                            else:
                                jumped = True
                        elif t:
                            if t >> 3 != side:
                                add(base | to)
                            break
            elif kind == N:
                for to, leg in KNIGHT[frm]:
                    if sq[leg] == 0:
                        t = sq[to]
                        if t == 0:
                            if not captures_only:
                                add(base | to)
                        elif t >> 3 != side:
                            add(base | to)
            else:
                if kind == P:
                    targets = PAWN_MOVES[side][frm]
                elif kind == B:
                    targets = [to for to, eye in ELEPHANT_MOVES[side][frm] if sq[eye] == 0]
                elif kind == A:
                    targets = ADVISOR_MOVES[side][frm]
                else:
                    targets = KING_MOVES[side][frm]
                for to in targets:
                    t = sq[to]
                    if t == 0:
                        if not captures_only:
                            add(base | to)
                    elif t >> 3 != side:
                        add(base | to)
        return moves

    def legal_moves(self):
        side = self.side
        result = []
        for m in self.gen():
            self.make(m, False)
            if not self.in_check(side):
                result.append(m)
            self.unmake()
        return result

    # ----- attacks -----
    def in_check(self, side):
        """Is `side`'s General attacked, or facing the other General?"""
        sq = self.sq
        k = self.king[side]
        e = 8 * (side ^ 1)
        e_rook, e_cannon, e_king = e + R, e + C, e + K
        for d, ray in enumerate(RAYS[k]):
            jumped = False
            for s in ray:
                t = sq[s]
                if t:
                    if not jumped:
                        if t == e_rook or (t == e_king and d < 2):
                            return True
                        jumped = True
                    else:
                        if t == e_cannon:
                            return True
                        break
        e_horse = e + N
        for frm, leg in KNIGHT_FROM[k]:
            if sq[frm] == e_horse and sq[leg] == 0:
                return True
        e_pawn = e + P
        for frm in PAWN_FROM[side ^ 1][k]:
            if sq[frm] == e_pawn:
                return True
        return False

    def attacked(self, s0, by):
        """Can side `by` capture on square s0 (any piece type)?"""
        sq = self.sq
        o = 8 * by
        rook, cannon = o + R, o + C
        for ray in RAYS[s0]:
            jumped = False
            for s in ray:
                t = sq[s]
                if t:
                    if not jumped:
                        if t == rook:
                            return True
                        jumped = True
                    else:
                        if t == cannon:
                            return True
                        break
        horse = o + N
        for frm, leg in KNIGHT_FROM[s0]:
            if sq[frm] == horse and sq[leg] == 0:
                return True
        pawn = o + P
        for frm in PAWN_FROM[by][s0]:
            if sq[frm] == pawn:
                return True
        for frm in KING_FROM[by][s0]:
            if sq[frm] == o + K:
                return True
        for frm in ADVISOR_FROM[by][s0]:
            if sq[frm] == o + A:
                return True
        for frm, eye in ELEPHANT_FROM[by][s0]:
            if sq[frm] == o + B and sq[eye] == 0:
                return True
        return False

    def repetition_value(self):
        """None if the current position (same side to move) has not occurred
        before. Otherwise the repetition is taken as the game's ruling, with
        the perpetual-check rule (the full rules, with chases, are in
        xiangqi.py and are used for the real game): -1 if the side to move
        gave check with every one of its moves since then and the other side
        did not (it loses), +1 the other way round, else 0 (draw)."""
        past = self.past
        h = self.hash
        n = len(past)
        stop = max(n - self.clock - 1, n - 40, -1)
        for i in range(n - 2, stop, -2):
            if past[i] == h:
                checks = self.checks
                mine = all(checks[j] for j in range(i, n, 2))
                theirs = all(checks[j] for j in range(i + 1, n, 2))
                return -1 if mine and not theirs else 1 if theirs and not mine else 0
        return None

    def has_attackers(self, side):
        cnt, o = self.count, 8 * side
        return cnt[o + R] + cnt[o + N] + cnt[o + C] > 0

    def dead_draw(self):
        """Neither side has a piece that can cross the river: nobody can win."""
        c = self.count                   # (written out: this runs at every node)
        return not (c[R] or c[8 + R] or c[N] or c[8 + N] or c[C] or c[8 + C]
                    or c[P] or c[8 + P])

    # ----- evaluation -----
    def evaluate(self):
        """Static score for the side to move (positive = good for it)."""
        ph = self.phase if self.phase < MAX_PHASE else MAX_PHASE
        score = (self.mg * ph + self.eg * (MAX_PHASE - ph)) // MAX_PHASE
        cnt = self.count
        red_attack = 2 * cnt[R] + cnt[N] + cnt[C]
        black_attack = 2 * cnt[8 + R] + cnt[8 + N] + cnt[8 + C]
        red_guards = cnt[A] + cnt[B]
        black_guards = cnt[8 + A] + cnt[8 + B]
        score += 6 * ((4 - black_guards) * red_attack - (4 - red_guards) * black_attack)
        # Without pieces that can attack, a material lead cannot be turned into a win.
        if score > 0 and red_attack + cnt[P] == 0:
            score //= 8
        elif score < 0 and black_attack + cnt[8 + P] == 0:
            score = -(-score // 8)
        return (score if self.side == RED else -score) + TEMPO


def evaluate(board):
    """Static evaluation of a 2-D xiangqi board, from Red's point of view."""
    return Board(xq.GameState(board=[row[:] for row in board])).evaluate() - TEMPO


# ----------------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------------
class Search:
    """The search for one move. A fresh object per move means that a search
    which was cancelled (for example after Undo) cannot disturb the next one."""

    def __init__(self, game, time_limit, max_depth=64, noise=0, control=None, avoid=(),
                 tables=True):
        self.board = Board(game)
        self.avoid = set(avoid)          # root moves that lose by the repetition rules
        self.tables = endgame_tables(tables)       # exact scores for endgames in a table
        self.table_hits = 0
        self.score = None                # of the move run() returns, once it has run
        self.time_limit = time_limit
        self.max_depth = max_depth
        self.noise = noise
        self.control = control
        self.start = time.perf_counter()
        self.deadline = self.start + time_limit
        self.nodes = 0
        self.stopped = False
        self.tt = {}                               # hash -> (depth, score, type, move)
        self.killers = [[0, 0] for _ in range(MAX_PLY + 2)]
        self.history = [0] * (16 * SQUARES)        # (piece, to) -> cutoff score

    def _check_time(self):
        if time.perf_counter() > self.deadline or (self.control is not None
                                                    and self.control.cancelled):
            self.stopped = True

    def _order(self, moves, tt_move, ply):
        sq = self.board.sq
        k1, k2 = self.killers[ply]
        hist = self.history

        def priority(m):
            if m == tt_move:
                return 1 << 30
            victim = sq[m & 127]
            if victim:      # most valuable victim first, then least valuable attacker
                return (1 << 26) + VALUE[victim & 7] * 64 - VALUE[sq[m >> 7] & 7]
            if m == k1:
                return 1 << 25
            if m == k2:
                return (1 << 25) - 1
            return hist[sq[m >> 7] * SQUARES + (m & 127)]

        moves.sort(key=priority, reverse=True)
        return moves

    def _good_quiet_move(self, m, depth, ply):
        killers = self.killers[ply]
        if killers[0] != m:
            killers[1] = killers[0]
            killers[0] = m
        i = self.board.sq[m >> 7] * SQUARES + (m & 127)
        self.history[i] = min(self.history[i] + depth * depth, 1 << 24)

    def search(self, depth, alpha, beta, ply, in_check, allow_null=True):
        """Score for the side to move, looking `depth` plies ahead."""
        self.nodes += 1
        if not self.nodes & 1023:
            self._check_time()
        if self.stopped:
            return 0
        b = self.board
        repeated = b.repetition_value()
        if repeated is not None:          # perpetual check loses, other repetitions draw
            return 0 if repeated == 0 else (MATE - ply if repeated > 0 else -MATE + ply)
        if b.clock >= NO_CAPTURE_DRAW_PLIES or b.dead_draw():
            return 0
        if b.phase <= 2 and self.tables is not None:      # (phase 2: one Chariot at most)
            hit = self.tables.probe_board(b)
            if hit is not None:
                score = table_score(hit, ply, b.clock)
                if score is not None:
                    self.table_hits += 1
                    return score
        # Mate-distance pruning: a shorter mate was already found.
        if alpha < -MATE + ply:
            alpha = -MATE + ply
        if beta > MATE - ply - 1:
            beta = MATE - ply - 1
        if alpha >= beta:
            return alpha
        if in_check:
            depth += 1                                    # check extension
        if depth <= 0 or ply >= MAX_PLY:
            return self.quiesce(alpha, beta, ply)

        pv_node = beta - alpha > 1
        h = b.hash
        tt_move = 0
        entry = self.tt.get(h)
        if entry is not None:
            e_depth, e_score, e_type, tt_move = entry
            if e_depth >= depth and not pv_node:
                e_score = _from_tt(e_score, ply)
                if (e_type == EXACT or (e_type == LOWER and e_score >= beta)
                        or (e_type == UPPER and e_score <= alpha)):
                    return e_score

        # Null-move pruning: let the opponent move twice; if we are still fine,
        # this position is too good for the opponent to allow.
        if (allow_null and not pv_node and not in_check and depth >= 3
                and b.has_attackers(b.side) and b.evaluate() >= beta):
            reduction = 3 if depth >= 6 else 2
            b.make_null()
            score = -self.search(depth - 1 - reduction, -beta, -beta + 1, ply + 1, False, False)
            b.unmake_null()
            if self.stopped:
                return 0
            if score >= beta:
                return beta

        side = b.side
        sq = b.sq
        k1, k2 = self.killers[ply]
        alpha_start = alpha
        best, best_move, legal = -INF, 0, 0
        for m in self._order(b.gen(), tt_move, ply):
            captured = sq[m & 127]
            b.make(m)
            if b.in_check(side):                          # illegal move
                b.unmake()
                continue
            legal += 1
            gives_check = b.checks[-1]
            if legal == 1:
                score = -self.search(depth - 1, -beta, -alpha, ply + 1, gives_check)
            else:
                # Late move reduction for quiet moves sorted late in the list.
                reduction = 0
                if (depth >= 3 and legal > 3 and not captured and not in_check
                        and not gives_check and m != k1 and m != k2):
                    reduction = min(1 if legal <= 8 else 2, depth - 2)
                score = -self.search(depth - 1 - reduction, -alpha - 1, -alpha, ply + 1,
                                     gives_check)
                if score > alpha and reduction:
                    score = -self.search(depth - 1, -alpha - 1, -alpha, ply + 1, gives_check)
                if alpha < score < beta:
                    score = -self.search(depth - 1, -beta, -alpha, ply + 1, gives_check)
            b.unmake()
            if self.stopped:
                return 0
            if score > best:
                best, best_move = score, m
                if score > alpha:
                    alpha = score
                    if score >= beta:
                        if not captured:
                            self._good_quiet_move(m, depth, ply)
                        break

        if legal == 0:          # checkmate or stalemate: both lose in Xiangqi
            return -MATE + ply
        if best <= alpha_start:
            entry_type = UPPER
        elif best >= beta:
            entry_type = LOWER
        else:
            entry_type = EXACT
        if len(self.tt) >= TT_LIMIT:
            self.tt.clear()
        self.tt[h] = (depth, _to_tt(best, ply), entry_type, best_move)
        return best

    def quiesce(self, alpha, beta, ply):
        """Follow captures until the position is quiet."""
        self.nodes += 1
        if not self.nodes & 1023:
            self._check_time()
        if self.stopped:
            return 0
        b = self.board
        if b.phase <= 2 and self.tables is not None:
            hit = self.tables.probe_board(b)
            if hit is not None:
                score = table_score(hit, ply, b.clock)
                if score is not None:
                    self.table_hits += 1
                    return score
        stand_pat = b.evaluate()
        if stand_pat >= beta or ply >= MAX_PLY:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat
        sq = b.sq
        side = b.side
        captures = b.gen(captures_only=True)
        captures.sort(key=lambda m: VALUE[sq[m & 127] & 7] * 64 - VALUE[sq[m >> 7] & 7],
                      reverse=True)
        for m in captures:
            to = m & 127
            gain = VALUE[sq[to] & 7]
            if stand_pat + gain + DELTA_MARGIN <= alpha:
                continue                       # even winning this piece is not enough
            if gain < VALUE[sq[m >> 7] & 7] and b.attacked(to, side ^ 1):
                continue                       # cheap piece, defended: loses material
            b.make(m, False)
            if b.in_check(side):
                b.unmake()
                continue
            score = -self.quiesce(-beta, -alpha, ply + 1)
            b.unmake()
            if self.stopped:
                return 0
            if score >= beta:
                return score
            if score > alpha:
                alpha = score
        return alpha

    def _root(self, moves, depth, alpha, beta):
        """PVS over the root moves. Returns (best move, score) among the moves
        searched completely whose score beat alpha, or (None, None)."""
        b = self.board
        side = b.side
        best_move = best = None
        for i, m in enumerate(moves):
            b.make(m)
            check = b.checks[-1]
            if i == 0:
                score = -self.search(depth - 1, -beta, -alpha, 1, check)
            else:
                score = -self.search(depth - 1, -alpha - 1, -alpha, 1, check)
                if alpha < score < beta:
                    score = -self.search(depth - 1, -beta, -alpha, 1, check)
            b.unmake()
            if self.stopped:
                break
            if score > alpha:
                alpha, best_move, best = score, m, score
                if score >= beta:
                    break
        return best_move, best

    def _root_with_noise(self, moves, depth, noise):
        """Exact score for every root move, plus a little randomness (easy levels)."""
        b = self.board
        side = b.side
        best_move = best = None
        best_noisy = -2 * INF
        for m in moves:
            b.make(m)
            score = -self.search(depth - 1, -INF, INF, 1, b.checks[-1])
            b.unmake()
            if self.stopped:
                return None, None
            noisy = score + (noise[m] if abs(score) < MATE_BOUND else 0)
            if noisy > best_noisy:
                best_noisy, best_move, best = noisy, m, score
        return best_move, best

    def run(self):
        """Iterative deepening. Returns (move as a tuple, short description)."""
        b = self.board
        moves = self._order(b.legal_moves(), 0, 0)
        if not moves:
            return None, 'no legal moves'
        moves = [m for m in moves if m not in self.avoid] or moves
        if len(moves) == 1:
            return move_to_tuple(moves[0]), 'only one legal move'
        noise = ({m: random.randint(-self.noise, self.noise) for m in moves}
                 if self.noise else None)

        best_move, best_score, depth_done = moves[0], None, 0
        for depth in range(1, self.max_depth + 1):
            if noise:
                move, score = self._root_with_noise(moves, depth, noise)
            elif depth >= 4 and best_score is not None and abs(best_score) < MATE_BOUND:
                lo, hi = best_score - ASPIRATION, best_score + ASPIRATION
                move, score = self._root(moves, depth, lo, hi)
                if not self.stopped and (move is None or score >= hi):
                    m2, s2 = self._root(moves, depth, -INF, INF)   # outside the window
                    if m2 is not None and (not self.stopped or move is None or s2 >= score):
                        move, score = m2, s2
            else:
                move, score = self._root(moves, depth, -INF, INF)
            if move is not None:
                best_move, best_score = move, score
                moves.remove(move)
                moves.insert(0, move)          # search it first next time
            if self.stopped:
                break
            depth_done = depth
            if abs(best_score) >= MATE_BOUND and MATE - abs(best_score) <= depth:
                break       # a forced mate inside the depth searched (a longer one, as from
                            # the endgame tables, may still have a faster one deeper down)
            if time.perf_counter() - self.start > self.time_limit * 0.5:
                break                          # the next depth would not finish in time

        info = (f'depth {depth_done} · {self.nodes:,} positions · '
                f'{time.perf_counter() - self.start:.1f} s')
        if best_score is not None:
            info += ' · ' + describe_score(best_score)
        if self.table_hits:
            info += f' · {self.table_hits:,} tablebase hits'
        self.score = best_score          # (AL-1S looks at it for its mate check)
        return move_to_tuple(best_move), info


class Arona:
    """The A.R.O.N.A. model as it appears in the AI model list."""

    name = 'A.R.O.N.A.'
    description = 'Alpha-beta search (not MCTS)'
    uses_levels = True
    levels = tuple(LEVELS)           # BASIC, ADVANCED, EXPERT, MASTER

    def __init__(self, time_limit=None, tables=True):
        self.time_limit = time_limit     # if set, overrides the level's time (tests)
        self.tables = tables             # endgame tablebases: True = tablebases/ if built

    def level_note(self, level):
        s = LEVELS[level]
        return f'~{s["time"]:g} s per move · {s["note"]}'

    def consider_draw(self, game, control=None):
        """The opponent (to move) offers a draw: (accept?, info)."""
        level = getattr(control, 'level', None) or DEFAULT_LEVEL
        t = self.time_limit if self.time_limit is not None else LEVELS[level]['time']
        return draw_verdict(game, min(t, DRAW_THINK), control, endgame_tables(self.tables))

    def choose_move(self, game, control=None):
        level = getattr(control, 'level', None) or DEFAULT_LEVEL
        s = LEVELS[level]
        t = self.time_limit if self.time_limit is not None else s['time']
        win, avoid = rule_verdicts(game)
        tables = endgame_tables(self.tables)
        known = None
        if win is None and tables is not None and one_attacker(game):
            known = table_move(tables, Board(game), avoid)
        if win is not None:
            move, info = win
        elif known is not None and known[0] != 0:          # a won or lost endgame: perfect play
            move, info = known[2], known[3]
        else:
            if known is not None:
                # A drawn endgame: search among the moves that keep the draw,
                # without the tables (they rate every such move 0), so that it
                # still plays for chances.
                avoid, tables = avoid | known[4], None
            move, info = Search(game, t, s['depth'], s['noise'], control, avoid, tables).run()
            if known is not None:
                info = known[3] + ' · ' + info
        if control is not None:
            control.info = info
        return move


DRAW_THINK = 2.0           # seconds, at most, to think about a draw offer
DRAW_MARGIN = 50           # centipawns: a draw offer is declined when better than this


def draw_verdict(game, seconds, control=None, tables=None):
    """The side to move in `game` offers a draw to the other side, played by
    A.R.O.N.A.'s search: (accept?, info). A short search from the offerer's
    side, turned round, scores the position for A.R.O.N.A.'s side; the offer
    is accepted unless that is better than DRAW_MARGIN (half a Soldier)."""
    search = Search(game, seconds, control=control, tables=tables)
    search.run()
    if search.score is None:                  # only one legal move: no search was needed
        mine = -Board(game).evaluate()
    else:
        mine = -search.score
    accept = mine <= DRAW_MARGIN
    if mine >= MATE_BOUND:          # (its own moves: the offerer moves first)
        why = f'it mates in {(MATE - mine + 1) // 2}'
    elif mine <= -MATE_BOUND:
        n = (MATE + mine) // 2
        why = 'it is mated next move' if n == 0 else f'it is mated in {n}'
    else:
        why = f'its score {mine / 100:+.1f}'
    return accept, f'{"accepts" if accept else "declines"} the draw ({why})'


def one_attacker(game):
    """Is there exactly one Chariot, Horse, Cannon or Soldier on the board
    (the endgames the tables can hold)?"""
    return sum(p is not None and p[1] in 'RNCP' for row in game.board for p in row) == 1


def table_move(tables, b, avoid=()):
    """If the position on Board b is in an endgame table: (result, plies,
    perfect move as a tuple, info text, moves that give the result away),
    else None. avoid: engine moves that lose by the repetition rules."""
    if tables is None or b.phase > 2:
        return None
    known = tables.root(b, avoid)
    if known is None:
        return None
    import tablebase
    result, plies, move, worse = known
    return result, plies, move_to_tuple(move), tablebase.describe(result, plies), worse


def rule_verdicts(game):
    """Moves that end the game by the repetition rules (the exact ones in
    xiangqi.py): ((move, info) of one that wins, or None; the moves that would
    lose, as engine moves, so the search leaves them out)."""
    win, avoid = None, set()
    for m, out in game.repetition_verdicts().items():
        if out.winner == game.turn:
            win = (m, 'wins by the repetition rules: ' + out.reason)
        elif out.winner is not None:
            avoid.add(move_from_tuple(m))
    return win, avoid
