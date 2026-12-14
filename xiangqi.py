"""
xiangqi.py - Chinese chess (象棋) rules for BetaQi.

This module is pure Python (no pygame), so both the user interface and the
MCTS AI can use it.

Coordinates
    board[row][col]   row 0..9 from top to bottom, col 0..8 from left to right.
    Black starts at the top (rows 0-4), Red at the bottom (rows 5-9).
    Red moves first.

Pieces
    Two-letter strings that match the image names in img/: side + kind.
        side  'w' = Red, 'b' = Black
        kind  K General   A Advisor   B Elephant   N Horse
              R Chariot   C Cannon    P Soldier
    Empty points are None.

Moves
    A tuple (from_row, from_col, to_row, to_col).

Setting up a position
    can_stand, placement_problem and setup_problems (at the end of this file)
    say whether a position made in the position editor could come up in a game.
"""

from collections import namedtuple

RED = 'w'
BLACK = 'b'
ROWS, COLS = 10, 9

# How a game ends follows the Chinese Xiangqi Association's competition rules
# (象棋竞赛规则, 2020 edition; article numbers in the comments):
#   - no legal move (checkmate 将死 or stalemate 困毙): that side loses (4.1);
#   - 60 moves by each side without a capture: draw (自然限着, 4.2.4);
#   - neither side has a piece that can attack: draw (4.2.2);
#   - the same position for the third time (待判局面, 23.1): ruled by the
#     repetition rules (棋例, articles 24-26), see repetition_outcome().
NO_CAPTURE_DRAW_PLIES = 120   # 60 moves by each side without any capture
REPETITION_DRAW = 3           # the same position appears for the third time
MATE_THREAT_CHECKS = 3        # a 杀 threatens mate with at most this many checks in a row
# Piece values for the repetition rules: does a threat win material? (26.6, 26.7)
RULE_VALUE = {'R': 9, 'N': 4, 'C': 4, 'A': 2, 'B': 2, 'P': 1, 'K': 100}

SIDE_NAME = {RED: 'Red', BLACK: 'Black'}
PIECE_NAME = {'K': 'General', 'A': 'Advisor', 'B': 'Elephant', 'N': 'Horse',
              'R': 'Chariot', 'C': 'Cannon', 'P': 'Soldier'}

ORTHO = ((-1, 0), (1, 0), (0, -1), (0, 1))
DIAG = ((-1, -1), (-1, 1), (1, -1), (1, 1))
HORSE = ((-2, -1), (-2, 1), (2, -1), (2, 1),
         (-1, -2), (1, -2), (-1, 2), (1, 2))
FORWARD = {RED: -1, BLACK: 1}   # Red walks up the board, Black walks down

# winner is RED, BLACK, or None for a draw; reason is a short text.
Outcome = namedtuple('Outcome', 'winner reason')


def opponent(side):
    return BLACK if side == RED else RED


def in_board(r, c):
    return 0 <= r < ROWS and 0 <= c < COLS


def in_palace(side, r, c):
    """The 3x3 palace that the General and Advisors may not leave."""
    if not 3 <= c <= 5:
        return False
    return 7 <= r <= 9 if side == RED else 0 <= r <= 2


def on_own_side(side, r):
    """True if row r is on `side`'s half of the river (Elephants must stay there)."""
    return r >= 5 if side == RED else r <= 4


def crossed_river(side, r):
    """True once a Soldier on row r is in the enemy half (it may then move sideways)."""
    return r <= 4 if side == RED else r >= 5


def initial_board():
    board = [[None] * COLS for _ in range(ROWS)]
    for c, kind in enumerate('RNBAKABNR'):
        board[0][c] = BLACK + kind
        board[9][c] = RED + kind
    for c in (1, 7):
        board[2][c] = BLACK + 'C'
        board[7][c] = RED + 'C'
    for c in (0, 2, 4, 6, 8):
        board[3][c] = BLACK + 'P'
        board[6][c] = RED + 'P'
    return board


class GameState:
    """A Xiangqi position plus the move history needed for undo and draw rules."""

    def __init__(self, board=None, turn=RED):
        self.board = board if board is not None else initial_board()
        self.turn = turn
        self.history = []            # stack of (move, captured piece, previous no_capture_plies)
        self.no_capture_plies = 0
        self.kings = {}              # side -> (row, col) of its General
        for r in range(ROWS):
            for c in range(COLS):
                p = self.board[r][c]
                if p is not None and p[1] == 'K':
                    self.kings[p[0]] = (r, c)
        self.position_counts = {self.position_key(): 1}
        self.keys = [self.position_key()]     # the position before each move, and now

    @classmethod
    def from_rows(cls, rows, turn=RED):
        """Build a position from 10 strings of 9 characters (handy for tests).
        Upper case = Red, lower case = Black, '.' = empty, letters as in KABNRCP."""
        board = [[None] * COLS for _ in range(ROWS)]
        for r, line in enumerate(rows):
            for c, ch in enumerate(line):
                if ch != '.':
                    board[r][c] = (RED if ch.isupper() else BLACK) + ch.upper()
        return cls(board, turn)

    def copy(self):
        g = GameState.__new__(GameState)
        g.board = [row[:] for row in self.board]
        g.turn = self.turn
        g.history = list(self.history)
        g.no_capture_plies = self.no_capture_plies
        g.kings = dict(self.kings)
        g.position_counts = dict(self.position_counts)
        g.keys = list(self.keys)
        return g

    def position_key(self):
        return self.turn + ''.join(p or '--' for row in self.board for p in row)

    @property
    def last_move(self):
        return self.history[-1][0] if self.history else None

    # ------------------------------------------------------------------
    # Making and taking back moves
    # ------------------------------------------------------------------
    def make_move(self, move):
        """Play a move (assumed legal). Returns the captured piece or None."""
        fr, fc, tr, tc = move
        piece = self.board[fr][fc]
        captured = self.board[tr][tc]
        self.board[tr][tc] = piece
        self.board[fr][fc] = None
        if piece[1] == 'K':
            self.kings[piece[0]] = (tr, tc)
        self.history.append((move, captured, self.no_capture_plies))
        self.no_capture_plies = 0 if captured else self.no_capture_plies + 1
        self.turn = opponent(self.turn)
        key = self.position_key()
        self.position_counts[key] = self.position_counts.get(key, 0) + 1
        self.keys.append(key)
        return captured

    def undo(self):
        """Take back the last move. Returns that move, or None if there is none."""
        if not self.history:
            return None
        key = self.position_key()
        if self.position_counts.get(key, 0) > 1:
            self.position_counts[key] -= 1
        else:
            self.position_counts.pop(key, None)
        self.keys.pop()
        move, captured, prev_no_capture = self.history.pop()
        fr, fc, tr, tc = move
        piece = self.board[tr][tc]
        self.board[fr][fc] = piece
        self.board[tr][tc] = captured
        if piece[1] == 'K':
            self.kings[piece[0]] = (fr, fc)
        self.no_capture_plies = prev_no_capture
        self.turn = opponent(self.turn)
        return move

    # ------------------------------------------------------------------
    # Fast moves for AI search (no history, no draw bookkeeping)
    # ------------------------------------------------------------------
    def push(self, move):
        """Play a move quickly while searching: only the board, the Generals'
        squares and the turn change. Returns the captured piece (or None);
        take the move back with pop(move, captured)."""
        fr, fc, tr, tc = move
        b = self.board
        piece = b[fr][fc]
        captured = b[tr][tc]
        b[tr][tc] = piece
        b[fr][fc] = None
        if piece[1] == 'K':
            self.kings[piece[0]] = (tr, tc)
        self.turn = BLACK if self.turn == RED else RED
        return captured

    def pop(self, move, captured):
        """Take back a move that was played with push()."""
        fr, fc, tr, tc = move
        b = self.board
        piece = b[tr][tc]
        b[fr][fc] = piece
        b[tr][tc] = captured
        if piece[1] == 'K':
            self.kings[piece[0]] = (fr, fc)
        self.turn = BLACK if self.turn == RED else RED

    def pseudo_moves(self):
        """Moves of the side to move that follow the piece rules but may still
        leave its own General in check. Faster than legal_moves(): a search can
        push() each move and skip it if in_check(mover) is then True."""
        side = self.turn
        moves = []
        for r in range(ROWS):
            row = self.board[r]
            for c in range(COLS):
                p = row[c]
                if p is not None and p[0] == side:
                    self._piece_moves(r, c, p, moves)
        return moves

    # ------------------------------------------------------------------
    # Attacks and check
    # ------------------------------------------------------------------
    def is_attacked(self, r, c, by):
        """True if side `by` attacks point (r, c).

        Meant for General squares: an enemy General on the same file with
        nothing in between also counts (the "flying general" rule).
        Advisors and Elephants never leave their own half, so they can
        never attack the enemy General and are not checked here.
        """
        b = self.board
        # Chariot, Cannon and flying General: look along the four lines.
        for dr, dc in ORTHO:
            rr, cc = r + dr, c + dc
            while in_board(rr, cc) and b[rr][cc] is None:
                rr += dr
                cc += dc
            if not in_board(rr, cc):
                continue
            p = b[rr][cc]
            if p[0] == by and (p[1] == 'R' or (p[1] == 'K' and dc == 0)):
                return True
            # The first piece is a screen; a Cannon behind it attacks (r, c).
            rr += dr
            cc += dc
            while in_board(rr, cc) and b[rr][cc] is None:
                rr += dr
                cc += dc
            if in_board(rr, cc) and b[rr][cc] == by + 'C':
                return True
        # Horse: find horses that could jump onto (r, c) with a free leg.
        horse = by + 'N'
        for dr, dc in HORSE:
            hr, hc = r - dr, c - dc
            if in_board(hr, hc) and b[hr][hc] == horse:
                if abs(dr) == 2:
                    leg = b[hr + dr // 2][hc]
                else:
                    leg = b[hr][hc + dc // 2]
                if leg is None:
                    return True
        # Soldier: from behind (relative to its walking direction) or, once
        # across the river, from the side.
        soldier = by + 'P'
        pr = r - FORWARD[by]
        if in_board(pr, c) and b[pr][c] == soldier:
            return True
        if crossed_river(by, r):
            for cc in (c - 1, c + 1):
                if in_board(r, cc) and b[r][cc] == soldier:
                    return True
        return False

    def in_check(self, side=None):
        side = self.turn if side is None else side
        r, c = self.kings[side]
        return self.is_attacked(r, c, opponent(side))

    # ------------------------------------------------------------------
    # Move generation
    # ------------------------------------------------------------------
    def _piece_moves(self, r, c, piece, out):
        """Append every move of one piece that follows its movement rules,
        without checking whether it leaves its own General in danger."""
        b = self.board
        side, kind = piece[0], piece[1]

        if kind == 'R':                              # Chariot: any distance in a line
            for dr, dc in ORTHO:
                rr, cc = r + dr, c + dc
                while in_board(rr, cc):
                    t = b[rr][cc]
                    if t is None:
                        out.append((r, c, rr, cc))
                    else:
                        if t[0] != side:
                            out.append((r, c, rr, cc))
                        break
                    rr += dr
                    cc += dc

        elif kind == 'C':                            # Cannon: moves like a Chariot,
            for dr, dc in ORTHO:                     # captures by jumping one screen
                rr, cc = r + dr, c + dc
                while in_board(rr, cc) and b[rr][cc] is None:
                    out.append((r, c, rr, cc))
                    rr += dr
                    cc += dc
                rr += dr                             # skip over the screen
                cc += dc
                while in_board(rr, cc):
                    t = b[rr][cc]
                    if t is not None:
                        if t[0] != side:
                            out.append((r, c, rr, cc))
                        break
                    rr += dr
                    cc += dc

        elif kind == 'N':                            # Horse: one straight + one diagonal,
            for dr, dc in HORSE:                     # blocked if the "leg" point is taken
                tr, tc = r + dr, c + dc
                if not in_board(tr, tc):
                    continue
                if abs(dr) == 2:
                    leg = b[r + dr // 2][c]
                else:
                    leg = b[r][c + dc // 2]
                if leg is not None:
                    continue
                t = b[tr][tc]
                if t is None or t[0] != side:
                    out.append((r, c, tr, tc))

        elif kind == 'B':                            # Elephant: two points diagonally,
            for dr, dc in DIAG:                      # never across the river,
                tr, tc = r + 2 * dr, c + 2 * dc      # blocked if the "eye" is taken
                if not in_board(tr, tc) or not on_own_side(side, tr):
                    continue
                if b[r + dr][c + dc] is not None:
                    continue
                t = b[tr][tc]
                if t is None or t[0] != side:
                    out.append((r, c, tr, tc))

        elif kind == 'A':                            # Advisor: one point diagonally in the palace
            for dr, dc in DIAG:
                tr, tc = r + dr, c + dc
                if not in_palace(side, tr, tc):
                    continue
                t = b[tr][tc]
                if t is None or t[0] != side:
                    out.append((r, c, tr, tc))

        elif kind == 'K':                            # General: one point straight in the palace
            for dr, dc in ORTHO:
                tr, tc = r + dr, c + dc
                if not in_palace(side, tr, tc):
                    continue
                t = b[tr][tc]
                if t is None or t[0] != side:
                    out.append((r, c, tr, tc))

        elif kind == 'P':                            # Soldier: forward; sideways after the river
            targets = [(r + FORWARD[side], c)]
            if crossed_river(side, r):
                targets += [(r, c - 1), (r, c + 1)]
            for tr, tc in targets:
                if not in_board(tr, tc):
                    continue
                t = b[tr][tc]
                if t is None or t[0] != side:
                    out.append((r, c, tr, tc))

    def _is_safe(self, move, side):
        """True if `move` does not leave `side`'s General attacked (or facing
        the other General). Plays the move on the board and puts it back."""
        fr, fc, tr, tc = move
        b = self.board
        piece = b[fr][fc]
        captured = b[tr][tc]
        b[tr][tc] = piece
        b[fr][fc] = None
        kr, kc = (tr, tc) if piece[1] == 'K' else self.kings[side]
        safe = not self.is_attacked(kr, kc, opponent(side))
        b[fr][fc] = piece
        b[tr][tc] = captured
        return safe

    def legal_moves(self):
        """All legal moves for the side to move."""
        side = self.turn
        moves = []
        for r in range(ROWS):
            row = self.board[r]
            for c in range(COLS):
                p = row[c]
                if p is not None and p[0] == side:
                    self._piece_moves(r, c, p, moves)
        return [m for m in moves if self._is_safe(m, side)]

    def legal_moves_from(self, r, c):
        """Legal moves of the piece on (r, c), if it belongs to the side to move."""
        p = self.board[r][c]
        if p is None or p[0] != self.turn:
            return []
        moves = []
        self._piece_moves(r, c, p, moves)
        return [m for m in moves if self._is_safe(m, self.turn)]

    # ------------------------------------------------------------------
    # Game result
    # ------------------------------------------------------------------
    def outcome(self, moves=None):
        """None while the game goes on, otherwise an Outcome(winner, reason).

        In Xiangqi a player with no legal move loses, whether in check
        (checkmate) or not (stalemate). Pass `moves` if you already have
        the legal move list, to avoid computing it again.
        """
        if moves is None:
            moves = self.legal_moves()
        if not moves:
            reason = 'checkmate' if self.in_check() else 'stalemate (no legal moves)'
            return Outcome(opponent(self.turn), reason)
        if self.position_counts.get(self.position_key(), 0) >= REPETITION_DRAW:
            return self.repetition_outcome()
        if self.no_capture_plies >= NO_CAPTURE_DRAW_PLIES:
            return Outcome(None, '60 moves each without a capture')
        if not self.has_attackers(RED) and not self.has_attackers(BLACK):
            return Outcome(None, 'neither side has a piece that can attack')
        return None

    def has_attackers(self, side):
        """True if `side` has a piece that can cross the river (Chariot, Horse,
        Cannon or Soldier). Without one on either side nobody can win (4.2.2)."""
        return any(p is not None and p[0] == side and p[1] in 'RNCP'
                   for row in self.board for p in row)

    # ------------------------------------------------------------------
    # Repetition rules (棋例): perpetual check, mate threats and chases
    # ------------------------------------------------------------------
    def repetition_outcome(self):
        """The ruling when the current position has come up for the third
        time (待判局面, 23.1). Every move since its first appearance is sorted
        into check (将), mate threat (杀), chase (捉) or idle (闲) by
        classify_move(); then:
          - a side that only gave check, while the other did not, loses (25.1);
          - a side that only attacked (将/杀/捉, a "forbidden" 禁止着法 series)
            loses if the other side had an idle move (25.3);
          - if both only attacked, the side whose series was 长杀, 一将一杀,
            or chases of a Chariot or of unprotected pieces (with or without
            checks) loses, if only one side's was (26.9.1); otherwise a draw;
          - if both had idle moves, a draw (25.2).
        The official rules let the forbidden side change its move within two
        more rounds (23.5.2); here, repeating a third time counts as not
        changing."""
        first = self.keys.index(self.keys[-1])
        g = self.copy()
        for _ in range(len(self.history) - first):
            g.undo()
        kinds = {RED: [], BLACK: []}
        for move, _, _ in self.history[first:]:
            kinds[g.turn].append(g.classify_move(move))
            g.make_move(move)
        return judge_repetition(kinds)

    def classify_move(self, move):
        """What `move` (of the side to move) does, for the repetition rules:
        ('check', True)    将: it attacks the enemy General;
        ('mate', True)     杀: if the enemy did nothing, it could now be mated
                           by a series of checks (at most MATE_THREAT_CHECKS),
                           which it could not before this move;
        ('chase', serious) 捉: it threatens to win material (see threats());
                           serious is True if a Chariot or an unprotected
                           piece is threatened (26.9.1);
        ('idle', False)    闲: anything else (兑, 献, 拦, 跟 are idle too).
        A move that does several of these counts as the most serious one
        (26.4). A General that answers a check never chases or threatens
        mate (26.1.2); Generals and Soldiers may chase by themselves (26.1),
        but a chase they uncover by moving counts (26.1.1)."""
        side, enemy = self.turn, opponent(self.turn)
        fr, fc, tr, tc = move
        mover = self.board[fr][fc]
        answering_check = self.in_check()
        after = self.copy()
        after.make_move(move)
        if after.in_check(enemy):
            return ('check', True)
        if mover[1] == 'K' and answering_check:
            return ('idle', False)
        after.turn = side                    # as if the enemy did nothing
        if (after._mate_by_checks(MATE_THREAT_CHECKS)        # a new mate threat (a
                and not self.copy()._mate_by_checks(MATE_THREAT_CHECKS)):   # mate it could
            return ('mate', True)                            # already give is not one)
        # threats that were there before the move are not new ones (but in
        # check, every threat made while answering it counts: 26.1.2)
        before = {} if answering_check else self.threats(side)
        chased = {}
        for target, (attackers, serious) in after.threats(side).items():
            if ((tr, tc) in attackers and mover[1] not in 'KP') or target not in before:
                chased[target] = serious
        if not chased:
            return ('idle', False)
        return ('chase', any(chased.values()))

    def threats(self, side):
        """Enemy pieces that `side` (to move in this position) could capture
        now and win material with, counting the replies on that point (a
        static exchange): {(row, col): (squares of the pieces that can take
        it, serious)}. Not counted: the General (that is a check), Soldiers
        that have not crossed the river, captures by Generals and Soldiers
        (26.1, 26.7), a protected Soldier (26.7), and a win that lets the
        enemy mate at once (24.3). serious: a Chariot, or an unprotected piece."""
        assert self.turn == side
        enemy = opponent(side)
        found = {}
        for m in self.legal_moves():
            fr, fc, tr, tc = m
            target = self.board[tr][tc]
            attacker = self.board[fr][fc]
            if target is None or target[1] == 'K' or attacker[1] in 'KP':
                continue
            if target[1] == 'P' and not crossed_river(enemy, tr):
                continue
            g = self.copy()
            g.make_move(m)
            protected = bool(g._captures_on(tr, tc))
            if target[1] == 'P' and protected:
                continue                     # Soldier exchanges win nothing (26.7)
            if RULE_VALUE[target[1]] - g._exchange(tr, tc) <= 0:
                continue
            if g._mates_at_once():
                continue
            attackers, serious = found.get((tr, tc), (set(), False))
            attackers.add((fr, fc))
            found[(tr, tc)] = (attackers, serious or target[1] == 'R' or not protected)
        return found

    def _captures_on(self, r, c):
        """Legal moves of the side to move that capture on (r, c)."""
        side = self.turn
        moves = []
        for rr in range(ROWS):
            for cc in range(COLS):
                p = self.board[rr][cc]
                if p is not None and p[0] == side:
                    self._piece_moves(rr, cc, p, moves)
        return [m for m in moves if m[2] == r and m[3] == c and self._is_safe(m, side)]

    def _exchange(self, r, c):
        """Material the side to move wins by going on with the captures on
        (r, c) as long as they pay, cheapest piece first (0 if it should not)."""
        captures = self._captures_on(r, c)
        if not captures:
            return 0
        m = min(captures, key=lambda m: RULE_VALUE[self.board[m[0]][m[1]][1]])
        value = RULE_VALUE[self.board[r][c][1]]
        captured = self.push(m)
        gain = value - self._exchange(r, c)
        self.pop(m, captured)
        return max(0, gain)

    def _mates_at_once(self):
        """Can the side to move checkmate the other side with one move?"""
        side, enemy = self.turn, opponent(self.turn)
        for m in self.legal_moves():
            captured = self.push(m)
            done = self.is_attacked(*self.kings[enemy], side) and not self.legal_moves()
            self.pop(m, captured)
            if done:
                return True
        return False

    def _mate_by_checks(self, checks):
        """Can the side to move force a win by giving check with every move,
        within `checks` checking moves?"""
        side, enemy = self.turn, opponent(self.turn)
        for m in self.legal_moves():
            captured = self.push(m)
            if self.is_attacked(*self.kings[enemy], side):
                replies = self.legal_moves()
                if not replies or (checks > 1 and all(
                        self._loses_after(r, checks - 1) for r in replies)):
                    self.pop(m, captured)
                    return True
            self.pop(m, captured)
        return False

    def _loses_after(self, reply, checks):
        captured = self.push(reply)
        lost = self._mate_by_checks(checks)
        self.pop(reply, captured)
        return lost

    def repetition_verdicts(self):
        """{move: Outcome} for the legal moves that would bring a position up
        for the third time, with the ruling the game would then get. Lets an
        AI avoid a move that loses by the repetition rules, or play one that
        wins by them."""
        verdicts = {}
        for m in self.legal_moves():
            captured = self.push(m)
            key = self.position_key()
            self.pop(m, captured)
            if self.position_counts.get(key, 0) >= REPETITION_DRAW - 1:
                g = self.copy()
                g.make_move(m)
                verdicts[m] = g.repetition_outcome()
        return verdicts

    def __str__(self):
        lines = []
        for row in self.board:
            lines.append(''.join('.' if p is None else
                                 (p[1] if p[0] == RED else p[1].lower()) for p in row))
        lines.append(SIDE_NAME[self.turn] + ' to move')
        return '\n'.join(lines)


SERIES_NAME = {                 # a side's moves in a repetition, by what they did
    frozenset({'check'}): 'kept giving check (perpetual check, 长将)',
    frozenset({'mate'}): 'kept threatening mate (长杀)',
    frozenset({'chase'}): 'kept chasing (perpetual chase, 长捉)',
    frozenset({'check', 'mate'}): 'alternated check and mate threats (一将一杀)',
    frozenset({'check', 'chase'}): 'alternated check and chase (一将一捉)',
    frozenset({'mate', 'chase'}): 'alternated mate threats and chase (一杀一捉)',
    frozenset({'check', 'mate', 'chase'}): 'kept attacking (将、杀、捉)',
}


def judge_repetition(kinds):
    """The ruling for a repeated position. kinds: {side: [(kind, serious), ...]}
    for that side's moves in the repetition (see GameState.classify_move)."""
    sides = (RED, BLACK)
    only_checks = {s: all(k == 'check' for k, _ in kinds[s]) for s in sides}
    forbidden = {s: all(k != 'idle' for k, _ in kinds[s]) for s in sides}

    def loses(side):
        series = SERIES_NAME[frozenset(k for k, _ in kinds[side])]
        return Outcome(opponent(side), f'{SIDE_NAME[side]} {series}')

    for s in sides:                                   # one-sided perpetual check (25.1)
        if only_checks[s] and not only_checks[opponent(s)]:
            return loses(s)
    if forbidden[RED] != forbidden[BLACK]:            # forbidden against allowed (25.3)
        return loses(RED if forbidden[RED] else BLACK)
    if forbidden[RED]:                                # both forbidden (26.9)
        must_change = [s for s in sides if not only_checks[s]
                       and all(serious for k, serious in kinds[s] if k == 'chase')]
        if len(must_change) == 1:
            return loses(must_change[0])
        return Outcome(None, 'same position three times, both sides attacking')
    return Outcome(None, 'same position three times')  # both allowed (25.2)


# ----------------------------------------------------------------------
# Setting up a position (the position editor in main.py)
# ----------------------------------------------------------------------
MAX_PIECES = {'K': 1, 'A': 2, 'B': 2, 'N': 2, 'R': 2, 'C': 2, 'P': 5}   # per side

WHERE_IT_STANDS = {
    'K': 'A General must stay in its palace',
    'A': 'An Advisor can only stand on the 5 points of its palace diagonals',
    'B': 'An Elephant can only stand on its 7 points on its own side of the river',
    'P': 'A Soldier never moves back, and only moves sideways after crossing the river',
}


def home_distance(side, r):
    """How many rows row r is in front of `side`'s back row (0..9)."""
    return ROWS - 1 - r if side == RED else r


def can_stand(piece, r, c):
    """True if `piece` can ever stand on (r, c) in a real game. Generals and
    Advisors stay on their palace points, Elephants on their 7 points, and a
    Soldier never moves back or (before the river) sideways: on its own side
    it is still on its starting file (columns 0, 2, 4, 6, 8), on its starting
    row or one step ahead (rows 3-4 counted from its own back row)."""
    side, kind = piece[0], piece[1]
    d = home_distance(side, r)
    if kind == 'K':
        return in_palace(side, r, c)
    if kind == 'A':
        return in_palace(side, r, c) and abs(d - 1) == abs(c - 4)
    if kind == 'B':
        return d in (0, 2, 4) and (d + c) % 4 == 2
    if kind == 'P':
        return crossed_river(side, r) or (d in (3, 4) and c % 2 == 0)
    return True                      # Horse, Chariot, Cannon: anywhere


def _plural(kind):
    return PIECE_NAME[kind] + 's'


def placement_problem(board, piece, r, c, moving_from=None):
    """Why `piece` may not be put on (r, c) of `board`, or None if it may.
    moving_from is the point it comes from when a piece already on the board
    is moved. Covers the piece's own rules and the number of such pieces; a
    General is never counted (the editor moves it instead of adding one)."""
    if not can_stand(piece, r, c):
        return WHERE_IT_STANDS[piece[1]]
    side, kind = piece[0], piece[1]
    others = [(rr, cc) for rr in range(ROWS) for cc in range(COLS)
              if board[rr][cc] == piece and (rr, cc) != moving_from and (rr, cc) != (r, c)]
    if kind != 'K' and len(others) >= MAX_PIECES[kind]:
        return f'{SIDE_NAME[side]} already has {MAX_PIECES[kind]} {_plural(kind)}'
    if kind == 'P' and not crossed_river(side, r):
        if any(cc == c and not crossed_river(side, rr) for rr, cc in others):
            return (f'Two {SIDE_NAME[side]} Soldiers cannot share a file before '
                    'the river (they never move sideways there)')
    return None


def setup_problems(board, turn):
    """Why the position (board, side to move) cannot come up in a game; an
    empty list if it can. Checks the number of each piece, where each piece
    stands, the two Generals facing each other, and that the side that has
    just moved (not `turn`) is not left in check."""
    problems = []

    def add(text):
        if text not in problems:
            problems.append(text)

    counts = {}
    for r in range(ROWS):
        for c in range(COLS):
            p = board[r][c]
            if p is None:
                continue
            counts[p] = counts.get(p, 0) + 1
            if not can_stand(p, r, c):
                add(f'{SIDE_NAME[p[0]]} {PIECE_NAME[p[1]]} on a point it can never reach')
    for side in (RED, BLACK):
        for kind, most in MAX_PIECES.items():
            n = counts.get(side + kind, 0)
            if kind == 'K' and n != 1:
                add(f'{SIDE_NAME[side]} needs exactly one General')
            elif n > most:
                add(f'{SIDE_NAME[side]} has {n} {_plural(kind)} (at most {most})')
        files = [c for r in range(ROWS) for c in range(COLS)
                 if board[r][c] == side + 'P' and not crossed_river(side, r)]
        if len(files) != len(set(files)):
            add(f'Two {SIDE_NAME[side]} Soldiers share a file before the river')
    if problems:
        return problems

    game = GameState([row[:] for row in board], turn)
    (rr, rc), (br, bc) = game.kings[RED], game.kings[BLACK]
    if rc == bc and all(board[r][rc] is None for r in range(br + 1, rr)):
        add('The two Generals face each other on an open file')
    elif game.in_check(opponent(turn)):
        add(f'{SIDE_NAME[opponent(turn)]} is in check, but it is '
            f'{SIDE_NAME[turn]}\'s turn')
    return problems
