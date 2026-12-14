"""
princess.py - 名もなき神々の王女, the BetaQi model that uses both engines.

Each engine plays the part of the game it is best at:

  * Opening and middlegame: AL-1S (MCTS with the neural network, al1s.py).
    With many pieces on the board, judging positions well (plans, piece
    activity, which trade pays off later) matters most, and there the
    network is the stronger of the two.
  * Endgame: A.R.O.N.A. (alpha-beta search, arona.py). With few pieces
    left, exact calculation matters most (forced mates, how to break a
    defence, the 60-move rule), and the deep alpha-beta search finishes
    endgames faster and more surely than the MCTS.

The endgame starts when little attacking material is left: Chariots count
2, Horses and Cannons 1 (both sides together; Soldiers, Advisors and
Elephants do not count), and at ENDGAME_PHASE or less it is an endgame. It
is the same line at which AL-1S starts its mate check. For example R+N
against R+C (2+1+2+1 = 6) is an endgame, 2R against R+N (7) is not yet.
Pieces are never added, so once the endgame starts it stays.

Both parts use the endgame tablebases if they are built (tablebase.py).
A draw offer from the player is answered the same way: by AL-1S before the
endgame, by A.R.O.N.A. in it.

Thinking intensity: EXPERT, MASTER and RE:MASTER only (4, 10 and 25 seconds
per move). In the opening and middlegame the network runs on the CPU or the
GPU, like AL-1S (the window's CPU / GPU switch).
"""

import arona
from al1s import AL1S, MATE_CHECK_PHASE
from arona import Board, KIND_OF_LETTER, PHASE_WEIGHT

LEVELS = {
    'EXPERT':    {'time': 4.0,  'note': 'strong'},
    'MASTER':    {'time': 10.0, 'note': 'very strong'},
    'RE:MASTER': {'time': 25.0, 'note': 'strongest'},
}
DEFAULT_LEVEL = 'EXPERT'
ENDGAME_PHASE = MATE_CHECK_PHASE        # 6: attacking material at which the endgame starts


def phase(game):
    """Attacking material on the board: Chariots 2, Horses and Cannons 1."""
    return sum(PHASE_WEIGHT[KIND_OF_LETTER[p[1]]] for row in game.board for p in row if p)


def is_endgame(game):
    return phase(game) <= ENDGAME_PHASE


class Princess(AL1S):
    """The model as it appears in the AI model list: an AL-1S (same network,
    CPU / GPU switch and tree keeping) that hands the endgame to A.R.O.N.A."""

    name = '名もなき神々の王女'
    description = 'AL-1S, endgames by A.R.O.N.A.'
    uses_levels = True
    levels = tuple(LEVELS)

    def level_note(self, level):
        s = LEVELS[level]
        return f'~{s["time"]:g} s per move · {s["note"]}'

    def consider_draw(self, game, control=None):
        """A draw offer is judged by the engine that plays this part of the game."""
        if not is_endgame(game):
            accept, info = super().consider_draw(game, control)
            return accept, 'AL-1S ' + info
        level = getattr(control, 'level', None) or DEFAULT_LEVEL
        s = LEVELS.get(level, LEVELS[DEFAULT_LEVEL])
        seconds = self.time_limit if self.time_limit is not None else s['time']
        accept, info = arona.draw_verdict(game, min(seconds, arona.DRAW_THINK), control,
                                          arona.endgame_tables(self.tables))
        return accept, 'A.R.O.N.A. ' + info

    def choose_move(self, game, control=None):
        if not is_endgame(game):                      # opening and middlegame: AL-1S
            move = super().choose_move(game, control)     # (al1s.LEVELS: same times)
            if control is not None:
                control.info = 'AL-1S: ' + control.info
            return move
        # endgame: A.R.O.N.A.
        self.forget_tree()
        level = getattr(control, 'level', None) or DEFAULT_LEVEL
        s = LEVELS.get(level, LEVELS[DEFAULT_LEVEL])
        seconds = self.time_limit if self.time_limit is not None else s['time']
        board = Board(game)
        found, avoid, tables, prefix = self.quick_move(board, game)
        if found is not None:                         # wins at once, repetition rules, tablebase
            move, info = found
        else:
            move, info = arona.Search(game, seconds, control=control, avoid=avoid,
                                      tables=tables).run()
            info = prefix + info
        if control is not None:
            control.info = 'endgame, A.R.O.N.A.: ' + info
        return move
