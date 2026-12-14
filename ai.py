"""
ai.py - the computer players ("models") for BetaQi.

The window shows MODELS as a list; the player picks which one to play
against. Every model is an object with

    name           shown in the list
    description    one short line shown under the name
    uses_levels    True if the model supports thinking intensities
    levels         the intensities it offers, weakest first (some of LEVELS;
                   only if uses_levels)
    level_note(level)           -> short text for that level (only if uses_levels)
    choose_move(game, control)  -> a move (from_row, from_col, to_row, to_col) or None

    consider_draw(game, control) -> (accept, info): the player, to move in
                   `game`, offers a draw; the model says yes or no (and why).
                   Runs in a background thread like choose_move.

and optionally, for a model that can run on a GPU (AL-1S):

    devices        ('CPU', 'GPU'); the window then shows a CPU / GPU switch
    device         the one chosen in the window
    gpu_status()   -> (usable, text); may take seconds (the window calls it
                   in the background); its result is kept in gpu_state

`game` is a private copy of the real game (xiangqi.GameState), so a model
may play moves on it and take them back freely. choose_move runs in a
background thread, so the window keeps working while it thinks.

`control` (a SearchControl) connects the model to the window:
    control.cancelled  becomes True when the result is no longer wanted
                       (Undo, New Game, mode or model change); stop early then
    control.info       a short text about the search, shown in the panel
    control.level      the thinking intensity the player chose (one of model.levels)

The models
    A.R.O.N.A.          alpha-beta search, not MCTS (arona.py)
    AL-1S               MCTS with a neural network, the way AlphaZero works (al1s.py)
    名もなき神々の王女    both: AL-1S until the endgame, then A.R.O.N.A. (princess.py)

RandomModel below (any legal move) is not in the list any more; it is kept
for the tests and as the simplest example of a model. To add a model, write
a class like it and add an instance of it to MODELS.
"""

import random
import threading

from al1s import AL1S
from arona import Arona
from princess import Princess

# All thinking intensities, weakest first. Each model offers some of them
# (model.levels) and decides what they mean for it: thinking time, depth,
# randomness (see arona.LEVELS, al1s.LEVELS and princess.LEVELS). A.R.O.N.A.
# has BASIC to MASTER, AL-1S all five, 名もなき神々の王女 EXPERT to RE:MASTER.
LEVELS = ('BASIC', 'ADVANCED', 'EXPERT', 'MASTER', 'RE:MASTER')
DEFAULT_LEVEL = 'EXPERT'


def levels_of(model):
    """The thinking intensities `model` offers, weakest first; () if none."""
    return tuple(model.levels) if getattr(model, 'uses_levels', False) else ()


class SearchControl:
    def __init__(self, level=DEFAULT_LEVEL):
        self._cancel = threading.Event()
        self.info = ''
        self.level = level

    def cancel(self):
        self._cancel.set()

    @property
    def cancelled(self):
        return self._cancel.is_set()


class RandomModel:
    """Plays a random legal move. Useful as an easy opponent and for testing."""

    name = 'Random'
    description = 'Any legal move, no thinking'
    uses_levels = False

    def choose_move(self, game, control):
        moves = game.legal_moves()
        control.info = f'picked 1 of {len(moves)} legal moves'
        return random.choice(moves) if moves else None

    def consider_draw(self, game, control):
        accept = random.random() < 0.5
        return accept, f'tossed a coin: {"accepts" if accept else "declines"} the draw'


# The list shown in the window; the first one is selected at start.
MODELS = [
    Arona(),
    AL1S(),
    Princess(),
]
