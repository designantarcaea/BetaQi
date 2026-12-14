"""
ai.py - the computer players ("models") for BetaQi.

The window shows MODELS as a list; the player picks which one to play
against. Every model is an object with

    name           shown in the list
    description    one short line shown under the name
    uses_levels    True if the model supports the thinking intensities (LEVELS)
    level_note(level)           -> short text for that level (only if uses_levels)
    choose_move(game, control)  -> a move (from_row, from_col, to_row, to_col) or None

`game` is a private copy of the real game (xiangqi.GameState), so a model
may play moves on it and take them back freely. choose_move runs in a
background thread, so the window keeps working while it thinks.

`control` (a SearchControl) connects the model to the window:
    control.cancelled  becomes True when the result is no longer wanted
                       (Undo, New Game, mode or model change); stop early then
    control.info       a short text about the search, shown in the panel
    control.level      the thinking intensity the player chose (one of LEVELS)

To add a model (for example an MCTS one), write a class like RandomModel
below and add an instance of it to MODELS.
"""

import random
import threading

from arona import Arona

# Thinking intensities, weakest first. Each model decides what they mean for
# it (A.R.O.N.A.: thinking time and depth, see arona.LEVELS).
LEVELS = ('BASIC', 'ADVANCED', 'EXPERT', 'MASTER')
DEFAULT_LEVEL = 'EXPERT'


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


# The list shown in the window; the first one is selected at start.
MODELS = [
    Arona(),
    RandomModel(),
]
