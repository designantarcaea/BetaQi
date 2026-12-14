"""
main.py - BetaQi: Xiangqi (Chinese chess) with a pygame window.

    python main.py

How to play
    Click one of your pieces to select it; dots show where it can go.
    Click a dot to move there. Red moves first.

Right-hand panel
    2 Players / vs AI   switch between two players and playing the computer
    You play Red/Black  (in "vs AI" mode) which colour you play; the AI plays
                        the other. Also works in the middle of a game. When
                        you play Black the board is turned round, so your
                        pieces are at the bottom; if Red's turn has come, the
                        AI moves first.
    AI model            drop-down list (shown in "vs AI" mode) to pick which AI
                        to play against; the models are in ai.py. Its last row,
                        "Thinking intensity", opens the model's intensities:
                        BASIC / ADVANCED / EXPERT / MASTER, and RE:MASTER
                        for AL-1S
    Compute CPU / GPU   for models that can use a GPU (AL-1S): where the
                        network runs. GPU needs PyTorch with CUDA and the
                        bigger network; the line below says if it can be used
    Undo                take back the last move (against the AI: your move
                        together with the AI's reply); after a resignation or
                        an agreed draw it takes that back instead
    New Game            start again
    Resign              give up: against the AI you lose; with two players
                        the side to move loses
    Offer Draw          (vs AI, on your turn) the AI thinks briefly and accepts
                        unless it finds itself better; once declined, you can
                        offer again after your next move.
                        "Agree Draw" with two players: the game is drawn
    Set Up              (top right) set up any legal position, starting from
                        the one on the board:
                          - pick a piece in the box, then click points on the
                            board to put it there (dots show where it may
                            stand); click it again to put it away
                          - click a piece on the board, then a point, to move
                            it (onto an enemy piece: that one is taken off)
                          - "Remove" or a right click takes a piece off
                          - "To move" sets whose turn it is
                        Only points where each piece can really stand are
                        allowed, and at most as many pieces as a side has at
                        the start; the Generals can be moved but not removed.
                        "Done" works once the whole position is legal (the
                        Generals do not face each other on an open file and
                        the side that has just moved is not in check); the
                        game then goes on from it, and Undo stops there.
                        "Cancel" keeps the old game. Against the AI: if it is
                        now the AI's turn, it moves at once.

Keyboard: M = switch mode, U = undo, N = new game, E = set up a position,
Esc = deselect. While setting up: Enter = Done, Esc = put the piece away
(or, with nothing picked, Cancel), Delete = remove the chosen piece.
"""

import os
import threading
import time

import pygame
from pygame import gfxdraw

import ai
import xiangqi as xq

# ----- layout -------------------------------------------------------------
SCALE = 1.5          # draw the 40px images 1.5x bigger
GRID_ORIGIN = 21     # pixel of the first grid line in img/checkerboard.png
GRID_STEP = 40       # pixels between grid lines in img/checkerboard.png
PIECE_PX = 40        # size of the piece images
PANEL_W = 290
PAD = 24             # left/right margin inside the panel

IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'img')
BOARD_FILE = os.path.join(IMG_DIR, 'checkerboard.png')

# ----- game modes ---------------------------------------------------------
MODE_HUMAN = 'human'     # two people take turns at the same computer
MODE_AI = 'ai'           # a person plays one colour, the computer the other
AI_MIN_DELAY = 0.5       # seconds; makes an instant AI reply visible
REMOVE = 'remove'        # the position editor's "Remove" tool (the others are piece codes)

# ----- colours ------------------------------------------------------------
PANEL_BG = (250, 242, 226)
PANEL_EDGE = (196, 160, 112)
TEXT = (58, 40, 28)
MUTED = (140, 116, 92)
RED_TEXT = (186, 40, 32)
BLACK_TEXT = (40, 40, 40)
ACCENT = (176, 58, 40)
ACCENT_HOVER = (198, 76, 56)
BUTTON = (236, 222, 196)
BUTTON_HOVER = (226, 206, 172)
BUTTON_DISABLED = (240, 234, 222)
ROW_SELECTED = (255, 250, 243)
SELECT = (30, 120, 220)
MOVE_DOT = (34, 139, 34, 200)
CAPTURE_RING = (214, 52, 40)
LAST_MOVE = (30, 120, 220)
CHECK_RING = (220, 30, 30)
CHECK_GLOW = (255, 40, 40, 110)

# Thinking-intensity badges: (background, text colour)
LEVEL_COLORS = {
    'BASIC':    ((46, 160, 67), (255, 255, 255)),     # green
    'ADVANCED': ((240, 186, 24), (74, 52, 0)),        # yellow
    'EXPERT':   ((214, 48, 49), (255, 255, 255)),     # red
    'MASTER':   ((132, 66, 204), (255, 255, 255)),    # purple
    'RE:MASTER': ((255, 255, 255), (74, 20, 140)),    # white with deep purple text
}

# Name colours in the AI model list and drop-down (others: TEXT). A pair of
# colours draws the name with a gradient from the first to the second.
MODEL_COLORS = {
    ai.Princess.name: ((0, 150, 190), (125, 55, 200)),   # cyan to purple: two engines in one
}

CJK_FONTS = ('microsoftyahei', 'simhei', 'pingfangsc', 'notosanscjksc')


def window_size():
    w, h = pygame.image.load(BOARD_FILE).get_size()
    return round(w * SCALE) + PANEL_W, round(h * SCALE)


def make_font(size, bold=False):
    return pygame.font.SysFont(','.join(CJK_FONTS + ('segoeui', 'arial')), size, bold=bold)


def fit_text(font, text, width):
    """Shorten text with '...' so that it fits in `width` pixels."""
    if font.size(text)[0] <= width:
        return text
    while text and font.size(text + '...')[0] > width:
        text = text[:-1]
    return text + '...'


def gradient_text(font, text, left, right):
    """Text whose colour runs from `left` to `right` (RGB), left to right:
    rendered white, then multiplied column by column with the colour."""
    surf = font.render(text, True, (255, 255, 255))
    w, h = surf.get_size()
    shade = pygame.Surface((w, h), pygame.SRCALPHA)
    for x in range(w):
        t = x / max(1, w - 1)
        shade.fill((*(round(a + (b - a) * t) for a, b in zip(left, right)), 255), (x, 0, 1, h))
    surf.blit(shade, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    return surf


def wrap_text(font, text, width):
    """Split text into lines that fit in `width` pixels."""
    lines, line = [], ''
    for word in text.split(' '):
        candidate = word if not line else line + ' ' + word
        if font.size(candidate)[0] <= width or not line:
            line = candidate
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def aa_ring(surf, color, center, radius, width):
    """A smooth circle outline."""
    x, y = round(center[0]), round(center[1])
    pygame.draw.circle(surf, color, (x, y), radius, width)
    gfxdraw.aacircle(surf, x, y, radius, color)
    gfxdraw.aacircle(surf, x, y, radius - width + 1, color)


def aa_disc(surf, color, center, radius):
    """A smooth filled circle."""
    x, y = round(center[0]), round(center[1])
    gfxdraw.filled_circle(surf, x, y, radius, color)
    gfxdraw.aacircle(surf, x, y, radius, color)


class Button:
    def __init__(self, rect, label, action, primary=False, icon=None):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.action = action
        self.primary = primary       # filled accent colour (also used for "selected")
        self.enabled = True
        self.icon = icon             # optional small image left of the label

    def draw(self, surf, font, hover):
        if not self.enabled:
            bg, fg = BUTTON_DISABLED, (190, 175, 155)
        elif self.primary:
            bg, fg = (ACCENT_HOVER if hover else ACCENT), (255, 248, 238)
        else:
            bg, fg = (BUTTON_HOVER if hover else BUTTON), TEXT
        pygame.draw.rect(surf, bg, self.rect, border_radius=8)
        if not self.primary:
            pygame.draw.rect(surf, PANEL_EDGE, self.rect, width=1, border_radius=8)
        text = font.render(self.label, True, fg)
        if self.icon is None:
            surf.blit(text, text.get_rect(center=self.rect.center))
            return
        gap = 5                      # icon and label centred together
        left = self.rect.centerx - (self.icon.get_width() + gap + text.get_width()) // 2
        surf.blit(self.icon, self.icon.get_rect(midleft=(left, self.rect.centery)))
        surf.blit(text, text.get_rect(midleft=(left + self.icon.get_width() + gap,
                                               self.rect.centery)))


class AIJob:
    """Runs model.choose_move on a copy of the game in a background thread,
    so the window keeps responding while the AI thinks."""

    def __init__(self, model, game, level):
        self.model = model
        self.control = ai.SearchControl(level)
        self.move = None
        self.done = False
        self.started = time.time()
        threading.Thread(target=self._run, args=(game.copy(),), daemon=True).start()

    def _run(self, game):
        try:
            self.move = self.model.choose_move(game, self.control)
        finally:
            self.done = True

    def cancel(self):
        self.control.cancel()


class DrawJob:
    """Runs model.consider_draw (the player offers a draw) in a background
    thread, like AIJob."""

    def __init__(self, model, game, level):
        self.model = model
        self.control = ai.SearchControl(level)
        self.accept, self.info = False, ''
        self.done = False
        self.started = time.time()
        threading.Thread(target=self._run, args=(game.copy(),), daemon=True).start()

    def _run(self, game):
        try:
            consider = getattr(self.model, 'consider_draw', None)
            if consider is None:
                self.info = 'does not accept draws'
            else:
                self.accept, self.info = consider(game, self.control)
        except Exception as error:      # declined; say why instead of failing silently
            self.accept, self.info = False, f'could not think about the draw ({error!r})'
            raise
        finally:
            self.done = True

    def cancel(self):
        self.control.cancel()


DRAW_AGREED = 'draw agreed'


class App:
    def __init__(self, screen):
        self.screen = screen
        self.cell = GRID_STEP * SCALE
        self.origin = GRID_ORIGIN * SCALE
        self.piece_size = round(PIECE_PX * SCALE)

        board = pygame.image.load(BOARD_FILE).convert_alpha()
        self.board_img = pygame.transform.smoothscale(
            board, (round(board.get_width() * SCALE), round(board.get_height() * SCALE)))
        self.board_w, self.board_h = self.board_img.get_size()

        self.pieces = {}
        for side in (xq.RED, xq.BLACK):
            for kind in 'KABNRCP':
                code = side + kind
                img = pygame.image.load(os.path.join(IMG_DIR, code + '.png')).convert_alpha()
                self.pieces[code] = pygame.transform.smoothscale(
                    img, (self.piece_size, self.piece_size))
        self.turn_icons = {s: pygame.transform.smoothscale(self.pieces[s + 'K'], (34, 34))
                           for s in (xq.RED, xq.BLACK)}

        self.font_title = make_font(36, bold=True)
        self.font_big = make_font(22, bold=True)
        self.font = make_font(18)
        self.font_name = make_font(17, bold=True)
        self.font_small = make_font(14)
        self.font_tiny = make_font(13)
        self.font_row = make_font(15)
        self.font_badge = make_font(12, bold=True)
        self.font_banner = make_font(40, bold=True)
        has_cjk = any(pygame.font.match_font(name) for name in CJK_FONTS)
        self.subtitle = '象棋 · Chinese Chess' if has_cjk else 'Chinese Chess'

        # Panel widgets
        x = self.board_w + PAD
        w = PANEL_W - 2 * PAD
        half = (w - 8) // 2
        self.inner_w = w
        self.human_button = Button((x, 222, half, 38), '2 Players',
                                   lambda: self.set_mode(MODE_HUMAN))
        self.ai_button = Button((x + w - half, 222, half, 38), 'vs AI',
                                lambda: self.set_mode(MODE_AI))
        # Rows with a label on the left and two buttons on the right
        label_w = 76
        row_w = (w - label_w - 6) // 2
        row_x = (x + label_w, x + w - row_w)
        # "You play" Red / Black (vs AI mode)
        self.side_y = 268
        self.side_buttons = [
            Button((row_x[i], self.side_y, row_w, 32), xq.SIDE_NAME[side],
                   lambda side=side: self.select_side(side),
                   icon=pygame.transform.smoothscale(self.pieces[side + 'K'], (22, 22)))
            for i, side in enumerate((xq.RED, xq.BLACK))]
        # AI model drop-down: the closed box, and the list that opens below it
        self.model_label_y = self.side_y + 42
        self.dropdown_rect = pygame.Rect(x, self.model_label_y + 22, w, 54)   # (room for a
        # long name with the level badge on the second line, see _draw_model_label)
        # The open list and, under it, the "Thinking intensity" row must fit
        # above the bottom of the window: with more models the rows get lower.
        n_models = len(ai.MODELS)
        list_top = self.dropdown_rect.bottom + 4
        room = self.board_h - 3 - list_top
        level_h = 40 if n_models * 46 + 9 + 40 + 3 <= room else 34
        gap = 9 if level_h == 40 else 6
        option_h = min(46, (room - gap - level_h - 3) // n_models)
        self.option_rects = [pygame.Rect(x, list_top + i * option_h, w, option_h)
                             for i in range(n_models)]
        self.dropdown_open = False
        self.info_y = self.dropdown_rect.bottom + 8      # the AI's last info, two lines
        # "Thinking intensity" row at the bottom of the open list; it opens a
        # submenu of levels to its left (see level_rects)
        self.level_row_rect = pygame.Rect(x, self.option_rects[-1].bottom + gap, w, level_h)
        self.level_menu_open = False
        # CPU / GPU switch for models that have `devices` (AL-1S)
        self.device_y = self.info_y + 38
        self.device_buttons = [
            Button((row_x[i], self.device_y, row_w, 32), name,
                   lambda name=name: self.select_device(name))
            for i, name in enumerate(('CPU', 'GPU'))]
        for m in ai.MODELS:          # finding out about the GPU imports PyTorch: in the background
            if hasattr(m, 'gpu_status'):
                threading.Thread(target=m.gpu_status, daemon=True).start()
        # Game buttons at the bottom, two rows above the two footer lines
        self.footer_y = self.board_h - 38
        end_y = self.footer_y - 6 - 32                   # Resign / Offer Draw
        game_y = end_y - 6 - 32                          # Undo / New Game
        self.undo_button = Button((x, game_y, half, 32), 'Undo', self.undo)
        self.new_button = Button((x + w - half, game_y, half, 32), 'New Game', self.new_game)
        self.resign_button = Button((x, end_y, half, 32), 'Resign', self.resign)
        self.draw_button = Button((x + w - half, end_y, half, 32), 'Offer Draw', self.offer_draw)
        self.setup_button = Button((x + w - 92, 22, 92, 34), 'Set Up', self.start_edit)
        self.buttons = [self.human_button, self.ai_button, self.undo_button, self.new_button,
                        self.resign_button, self.draw_button, self.setup_button]

        # Position editor (Set Up): a box of pieces, the Remove tool, whose turn,
        # Clear / Start Position, Cancel / Done
        cell_w = w // 7
        left = x + (w - 7 * cell_w) // 2
        self.palette = [(pygame.Rect(left + i * cell_w, 154 + row * 38, cell_w, 36), side + kind)
                        for row, side in enumerate((xq.RED, xq.BLACK))
                        for i, kind in enumerate('KABNRCP')]
        self.palette_icons = {}
        for _, piece in self.palette:
            icon = pygame.transform.smoothscale(self.pieces[piece], (30, 30))
            faded = icon.copy()
            faded.set_alpha(70)              # shown when a side has all of that piece
            self.palette_icons[piece] = (icon, faded)
        self.remove_button = Button((x, 234, 100, 30), 'Remove', self.toggle_remove_tool)
        self.edit_turn_y = 276
        self.edit_turn_buttons = [
            Button((row_x[i], self.edit_turn_y, row_w, 32), xq.SIDE_NAME[side],
                   lambda side=side: self.set_edit_turn(side),
                   icon=pygame.transform.smoothscale(self.pieces[side + 'K'], (22, 22)))
            for i, side in enumerate((xq.RED, xq.BLACK))]
        self.clear_button = Button((x, 318, half, 34), 'Clear', self.edit_clear)
        self.start_pos_button = Button((x + w - half, 318, half, 34), 'Start Position',
                                       self.edit_start_position)
        self.cancel_button = Button((x, self.board_h - 110, half, 40), 'Cancel', self.cancel_edit)
        self.done_button = Button((x + w - half, self.board_h - 110, half, 40), 'Done',
                                  self.finish_edit, primary=True)
        self.edit_buttons = ([self.remove_button] + self.edit_turn_buttons
                             + [self.clear_button, self.start_pos_button,
                                self.cancel_button, self.done_button])
        self.editing = False

        self.mode = MODE_HUMAN
        self.human_side = xq.RED     # the colour you play against the AI
        self.model_index = 0
        self.chosen_levels = {}      # model index -> the intensity chosen for it
        self.ai_job = None
        self.ai_failed = False
        self.ai_info = ''
        self.draw_job = None         # the AI thinking about the player's draw offer
        self.new_game()

    @property
    def model(self):
        return ai.MODELS[self.model_index]

    @property
    def ai_side(self):
        return xq.opponent(self.human_side)

    @property
    def flipped(self):
        """True when the board is seen from Black's side (you play Black
        against the AI): Black's pieces are drawn at the bottom."""
        return self.mode == MODE_AI and self.human_side == xq.BLACK

    @property
    def levels(self):
        """The thinking intensities of the chosen model (may be none)."""
        return ai.levels_of(self.model)

    @property
    def level(self):
        """The chosen model's thinking intensity, or None if it has none."""
        levels = self.levels
        if not levels:
            return None
        level = self.chosen_levels.get(self.model_index, ai.DEFAULT_LEVEL)
        return level if level in levels else levels[-1]

    def _has_levels(self):
        return bool(self.levels)

    @property
    def level_rects(self):
        """One row per intensity of the chosen model, in a submenu that opens
        left of the drop-down (over the board)."""
        n = len(self.levels)
        sub_w, sub_h = 250, n * 46
        sub_top = min(self.level_row_rect.top, self.board_h - sub_h - 12)
        sub_x = self.dropdown_rect.x - 10 - sub_w
        return [pygame.Rect(sub_x, sub_top + i * 46, sub_w, 46) for i in range(n)]

    # ------------------------------------------------------------------
    # Game control
    # ------------------------------------------------------------------
    def new_game(self):
        self.game = xq.GameState()
        self._stop_ai()
        self.ai_info = ''
        self._clear_agreements()
        self.refresh()

    def _clear_agreements(self):
        self.ended = None            # an Outcome by resignation or agreed draw (not by the rules)
        self.draw_declined_at = None     # plies played when the AI last declined a draw

    def refresh(self):
        """Recompute everything that depends on the position."""
        self.selected = None
        self.targets = []
        self.legal = self.game.legal_moves()
        self.check = self.game.in_check()
        self.outcome = self.ended or self.game.outcome(self.legal)

    def play(self, move):
        self.game.make_move(move)
        self.refresh()

    def resign(self):
        """Give up: against the AI the player's side loses, with two players
        the side to move."""
        if self.outcome is not None:
            return
        self._stop_ai()
        loser = self.human_side if self.mode == MODE_AI else self.game.turn
        self.ended = xq.Outcome(xq.opponent(loser), f'{xq.SIDE_NAME[loser]} resigned')
        self.refresh()

    def can_offer_draw(self):
        if self.outcome is not None or self.editing:
            return False
        if self.mode == MODE_HUMAN:
            return True
        return (self.game.turn == self.human_side and self.ai_job is None
                and self.draw_job is None and self.draw_declined_at != len(self.game.history))

    def offer_draw(self):
        """Two players: the game is drawn. Against the AI: it thinks about the
        offer in the background (see update)."""
        if not self.can_offer_draw():
            return
        if self.mode == MODE_HUMAN:
            self.ended = xq.Outcome(None, DRAW_AGREED)
            self.refresh()
            return
        self.selected, self.targets = None, []
        self.draw_job = DrawJob(self.model, self.game, self.level or ai.DEFAULT_LEVEL)

    def undo(self):
        if self.ended is not None:   # take back the resignation or the agreed draw
            self._clear_agreements()
            self.refresh()
            return
        if not self.game.history:
            return
        self._stop_ai()
        self.game.undo()
        # In AI mode take back the AI's reply too, so it is the human's turn again.
        if self.mode == MODE_AI and self.game.turn == self.ai_side and self.game.history:
            self.game.undo()
        self.refresh()

    def set_mode(self, mode):
        if mode == self.mode:
            return
        self.mode = mode
        self._stop_ai()
        self._close_dropdown()
        self.selected = None
        self.targets = []
        # If it is now the AI's turn in AI mode, the AI moves straight away.

    def select_side(self, side):
        """Play `side` against the AI; the AI takes the other colour. If it is
        now the AI's turn (also in the middle of a game), it moves straight away."""
        if side == self.human_side:
            return
        self.human_side = side
        self._stop_ai()
        self.selected = None
        self.targets = []

    def toggle_mode(self):
        self.set_mode(MODE_AI if self.mode == MODE_HUMAN else MODE_HUMAN)

    def select_model(self, index):
        if index == self.model_index:
            return
        self.model_index = index
        self._stop_ai()          # if the old model was thinking, the new one starts over

    def select_level(self, index):
        level = self.levels[index]
        if level == self.level:
            return
        self.chosen_levels[self.model_index] = level
        self._stop_ai()          # restart the thinking at the new intensity

    def _shows_devices(self):
        return self.mode == MODE_AI and len(getattr(self.model, 'devices', ())) > 1

    def _gpu_state(self):
        """(usable, text) for the GPU button; (False, 'checking...') at first."""
        return getattr(self.model, 'gpu_state', None) or (False, 'checking...')

    def select_device(self, name):
        if name == self.model.device:
            return
        self.model.device = name
        self._stop_ai()          # think again, on the new device

    def _close_dropdown(self):
        self.dropdown_open = False
        self.level_menu_open = False

    def _stop_ai(self):
        for job in (self.ai_job, self.draw_job):
            if job is not None:
                job.cancel()      # the thread stops soon; its result is ignored
        self.ai_job = self.draw_job = None
        self.ai_failed = False
        self.draw_declined_at = None     # the position or the AI changed: you may ask again

    def is_ai_turn(self):
        return (self.mode == MODE_AI and self.game.turn == self.ai_side
                and self.outcome is None and not self.ai_failed and not self.editing)

    # ------------------------------------------------------------------
    # Position editor (Set Up)
    # ------------------------------------------------------------------
    def start_edit(self):
        """Set up a position, starting from the one on the board."""
        self._stop_ai()
        self._close_dropdown()
        self.selected, self.targets = None, []
        self.editing = True
        self.edit_board = [row[:] for row in self.game.board]
        self.edit_turn = self.game.turn
        self.edit_tool = None        # a piece code from the box, REMOVE, or None
        self.edit_selected = None    # a piece on the board picked up to be moved
        self.edit_message = ''       # why the last click did nothing
        self._edit_refresh()

    def finish_edit(self):
        """Play on from the set-up position (only when it is legal)."""
        if self.edit_problems:
            return
        self.game = xq.GameState([row[:] for row in self.edit_board], self.edit_turn)
        self.editing = False
        self.ai_info = ''
        self._clear_agreements()
        self.refresh()

    def cancel_edit(self):
        self.editing = False         # the game is as it was

    def set_edit_turn(self, side):
        self.edit_turn = side
        self.edit_message = ''
        self._edit_refresh()

    def toggle_remove_tool(self):
        self.edit_tool = None if self.edit_tool == REMOVE else REMOVE
        self.edit_selected = None
        self.edit_message = ''
        self._edit_refresh()

    def edit_clear(self):
        """Take off every piece except the two Generals."""
        for row in self.edit_board:
            for c, p in enumerate(row):
                if p is not None and p[1] != 'K':
                    row[c] = None
        self.edit_selected = None
        self.edit_message = ''
        self._edit_refresh()

    def edit_start_position(self):
        self.edit_board = xq.initial_board()
        self.edit_turn = xq.RED
        self.edit_selected = None
        self.edit_message = ''
        self._edit_refresh()

    def _edit_put(self, piece, r, c, source=None):
        """Put `piece` on (r, c): from the box (source None) or moved from the
        point `source`. Returns False, with the reason in edit_message, if it
        may not stand there."""
        b = self.edit_board
        here = b[r][c]
        if here is not None and here[1] == 'K':
            self.edit_message = 'A General can be moved, but not removed or covered'
            return False
        problem = xq.placement_problem(b, piece, r, c, source)
        if problem:
            self.edit_message = problem
            return False
        if source is not None:
            b[source[0]][source[1]] = None
        elif piece[1] == 'K':            # each side has one General: putting it moves it
            for row in b:
                for cc, p in enumerate(row):
                    if p == piece:
                        row[cc] = None
        b[r][c] = piece
        self.edit_message = ''
        return True

    def _edit_remove(self, r, c):
        p = self.edit_board[r][c]
        if p is None:
            return
        if p[1] == 'K':
            self.edit_message = 'A General can be moved, but not removed'
            return
        self.edit_board[r][c] = None
        self.edit_message = ''
        if self.edit_selected == (r, c):
            self.edit_selected = None

    def _edit_refresh(self):
        """Recompute the editor's dots, the position's problems and its note."""
        b = self.edit_board
        self.edit_targets = []
        if self.edit_tool not in (None, REMOVE):          # putting a piece from the box
            piece, source = self.edit_tool, None
        elif self.edit_selected is not None:              # moving a piece on the board
            piece, source = b[self.edit_selected[0]][self.edit_selected[1]], self.edit_selected
        else:
            piece = source = None
        if piece is not None:
            for r in range(xq.ROWS):
                for c in range(xq.COLS):
                    here = b[r][c]
                    if (r, c) == source or here == piece or (here is not None and here[1] == 'K'):
                        continue
                    if source is not None and here is not None and here[0] == piece[0]:
                        continue                          # a click there picks that piece
                    if xq.placement_problem(b, piece, r, c, source) is None:
                        self.edit_targets.append((r, c))
        self.edit_problems = xq.setup_problems(b, self.edit_turn)
        self.done_button.enabled = not self.edit_problems
        game = xq.GameState([row[:] for row in b], self.edit_turn)
        self.edit_checked = [game.kings[s] for s in (xq.RED, xq.BLACK)    # ringed in red
                             if len(game.kings) == 2 and game.in_check(s)]
        self.edit_note = ''
        if not self.edit_problems:
            side, other = xq.SIDE_NAME[self.edit_turn], xq.SIDE_NAME[xq.opponent(self.edit_turn)]
            if not game.legal_moves():
                self.edit_note = f'{side} has no legal move here, so {other} has already won.'
            elif game.in_check():
                self.edit_note = f'{side} is in check. Press Done to play from here.'
            else:
                self.edit_note = 'Legal position. Press Done to play from here.'

    def on_edit_click(self, pos):
        for button in self.edit_buttons:
            if button.enabled and button.rect.collidepoint(pos):
                button.action()
                return
        for rect, piece in self.palette:
            if rect.collidepoint(pos):
                self.edit_tool = None if self.edit_tool == piece else piece
                self.edit_selected = None
                self.edit_message = ''
                self._edit_refresh()
                return
        point = self.point_at(pos)
        if point is None:
            self.edit_selected = None
        else:
            r, c = point
            here = self.edit_board[r][c]
            if self.edit_tool == REMOVE:
                self._edit_remove(r, c)
            elif self.edit_tool is not None:
                self._edit_put(self.edit_tool, r, c)
            elif self.edit_selected is not None and point in self.edit_targets:
                self._edit_put(self.edit_board[self.edit_selected[0]][self.edit_selected[1]],
                               r, c, self.edit_selected)
                self.edit_selected = None
            elif here is not None and point != self.edit_selected:
                self.edit_selected = point
                self.edit_message = ''
            elif self.edit_selected is not None and here is None:
                sr, sc = self.edit_selected               # say why it cannot go there
                self.edit_message = xq.placement_problem(
                    self.edit_board, self.edit_board[sr][sc], r, c, self.edit_selected) or ''
            else:
                self.edit_selected = None
        self._edit_refresh()

    def on_right_click(self, pos):
        if not self.editing:
            return
        point = self.point_at(pos)
        if point is not None:
            self._edit_remove(*point)
            self._edit_refresh()

    def on_edit_key(self, key):
        if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.finish_edit()
        elif key == pygame.K_ESCAPE:
            if self.edit_tool is not None or self.edit_selected is not None:
                self.edit_tool = self.edit_selected = None
                self.edit_message = ''
                self._edit_refresh()
            else:
                self.cancel_edit()
        elif key in (pygame.K_DELETE, pygame.K_BACKSPACE) and self.edit_selected is not None:
            self._edit_remove(*self.edit_selected)
            self._edit_refresh()

    @staticmethod
    def _who(job):
        who = job.model.name
        if getattr(job.model, 'uses_levels', False):
            who += ' · ' + job.control.level
        return who

    def update(self):
        """Called every frame: start the AI when it is its turn, and play its
        move when ready; take the AI's answer to a draw offer."""
        if self.draw_job is not None:
            job = self.draw_job
            if job.done and time.time() - job.started >= AI_MIN_DELAY:
                self.draw_job = None
                self.ai_info = f'{self._who(job)}: {job.info}'
                if job.accept:
                    self.ended = xq.Outcome(None, DRAW_AGREED)
                    self.refresh()
                else:
                    self.draw_declined_at = len(self.game.history)
            return
        if not self.is_ai_turn():
            return
        if self.ai_job is None:
            self.ai_job = AIJob(self.model, self.game, self.level or ai.DEFAULT_LEVEL)
        elif self.ai_job.done and time.time() - self.ai_job.started >= AI_MIN_DELAY:
            job = self.ai_job
            self.ai_job = None
            if job.move in self.legal:
                self.ai_info = f'{self._who(job)}: {job.control.info}'
                self.play(job.move)
            else:
                self.ai_failed = True
                print(f'{job.model.name} returned an invalid move:', job.move)

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------
    def point_xy(self, r, c):
        """Pixel centre of board point (r, c); turned round when flipped."""
        if self.flipped:
            r, c = xq.ROWS - 1 - r, xq.COLS - 1 - c
        return self.origin + c * self.cell, self.origin + r * self.cell

    def point_at(self, pos):
        """Board point (r, c) under a pixel position, or None."""
        x, y = pos
        c = round((x - self.origin) / self.cell)
        r = round((y - self.origin) / self.cell)
        if not xq.in_board(r, c):
            return None
        if self.flipped:
            r, c = xq.ROWS - 1 - r, xq.COLS - 1 - c
        px, py = self.point_xy(r, c)
        if (x - px) ** 2 + (y - py) ** 2 > (self.cell * 0.5) ** 2:
            return None
        return r, c

    def on_click(self, pos):
        if self.editing:
            self.on_edit_click(pos)
            return
        if self.dropdown_open:                  # an open list takes the next click
            if self.level_menu_open:
                for i, rect in enumerate(self.level_rects):
                    if rect.collidepoint(pos):
                        self.select_level(i)
                        self._close_dropdown()
                        return
            if self._has_levels() and self.level_row_rect.collidepoint(pos):
                self.level_menu_open = not self.level_menu_open
                return
            for i, rect in enumerate(self.option_rects):
                if rect.collidepoint(pos):
                    self.select_model(i)
            self._close_dropdown()
            return
        if self.mode == MODE_AI and self.dropdown_rect.collidepoint(pos):
            self.dropdown_open = True
            return
        for button in self._active_buttons():
            if button.enabled and button.rect.collidepoint(pos):
                button.action()
                return
        if not self._board_open():
            return
        point = self.point_at(pos)
        if point is None:
            self.selected, self.targets = None, []
            return
        r, c = point
        if self.selected is not None and point in self.targets:
            self.play((self.selected[0], self.selected[1], r, c))
            return
        piece = self.game.board[r][c]
        if piece is not None and piece[0] == self.game.turn and point != self.selected:
            self.selected = point
            self.targets = [(m[2], m[3]) for m in self.legal if m[0] == r and m[1] == c]
        else:
            self.selected, self.targets = None, []

    def on_key(self, key):
        if self.editing:
            self.on_edit_key(key)
        elif key == pygame.K_m:
            self.toggle_mode()
        elif key == pygame.K_u:
            self.undo()
        elif key == pygame.K_n:
            self.new_game()
        elif key == pygame.K_e:
            self.start_edit()
        elif key == pygame.K_ESCAPE:
            self._close_dropdown()
            self.selected, self.targets = None, []

    def on_motion(self, pos):
        if self.editing:
            clickable = (any(b.enabled and b.rect.collidepoint(pos) for b in self.edit_buttons)
                         or any(rect.collidepoint(pos) for rect, _ in self.palette))
            point = None if clickable else self.point_at(pos)
            if point is not None:
                clickable = (self.edit_board[point[0]][point[1]] is not None
                             or point in self.edit_targets)
            self._set_cursor(clickable)
            return
        if self.dropdown_open:
            over_option = any(r.collidepoint(pos) for r in self.option_rects)
            over_level_row = self._has_levels() and self.level_row_rect.collidepoint(pos)
            if over_level_row:
                self.level_menu_open = True          # hovering opens the submenu
            elif over_option:
                self.level_menu_open = False
            over_level = self.level_menu_open and any(r.collidepoint(pos)
                                                      for r in self.level_rects)
            self._set_cursor(over_option or over_level_row or over_level)
            return
        clickable = (any(b.enabled and b.rect.collidepoint(pos) for b in self._active_buttons())
                     or (self.mode == MODE_AI and self.dropdown_rect.collidepoint(pos)))
        if not clickable and self._board_open():
            point = self.point_at(pos)
            if point is not None:
                piece = self.game.board[point[0]][point[1]]
                clickable = (point in self.targets
                             or (piece is not None and piece[0] == self.game.turn))
        self._set_cursor(clickable)

    def _board_open(self):
        """True when a piece may be moved now: the game is on, it is not the
        AI's turn, and the AI is not thinking about a draw offer."""
        return self.outcome is None and not self.is_ai_turn() and self.draw_job is None

    def _active_buttons(self):
        """The panel buttons that are shown now."""
        if self.editing:
            return list(self.edit_buttons)
        buttons = list(self.buttons)
        if self.mode == MODE_AI:
            buttons += self.side_buttons
        if self._shows_devices():
            buttons += self.device_buttons
        return buttons

    @staticmethod
    def _set_cursor(hand):
        try:
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_HAND if hand
                                    else pygame.SYSTEM_CURSOR_ARROW)
        except pygame.error:     # some systems/drivers have no system cursors
            pass

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def draw(self):
        self.human_button.primary = self.mode == MODE_HUMAN
        self.ai_button.primary = self.mode == MODE_AI
        self.undo_button.enabled = bool(self.game.history) or self.ended is not None
        self.resign_button.enabled = self.outcome is None
        self.draw_button.enabled = self.can_offer_draw()
        self.draw_button.label = 'Offer Draw' if self.mode == MODE_AI else 'Agree Draw'
        self.draw_board()
        self.draw_panel()

    def _brackets(self, surf, center, color):
        """Corner brackets around a point, used to mark the last move."""
        x, y = center
        h = self.cell * 0.46
        n = self.cell * 0.16
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx, cy = x + sx * h, y + sy * h
                pygame.draw.line(surf, color, (cx, cy), (cx - sx * n, cy), 3)
                pygame.draw.line(surf, color, (cx, cy), (cx, cy - sy * n), 3)

    def _draw_pieces(self, board):
        half = self.piece_size // 2
        for r in range(xq.ROWS):
            for c in range(xq.COLS):
                piece = board[r][c]
                if piece is not None:
                    x, y = self.point_xy(r, c)
                    self.screen.blit(self.pieces[piece], (round(x - half), round(y - half)))

    def _draw_marks(self, board, selected, targets):
        """Ring round the selected piece; dots on empty targets, rings round taken ones."""
        s = self.screen
        half = self.piece_size // 2
        if selected is not None:
            aa_ring(s, SELECT, self.point_xy(*selected), half + 2, 3)
        dots = pygame.Surface((self.board_w, self.board_h), pygame.SRCALPHA)
        for r, c in targets:
            if board[r][c] is None:
                aa_disc(dots, MOVE_DOT, self.point_xy(r, c), round(self.cell * 0.12))
        s.blit(dots, (0, 0))
        for r, c in targets:
            if board[r][c] is not None:
                aa_ring(s, CAPTURE_RING, self.point_xy(r, c), half + 2, 3)

    def draw_board(self):
        s = self.screen
        s.blit(self.board_img, (0, 0))
        half = self.piece_size // 2
        if self.editing:
            self._draw_pieces(self.edit_board)
            for point in self.edit_checked:          # a General in check
                aa_ring(s, CHECK_RING, self.point_xy(*point), half + 2, 3)
            self._draw_marks(self.edit_board, self.edit_selected, self.edit_targets)
            return

        last = self.game.last_move
        if last is not None:
            self._brackets(s, self.point_xy(last[0], last[1]), LAST_MOVE)
            self._brackets(s, self.point_xy(last[2], last[3]), LAST_MOVE)

        if self.check:
            glow = pygame.Surface((self.board_w, self.board_h), pygame.SRCALPHA)
            aa_disc(glow, CHECK_GLOW, self.point_xy(*self.game.kings[self.game.turn]), half + 8)
            s.blit(glow, (0, 0))

        self._draw_pieces(self.game.board)
        if self.check:
            aa_ring(s, CHECK_RING, self.point_xy(*self.game.kings[self.game.turn]), half + 2, 3)
        self._draw_marks(self.game.board, self.selected, self.targets)

        if self.outcome is not None:
            self.draw_game_over()

    def draw_game_over(self):
        winner, reason = self.outcome
        banner = pygame.Surface((self.board_w, 120), pygame.SRCALPHA)
        banner.fill((40, 26, 16, 200))
        top = (self.board_h - 120) // 2
        self.screen.blit(banner, (0, top))
        title = 'Draw' if winner is None else xq.SIDE_NAME[winner] + ' wins!'
        color = (255, 236, 200) if winner is None else (
            (255, 120, 100) if winner == xq.RED else (235, 235, 235))
        t = self.font_banner.render(title, True, color)
        self.screen.blit(t, t.get_rect(center=(self.board_w // 2, top + 38)))
        text = fit_text(self.font, reason[0].upper() + reason[1:], self.board_w - 24)
        sub = self.font.render(text, True, (240, 224, 200))
        self.screen.blit(sub, sub.get_rect(center=(self.board_w // 2, top + 78)))
        hint = self.font_small.render('Press New Game to play again', True, (200, 184, 160))
        self.screen.blit(hint, hint.get_rect(center=(self.board_w // 2, top + 102)))

    def draw_badge(self, level, x, center_y):
        """A coloured pill with the level's name. Returns its width."""
        bg, fg = LEVEL_COLORS[level]
        text = self.font_badge.render(level, True, fg)
        rect = pygame.Rect(0, 0, text.get_width() + 14, text.get_height() + 2)
        rect.midleft = (x, center_y)
        pygame.draw.rect(self.screen, bg, rect, border_radius=rect.h // 2)
        if min(bg) > 235:                    # a white badge (RE:MASTER) gets an outline
            pygame.draw.rect(self.screen, fg, rect, width=1, border_radius=rect.h // 2)
        self.screen.blit(text, text.get_rect(center=rect.center))
        return rect.w

    def _draw_model_label(self, rect, model, level=None):
        """Model name (plus a level badge) with its description underneath."""
        text_x = rect.x + 14
        text_w = rect.right - 40 - text_x
        shown = fit_text(self.font_name, model.name, text_w)
        color = MODEL_COLORS.get(model.name, TEXT)
        if isinstance(color[0], tuple):
            name = gradient_text(self.font_name, shown, *color)
        else:
            name = self.font_name.render(shown, True, color)
        # The level badge goes right of the name, or, for a long name that leaves
        # no room left of the arrow, in front of the description, a little
        # further down so that it does not touch the name.
        badge_w = self.font_badge.size(level)[0] + 14 if level else 0   # (as draw_badge)
        badge_below = (level is not None
                       and name.get_width() + 8 + badge_w > rect.right - 34 - text_x)
        line2 = name.get_height() + (2 if badge_below else -1)
        top = rect.y + (rect.h - line2 - self.font_tiny.get_height()) // 2   # both lines centred
        self.screen.blit(name, (text_x, top))
        desc_x, desc_y = text_x, top + line2
        if badge_below:
            desc_x += self.draw_badge(level, text_x, desc_y + self.font_tiny.get_height() // 2) + 6
        elif level is not None:
            self.draw_badge(level, text_x + name.get_width() + 8, top + name.get_height() // 2)
        self.screen.blit(self.font_tiny.render(fit_text(self.font_tiny, model.description,
                                                        text_x + text_w - desc_x), True, MUTED),
                         (desc_x, desc_y))

    def draw_model_dropdown(self, mouse):
        """The closed drop-down box that shows the chosen model."""
        s = self.screen
        rect = self.dropdown_rect
        hover = rect.collidepoint(mouse) and not self.dropdown_open
        pygame.draw.rect(s, BUTTON_HOVER if hover else ROW_SELECTED, rect, border_radius=8)
        pygame.draw.rect(s, ACCENT if self.dropdown_open else PANEL_EDGE, rect,
                         width=2 if self.dropdown_open else 1, border_radius=8)
        self._draw_model_label(rect, self.model, self.level)
        cx, cy = rect.right - 22, rect.centery      # arrow: down when closed, up when open
        if self.dropdown_open:
            arrow = [(cx - 6, cy + 3), (cx + 6, cy + 3), (cx, cy - 4)]
        else:
            arrow = [(cx - 6, cy - 3), (cx + 6, cy - 3), (cx, cy + 4)]
        pygame.draw.polygon(s, TEXT, arrow)

    def draw_model_options(self, mouse):
        """The opened drop-down list, drawn on top of the rest of the panel."""
        s = self.screen
        has_levels = self._has_levels()
        bottom = self.level_row_rect.bottom + 3 if has_levels else self.option_rects[-1].bottom
        frame = pygame.Rect(self.dropdown_rect.x, self.option_rects[0].top,
                            self.dropdown_rect.w, bottom - self.option_rects[0].top)
        self._draw_popup_frame(frame)
        for i, rect in enumerate(self.option_rects):
            if rect.collidepoint(mouse):
                pygame.draw.rect(s, BUTTON_HOVER, rect.inflate(-6, -4), border_radius=6)
            self._draw_model_label(rect, ai.MODELS[i])
            if i == self.model_index:
                self._draw_tick(rect)
        if has_levels:
            row = self.level_row_rect
            y = self.option_rects[-1].bottom + 4
            pygame.draw.line(s, PANEL_EDGE, (frame.x + 10, y), (frame.right - 10, y), 1)
            if self.level_menu_open or row.collidepoint(mouse):
                pygame.draw.rect(s, BUTTON_HOVER, row.inflate(-6, -4), border_radius=6)
            cx, cy = row.right - 20, row.centery     # ">" opens the level submenu
            pygame.draw.lines(s, TEXT, False, [(cx - 3, cy - 6), (cx + 3, cy), (cx - 3, cy + 6)], 2)
            badge_x = cx - 14 - (self.font_badge.size(self.level)[0] + 14)
            self.draw_badge(self.level, badge_x, cy)
            text = 'Thinking intensity'              # shorter if a wide badge needs the room
            if row.x + 14 + self.font_row.size(text)[0] + 8 > badge_x:
                text = 'Intensity'
            label = self.font_row.render(text, True, TEXT)
            s.blit(label, label.get_rect(midleft=(row.x + 14, row.centery)))
        pygame.draw.rect(s, PANEL_EDGE, frame, width=1, border_radius=8)

    def draw_level_menu(self, mouse):
        """Submenu with the model's thinking intensities, left of the drop-down."""
        s = self.screen
        rects = self.level_rects
        frame = pygame.Rect(rects[0].x, rects[0].y, rects[0].w, rects[-1].bottom - rects[0].y)
        self._draw_popup_frame(frame)
        for rect, level in zip(rects, self.levels):
            if rect.collidepoint(mouse):
                pygame.draw.rect(s, BUTTON_HOVER, rect.inflate(-6, -4), border_radius=6)
            self.draw_badge(level, rect.x + 14, rect.y + 14)
            note = fit_text(self.font_tiny, self.model.level_note(level), rect.w - 60)
            s.blit(self.font_tiny.render(note, True, MUTED), (rect.x + 14, rect.y + 25))
            if level == self.level:
                self._draw_tick(rect)
        pygame.draw.rect(s, PANEL_EDGE, frame, width=1, border_radius=8)

    def _draw_popup_frame(self, frame):
        shadow = pygame.Surface((frame.w + 8, frame.h + 8), pygame.SRCALPHA)
        pygame.draw.rect(shadow, (60, 40, 20, 45), shadow.get_rect(), border_radius=12)
        self.screen.blit(shadow, (frame.x - 2, frame.y + 2))
        pygame.draw.rect(self.screen, ROW_SELECTED, frame, border_radius=8)

    def _draw_tick(self, rect):
        cx, cy = rect.right - 22, rect.centery
        pygame.draw.lines(self.screen, ACCENT, False,
                          [(cx - 7, cy), (cx - 2, cy + 5), (cx + 7, cy - 5)], 3)

    def _draw_row_label(self, text, button_rect):
        """A small label at the left of a row of buttons."""
        label = self.font_small.render(text, True, MUTED)
        self.screen.blit(label, label.get_rect(midleft=(self.board_w + PAD, button_rect.centery)))

    def draw_panel(self):
        s = self.screen
        x0 = self.board_w
        x = x0 + PAD
        right = x0 + PANEL_W - PAD
        s.fill(PANEL_BG, (x0, 0, PANEL_W, self.board_h))
        pygame.draw.line(s, PANEL_EDGE, (x0, 0), (x0, self.board_h), 2)

        s.blit(self.font_title.render('BetaQi', True, ACCENT), (x, 14))
        s.blit(self.font_small.render(self.subtitle, True, MUTED), (x, 60))
        pygame.draw.line(s, PANEL_EDGE, (x, 88), (right, 88), 1)
        if self.editing:
            self.draw_edit_panel(pygame.mouse.get_pos())
            return

        # Whose turn
        turn = self.game.turn
        label = 'TURN'
        if self.mode == MODE_AI and self.outcome is None:
            label += '  ·  AI' if turn == self.ai_side else '  ·  YOU'
        s.blit(self.font_small.render(label, True, MUTED), (x, 98))
        s.blit(self.turn_icons[turn], (x, 120))
        if self.outcome is not None:
            turn_text, turn_color = 'Game over', TEXT
        else:
            turn_text = xq.SIDE_NAME[turn] + ' to move'
            turn_color = RED_TEXT if turn == xq.RED else BLACK_TEXT
        s.blit(self.font_big.render(turn_text, True, turn_color), (x + 44, 122))

        # Status line
        if self.outcome is not None:
            winner = self.outcome.winner
            reason = self.outcome.reason.split(' (')[0]
            if winner is None:
                status = 'Draw by agreement' if reason == DRAW_AGREED else 'Draw'
            elif reason.startswith(tuple(xq.SIDE_NAME.values())):   # the loser broke a rule
                status = f'{xq.SIDE_NAME[winner]} wins: {reason}'
            else:
                status = f'{xq.SIDE_NAME[winner]} wins by {reason}'
            status_color = ACCENT
        elif self.ai_failed:
            status, status_color = f'{self.model.name} could not move', ACCENT
        elif self.draw_job is not None:
            waited = time.time() - self.draw_job.started
            status, status_color = f'Draw offered: thinking... {waited:.0f} s', MUTED
        elif self.mode == MODE_AI and self.draw_declined_at == len(self.game.history):
            status, status_color = f'{self.model.name} declines the draw', ACCENT
            if self.font.size(status)[0] > self.inner_w:      # (a long model name)
                status = 'Draw offer declined'
        elif self.is_ai_turn():
            waited = time.time() - self.ai_job.started if self.ai_job is not None else 0
            status, status_color = f'{self.model.name} thinking... {waited:.0f} s', MUTED
        elif self.check:
            status, status_color = 'Check!', CHECK_RING
        else:
            status, status_color = '', TEXT
        s.blit(self.font.render(fit_text(self.font, status, self.inner_w), True, status_color),
               (x, 162))
        pygame.draw.line(s, PANEL_EDGE, (x, 194), (right, 194), 1)

        # Mode switch
        s.blit(self.font_small.render('MODE', True, MUTED), (x, 202))
        mouse = pygame.mouse.get_pos()
        for button in self.buttons:
            button.draw(s, self.font, button.enabled and button.rect.collidepoint(mouse))

        # Your colour and the AI model drop-down (only shown when playing against the AI)
        if self.mode == MODE_AI:
            self._draw_row_label('YOU PLAY', self.side_buttons[0].rect)
            for button, side in zip(self.side_buttons, (xq.RED, xq.BLACK)):
                button.primary = side == self.human_side
                button.draw(s, self.font, button.rect.collidepoint(mouse) and not self.dropdown_open)
            s.blit(self.font_small.render('AI MODEL', True, MUTED), (x, self.model_label_y))
            side_note = self.font_small.render('plays ' + xq.SIDE_NAME[self.ai_side], True, MUTED)
            s.blit(side_note, (right - side_note.get_width(), self.model_label_y))
            self.draw_model_dropdown(mouse)
            if self.ai_info:
                lines = wrap_text(self.font_tiny, self.ai_info, self.inner_w)[:2]
                for n, line in enumerate(lines):
                    s.blit(self.font_tiny.render(line, True, MUTED), (x, self.info_y + n * 17))

        # CPU / GPU switch (AL-1S)
        if self._shows_devices():
            self._draw_row_label('COMPUTE', self.device_buttons[0].rect)
            usable, text = self._gpu_state()
            cpu, gpu = self.device_buttons
            gpu.enabled = usable
            cpu.primary = self.model.device == 'CPU' or not usable
            gpu.primary = self.model.device == 'GPU' and usable
            for button in self.device_buttons:
                button.draw(s, self.font, button.enabled and button.rect.collidepoint(mouse)
                            and not self.dropdown_open)
            note = fit_text(self.font_tiny, 'GPU: ' + text, self.inner_w)
            s.blit(self.font_tiny.render(note, True, MUTED), (x, cpu.rect.bottom + 5))

        # Footer
        y = self.footer_y
        plies = len(self.game.history)
        s.blit(self.font_tiny.render(f'Move {plies // 2 + 1}   ·   {plies} half-moves played',
                                     True, MUTED), (x, y))
        s.blit(self.font_tiny.render('Keys: M mode · U undo · N new game', True, MUTED),
               (x, y + 17))

        if self.mode == MODE_AI and self.dropdown_open:
            self.draw_model_options(mouse)           # last, so it covers what is below
            if self.level_menu_open and self._has_levels():
                self.draw_level_menu(mouse)

    def draw_edit_panel(self, mouse):
        """The panel while setting up a position (below the title)."""
        s = self.screen
        x = self.board_w + PAD
        s.blit(self.font_small.render('SET UP A POSITION', True, MUTED), (x, 98))
        for n, line in enumerate(('Pick a piece, then click the board.',
                                  'Click a piece on the board to move it.')):
            s.blit(self.font_tiny.render(line, True, TEXT), (x, 117 + n * 17))

        # The box of pieces; a piece a side already has all of is drawn faded
        counts = {}
        for row in self.edit_board:
            for p in row:
                if p is not None:
                    counts[p] = counts.get(p, 0) + 1
        for rect, piece in self.palette:
            if piece == self.edit_tool:
                pygame.draw.rect(s, ROW_SELECTED, rect, border_radius=6)
                pygame.draw.rect(s, ACCENT, rect, width=2, border_radius=6)
            elif rect.collidepoint(mouse):
                pygame.draw.rect(s, BUTTON_HOVER, rect, border_radius=6)
            icon, faded = self.palette_icons[piece]
            if piece[1] != 'K' and counts.get(piece, 0) >= xq.MAX_PIECES[piece[1]]:
                icon = faded
            s.blit(icon, icon.get_rect(center=rect.center))

        self.remove_button.primary = self.edit_tool == REMOVE
        for button, side in zip(self.edit_turn_buttons, (xq.RED, xq.BLACK)):
            button.primary = side == self.edit_turn
        for button in self.edit_buttons:
            button.draw(s, self.font, button.enabled and button.rect.collidepoint(mouse))
        hint = self.font_small.render('or right-click a piece', True, MUTED)
        s.blit(hint, hint.get_rect(midleft=(self.remove_button.rect.right + 8,
                                            self.remove_button.rect.centery)))
        self._draw_row_label('TO MOVE', self.edit_turn_buttons[0].rect)

        # Why the last click did nothing, what is wrong with the position, or that it is fine
        lines = []
        for text, color in ([(self.edit_message, ACCENT)] if self.edit_message else []) + \
                [(p, ACCENT) for p in self.edit_problems] + \
                ([(self.edit_note, MUTED)] if self.edit_note else []):
            lines += [(line, color) for line in wrap_text(self.font_small, text, self.inner_w)]
        y = self.clear_button.rect.bottom + 12
        for line, color in lines:
            if y + 18 > self.cancel_button.rect.top - 6:
                break
            s.blit(self.font_small.render(line, True, color), (x, y))
            y += 18

        # Footer
        y = self.board_h - 54
        sizes = [sum(n for p, n in counts.items() if p[0] == side) for side in (xq.RED, xq.BLACK)]
        red, black = (f'{n} piece' + ('' if n == 1 else 's') for n in sizes)
        s.blit(self.font_small.render(f'Red {red}   ·   Black {black}', True, MUTED), (x, y))
        s.blit(self.font_small.render('Enter done · Esc back · Del remove', True, MUTED),
               (x, y + 22))


def main():
    pygame.init()
    pygame.display.set_caption('BetaQi - Xiangqi')
    screen = pygame.display.set_mode(window_size())
    pygame.display.set_icon(pygame.image.load(os.path.join(IMG_DIR, 'wK.png')))
    app = App(screen)
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                app.on_click(event.pos)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                app.on_right_click(event.pos)
            elif event.type == pygame.MOUSEMOTION:
                app.on_motion(event.pos)
            elif event.type == pygame.KEYDOWN:
                app.on_key(event.key)
        app.update()
        app.draw()
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()


if __name__ == '__main__':
    main()
