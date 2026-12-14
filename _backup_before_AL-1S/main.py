"""
main.py - BetaQi: Xiangqi (Chinese chess) with a pygame window.

    python main.py

How to play
    Click one of your pieces to select it; dots show where it can go.
    Click a dot to move there. Red moves first.

Right-hand panel
    2 Players / vs AI   switch between two players and playing the computer
                        (against the computer you play Red, the AI plays Black)
    AI model            drop-down list (shown in "vs AI" mode) to pick which AI
                        to play against; the models are in ai.py. Its last row,
                        "Thinking intensity", opens BASIC / ADVANCED / EXPERT /
                        MASTER for models that support it
    Undo                take back the last move (against the AI: your move
                        together with the AI's reply)
    New Game            start again

Keyboard: M = switch mode, U = undo, N = new game, Esc = deselect.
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
MODE_AI = 'ai'           # a person plays Red, the computer plays Black
AI_SIDE = xq.BLACK
AI_MIN_DELAY = 0.5       # seconds; makes an instant AI reply visible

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
    def __init__(self, rect, label, action, primary=False):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.action = action
        self.primary = primary       # filled accent colour (also used for "selected")
        self.enabled = True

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
        surf.blit(text, text.get_rect(center=self.rect.center))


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
        # AI model drop-down: the closed box, and the list that opens below it
        self.dropdown_rect = pygame.Rect(x, 296, w, 48)
        self.option_rects = [pygame.Rect(x, self.dropdown_rect.bottom + 4 + i * 46, w, 46)
                             for i in range(len(ai.MODELS))]
        self.dropdown_open = False
        self.info_y = self.dropdown_rect.bottom + 8
        # "Thinking intensity" row at the bottom of the open list, and the
        # submenu of levels that opens to its left (over the board)
        self.level_row_rect = pygame.Rect(x, self.option_rects[-1].bottom + 9, w, 40)
        sub_w, sub_h = 250, len(ai.LEVELS) * 46
        sub_top = min(self.level_row_rect.top, self.board_h - sub_h - 12)
        sub_x = self.dropdown_rect.x - 10 - sub_w
        self.level_rects = [pygame.Rect(sub_x, sub_top + i * 46, sub_w, 46)
                            for i in range(len(ai.LEVELS))]
        self.level_menu_open = False
        self.undo_button = Button((x, self.board_h - 110, half, 40), 'Undo', self.undo)
        self.new_button = Button((x + w - half, self.board_h - 110, half, 40), 'New Game',
                                 self.new_game)
        self.buttons = [self.human_button, self.ai_button, self.undo_button, self.new_button]

        self.mode = MODE_HUMAN
        self.model_index = 0
        self.level_index = ai.LEVELS.index(ai.DEFAULT_LEVEL)
        self.ai_job = None
        self.ai_failed = False
        self.ai_info = ''
        self.new_game()

    @property
    def model(self):
        return ai.MODELS[self.model_index]

    @property
    def level(self):
        return ai.LEVELS[self.level_index]

    def _has_levels(self):
        return getattr(self.model, 'uses_levels', False)

    # ------------------------------------------------------------------
    # Game control
    # ------------------------------------------------------------------
    def new_game(self):
        self.game = xq.GameState()
        self._stop_ai()
        self.ai_info = ''
        self.refresh()

    def refresh(self):
        """Recompute everything that depends on the position."""
        self.selected = None
        self.targets = []
        self.legal = self.game.legal_moves()
        self.check = self.game.in_check()
        self.outcome = self.game.outcome(self.legal)

    def play(self, move):
        self.game.make_move(move)
        self.refresh()

    def undo(self):
        if not self.game.history:
            return
        self._stop_ai()
        self.game.undo()
        # In AI mode take back the AI's reply too, so it is the human's turn again.
        if self.mode == MODE_AI and self.game.turn == AI_SIDE and self.game.history:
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
        # If it is now Black's turn in AI mode, the AI moves straight away.

    def toggle_mode(self):
        self.set_mode(MODE_AI if self.mode == MODE_HUMAN else MODE_HUMAN)

    def select_model(self, index):
        if index == self.model_index:
            return
        self.model_index = index
        self._stop_ai()          # if the old model was thinking, the new one starts over

    def select_level(self, index):
        if index == self.level_index:
            return
        self.level_index = index
        self._stop_ai()          # restart the thinking at the new intensity

    def _close_dropdown(self):
        self.dropdown_open = False
        self.level_menu_open = False

    def _stop_ai(self):
        if self.ai_job is not None:
            self.ai_job.cancel()  # the thread stops soon; its result is ignored
        self.ai_job = None
        self.ai_failed = False

    def is_ai_turn(self):
        return (self.mode == MODE_AI and self.game.turn == AI_SIDE
                and self.outcome is None and not self.ai_failed)

    def update(self):
        """Called every frame: start the AI when it is its turn, and play its move when ready."""
        if not self.is_ai_turn():
            return
        if self.ai_job is None:
            self.ai_job = AIJob(self.model, self.game, self.level)
        elif self.ai_job.done and time.time() - self.ai_job.started >= AI_MIN_DELAY:
            job = self.ai_job
            self.ai_job = None
            if job.move in self.legal:
                who = job.model.name
                if getattr(job.model, 'uses_levels', False):
                    who += ' · ' + job.control.level
                self.ai_info = f'{who}: {job.control.info}'
                self.play(job.move)
            else:
                self.ai_failed = True
                print(f'{job.model.name} returned an invalid move:', job.move)

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------
    def point_xy(self, r, c):
        """Pixel centre of board point (r, c)."""
        return self.origin + c * self.cell, self.origin + r * self.cell

    def point_at(self, pos):
        """Board point (r, c) under a pixel position, or None."""
        x, y = pos
        c = round((x - self.origin) / self.cell)
        r = round((y - self.origin) / self.cell)
        if not xq.in_board(r, c):
            return None
        px, py = self.point_xy(r, c)
        if (x - px) ** 2 + (y - py) ** 2 > (self.cell * 0.5) ** 2:
            return None
        return r, c

    def on_click(self, pos):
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
        for button in self.buttons:
            if button.enabled and button.rect.collidepoint(pos):
                button.action()
                return
        if self.outcome is not None or self.is_ai_turn():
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
        if key == pygame.K_m:
            self.toggle_mode()
        elif key == pygame.K_u:
            self.undo()
        elif key == pygame.K_n:
            self.new_game()
        elif key == pygame.K_ESCAPE:
            self._close_dropdown()
            self.selected, self.targets = None, []

    def on_motion(self, pos):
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
        clickable = (any(b.enabled and b.rect.collidepoint(pos) for b in self.buttons)
                     or (self.mode == MODE_AI and self.dropdown_rect.collidepoint(pos)))
        if not clickable and self.outcome is None and not self.is_ai_turn():
            point = self.point_at(pos)
            if point is not None:
                piece = self.game.board[point[0]][point[1]]
                clickable = (point in self.targets
                             or (piece is not None and piece[0] == self.game.turn))
        self._set_cursor(clickable)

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
        self.undo_button.enabled = bool(self.game.history)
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

    def draw_board(self):
        s = self.screen
        s.blit(self.board_img, (0, 0))
        half = self.piece_size // 2

        last = self.game.last_move
        if last is not None:
            self._brackets(s, self.point_xy(last[0], last[1]), LAST_MOVE)
            self._brackets(s, self.point_xy(last[2], last[3]), LAST_MOVE)

        if self.check:
            glow = pygame.Surface((self.board_w, self.board_h), pygame.SRCALPHA)
            aa_disc(glow, CHECK_GLOW, self.point_xy(*self.game.kings[self.game.turn]), half + 8)
            s.blit(glow, (0, 0))

        for r in range(xq.ROWS):
            for c in range(xq.COLS):
                piece = self.game.board[r][c]
                if piece is not None:
                    x, y = self.point_xy(r, c)
                    s.blit(self.pieces[piece], (round(x - half), round(y - half)))

        if self.check:
            aa_ring(s, CHECK_RING, self.point_xy(*self.game.kings[self.game.turn]), half + 2, 3)

        if self.selected is not None:
            aa_ring(s, SELECT, self.point_xy(*self.selected), half + 2, 3)
        dots = pygame.Surface((self.board_w, self.board_h), pygame.SRCALPHA)
        for r, c in self.targets:
            if self.game.board[r][c] is None:
                aa_disc(dots, MOVE_DOT, self.point_xy(r, c), round(self.cell * 0.12))
        s.blit(dots, (0, 0))
        for r, c in self.targets:
            if self.game.board[r][c] is not None:
                aa_ring(s, CAPTURE_RING, self.point_xy(r, c), half + 2, 3)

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
        self.screen.blit(t, t.get_rect(center=(self.board_w // 2, top + 44)))
        sub = self.font.render(reason[0].upper() + reason[1:] + '  ·  press New Game to play again',
                               True, (240, 224, 200))
        self.screen.blit(sub, sub.get_rect(center=(self.board_w // 2, top + 88)))

    def draw_badge(self, level, x, center_y):
        """A coloured pill with the level's name. Returns its width."""
        bg, fg = LEVEL_COLORS[level]
        text = self.font_badge.render(level, True, fg)
        rect = pygame.Rect(0, 0, text.get_width() + 14, text.get_height() + 2)
        rect.midleft = (x, center_y)
        pygame.draw.rect(self.screen, bg, rect, border_radius=rect.h // 2)
        self.screen.blit(text, text.get_rect(center=rect.center))
        return rect.w

    def _draw_model_label(self, rect, model, level=None):
        """Model name (plus a level badge) with its description underneath."""
        text_x = rect.x + 14
        text_w = rect.right - 40 - text_x
        name = self.font_name.render(fit_text(self.font_name, model.name, text_w), True, TEXT)
        self.screen.blit(name, (text_x, rect.y + 4))
        if level is not None:
            self.draw_badge(level, text_x + name.get_width() + 8, rect.y + 4 + name.get_height() // 2)
        self.screen.blit(self.font_tiny.render(fit_text(self.font_tiny, model.description,
                                                        text_w), True, MUTED),
                         (text_x, rect.y + 26))

    def draw_model_dropdown(self, mouse):
        """The closed drop-down box that shows the chosen model."""
        s = self.screen
        rect = self.dropdown_rect
        hover = rect.collidepoint(mouse) and not self.dropdown_open
        pygame.draw.rect(s, BUTTON_HOVER if hover else ROW_SELECTED, rect, border_radius=8)
        pygame.draw.rect(s, ACCENT if self.dropdown_open else PANEL_EDGE, rect,
                         width=2 if self.dropdown_open else 1, border_radius=8)
        self._draw_model_label(rect, self.model, self.level if self._has_levels() else None)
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
            label = self.font_row.render('Thinking intensity', True, TEXT)
            s.blit(label, label.get_rect(midleft=(row.x + 14, row.centery)))
            cx, cy = row.right - 20, row.centery     # ">" opens the level submenu
            pygame.draw.lines(s, TEXT, False, [(cx - 3, cy - 6), (cx + 3, cy), (cx - 3, cy + 6)], 2)
            badge_w = self.font_badge.size(self.level)[0] + 14
            self.draw_badge(self.level, cx - 14 - badge_w, cy)
        pygame.draw.rect(s, PANEL_EDGE, frame, width=1, border_radius=8)

    def draw_level_menu(self, mouse):
        """Submenu with the four thinking intensities, left of the drop-down."""
        s = self.screen
        first, last = self.level_rects[0], self.level_rects[-1]
        frame = pygame.Rect(first.x, first.y, first.w, last.bottom - first.y)
        self._draw_popup_frame(frame)
        for i, rect in enumerate(self.level_rects):
            level = ai.LEVELS[i]
            if rect.collidepoint(mouse):
                pygame.draw.rect(s, BUTTON_HOVER, rect.inflate(-6, -4), border_radius=6)
            self.draw_badge(level, rect.x + 14, rect.y + 14)
            note = fit_text(self.font_tiny, self.model.level_note(level), rect.w - 60)
            s.blit(self.font_tiny.render(note, True, MUTED), (rect.x + 14, rect.y + 25))
            if i == self.level_index:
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

        # Whose turn
        turn = self.game.turn
        label = 'TURN'
        if self.mode == MODE_AI and self.outcome is None:
            label += '  ·  AI' if turn == AI_SIDE else '  ·  YOU'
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
            status = 'Draw' if winner is None else xq.SIDE_NAME[winner] + ' wins by ' + \
                self.outcome.reason.split(' (')[0]
            status_color = ACCENT
        elif self.ai_failed:
            status, status_color = f'{self.model.name} could not move', ACCENT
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

        # AI model drop-down (only shown when playing against the AI)
        if self.mode == MODE_AI:
            s.blit(self.font_small.render('AI MODEL', True, MUTED), (x, 274))
            side_note = self.font_small.render('plays ' + xq.SIDE_NAME[AI_SIDE], True, MUTED)
            s.blit(side_note, (right - side_note.get_width(), 274))
            self.draw_model_dropdown(mouse)
            if self.ai_info:
                lines = wrap_text(self.font_tiny, self.ai_info, self.inner_w)[:2]
                for n, line in enumerate(lines):
                    s.blit(self.font_tiny.render(line, True, MUTED), (x, self.info_y + n * 17))

        # Footer
        y = self.board_h - 54
        plies = len(self.game.history)
        s.blit(self.font_small.render(f'Move {plies // 2 + 1}   ·   {plies} half-moves played',
                                      True, MUTED), (x, y))
        s.blit(self.font_small.render('Keys: M mode · U undo · N new game', True, MUTED),
               (x, y + 22))

        if self.mode == MODE_AI and self.dropdown_open:
            self.draw_model_options(mouse)           # last, so it covers what is below
            if self.level_menu_open and self._has_levels():
                self.draw_level_menu(mouse)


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
