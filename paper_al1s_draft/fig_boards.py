"""Board figures for the AL-1S paper: fig_planes, fig_start_policy."""
import math
import os

from PIL import Image

from fig_common import (Canvas, font, mfont, S, INK, MUTED, RED, BLUE, GREEN, ORANGE, PURPLE,
                        BOARD, WHITE, PROJECT)
import xiangqi as xq

LINE = (90, 70, 50)
IMG = os.path.join(PROJECT, 'img')
_cache = {}


def piece_img(code, size):
    key = (code, size)
    if key not in _cache:
        im = Image.open(os.path.join(IMG, code + '.png')).convert('RGBA')
        _cache[key] = im.resize((size, size), Image.LANCZOS)
    return _cache[key]


def draw_board(c, x0, y0, step, board=None, river=True):
    c.d.rectangle(c.p(x0 - step * 0.55, y0 - step * 0.55, x0 + 8.55 * step, y0 + 9.55 * step),
                  fill=BOARD)
    for r in range(10):
        c.line(x0, y0 + r * step, x0 + 8 * step, y0 + r * step, LINE, 1.3)
    for col in range(9):
        if col in (0, 8):
            c.line(x0 + col * step, y0, x0 + col * step, y0 + 9 * step, LINE, 1.3)
        else:
            c.line(x0 + col * step, y0, x0 + col * step, y0 + 4 * step, LINE, 1.3)
            c.line(x0 + col * step, y0 + 5 * step, x0 + col * step, y0 + 9 * step, LINE, 1.3)
    for top in (0, 7):
        c.line(x0 + 3 * step, y0 + top * step, x0 + 5 * step, y0 + (top + 2) * step, LINE, 1.3)
        c.line(x0 + 5 * step, y0 + top * step, x0 + 3 * step, y0 + (top + 2) * step, LINE, 1.3)
    if river:
        c.text(x0 + 2 * step, y0 + 4.5 * step, '楚 河', font(step * 0.36, True), (110, 80, 50))
        c.text(x0 + 6 * step, y0 + 4.5 * step, '汉 界', font(step * 0.36, True), (110, 80, 50))
    if board:
        size = int(step * 0.9 * S)
        for r in range(10):
            for col in range(9):
                p = board[r][col]
                if p:
                    im = piece_img(p, size)
                    cx, cy = (x0 + col * step) * S, (y0 + r * step) * S
                    c.img.paste(im, (int(cx - size / 2), int(cy - size / 2)), im)


def fig_planes():
    step = 40
    c = Canvas(1240, 520)
    board = xq.GameState().board
    x0, y0 = 50, 75
    c.text(x0 + 4 * step, 28, '开局局面（红方走）', font(19, True))
    draw_board(c, x0, y0, step, board)
    planes = [('平面 4：己方的车', [(9, 0), (9, 8)], RED),
              ('平面 5：己方的炮', [(7, 1), (7, 7)], RED),
              ('平面 13：对方的卒', [(3, 0), (3, 2), (3, 4), (3, 6), (3, 8)], INK)]
    cell = 26
    for k, (title, ones, color) in enumerate(planes):
        gx = 440 + k * 270
        gy = 75
        c.text(gx + 4.5 * cell, 28, title, font(17, True), color)
        for r in range(10):
            for col in range(9):
                x, y = gx + col * cell, gy - cell / 2 + r * cell
                on = (r, col) in ones
                c.d.rectangle(c.p(x, y, x + cell, y + cell),
                              fill=(255, 214, 200) if on and color == RED else
                              (210, 210, 220) if on else (250, 248, 244),
                              outline=(200, 190, 180), width=S)
                c.text(x + cell / 2, y + cell / 2, '1' if on else '0',
                       mfont(15) if on else mfont(12), color if on else (190, 180, 170))
        c.text(gx + 4.5 * cell, gy + 10 * cell + 4, '10 行 × 9 列', font(14), MUTED)
    c.text(800, 400, '另有 11 个平面（己方帅仕相马兵、对方的 6 种子力）和 1 个全 1 平面，共 15 个',
           font(15), MUTED)
    c.save('fig_planes.png')


def fig_start_policy():
    step = 56
    c = Canvas(980, 640)
    board = xq.GameState().board
    x0, y0 = 60, 55
    draw_board(c, x0, y0, step, board)

    def pt(r, col):
        return x0 + col * step, y0 + r * step

    moves = [((7, 7), (7, 4), 0.482, '炮二平五', 0),
             ((7, 1), (7, 4), 0.461, '炮八平五', 0),
             ((9, 1), (7, 2), 0.004, '马八进七', 0),
             ((9, 7), (7, 6), 0.003, '马二进三', 0),
             ((7, 1), (7, 5), 0.002, '炮八平四', 24)]
    lx, ly = 600, 150
    c.text(lx, ly - 70, '先验概率最高的五个走法', font(19, True), INK, 'lm')
    for k, (f, t, p, name, dy) in enumerate(moves, 1):
        (x1, y1), (x2, y2) = pt(*f), pt(*t)
        y1 += dy
        y2 += dy
        color = RED if p > 0.1 else BLUE
        width = 2.5 + 9 * math.sqrt(p / 0.482)
        ang = math.atan2(y2 - y1, x2 - x1)
        s0 = 0 if dy else 28
        x1s, y1s = x1 + s0 * math.cos(ang), y1 + s0 * math.sin(ang)
        x2s, y2s = x2 - 14 * math.cos(ang), y2 - 14 * math.sin(ang)
        c.arrow(x1s, y1s, x2s, y2s, color, width, head=12 + width)
        mx, my = (x1s + x2s) / 2, (y1s + y2s) / 2
        if dy:
            mx = x1 + 1.5 * step
        c.circle(mx, my, 12, fill=WHITE, outline=color, width=2)
        c.text(mx, my, str(k), font(14, True), color)
        yy = ly + (k - 1) * 52
        c.circle(lx + 12, yy, 13, fill=WHITE, outline=color, width=2)
        c.text(lx + 12, yy, str(k), font(15, True), color)
        c.text(lx + 40, yy, name, font(19, True), color, 'lm')
        c.text(lx + 150, yy, f'{p:.3f}', mfont(19, True), color, 'lm')
        c.d.rectangle(c.p(lx + 230, yy - 7, lx + 230 + 120 * p / 0.482, yy + 7), fill=color)
    c.text(lx, ly + 5 * 52 + 20, '其余 39 个合法走法合计约 0.048', font(15), MUTED, 'lm')
    c.text(lx, ly + 5 * 52 + 50, '箭头粗细与先验概率的平方根成正比', font(15), MUTED, 'lm')
    c.save('fig_start_policy.png')

if __name__ == '__main__':
    fig_planes()
    fig_start_policy()
