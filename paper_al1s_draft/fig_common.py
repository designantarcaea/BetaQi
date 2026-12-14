"""Draw the paper's figures with Pillow. Usage: python figures.py <project dir> <out dir>"""
import math
import os
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")
sys.path.insert(0, PROJECT)
os.makedirs(OUT, exist_ok=True)

S = 2                                     # supersampling factor
F_REG = r'C:\Windows\Fonts\msyh.ttc'
F_BOLD = r'C:\Windows\Fonts\msyhbd.ttc'
F_MATH = r'C:\Windows\Fonts\cambria.ttc'  # index 1 = Cambria Math
F_MATH_I = r'C:\Windows\Fonts\cambriai.ttf'
F_CODE = r'C:\Windows\Fonts\consola.ttf'

INK = (40, 40, 48)
MUTED = (120, 112, 104)
RED = (186, 40, 32)
BLUE = (30, 110, 200)
GREEN = (46, 150, 67)
ORANGE = (224, 140, 30)
PURPLE = (132, 66, 204)
GRAY = (170, 170, 170)
LIGHT = (236, 236, 236)
BOARD = (245, 222, 175)
WHITE = (255, 255, 255)


def font(size, bold=False):
    return ImageFont.truetype(F_BOLD if bold else F_REG, int(size * S))


def mfont(size, italic=False):
    if italic:
        return ImageFont.truetype(F_MATH_I, int(size * S))
    return ImageFont.truetype(F_MATH, int(size * S), index=1)


def cfont(size):
    return ImageFont.truetype(F_CODE, int(size * S))


class Canvas:
    def __init__(self, w, h, bg=WHITE):
        self.img = Image.new('RGB', (w * S, h * S), bg)
        self.d = ImageDraw.Draw(self.img)

    def p(self, *xy):
        return tuple(v * S for v in xy)

    def text(self, x, y, s, f, fill=INK, anchor='mm'):
        self.d.text(self.p(x, y), s, font=f, fill=fill, anchor=anchor)

    def mixed(self, x, y, parts, fill=INK, anchor='lm'):
        """Text made of (string, font) parts, e.g. math font + Chinese font."""
        widths = [f.getlength(t) / S for t, f in parts]
        total = sum(widths)
        x0 = {'lm': x, 'rm': x - total, 'mm': x - total / 2}[anchor]
        for (t, f), w in zip(parts, widths):
            self.text(x0, y, t, f, fill, 'lm')
            x0 += w

    def line(self, x1, y1, x2, y2, fill=INK, w=2):
        self.d.line(self.p(x1, y1, x2, y2), fill=fill, width=int(w * S))

    def dashed(self, x1, y1, x2, y2, fill=GRAY, w=2, dash=8, gap=6):
        length = math.hypot(x2 - x1, y2 - y1)
        n = int(length // (dash + gap)) + 1
        for k in range(n):
            a = k * (dash + gap) / length
            b = min((k * (dash + gap) + dash) / length, 1)
            self.line(x1 + (x2 - x1) * a, y1 + (y2 - y1) * a,
                      x1 + (x2 - x1) * b, y1 + (y2 - y1) * b, fill, w)

    def arrow(self, x1, y1, x2, y2, fill=INK, w=2, head=11):
        self.line(x1, y1, x2, y2, fill, w)
        ang = math.atan2(y2 - y1, x2 - x1)
        pts = [(x2, y2),
               (x2 - head * math.cos(ang - 0.4), y2 - head * math.sin(ang - 0.4)),
               (x2 - head * math.cos(ang + 0.4), y2 - head * math.sin(ang + 0.4))]
        self.d.polygon([self.p(*pt) for pt in pts], fill=fill)

    def box(self, x, y, w, h, fill=WHITE, outline=INK, r=10, width=2):
        self.d.rounded_rectangle(self.p(x, y, x + w, y + h), radius=r * S, fill=fill,
                                 outline=outline, width=int(width * S))

    def circle(self, x, y, r, fill=WHITE, outline=INK, width=2):
        self.d.ellipse(self.p(x - r, y - r, x + r, y + r), fill=fill, outline=outline,
                       width=int(width * S))

    def poly(self, pts, fill=WHITE, outline=INK, width=2):
        self.d.polygon([self.p(*pt) for pt in pts], fill=fill, outline=outline,
                       width=int(width * S))

    def save(self, name):
        path = os.path.join(OUT, name)
        self.img.save(path, dpi=(220, 220))
        print('saved', path, self.img.size)

