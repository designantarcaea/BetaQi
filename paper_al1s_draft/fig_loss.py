"""Loss-by-generation chart for the AL-1S paper (two panels, one measure each)."""
import csv
import os

from fig_common import Canvas, font, S

SERIES = (37, 125, 224)      # categorical slot 1
GRID = (231, 231, 231)
TEXT = (40, 40, 44)
SUB = (110, 110, 118)
PHASE = (150, 150, 158)

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, 'loss_by_gen.csv'), encoding='utf-8')))
gens = [int(r['gen']) for r in rows]
pol = [float(r['policy']) for r in rows]
val = [float(r['value']) for r in rows]

X0, X1 = 110, 1050
G0, G1 = 1, 187


def gx(g):
    return X0 + (g - G0) / (G1 - G0) * (X1 - X0)


def panel(c, top, bottom, lo, hi, ticks, fmt, data, title, end_fmt):
    def gy(v):
        return bottom - (v - lo) / (hi - lo) * (bottom - top)
    c.text(X0 - 70, top - 34, title, font(17, True), TEXT, 'lm')
    for t in ticks:
        y = gy(t)
        c.line(X0, y, X1, y, GRID, 1)
        c.text(X0 - 10, y, fmt.format(t), font(13), SUB, 'rm')
    c.line(X0, bottom, X1, bottom, (190, 190, 196), 1.2)
    for g in (1, 25, 50, 75, 100, 125, 150, 175):
        c.line(gx(g), bottom, gx(g), bottom + 5, (190, 190, 196), 1.2)
        c.text(gx(g), bottom + 18, str(g), font(13), SUB)
    for g in (60, 102, 125, 172):
        c.dashed(gx(g - 0.5), top - 6, gx(g - 0.5), bottom, PHASE, 1.3)
    pts = [c.p(gx(g), gy(v)) for g, v in zip(gens, data)]
    c.d.line(pts, fill=SERIES, width=int(2 * S), joint='curve')
    ex, ey = gx(gens[-1]), gy(data[-1])
    c.circle(ex, ey, 4.5, fill=SERIES, outline=(255, 255, 255), width=2)
    c.text(ex + 10, ey, end_fmt.format(data[-1]), font(13, True), TEXT, 'lm')
    return gy


def main():
    c = Canvas(1120, 700)
    labels = [(60, ['第 60 代起', '学习率降为 5e-5']), (102, ['第 102 代起', '25% 残局开局']),
              (125, ['第 125 代起', '残局库裁定']), (172, ['第 172 代起', '学习率降为 2e-5', '不再残局开局'])]
    for g, lines in labels:
        anchor = 'rm' if g == 102 else 'lm'
        dx = -6 if anchor == 'rm' else 6
        for k, s in enumerate(lines):
            c.text(gx(g - 0.5) + dx, 16 + 19 * k, s, font(12, k == 0), SUB, anchor)
    panel(c, 100, 320, 1.7, 2.6, [1.8, 2.0, 2.2, 2.4, 2.6], '{:.1f}', pol,
          '策略损失（交叉熵）', '{:.3f}')
    panel(c, 410, 630, 0.08, 0.145, [0.08, 0.10, 0.12, 0.14], '{:.2f}', val,
          '价值损失（平方误差）', '{:.3f}')
    c.text((X0 + X1) / 2, 682, '代数（generation）', font(14), SUB)
    c.save('fig_loss.png')


if __name__ == '__main__':
    main()
