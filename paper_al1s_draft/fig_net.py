"""Network figures for the AL-1S paper: fig_resnet, fig_conv."""
from fig_common import Canvas, font, mfont, INK, MUTED, RED, BLUE, GREEN, ORANGE, PURPLE, WHITE

LIGHT = (250, 250, 252)


def block(c, cx, y, w, h, title, shape=None, color=INK, fill=LIGHT):
    c.box(cx - w / 2, y, w, h, fill=fill, outline=color, width=2)
    if shape:
        c.text(cx, y + h * 0.36, title, font(16, True), color)
        c.text(cx, y + h * 0.74, shape, font(13), MUTED)
    else:
        c.text(cx, y + h / 2, title, font(16, True), color)


def down(c, cx, y1, y2, color=INK):
    c.arrow(cx, y1, cx, y2 - 2, color, 2, head=10)


def fig_resnet():
    c = Canvas(1120, 800)
    H = 54
    cx = 290
    rows = [(30, '输入：15 个平面', '10 × 9 × 15', INK),
            (120, 'stem：3×3 卷积 + BN + ReLU', '10 × 9 × 96', INK),
            (210, '残差块 1', '10 × 9 × 96', PURPLE),
            (330, '残差块 8', '10 × 9 × 96', PURPLE)]
    for y, t, s, col in rows:
        block(c, cx, y, 320, H, t, s, col)
    down(c, cx, 30 + H, 120)
    down(c, cx, 120 + H, 210)
    c.text(cx + 14, 298, '（中间还有残差块 2～7）', font(15), PURPLE, 'lm')
    down(c, cx, 210 + H, 330)
    # split into two heads
    pcx, vcx = 150, 430
    ys = [450, 535, 620, 705]
    c.line(cx, 330 + H, cx, 414, INK, 2)
    c.line(pcx, 414, vcx, 414, INK, 2)
    down(c, pcx, 414, ys[0], RED)
    down(c, vcx, 414, ys[0], BLUE)
    c.text(pcx - 12, 432, '策略头', font(16, True), RED, 'rm')
    c.text(vcx + 12, 432, '价值头', font(16, True), BLUE, 'lm')
    pol = [('3×3 卷积 + BN + ReLU', '10 × 9 × 96'), ('1×1 卷积', '10 × 9 × 52'),
           ('取出 2138 种走法', '2138'), ('对合法走法 softmax', '→ 先验概率 p')]
    val = [('1×1 卷积 + BN + ReLU', '10 × 9 × 4 = 360'), ('全连接 + ReLU', '128'),
           ('全连接', '1'), ('tanh', '→ 价值 v ∈ (−1, 1)')]
    for k in range(4):
        block(c, pcx, ys[k], 250, H, pol[k][0], pol[k][1], RED)
        block(c, vcx, ys[k], 250, H, val[k][0], val[k][1], BLUE)
        if k < 3:
            down(c, pcx, ys[k] + H, ys[k + 1], RED)
            down(c, vcx, ys[k] + H, ys[k + 1], BLUE)

    # one residual block on the right
    c.dashed(620, 20, 620, 780, MUTED, 1.5)
    bx = 850
    c.text(bx, 40, '一个残差块', font(19, True), PURPLE)
    c.circle(bx, 95, 6, fill=INK, outline=INK)
    c.text(bx - 16, 95, '输入 x（10 × 9 × 96）', font(15), INK, 'rm')
    steps = [(140, '3×3 卷积'), (215, 'BN'), (290, 'ReLU'), (365, '3×3 卷积'), (440, 'BN')]
    down(c, bx, 101, 140)
    for k, (y, t) in enumerate(steps):
        block(c, bx, y, 200, 46, t, None, PURPLE if '卷积' in t else INK)
        nxt = steps[k + 1][0] if k + 1 < len(steps) else 540
        down(c, bx, y + 46, nxt - 18 if k + 1 == len(steps) else nxt)
    # bracket F(x)
    c.line(725, 140, 715, 140, MUTED, 2)
    c.line(715, 140, 715, 486, MUTED, 2)
    c.line(715, 486, 725, 486, MUTED, 2)
    c.text(700, 313, 'F(x)', mfont(18, True), MUTED, 'rm')
    # plus node and skip connection
    c.circle(bx, 540, 18, fill=WHITE, outline=INK, width=2.5)
    c.text(bx, 539, '+', font(26, True), INK)
    c.line(bx + 6, 95, 1000, 95, ORANGE, 3)
    c.line(1000, 95, 1000, 540, ORANGE, 3)
    c.arrow(1000, 540, bx + 20, 540, ORANGE, 3, head=12)
    c.text(1012, 320, '捷径连接', font(16, True), ORANGE, 'lm')
    c.text(1012, 346, '（原样加回）', font(14), ORANGE, 'lm')
    down(c, bx, 558, 600)
    block(c, bx, 600, 200, 46, 'ReLU', None, INK)
    down(c, bx, 646, 690)
    c.text(bx, 712, '输出 y = ReLU(x + F(x))', font(17, True), INK)
    c.save('fig_resnet.png')


def fig_conv():
    c = Canvas(1160, 470)
    cell = 30
    x0, y0 = 70, 85
    c.text(x0 + 4.5 * cell, 30, '输入平面（四周补 0）', font(17, True))
    # padding ring
    for r in range(-1, 11):
        for col in range(-1, 10):
            x, y = x0 + col * cell, y0 + r * cell
            inside = 0 <= r < 10 and 0 <= col < 9
            c.d.rectangle(c.p(x, y, x + cell, y + cell),
                          fill=(250, 248, 244) if inside else (236, 236, 240),
                          outline=(200, 190, 180) if inside else (215, 215, 222), width=2)
            if not inside:
                c.text(x + cell / 2, y + cell / 2, '0', mfont(12), (160, 160, 170))
    # two example windows
    wins = [((3, 4), ORANGE), ((0, 0), GREEN)]
    for (r, col), color in wins:
        x, y = x0 + (col - 1) * cell, y0 + (r - 1) * cell
        c.d.rectangle(c.p(x, y, x + 3 * cell, y + 3 * cell), outline=color, width=8)
    c.text(x0 - 1.5 * cell, y0 - 1.6 * cell, '棋盘外补 0', font(14), GREEN, 'lm')
    # kernel
    kx, ky, kc = 520, 150, 54
    kernel = [[0.1, -0.3, 0.2], [0.5, 0.9, -0.1], [0.0, 0.4, -0.2]]
    c.text(kx + 1.5 * kc, 30, '卷积核（3 × 3 个权重）', font(17, True), ORANGE)
    for r in range(3):
        for col in range(3):
            x, y = kx + col * kc, ky + r * kc
            c.d.rectangle(c.p(x, y, x + kc, y + kc), fill=(255, 240, 220),
                          outline=ORANGE, width=4)
            c.text(x + kc / 2, y + kc / 2, f'{kernel[r][col]:g}', mfont(16), INK)
    c.text(kx + 1.5 * kc, ky + 3 * kc + 34, '同一个核用于所有 90 个格子', font(15), MUTED)
    c.arrow(x0 + 6 * cell + 4, y0 + 3.5 * cell, kx - 14, ky + 1.5 * kc, ORANGE, 2.5, head=12)
    c.text(445, ky + 98, '对应位置相乘再求和', font(14), ORANGE)
    # output plane
    ox, oy = 800, 85
    c.text(ox + 4.5 * cell, 30, '输出平面', font(17, True))
    for r in range(10):
        for col in range(9):
            x, y = ox + col * cell, oy + r * cell
            hit = (r, col) == (3, 4)
            corner = (r, col) == (0, 0)
            c.d.rectangle(c.p(x, y, x + cell, y + cell),
                          fill=(255, 225, 190) if hit else (215, 240, 220) if corner
                          else (250, 248, 244), outline=(200, 190, 180), width=2)
    c.arrow(kx + 3 * kc + 14, ky + 1.5 * kc, ox + 4 * cell - 6, oy + 3.5 * cell, ORANGE, 2.5,
            head=12)
    c.text(ox + 4.5 * cell, oy + 10 * cell + 24, '+ 偏置 b，每个格子得到一个数', font(15), MUTED)
    c.text(580, 440, '有 96 个输入平面时，把 96 个这样的 3 × 3 求和再加起来，得到一个输出平面；'
           '96 个输出平面各用一组卷积核', font(14), MUTED)
    c.save('fig_conv.png')


if __name__ == '__main__':
    fig_resnet()
    fig_conv()
