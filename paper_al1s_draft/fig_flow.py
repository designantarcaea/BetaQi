"""Flow figures for the AL-1S paper: fig_mcts, fig_overview."""
from fig_common import Canvas, font, mfont, INK, MUTED, RED, BLUE, GREEN, ORANGE, PURPLE, WHITE

LIGHT = (250, 250, 252)
HL = ORANGE


def node(c, x, y, label, color=INK, fill=WHITE, r=20):
    c.circle(x, y, r, fill=fill, outline=color, width=2.5)
    if label:
        c.text(x, y, label, font(13, True), color)


def edge(c, x1, y1, x2, y2, text=None, color=MUTED, w=2, side='l'):
    c.line(x1, y1 + 20, x2, y2 - 20, color, w)
    if text:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        dx = -8 if side == 'l' else 8
        c.text(mx + dx, my, text, mfont(12), color, 'rm' if side == 'l' else 'lm')


def tree(c, ox, step, title):
    """One small tree. step: 1 select, 2 expand, 3 evaluate, 4 backup."""
    root = (ox + 130, 110)
    kids = [(ox + 40, 200), (ox + 130, 200), (ox + 220, 200)]
    grand = [(ox + 90, 290), (ox + 170, 290)]
    leaf = (ox + 130, 380)
    c.text(ox + 130, 40, title, font(18, True), HL)
    path = RED if step == 4 else HL
    kst = ['N=3\nQ=+.10', 'N=6\nQ=+.22' if step == 4 else 'N=5\nQ=+.32', 'N=1\nQ=−.20']
    gst = ['N=3\nQ=0.00' if step == 4 else 'N=2\nQ=−.15', 'N=2\nQ=−.40']
    for k, (kx, ky) in enumerate(kids):
        on = k == 1
        c.line(root[0], root[1] + 20, kx, ky - 20, path if on else MUTED, 4 if on else 2)
    for k, (gx, gy) in enumerate(grand):
        on = k == 0
        c.line(kids[1][0], kids[1][1] + 20, gx, gy - 20, path if on else MUTED, 4 if on else 2)
    node(c, *root, '', HL, (255, 240, 220))
    for k, (kx, ky) in enumerate(kids):
        node(c, kx, ky, '', HL if k == 1 else INK, (255, 240, 220) if k == 1 else WHITE)
    for k, (gx, gy) in enumerate(grand):
        node(c, gx, gy, '', HL if k == 0 else INK, (255, 240, 220) if k == 0 else WHITE)
    red4 = lambda on: RED if (on and step == 4) else MUTED
    c.text(kids[0][0], kids[0][1] + 44, kst[0], mfont(12), MUTED)
    c.text(kids[1][0] + 25, kids[1][1], kst[1], mfont(12, step == 4), red4(True), 'lm')
    c.text(kids[2][0], kids[2][1] + 44, kst[2], mfont(12), MUTED)
    c.text(grand[0][0] - 25, grand[0][1], gst[0], mfont(12, step == 4), red4(True), 'rm')
    c.text(grand[1][0], grand[1][1] + 44, gst[1], mfont(12), MUTED)
    if step >= 2:
        c.line(grand[0][0], grand[0][1] + 20, leaf[0], leaf[1] - 20, RED if step == 4 else GREEN, 4)
        node(c, *leaf, '新', GREEN, (220, 245, 225))
        if step == 4:
            c.text(leaf[0] + 25, leaf[1], 'N=1\nQ=−.30', mfont(12, True), RED, 'lm')
    else:
        c.dashed(grand[0][0], grand[0][1] + 20, leaf[0], leaf[1] - 20, MUTED, 2)
        c.circle(leaf[0], leaf[1], 20, fill=WHITE, outline=(200, 200, 205), width=2)
        c.text(leaf[0], leaf[1], '?', font(14, True), MUTED)
    return root, kids, grand, leaf


def fig_mcts():
    c = Canvas(1200, 580)
    titles = ['① 选择', '② 扩展', '③ 评估', '④ 回传']
    for k in range(4):
        ox = 15 + k * 295
        root, kids, grand, leaf = tree(c, ox, k + 1, titles[k])
        cx = ox + 130
        if k < 3:
            c.dashed(ox + 285, 70, ox + 285, 500, (215, 215, 222), 1.5)
        if k == 0:
            c.text(cx, 455, '从根节点出发，每层选', font(14), INK)
            c.text(cx, 479, 'Q + U 最大的走法', font(14), INK)
        elif k == 1:
            c.text(cx, 455, '走到没见过的局面，', font(14), INK)
            c.text(cx, 479, '为它建立一个新节点', font(14), INK)
        elif k == 2:
            c.box(cx - 115, 425, 230, 40, fill=(235, 242, 252), outline=BLUE, width=2)
            c.text(cx, 445, '神经网络 → (p, v = +0.3)', font(14, True), BLUE)
            c.arrow(cx, 425, leaf[0], leaf[1] + 22, BLUE, 2, head=10)
            c.text(cx, 485, 'p 存入新节点，v 用于回传', font(14), INK)
        else:
            c.text(cx, 455, '沿来路送回 v：每层 N 加 1，', font(14), INK)
            c.text(cx, 479, 'W 依次加 −0.3、+0.3、−0.3', font(14), INK)
    c.text(600, 535, '例：网络对新局面给出 v = +0.3（站在新局面走棋方的立场）。由下往上，三条边的 W 依次加上'
           ' −0.3、+0.3、−0.3；', font(13), MUTED)
    c.text(600, 560, '于是中间那条边的 Q 由 −0.15 变为 0.00，根节点下那条边的 Q 由 +0.32 变为 +0.22',
           font(13), MUTED)
    c.save('fig_mcts.png')

def fig_overview():
    c = Canvas(1100, 640)
    # top half: playing
    c.text(40, 32, '下棋（每一步）', font(19, True), RED, 'lm')
    c.box(40, 60, 1020, 210, fill=(253, 246, 244), outline=RED, r=14, width=2)
    boxes = [(70, '当前局面 s', '棋盘 + 轮到谁走', INK),
             (330, '蒙特卡洛树搜索', '反复模拟，数百～数万次', ORANGE),
             (590, '神经网络 fθ', '15 个平面 → (p, v)', BLUE),
             (850, '走出访问最多的一步', 'argmax N(s, a)', GREEN)]
    for x, t, s, col in boxes:
        c.box(x, 110, 190, 90, fill=WHITE, outline=col, width=2.5)
        c.text(x + 95, 140, t, font(17, True), col)
        c.text(x + 95, 172, s, font(13), MUTED)
    c.arrow(260, 155, 328, 155, INK, 2.5, head=11)
    c.arrow(520, 140, 588, 140, BLUE, 2.5, head=11)
    c.arrow(588, 172, 520, 172, BLUE, 2.5, head=11)
    c.text(554, 125, '叶子局面', font(12), BLUE)
    c.text(554, 192, '(p, v)', mfont(12), BLUE)
    c.arrow(425, 230, 848, 230, INK, 2.5, head=11)
    c.line(425, 200, 425, 230, INK, 2.5)
    c.text(690, 246, '根节点的访问次数 N(s, a)', font(13), INK)
    # bottom half: learning loop
    c.text(40, 322, '学习（每一代，约 10 分钟）', font(19, True), PURPLE, 'lm')
    c.box(40, 350, 1020, 260, fill=(248, 245, 253), outline=PURPLE, r=14, width=2)
    b2 = [(70, 400, '自我对弈', '同样的搜索，每步 400 次模拟', '约 1800 盘 / 代', ORANGE),
          (420, 400, '训练样本 (s, π, y)', 'π：访问分布', 'y = (z + q)/2', INK),
          (770, 400, '训练网络', '损失 = (y − v)² − π·log p', 'AdamW，约 750 步', BLUE)]
    for x, y, t, s1, s2, col in b2:
        c.box(x, y, 260, 110, fill=WHITE, outline=col, width=2.5)
        c.text(x + 130, y + 30, t, font(17, True), col)
        c.text(x + 130, y + 62, s1, font(13), MUTED)
        c.text(x + 130, y + 88, s2, font(13), MUTED)
    c.arrow(330, 455, 418, 455, INK, 2.5, head=11)
    c.arrow(680, 455, 768, 455, INK, 2.5, head=11)
    c.line(900, 510, 900, 570, PURPLE, 2.5)
    c.line(900, 570, 200, 570, PURPLE, 2.5)
    c.arrow(200, 570, 200, 512, PURPLE, 2.5, head=11)
    c.text(550, 588, '新网络用于下一代的自我对弈（共 187 代）', font(14, True), PURPLE)
    c.save('fig_overview.png')


if __name__ == '__main__':
    fig_mcts()
    fig_overview()
