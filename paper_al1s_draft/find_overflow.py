import re, sys, fitz
doc = fitz.open(sys.argv[1])
RIGHT = 72 + 45 + (9026 - 1800) / 20
MATH = ('LiberationSerif', 'OpenSymbol', 'PMingLiU')
for pno, pg in enumerate(doc, 1):
    spans = [s for b in pg.get_text('dict')['blocks'] for l in b.get('lines', []) for s in l['spans'] if s['text'].strip()]
    nums = [s for s in spans if re.fullmatch(r'\(\d+\)', s['text'].strip()) and s['bbox'][0] > RIGHT]
    for n in nums:
        y0, y1 = n['bbox'][1] - 22, n['bbox'][3] + 22
        over = [s for s in spans if s['font'].startswith(MATH) and s['bbox'][2] > RIGHT + 0.5
                and s['bbox'][1] < y1 and s['bbox'][3] > y0]
        if over:
            print(f'page {pno} eq {n["text"].strip()}: ' + ' | '.join(repr(s['text'][:16]) + f' x1={s["bbox"][2]:.0f}' for s in over[:3]))
