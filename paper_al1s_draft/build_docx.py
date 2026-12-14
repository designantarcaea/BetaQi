"""Build a .docx from a small Markdown-like markup file.

Usage: python build_docx.py paper.txt out.docx

Markup
  #title / #subtitle / #author / #date <text>
  #abstract ... #endabstract      (#keywords <text> inside)
  #pagebreak
  # / ## / ### heading
  text paragraphs ($inline math$, **bold**, `code`, @eq:x @fig:x @tab:x refs)
  $$ latex $$ {#eq:label}          (may span lines; numbered display equation)
  ```  code  ```
  Table: caption {#tab:label}  followed by a pipe table
  ![caption](file.png){#fig:label width=14}
  - bullet item / 1. numbered item
  > note box paragraph
  [n] reference entry
"""
import datetime
import os
import re
import sys
import zipfile
from xml.sax.saxutils import escape

from PIL import Image

from latex2omml import latex_to_omml

PAGE_W, PAGE_H = 11906, 16838            # A4 in twips
MARGIN_LR, MARGIN_TB = 1440, 1440
TEXT_W = PAGE_W - 2 * MARGIN_LR          # 9026
EMU_PER_CM = 360000

NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')

INLINE_RE = re.compile(r'(\$[^$]+\$|\*\*.+?\*\*|`[^`]+`)')
REF_RE = re.compile(r'@(eq|fig|tab):([A-Za-z0-9_-]+)')
LABEL_RE = re.compile(r'\{#((?:eq|fig|tab):[A-Za-z0-9_-]+)([^}]*)\}')

YAHEI = ('<w:rFonts w:ascii="Microsoft YaHei" w:hAnsi="Microsoft YaHei" '
         'w:eastAsia="Microsoft YaHei" w:cs="Microsoft YaHei"/>')
CODEF = ('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:eastAsia="Microsoft YaHei" '
         'w:cs="Consolas"/>')
NO_INDENT = '<w:ind w:firstLine="0" w:firstLineChars="0"/>'


def is_wide(ch):
    return ord(ch) > 0x2E80


def display_len(text):
    text = re.sub(r'\$([^$]*)\$', lambda m: 'x' * max(1, len(m.group(1)) // 2), text)
    text = text.replace('**', '').replace('`', '')
    return sum(2 if is_wide(c) else 1 for c in text)


def join_lines(lines):
    out = ''
    for line in lines:
        line = line.strip()
        if out and line and out[-1].isascii() and line[0].isascii() \
                and (out[-1].isalnum() or out[-1] in '.,;:)$') and line[0] != ')':
            out += ' '
        out += line
    return out


class Doc:
    def __init__(self, base_dir):
        self.base_dir = base_dir
        self.labels = {}
        self.counters = {'eq': 0, 'fig': 0, 'tab': 0}
        self.dry = True
        self.meta = {}
        self.reset()

    def reset(self):
        self.body = []
        self.media = []              # (rid, zip name, source path)
        self.lists = 0               # numbered lists so far (each restarts at 1)
        self.counters = {'eq': 0, 'fig': 0, 'tab': 0}
        self.pic_id = 0

    # ---------------- inline text ----------------
    def resolve(self, text):
        def repl(m):
            kind, name = m.group(1), m.group(2)
            key = f'{kind}:{name}'
            if self.dry:
                return '?'
            if key not in self.labels:
                raise KeyError(f'unknown reference {key}')
            n = self.labels[key]
            return {'eq': f'({n})', 'fig': f'图 {n}', 'tab': f'表 {n}'}[kind]
        return REF_RE.sub(repl, text)

    @staticmethod
    def trun(text, rpr='', style=None):
        props = (f'<w:rStyle w:val="{style}"/>' if style else '') + rpr
        rp = f'<w:rPr>{props}</w:rPr>' if props else ''
        return f'<w:r>{rp}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'

    def inline(self, text, rpr=''):
        out = []
        for part in INLINE_RE.split(self.resolve(text)):
            if not part:
                continue
            if len(part) > 1 and part[0] == '$' and part[-1] == '$':
                out.append(latex_to_omml(part[1:-1]))
            elif part.startswith('**') and part.endswith('**') and len(part) > 4:
                out.append(self.inline(part[2:-2], rpr + '<w:b/><w:bCs/>'))  # math inside bold
            elif len(part) > 1 and part[0] == '`' and part[-1] == '`':
                out.append(self.trun(part[1:-1], rpr, style='InlineCode'))
            else:
                out.append(self.trun(part, rpr))
        return ''.join(out)

    def para(self, content, style='Normal', ppr=''):
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{ppr}</w:pPr>{content}</w:p>')

    # ---------------- blocks ----------------
    def number(self, kind, label):
        self.counters[kind] += 1
        n = self.counters[kind]
        if label:
            self.labels[label] = n
        return n

    def equation(self, latex, label):
        n = self.number('eq', label)
        omml = latex_to_omml(latex, display=True)
        widths = (900, TEXT_W - 1800, 900)
        cells = [('', 'EqCell'), (omml, 'EqCell'), (self.trun(f'({n})'), 'EqNum')]
        tcs = ''.join(
            f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:pStyle w:val="{st}"/></w:pPr>{c}</w:p></w:tc>'
            for w, (c, st) in zip(widths, cells))
        none = ''.join(f'<w:{s} w:val="nil"/>' for s in
                       ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'))
        self.body.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:jc w:val="center"/>'
            f'<w:tblBorders>{none}</w:tblBorders><w:tblLayout w:type="fixed"/>'
            '<w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="0" w:type="dxa"/>'
            '<w:bottom w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>'
            '<w:tblLook w:val="0000" w:firstRow="0" w:lastRow="0" w:firstColumn="0" '
            'w:lastColumn="0" w:noHBand="1" w:noVBand="1"/></w:tblPr>'
            + '<w:tblGrid>' + ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid>'
            + f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{tcs}</w:tr></w:tbl>')

    def code(self, lines):
        while lines and not lines[-1].strip():
            lines.pop()
        for k, line in enumerate(lines):
            extra = ''
            if k < len(lines) - 1 and len(lines) <= 30:
                extra += '<w:keepNext/>'
            spacing = ''
            if k == 0:
                spacing = '<w:spacing w:before="100"/>'
            if k == len(lines) - 1:
                spacing = f'<w:spacing w:before="{100 if k == 0 else 0}" w:after="140"/>'
            text = line.replace('\t', '    ')
            run = self.trun(text) if text else ''
            self.para(run, 'Code', extra + spacing)

    def table(self, caption, label, rows, aligns):
        n = self.number('tab', label)
        self.para(self.inline(f'表 {n} {caption}'), 'TableCaption')
        ncols = len(rows[0])
        weights = [max(display_len(r[c]) for r in rows) + 3 for c in range(ncols)]
        weights = [min(max(w, 5), 46) for w in weights]
        total = sum(weights)
        width = TEXT_W if total * 110 > TEXT_W * 0.7 else int(max(total * 130, TEXT_W * 0.55))
        widths = [int(width * w / total) for w in weights]
        widths[-1] = width - sum(widths[:-1])
        trs = []
        for ri, row in enumerate(rows):
            tcs = []
            for ci, cell in enumerate(row):
                borders = ''
                if ri == 0:
                    borders = ('<w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" '
                               'w:color="000000"/></w:tcBorders>')
                jc = f'<w:jc w:val="{aligns[ci]}"/>'
                keep = '<w:keepNext/>' if ri < len(rows) - 1 and len(rows) <= 16 else ''
                rpr = '<w:b/><w:bCs/>' if ri == 0 else ''
                tcs.append(f'<w:tc><w:tcPr><w:tcW w:w="{widths[ci]}" w:type="dxa"/>{borders}'
                           f'<w:vAlign w:val="center"/></w:tcPr><w:p><w:pPr>'
                           f'<w:pStyle w:val="TableText"/>{keep}{jc}</w:pPr>'
                           f'{self.inline(cell, rpr)}</w:p></w:tc>')
            trpr = '<w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>' if ri == 0 else \
                '<w:trPr><w:cantSplit/></w:trPr>'
            trs.append(f'<w:tr>{trpr}{"".join(tcs)}</w:tr>')
        self.body.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="{width}" w:type="dxa"/><w:jc w:val="center"/>'
            '<w:tblBorders><w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:left w:val="nil"/><w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:right w:val="nil"/><w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders>'
            '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="80" w:type="dxa"/>'
            '<w:right w:w="80" w:type="dxa"/></w:tblCellMar>'
            '<w:tblLook w:val="0000" w:firstRow="0" w:lastRow="0" w:firstColumn="0" '
            'w:lastColumn="0" w:noHBand="1" w:noVBand="1"/></w:tblPr>'
            + '<w:tblGrid>' + ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid>'
            + ''.join(trs) + '</w:tbl>')
        self.para('', 'AfterTable')

    def figure(self, caption, label, path, width_cm):
        n = self.number('fig', label)
        full = os.path.join(self.base_dir, path)
        w, h = Image.open(full).size
        cx = int(width_cm * EMU_PER_CM)
        cy = int(cx * h / w)
        rid = f'rIdImg{len(self.media) + 1}'
        name = f'image{len(self.media) + 1}{os.path.splitext(path)[1]}'
        self.media.append((rid, name, full))
        self.pic_id += 1
        pid = self.pic_id
        drawing = (
            f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{pid}" name="图 {n}"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{pid}" name="{escape(name)}"/><pic:cNvPicPr/>'
            f'</pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/>'
            '</a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/>'
            f'<a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/>'
            '</a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline>'
            '</w:drawing></w:r>')
        self.para(drawing, 'Figure')
        self.para(self.inline(f'图 {n} {caption}'), 'Caption')

    def list_items(self, items, numbered):
        if numbered:
            self.lists += 1
            num_id = 1 + self.lists
        else:
            num_id = 1
        for item in items:
            self.para(self.inline(item), 'ListPara',
                      f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{num_id}"/></w:numPr>')

    # ---------------- parsing ----------------
    def build(self, text):
        lines = text.split('\n')
        self.reset()
        i = 0
        para = []

        def flush():
            if para:
                self.para(self.inline(join_lines(para)))
                para.clear()

        in_abstract = False
        while i < len(lines):
            raw = lines[i]
            s = raw.strip()
            if s.startswith('%'):
                i += 1
                continue
            if not s:
                flush()
                i += 1
                continue
            if s.startswith('#') and not s.startswith('# ') and not s.startswith('## ') \
                    and not s.startswith('### '):
                flush()
                key, _, val = s[1:].partition(' ')
                val = val.strip()
                if key in ('title', 'subtitle', 'author', 'date'):
                    self.meta[key] = val
                    style = {'title': 'Title', 'subtitle': 'Subtitle', 'author': 'Author',
                             'date': 'Author'}[key]
                    self.para(self.inline(val), style)
                elif key == 'abstract':
                    in_abstract = True
                    self.para(self.trun('摘　要'), 'AbstractTitle')
                elif key == 'endabstract':
                    in_abstract = False
                elif key == 'keywords':
                    self.para(self.trun('关键词：', '<w:b/><w:bCs/>') + self.inline(val),
                              'Keywords')
                elif key == 'pagebreak':
                    self.body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
                else:
                    raise ValueError(f'unknown directive {s}')
                i += 1
                continue
            m = re.match(r'(#{1,3}) (.*)', s)
            if m:
                flush()
                level = len(m.group(1))
                self.para(self.inline(m.group(2)), f'Heading{level}')
                i += 1
                continue
            if s.startswith('$$'):
                flush()
                content = s[2:]
                if '$$' in content:
                    latex, rest = content.split('$$', 1)
                else:
                    buf = [content]
                    i += 1
                    while '$$' not in lines[i]:
                        buf.append(lines[i])
                        i += 1
                    before, rest = lines[i].split('$$', 1)
                    buf.append(before)
                    latex = '\n'.join(buf)
                lm = LABEL_RE.search(rest)
                self.equation(latex, lm.group(1) if lm else None)
                i += 1
                continue
            if s.startswith('```'):
                flush()
                buf = []
                i += 1
                while not lines[i].strip().startswith('```'):
                    buf.append(lines[i].rstrip())
                    i += 1
                self.code(buf)
                i += 1
                continue
            if s.startswith('Table:'):
                flush()
                cap = s[len('Table:'):].strip()
                lm = LABEL_RE.search(cap)
                label = lm.group(1) if lm else None
                cap = LABEL_RE.sub('', cap).strip()
                i += 1
                rows, aligns = [], None
                while i < len(lines) and lines[i].strip().startswith('|'):
                    cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                    if all(re.fullmatch(r':?-{3,}:?', c) for c in cells):
                        aligns = ['center' if c.startswith(':') and c.endswith(':') else
                                  'right' if c.endswith(':') else
                                  'left' if c.startswith(':') else 'center' for c in cells]
                    else:
                        rows.append(cells)
                    i += 1
                self.table(cap, label, rows, aligns or ['center'] * len(rows[0]))
                continue
            m = re.match(r'!\[(.*?)\]\((.*?)\)(\{.*\})?$', s)
            if m:
                flush()
                opts = m.group(3) or ''
                lm = LABEL_RE.search(opts)
                wm = re.search(r'width=([\d.]+)', opts)
                self.figure(m.group(1), lm.group(1) if lm else None, m.group(2),
                            float(wm.group(1)) if wm else 14.0)
                i += 1
                continue
            if re.match(r'(- |\d+\. )', s):
                flush()
                numbered = not s.startswith('- ')
                items = []
                while i < len(lines) and re.match(r'(- |\d+\. )', lines[i].strip()):
                    item = re.sub(r'^(- |\d+\. )', '', lines[i].strip())
                    i += 1
                    while i < len(lines) and lines[i].startswith('  ') and lines[i].strip() \
                            and not re.match(r'(- |\d+\. )', lines[i].strip()):
                        item = join_lines([item, lines[i]])
                        i += 1
                    items.append(item)
                self.list_items(items, numbered)
                continue
            if s.startswith('>'):
                flush()
                buf = []
                while i < len(lines) and lines[i].strip().startswith('>'):
                    buf.append(lines[i].strip()[1:].strip())
                    i += 1
                paras, cur = [], []
                for b in buf:
                    if b:
                        cur.append(b)
                    elif cur:
                        paras.append(cur)
                        cur = []
                if cur:
                    paras.append(cur)
                for k, p in enumerate(paras):
                    first = '<w:spacing w:before="120" w:after="0"/>' if k == 0 else ''
                    last = '<w:spacing w:before="0" w:after="160"/>' if k == len(paras) - 1 else ''
                    if len(paras) == 1:
                        first, last = '<w:spacing w:before="120" w:after="160"/>', ''
                    keep = '<w:keepNext/>' if k < len(paras) - 1 else ''
                    self.para(self.inline(join_lines(p)), 'Note', keep + (first or last))
                continue
            if re.match(r'\[\d+\] ', s):
                flush()
                self.para(self.inline(s), 'Reference')
                i += 1
                continue
            para.append(raw)
            i += 1
        flush()
        if in_abstract:
            raise ValueError('#abstract not closed')

    # ---------------- package ----------------
    def write(self, out_path):
        sect = (f'<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter"/>'
                f'<w:pgSz w:w="{PAGE_W}" w:h="{PAGE_H}"/>'
                f'<w:pgMar w:top="{MARGIN_TB}" w:right="{MARGIN_LR}" w:bottom="{MARGIN_TB}" '
                f'w:left="{MARGIN_LR}" w:header="851" w:footer="851" w:gutter="0"/>'
                '<w:cols w:space="425"/></w:sectPr>')
        document = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                    f'<w:document {NS}><w:body>{"".join(self.body)}{sect}</w:body></w:document>')
        rels = ['<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
                '<Relationship Id="rIdSettings" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>',
                '<Relationship Id="rIdNumbering" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>',
                '<Relationship Id="rIdFooter" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>']
        for rid, name, _ in self.media:
            rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{name}"/>')
        now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        title = escape(self.meta.get('title', ''))
        with zipfile.ZipFile(out_path, 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr('[Content_Types].xml', CONTENT_TYPES)
            z.writestr('_rels/.rels', ROOT_RELS)
            z.writestr('docProps/core.xml', CORE.format(title=title, now=now))
            z.writestr('docProps/app.xml', APP)
            z.writestr('word/document.xml', document)
            z.writestr('word/_rels/document.xml.rels',
                       '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                       '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                       + ''.join(rels) + '</Relationships>')
            z.writestr('word/styles.xml', STYLES)
            z.writestr('word/settings.xml', SETTINGS)
            z.writestr('word/numbering.xml', numbering_xml(self.lists))
            z.writestr('word/footer1.xml', FOOTER)
            for rid, name, src in self.media:
                z.write(src, f'word/media/{name}')


CONTENT_TYPES = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/><Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/><Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/><Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/><Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/></Types>'''

ROOT_RELS = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/><Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/></Relationships>'''

CORE = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>{title}</dc:title><dc:creator>BetaQi</dc:creator><dc:language>zh-CN</dc:language><dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified></cp:coreProperties>'''

APP = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>Microsoft Office Word</Application></Properties>'''

FOOTER = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr><w:r><w:t xml:space="preserve">— </w:t></w:r><w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r><w:r><w:t xml:space="preserve"> —</w:t></w:r></w:p></w:ftr>'''

SETTINGS = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"><w:zoom w:percent="100"/><w:defaultTabStop w:val="420"/><w:characterSpacingControl w:val="compressPunctuation"/><m:mathPr><m:mathFont m:val="Cambria Math"/><m:brkBin m:val="before"/><m:brkBinSub m:val="--"/><m:smallFrac m:val="0"/><m:dispDef/><m:lMargin m:val="0"/><m:rMargin m:val="0"/><m:defJc m:val="centerGroup"/><m:wrapIndent m:val="1440"/><m:intLim m:val="subSup"/><m:naryLim m:val="undOvr"/></m:mathPr><w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>'''


def numbering_xml(lists):
    nums = '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>'
    for k in range(lists):
        nums += (f'<w:num w:numId="{k + 2}"><w:abstractNumId w:val="1"/><w:lvlOverride w:ilvl="0">'
                 '<w:startOverride w:val="1"/></w:lvlOverride></w:num>')
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="singleLevel"/>'
            '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/>'
            '<w:lvlJc w:val="left"/><w:pPr><w:ind w:left="840" w:hanging="360"/></w:pPr>'
            '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr></w:lvl>'
            '</w:abstractNum>'
            '<w:abstractNum w:abstractNumId="1"><w:multiLevelType w:val="singleLevel"/>'
            '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="(%1)"/>'
            '<w:lvlJc w:val="left"/><w:pPr><w:ind w:left="840" w:hanging="420"/></w:pPr></w:lvl>'
            '</w:abstractNum>' + nums + '</w:numbering>')


def pstyle(sid, name, ppr='', rpr='', based='Normal', nxt='Normal', extra=''):
    return (f'<w:style w:type="paragraph" w:customStyle="1" w:styleId="{sid}"><w:name w:val="{name}"/>'
            f'<w:basedOn w:val="{based}"/><w:next w:val="{nxt}"/>{extra}<w:qFormat/>'
            f'<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>')


def heading(level, size, before, after):
    return (f'<w:style w:type="paragraph" w:styleId="Heading{level}"><w:name w:val="heading {level}"/>'
            f'<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="9"/><w:qFormat/>'
            f'<w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="{before}" w:after="{after}" '
            f'w:line="300" w:lineRule="auto"/>{NO_INDENT}<w:jc w:val="left"/>'
            f'<w:outlineLvl w:val="{level - 1}"/></w:pPr>'
            f'<w:rPr>{YAHEI}<w:b/><w:bCs/><w:color w:val="1F2A44"/><w:sz w:val="{size}"/>'
            f'<w:szCs w:val="{size}"/></w:rPr></w:style>')


STYLES = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
          '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
          '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Times New Roman" '
          'w:hAnsi="Times New Roman" w:eastAsia="SimSun" w:cs="Times New Roman"/>'
          '<w:sz w:val="24"/><w:szCs w:val="24"/><w:lang w:val="en-US" w:eastAsia="zh-CN" '
          'w:bidi="ar-SA"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr>'
          '<w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr></w:pPrDefault>'
          '</w:docDefaults>'
          '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/>'
          '<w:qFormat/><w:pPr><w:spacing w:before="0" w:after="60" w:line="336" w:lineRule="auto"/>'
          '<w:ind w:firstLineChars="200" w:firstLine="480"/><w:jc w:val="both"/></w:pPr></w:style>'
          '<w:style w:type="character" w:default="1" w:styleId="DefaultParagraphFont">'
          '<w:name w:val="Default Paragraph Font"/><w:uiPriority w:val="1"/><w:semiHidden/>'
          '<w:unhideWhenUsed/></w:style>'
          '<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/>'
          '<w:uiPriority w:val="99"/><w:semiHidden/><w:unhideWhenUsed/><w:tblPr>'
          '<w:tblInd w:w="0" w:type="dxa"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/>'
          '<w:left w:w="108" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/>'
          '<w:right w:w="108" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>'
          '<w:style w:type="numbering" w:default="1" w:styleId="NoList"><w:name w:val="No List"/>'
          '<w:uiPriority w:val="99"/><w:semiHidden/><w:unhideWhenUsed/></w:style>'
          + heading(1, 30, 400, 200) + heading(2, 27, 300, 140) + heading(3, 24, 220, 80)
          + pstyle('Title', 'Title', '<w:spacing w:before="240" w:after="120" w:line="360" '
                   f'w:lineRule="auto"/>{NO_INDENT}<w:jc w:val="center"/>',
                   f'{YAHEI}<w:b/><w:bCs/><w:color w:val="1F2A44"/><w:sz w:val="40"/><w:szCs w:val="40"/>')
          + pstyle('Subtitle', 'Subtitle', f'<w:spacing w:before="0" w:after="200"/>{NO_INDENT}'
                   '<w:jc w:val="center"/>', '<w:color w:val="444444"/><w:sz w:val="28"/><w:szCs w:val="28"/>')
          + pstyle('Author', 'Author', f'<w:spacing w:before="0" w:after="60"/>{NO_INDENT}'
                   '<w:jc w:val="center"/>', '<w:color w:val="555555"/><w:sz w:val="22"/><w:szCs w:val="22"/>')
          + pstyle('AbstractTitle', 'Abstract Title', '<w:keepNext/><w:spacing w:before="360" '
                   f'w:after="120"/>{NO_INDENT}<w:jc w:val="center"/>',
                   f'{YAHEI}<w:b/><w:bCs/><w:sz w:val="24"/><w:szCs w:val="24"/>')
          + pstyle('Keywords', 'Keywords', '<w:spacing w:before="120" w:after="360"/>'
                   '<w:ind w:left="420" w:right="420" w:firstLine="0" w:firstLineChars="0"/>',
                   '<w:sz w:val="21"/><w:szCs w:val="21"/>')
          + pstyle('Caption', 'caption', f'<w:spacing w:before="60" w:after="240" w:line="276" '
                   f'w:lineRule="auto"/>{NO_INDENT}<w:jc w:val="center"/>',
                   '<w:sz w:val="21"/><w:szCs w:val="21"/>')
          + pstyle('TableCaption', 'Table Caption', '<w:keepNext/><w:spacing w:before="200" '
                   f'w:after="80" w:line="276" w:lineRule="auto"/>{NO_INDENT}<w:jc w:val="center"/>',
                   '<w:sz w:val="21"/><w:szCs w:val="21"/>')
          + pstyle('Figure', 'Figure', '<w:keepNext/><w:spacing w:before="160" w:after="0" '
                   f'w:line="240" w:lineRule="auto"/>{NO_INDENT}<w:jc w:val="center"/>')
          + pstyle('Code', 'Code Block', '<w:keepLines/><w:pBdr><w:left w:val="single" w:sz="18" '
                   'w:space="6" w:color="B8C4D6"/></w:pBdr><w:shd w:val="clear" w:color="auto" '
                   'w:fill="F3F5F8"/><w:spacing w:before="0" w:after="0" w:line="270" '
                   'w:lineRule="exact"/><w:ind w:left="300" w:right="120" w:firstLine="0" '
                   'w:firstLineChars="0"/><w:jc w:val="left"/>',
                   f'{CODEF}<w:sz w:val="18"/><w:szCs w:val="18"/>')
          + pstyle('Note', 'Note Box', '<w:pBdr><w:left w:val="single" w:sz="24" w:space="8" '
                   'w:color="E0A030"/></w:pBdr><w:shd w:val="clear" w:color="auto" w:fill="FFF6E5"/>'
                   '<w:spacing w:before="0" w:after="0" w:line="312" w:lineRule="auto"/>'
                   '<w:ind w:left="320" w:right="200" w:firstLine="0" w:firstLineChars="0"/>',
                   '<w:sz w:val="22"/><w:szCs w:val="22"/>')
          + pstyle('TableText', 'Table Text', '<w:spacing w:before="30" w:after="30" w:line="252" '
                   f'w:lineRule="auto"/>{NO_INDENT}<w:jc w:val="center"/>',
                   '<w:sz w:val="21"/><w:szCs w:val="21"/>')
          + pstyle('AfterTable', 'After Table', '<w:spacing w:before="0" w:after="120" w:line="200" '
                   f'w:lineRule="auto"/>{NO_INDENT}', '<w:sz w:val="12"/><w:szCs w:val="12"/>')
          + pstyle('EqCell', 'Equation Cell', '<w:spacing w:before="80" w:after="80" w:line="240" '
                   f'w:lineRule="auto"/>{NO_INDENT}<w:jc w:val="center"/>')
          + pstyle('EqNum', 'Equation Number', '<w:spacing w:before="80" w:after="80" w:line="240" '
                   f'w:lineRule="auto"/>{NO_INDENT}<w:jc w:val="right"/>')
          + pstyle('ListPara', 'List Paragraph', '<w:spacing w:before="0" w:after="40"/>'
                   '<w:ind w:left="840" w:hanging="360" w:firstLineChars="0"/>')
          + pstyle('Reference', 'Reference', '<w:spacing w:before="0" w:after="60" w:line="288" '
                   'w:lineRule="auto"/><w:ind w:left="480" w:hanging="480" w:firstLineChars="0"/>'
                   '<w:jc w:val="left"/>', '<w:sz w:val="21"/><w:szCs w:val="21"/>')
          + pstyle('Footer', 'footer', f'{NO_INDENT}<w:jc w:val="center"/>',
                   '<w:sz w:val="18"/><w:szCs w:val="18"/>')
          + '<w:style w:type="character" w:customStyle="1" w:styleId="InlineCode">'
          '<w:name w:val="Inline Code"/><w:basedOn w:val="DefaultParagraphFont"/><w:rPr>'
          f'{CODEF}<w:color w:val="9C2A1C"/><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr></w:style>'
          + '</w:styles>')


def main():
    src, out = sys.argv[1], sys.argv[2]
    with open(src, encoding='utf-8') as f:
        text = f.read()
    doc = Doc(os.path.dirname(os.path.abspath(src)))
    doc.dry = True
    doc.build(text)              # first pass: collect label numbers
    doc.dry = False
    doc.build(text)
    doc.write(out)
    print(f'wrote {out}: {doc.counters["eq"]} equations, {doc.counters["fig"]} figures, '
          f'{doc.counters["tab"]} tables')


if __name__ == '__main__':
    main()
