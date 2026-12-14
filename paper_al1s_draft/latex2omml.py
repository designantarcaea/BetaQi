"""Convert the LaTeX math subset used in the paper to Office Math (OMML) XML.

latex_to_omml(src, display=False) -> '<m:oMath>...</m:oMath>' or an
'<m:oMathPara>' for display equations. Raises LatexError on anything unknown,
so typos are caught when the document is built.
"""
from xml.sax.saxutils import escape

GREEK = {
    'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ', 'epsilon': 'ϵ', 'varepsilon': 'ε',
    'zeta': 'ζ', 'eta': 'η', 'theta': 'θ', 'vartheta': 'ϑ', 'iota': 'ι', 'kappa': 'κ',
    'lambda': 'λ', 'mu': 'μ', 'nu': 'ν', 'xi': 'ξ', 'pi': 'π', 'rho': 'ρ', 'sigma': 'σ',
    'tau': 'τ', 'upsilon': 'υ', 'phi': 'ϕ', 'varphi': 'φ', 'chi': 'χ', 'psi': 'ψ', 'omega': 'ω',
    'Gamma': 'Γ', 'Delta': 'Δ', 'Theta': 'Θ', 'Lambda': 'Λ', 'Xi': 'Ξ', 'Pi': 'Π',
    'Sigma': 'Σ', 'Phi': 'Φ', 'Psi': 'Ψ', 'Omega': 'Ω',
}
SYMBOLS = {
    'le': '≤', 'leq': '≤', 'ge': '≥', 'geq': '≥', 'ne': '≠', 'neq': '≠', 'in': '∈',
    'notin': '∉', 'cdot': '⋅', 'times': '×', 'oplus': '⊕', 'infty': '∞', 'to': '→',
    'rightarrow': '→', 'leftarrow': '←', 'gets': '←', 'Rightarrow': '⇒', 'Leftarrow': '⇐',
    'Leftrightarrow': '⇔', 'iff': '⇔', 'approx': '≈', 'sim': '∼', 'equiv': '≡', 'pm': '±',
    'mp': '∓', 'ldots': '…', 'dots': '…', 'cdots': '⋯', 'vdots': '⋮', 'forall': '∀',
    'exists': '∃', 'emptyset': '∅', 'varnothing': '∅', 'subseteq': '⊆', 'subset': '⊂',
    'cup': '∪', 'cap': '∩', 'wedge': '∧', 'land': '∧', 'vee': '∨', 'lor': '∨', 'neg': '¬',
    'lfloor': '⌊', 'rfloor': '⌋', 'lceil': '⌈', 'rceil': '⌉', 'langle': '⟨', 'rangle': '⟩',
    'mid': '|', '|': '‖', 'gg': '≫', 'll': '≪', 'propto': '∝', 'partial': '∂', 'nabla': '∇',
    'prime': '′', 'circ': '∘', 'ast': '∗', 'star': '⋆', 'mapsto': '↦', 'top': '⊤',
    'bot': '⊥', 'perp': '⊥', 'setminus': '∖', 'div': '÷', 'lt': '<', 'gt': '>',
    'uparrow': '↑', 'downarrow': '↓', 'triangleq': '≜', 'coloneqq': '≔', 'checkmark': '✓',
    'odot': '⊙', 'ell': 'ℓ', 'leftrightarrow': '↔', 'mapsfrom': '↤', 'square': '□',
}
SPACES = {',': ' ', ';': ' ', ':': ' ', '!': '', ' ': ' ',
          'quad': ' ', 'qquad': '  ', 'enspace': ' '}
ESCAPED = {'{': '{', '}': '}', '%': '%', '#': '#', '&': '&', '_': '_', '$': '$'}
FUNCS = {'log', 'ln', 'exp', 'sin', 'cos', 'tan', 'tanh', 'det', 'dim', 'gcd', 'sgn', 'Pr'}
LIMIT_OPS = {'max': 'max', 'min': 'min', 'lim': 'lim', 'sup': 'sup', 'inf': 'inf',
             'argmax': 'arg max', 'argmin': 'arg min'}
NARY = {'sum': '∑', 'prod': '∏', 'bigoplus': '⨁', 'int': '∫', 'bigcup': '⋃', 'bigcap': '⋂'}
ACCENTS = {'hat': '̂', 'widehat': '̂', 'tilde': '̃', 'vec': '⃗',
           'dot': '̇', 'ddot': '̈', 'check': '̌'}
DOUBLE_STRUCK = {'R': 'ℝ', 'N': 'ℕ', 'Z': 'ℤ', 'Q': 'ℚ', 'C': 'ℂ', 'F': '𝔽', 'E': 'E', 'P': 'ℙ'}   # expectation: upright E (𝔼 is missing from many fonts)
DELIMS = {'(': '(', ')': ')', '[': '[', ']': ']', '|': '|', '.': '', '/': '/',
          '\\{': '{', '\\}': '}', '\\lfloor': '⌊', '\\rfloor': '⌋', '\\lceil': '⌈',
          '\\rceil': '⌉', '\\langle': '⟨', '\\rangle': '⟩', '\\|': '‖', '\\vert': '|',
          '\\Vert': '‖'}
SIZE_CMDS = {'big', 'Big', 'bigg', 'Bigg', 'bigl', 'bigr', 'Bigl', 'Bigr', 'biggl', 'biggr',
             'Biggl', 'Biggr', 'bigm', 'Bigm'}
IGNORED = {'displaystyle', 'textstyle', 'limits', 'nolimits', 'left.', 'nonumber'}

MATH_FONT = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
TEXT_FONT = ('<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
             'w:eastAsia="SimSun" w:cs="Times New Roman"/></w:rPr>')
CODE_FONT = ('<w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" '
             'w:eastAsia="Microsoft YaHei"/></w:rPr>')


class LatexError(ValueError):
    pass


def run(text, style=None, normal=False, font=None):
    if text == '':
        return ''
    t = escape(text)
    if normal:
        return (f'<m:r><m:rPr><m:nor/></m:rPr>{font or TEXT_FONT}'
                f'<m:t xml:space="preserve">{t}</m:t></m:r>')
    rpr = f'<m:rPr><m:sty m:val="{style}"/></m:rPr>' if style else ''
    return f'<m:r>{rpr}{MATH_FONT}<m:t xml:space="preserve">{t}</m:t></m:r>'


FLOOR_CEIL = set('⌈⌉⌊⌋⊕∅')  # also ⊕ and ∅, which LibreOffice slants too


def bracket(ch):
    """Floor/ceiling brackets as plain text in the math font: LibreOffice draws
    them slanted (like '/') when they are ordinary math symbols."""
    return run(ch, normal=True, font=MATH_FONT)


def delim(beg, end, inner):
    if beg in FLOOR_CEIL or end in FLOOR_CEIL:
        return bracket(beg) + inner + bracket(end)
    return (f'<m:d><m:dPr><m:begChr m:val="{escape(beg)}"/><m:endChr m:val="{escape(end)}"/>'
            f'</m:dPr><m:e>{inner}</m:e></m:d>')


class Parser:
    def __init__(self, src, display):
        self.s = src
        self.i = 0
        self.display = display

    # ---------- low level ----------
    def error(self, msg):
        raise LatexError(f'{msg} at {self.i} in: {self.s!r}')

    def skip_ws(self):
        while self.i < len(self.s) and self.s[self.i] in ' \t\r\n':
            self.i += 1

    def at_end(self):
        self.skip_ws()
        return self.i >= len(self.s)

    def peek_cmd(self):
        """Name of the command at the current position (without consuming it)."""
        if self.i < len(self.s) and self.s[self.i] == '\\':
            j = self.i + 1
            if j < len(self.s) and self.s[j].isalpha():
                k = j
                while k < len(self.s) and self.s[k].isalpha():
                    k += 1
                return self.s[j:k]
            return self.s[j:j + 1]
        return None

    def read_cmd(self):
        name = self.peek_cmd()
        self.i += 1 + len(name)
        return name

    def expect(self, ch):
        self.skip_ws()
        if not self.s.startswith(ch, self.i):
            self.error(f'expected {ch!r}')
        self.i += len(ch)

    def raw_group(self):
        """Raw text inside {...} (for \\text and friends), or a single token."""
        self.skip_ws()
        if self.i < len(self.s) and self.s[self.i] != '{':
            name = self.peek_cmd()
            if name is not None:                     # e.g. \boldsymbol\phi
                self.i += 1 + len(name)
                return GREEK.get(name, SYMBOLS.get(name, '\\' + name))
            self.i += 1
            return self.s[self.i - 1]                # e.g. \mathsf T
        self.expect('{')
        depth, start = 1, self.i
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == '\\':
                self.i += 2
                continue
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    raw = self.s[start:self.i]
                    self.i += 1
                    for a, b in (('\\ ', ' '), ('\\%', '%'), ('\\_', '_'), ('\\&', '&'),
                                 ('\\#', '#'), ('\\{', '{'), ('\\}', '}'), ('~', ' '),
                                 ('\\,', ' '), ('\\quad', ' ')):
                        raw = raw.replace(a, b)
                    return raw
            self.i += 1
        self.error('unclosed {')

    # ---------- grammar ----------
    def parse(self):
        out = self.seq(set())
        if not self.at_end():
            self.error('unexpected text')
        return ''.join(out)

    def at_stop(self, stops):
        self.skip_ws()
        if self.i >= len(self.s):
            return True
        c = self.s[self.i]
        if c == '}' and '}' in stops:
            return True
        if c == '&' and '&' in stops:
            return True
        if c == ']' and ']' in stops:
            return True
        name = self.peek_cmd()
        if name == '\\' and 'row' in stops:
            return True
        if name == 'right' and 'right' in stops:
            return True
        if name == 'end' and 'end' in stops:
            return True
        return False

    def seq(self, stops):
        out = []
        while not self.at_stop(stops):
            atom = self.atom()
            out.append(self.scripts(atom))
        return out

    def group(self):
        """{...} or a single atom, as XML."""
        self.skip_ws()
        if self.i < len(self.s) and self.s[self.i] == '{':
            self.i += 1
            inner = ''.join(self.seq({'}'}))
            self.expect('}')
            return inner
        kind, data = self.atom()
        if kind != 'base':
            self.error('operator used as an argument')
        return data

    def script_arg(self):
        self.skip_ws()
        if self.i >= len(self.s):
            self.error('missing script')
        return self.group()

    def read_delim(self):
        self.skip_ws()
        name = self.peek_cmd()
        if name is not None:
            key = '\\' + name
            self.i += 1 + len(name)
        else:
            key = self.s[self.i]
            self.i += 1
        if key not in DELIMS:
            self.error(f'unknown delimiter {key}')
        return DELIMS[key]

    def atom(self):
        self.skip_ws()
        c = self.s[self.i]
        if c == '{':
            return 'base', self.group()
        if c == '\\':
            return self.command(self.read_cmd())
        if c in '^_':
            return 'base', ''                      # script on an empty base
        self.i += 1
        if c.isdigit():
            j = self.i
            while j < len(self.s) and (self.s[j].isdigit() or
                                       (self.s[j] == '.' and j + 1 < len(self.s)
                                        and self.s[j + 1].isdigit())):
                j += 1
            text = c + self.s[self.i:j]
            self.i = j
            return 'base', run(text)
        if c.isascii() and c.isalpha():
            return 'base', run(c)
        if c == '-':
            return 'base', run('−')
        if c == "'":
            return 'base', run('′')
        if c == '*':
            return 'base', run('∗')
        if c == '~':
            return 'base', run(' ')
        if c in '}&':
            self.error(f'unexpected {c}')
        if not c.isascii() and c not in '′−×⋅…':
            return 'base', run(c, normal=True)     # e.g. Chinese characters
        return 'base', run(c)

    def command(self, name):
        if name in GREEK:
            return 'base', run(GREEK[name], 'p' if name[0].isupper() else None)
        if name in SYMBOLS:
            # Upright style keeps brackets such as ⌈ ⌉ ⌊ ⌋ from being slanted like variables.
            if SYMBOLS[name] in FLOOR_CEIL:
                return 'base', bracket(SYMBOLS[name])
            return 'base', run(SYMBOLS[name], style='p')
        if name in SPACES:
            # Normal-text spaces survive conversion in renderers that drop math whitespace.
            return 'base', run(SPACES[name], normal=True)
        if name in ESCAPED:
            return 'base', run(ESCAPED[name])
        if name in IGNORED:
            return 'base', ''
        if name in FUNCS:
            return 'func', name
        if name in LIMIT_OPS:
            return 'limop', LIMIT_OPS[name]
        if name == 'operatorname':
            star = self.s.startswith('*', self.i)
            if star:
                self.i += 1
            text = self.raw_group()
            return ('limop' if star else 'func'), text
        if name in NARY:
            return 'nary', NARY[name]
        if name in ('frac', 'dfrac', 'tfrac'):
            a = self.group()
            b = self.group()
            return 'base', f'<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>'
        if name == 'binom':
            a = self.group()
            b = self.group()
            frac = (f'<m:f><m:fPr><m:type m:val="noBar"/></m:fPr>'
                    f'<m:num>{a}</m:num><m:den>{b}</m:den></m:f>')
            return 'base', delim('(', ')', frac)
        if name == 'sqrt':
            self.skip_ws()
            if self.s.startswith('[', self.i):
                self.i += 1
                deg = ''.join(self.seq({']'}))
                self.expect(']')
                body = self.group()
                return 'base', f'<m:rad><m:deg>{deg}</m:deg><m:e>{body}</m:e></m:rad>'
            body = self.group()
            return 'base', (f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/>'
                            f'<m:e>{body}</m:e></m:rad>')
        if name in ('text', 'textrm', 'mbox', 'textup', 'textnormal'):
            return 'base', run(self.raw_group(), normal=True)
        if name == 'textbf':
            font = TEXT_FONT.replace('<w:rPr>', '<w:rPr><w:b/>')
            return 'base', run(self.raw_group(), normal=True, font=font)
        if name == 'texttt':
            return 'base', run(self.raw_group(), normal=True, font=CODE_FONT)
        if name in ('mathrm', 'mathsf'):
            return 'base', run(self.raw_group(), normal=True)
        if name in ('mathbf', 'boldsymbol'):
            inner = self.raw_group().strip()
            if inner.startswith('\\'):
                inner = GREEK.get(inner[1:], SYMBOLS.get(inner[1:], inner))
            font = TEXT_FONT.replace('<w:rPr>', '<w:rPr><w:b/>')
            return 'base', run(inner, normal=True, font=font)
        if name == 'mathit':
            return 'base', run(self.raw_group(), 'i')
        if name == 'mathbb':
            text = ''.join(DOUBLE_STRUCK.get(ch, ch) for ch in self.raw_group())
            return 'base', run(text, 'p')
        if name in ACCENTS:
            body = self.group()
            return 'base', (f'<m:acc><m:accPr><m:chr m:val="{ACCENTS[name]}"/></m:accPr>'
                            f'<m:e>{body}</m:e></m:acc>')
        if name in ('bar', 'overline'):
            body = self.group()
            return 'base', f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{body}</m:e></m:bar>'
        if name == 'underline':
            body = self.group()
            return 'base', f'<m:bar><m:barPr><m:pos m:val="bot"/></m:barPr><m:e>{body}</m:e></m:bar>'
        if name == 'boxed':
            body = self.group()
            return 'base', f'<m:borderBox><m:e>{body}</m:e></m:borderBox>'
        if name == 'left':
            beg = self.read_delim()
            inner = ''.join(self.seq({'right'}))
            if self.read_cmd() != 'right':
                self.error('missing \\right')
            end = self.read_delim()
            return 'base', delim(beg, end, inner)
        if name in SIZE_CMDS:
            return 'base', run(self.read_delim())
        if name == 'begin':
            return 'base', self.environment(self.raw_group())
        if name == 'pmod':
            body = self.group()
            return 'base', run(' (') + run('mod ', normal=True) + body + run(')')
        if name == 'bmod':
            return 'base', run(' ') + run('mod', normal=True) + run(' ')
        if name == 'xrightarrow':              # arrow with a label above it
            body = self.group()
            return 'base', f'<m:limUpp><m:e>{run("⟶")}</m:e><m:lim>{body}</m:lim></m:limUpp>'
        if name == 'underbrace':
            body = self.group()
            return 'base', (f'<m:groupChr><m:groupChrPr><m:chr m:val="⏟"/><m:pos m:val="bot"/>'
                            f'<m:vertJc m:val="top"/></m:groupChrPr><m:e>{body}</m:e></m:groupChr>')
        self.error(f'unknown command \\{name}')

    def scripts(self, atom):
        kind, data = atom
        sub = sup = None
        while True:
            self.skip_ws()
            if self.i < len(self.s) and self.s[self.i] == '_' and sub is None:
                self.i += 1
                sub = self.script_arg()
            elif self.i < len(self.s) and self.s[self.i] == '^' and sup is None:
                self.i += 1
                sup = self.script_arg()
            else:
                break
        if kind == 'nary':
            body = ''
            if not self.at_stop({'}', '&', 'row', 'right', 'end'}):
                body = self.scripts(self.atom())
            loc = 'undOvr' if self.display and data != '∫' else 'subSup'
            pr = f'<m:chr m:val="{data}"/><m:limLoc m:val="{loc}"/>'
            if sub is None:
                pr += '<m:subHide m:val="1"/>'
            if sup is None:
                pr += '<m:supHide m:val="1"/>'
            return (f'<m:nary><m:naryPr>{pr}</m:naryPr><m:sub>{sub or ""}</m:sub>'
                    f'<m:sup>{sup or ""}</m:sup><m:e>{body}</m:e></m:nary>')
        if kind == 'func':
            name = run(data, normal=True)
            if sub is not None and sup is not None:
                name = (f'<m:sSubSup><m:e>{name}</m:e><m:sub>{sub}</m:sub>'
                        f'<m:sup>{sup}</m:sup></m:sSubSup>')
            elif sub is not None:
                name = f'<m:sSub><m:e>{name}</m:e><m:sub>{sub}</m:sub></m:sSub>'
            elif sup is not None:
                name = f'<m:sSup><m:e>{name}</m:e><m:sup>{sup}</m:sup></m:sSup>'
            return name + run(' ')
        if kind == 'limop':
            name = run(data, normal=True)
            if sub is None and sup is None:
                return name + run(' ')
            if not self.display:
                if sub is not None:
                    name = f'<m:sSub><m:e>{name}</m:e><m:sub>{sub}</m:sub></m:sSub>'
                return name + run(' ')
            if sub is not None:
                name = f'<m:limLow><m:e>{name}</m:e><m:lim>{sub}</m:lim></m:limLow>'
            if sup is not None:
                name = f'<m:limUpp><m:e>{name}</m:e><m:lim>{sup}</m:lim></m:limUpp>'
            return name + run(' ')
        if sub is not None and sup is not None:
            return (f'<m:sSubSup><m:e>{data}</m:e><m:sub>{sub}</m:sub>'
                    f'<m:sup>{sup}</m:sup></m:sSubSup>')
        if sub is not None:
            return f'<m:sSub><m:e>{data}</m:e><m:sub>{sub}</m:sub></m:sSub>'
        if sup is not None:
            return f'<m:sSup><m:e>{data}</m:e><m:sup>{sup}</m:sup></m:sSup>'
        return data

    def rows(self, env):
        """Rows of an environment: list of rows, each a list of cell XML strings."""
        rows, cells = [], []
        while True:
            cells.append(''.join(self.seq({'&', 'row', 'end'})))
            self.skip_ws()
            if self.s.startswith('&', self.i):
                self.i += 1
                continue
            name = self.peek_cmd()
            if name == '\\':
                self.i += 2
                rows.append(cells)
                cells = []
                continue
            if name == 'end':
                self.read_cmd()
                if self.raw_group() != env:
                    self.error(f'\\end does not match {env}')
                if any(cells):
                    rows.append(cells)
                return rows
            self.error(f'unterminated environment {env}')

    def environment(self, env):
        rows = self.rows(env)
        if env == 'cases':
            # A matrix with left-aligned columns and a gap, so the conditions line up.
            ncols = max(len(r) for r in rows)
            mpr = ('<m:mPr><m:baseJc m:val="center"/><m:cSp m:val="400"/><m:mcs><m:mc><m:mcPr>'
                   f'<m:count m:val="{ncols}"/><m:mcJc m:val="left"/></m:mcPr></m:mc></m:mcs></m:mPr>')
            body = ''.join('<m:mr>' + ''.join(f'<m:e>{c}</m:e>' for c in
                                               r + [''] * (ncols - len(r))) + '</m:mr>'
                           for r in rows)
            return delim('{', '', f'<m:m>{mpr}{body}</m:m>')
        if env in ('pmatrix', 'bmatrix', 'vmatrix', 'Bmatrix', 'matrix'):
            ncols = max(len(r) for r in rows)
            mpr = (f'<m:mPr><m:mcs><m:mc><m:mcPr><m:count m:val="{ncols}"/>'
                   f'<m:mcJc m:val="center"/></m:mcPr></m:mc></m:mcs></m:mPr>')
            body = ''.join('<m:mr>' + ''.join(f'<m:e>{c}</m:e>' for c in
                                               r + [''] * (ncols - len(r))) + '</m:mr>'
                           for r in rows)
            m = f'<m:m>{mpr}{body}</m:m>'
            brackets = {'pmatrix': ('(', ')'), 'bmatrix': ('[', ']'), 'vmatrix': ('|', '|'),
                        'Bmatrix': ('{', '}')}
            if env in brackets:
                return delim(*brackets[env], m)
            return m
        if env in ('aligned', 'gathered', 'split', 'align*'):
            body = ''.join(f'<m:e>{"".join(r)}</m:e>' for r in rows)
            return f'<m:eqArr>{body}</m:eqArr>'
        self.error(f'unknown environment {env}')


def latex_to_omml(src, display=False):
    body = Parser(src.strip(), display).parse()
    omath = f'<m:oMath>{body}</m:oMath>'
    if display:
        return (f'<m:oMathPara><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr>'
                f'{omath}</m:oMathPara>')
    return omath
