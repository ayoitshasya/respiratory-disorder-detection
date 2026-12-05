"""Document builder for the final B.Tech project report (Somaiya Vidyavihar University format).

Formatting follows '67K_B .Tech Semester VIII Project Report Front Pages' : Letter page, Times New Roman, red page
border, footer with rule 'Department ... Batch   Page N', roman page numbers in the front matter, arabic from chapter 1.
"""
import io, os, re
from fr_crop import crop_title
from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Emu, Inches, Pt, RGBColor, Twips

FONT = 'Times New Roman'
TEXT_W_IN = 6.55          # usable text width (Letter, 2.54 cm + 2.0 cm margins)
BORDER = 'C00000'
HEAD_FILL = 'F2DCDB'
KV_FILL = 'F7F2F2'
NOTE_FILL = 'FFF8E5'
CODE_FILL = 'F2F2F2'

J, C, L, R = WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT


def _set_font(run_or_style, name=FONT, size=None, bold=None, italic=None, color=None):
    f = run_or_style.font
    f.name = name
    el = run_or_style._element if hasattr(run_or_style, '_element') else run_or_style.element
    rpr = el.get_or_add_rPr()
    rf = rpr.find(qn('w:rFonts'))
    if rf is None:
        rf = OxmlElement('w:rFonts')
        rpr.insert(0, rf)
    for a in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'):
        rf.set(qn(a), name)
    for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:cstheme', 'w:eastAsiaTheme'):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    if size:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color is not None:
        f.color.rgb = RGBColor.from_string(color)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    for e in tcPr.findall(qn('w:shd')):
        tcPr.remove(e)
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill)
    tcPr.append(shd)


def cell_margins(table, top=30, bottom=30, left=60, right=60):
    tblPr = table._tbl.tblPr
    m = OxmlElement('w:tblCellMar')
    for k, v in (('top', top), ('left', left), ('bottom', bottom), ('right', right)):
        e = OxmlElement(f'w:{k}')
        e.set(qn('w:w'), str(v))
        e.set(qn('w:type'), 'dxa')
        m.append(e)
    tblPr.append(m)


def table_borders(table, color='7F7F7F', sz=4):
    tblPr = table._tbl.tblPr
    b = OxmlElement('w:tblBorders')
    for k in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        e = OxmlElement(f'w:{k}')
        e.set(qn('w:val'), 'single')
        e.set(qn('w:sz'), str(sz))
        e.set(qn('w:space'), '0')
        e.set(qn('w:color'), color)
        b.append(e)
    tblPr.append(b)


def fixed_layout(table):
    tblPr = table._tbl.tblPr
    lay = OxmlElement('w:tblLayout')
    lay.set(qn('w:type'), 'fixed')
    tblPr.append(lay)


def repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    e = OxmlElement('w:tblHeader')
    e.set(qn('w:val'), 'true')
    trPr.append(e)


def cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    e = OxmlElement('w:cantSplit')
    e.set(qn('w:val'), 'true')
    trPr.append(e)


def add_field(par, instr, placeholder='', bold=False, size=None):
    def mk(t, **kw):
        r = par.add_run()
        _set_font(r, size=size, bold=bold)
        return r
    r = mk(0)
    fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), 'begin'); r._r.append(fc)
    r = mk(0)
    it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = f' {instr} '; r._r.append(it)
    r = mk(0)
    fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), 'separate'); r._r.append(fc)
    r = mk(0); r.text = placeholder
    r = mk(0)
    fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), 'end'); r._r.append(fc)


GLOBAL_SUBS = [
    ('Before drawing the final diagrams I measured the model that the diagrams assume', 'Before the final diagrams were drawn, the model that they assume was measured'),
    ('I propose SQLite 3', 'SQLite 3 is proposed'),
    ('I picked the one where', 'The function chosen is the one where'),
    ('the two pooling readings I tried', 'the two pooling readings that were tried'),
    ('my own test script', 'the test script itself'),
    ('my test script', 'the test script'),
    ('(not available to me)', '(not available)'),
    ('my reading of the datasheet', 'a reading of the datasheet'),
    ('my table copies', 'the table copies'),
    ('Hardware part of this task.', 'Hardware part.'),
    ('This task makes it a real layout', 'The layout step makes it real'),
    ('This task adds the screens', 'This step adds the screens'),
    ('real code run in this task', 'real code run'),
    ('Uncertainty before this task', 'Uncertainty before validation'),
    ('(most important result of this task)', '(most important result of the validation)'),
    ('This PDF reproduces the raw rows', 'Appendix F reproduces the raw rows'),
    ('Section 6 lists every failed check', 'Appendix F lists every failed check'),
    ('Section 3 gives the reason for each of the 23 Task 10 measures', 'the coverage table gives the reason for each of the 23 measures of the protocol'),
    ('Completed and verified (section 2)', 'Completed and verified (Chapter 4)'),
    ('everything listed in section 5', 'everything listed in the future-scope tables of this chapter'),
    ('Measured evidence (section 2)', 'Measured evidence (Chapter 4)'),
    ('Done (section 7)', 'Done'),
    ('Concluded Normal and Crackle inseparable. Section 5.3 offers a mechanistic alternative explanation.', 'Concluded Normal and Crackle inseparable; the analysis-window finding offers a mechanistic alternative explanation.'),
]

XREF_PAREN = re.compile(r'\s?\((?:see |in |as in )?(?:[Ss]ections?|§)\s?\d[\d.]*(?:\s?(?:and|[–,-])\s?\d[\d.]*)*\)')
XREF_BARE = re.compile(r'(?:,\s|;\s|\s)?(?:see |in |as in )?§\s?\d[\d.]*(?:[–-]\d[\d.]*)?')


def strip_xrefs(text):
    def keep(m):
        before = text[max(0, m.start() - 30):m.start()].lower()
        return 'brief' in before or 'task' in before
    def sub(rx, t):
        out, last = [], 0
        for m in rx.finditer(t):
            before = t[max(0, m.start() - 30):m.start()].lower()
            if 'brief' in before or 'task' in before:
                continue
            out.append(t[last:m.start()])
            last = m.end()
        out.append(t[last:])
        return ''.join(out)
    return sub(XREF_BARE, sub(XREF_PAREN, text))


INLINE = re.compile(r'(\*\*.+?\*\*|\*[^*\s][^*]*?\*|\[\[.+?\]\]|\^\{.+?\}|_\{.+?\})')


class Report:
    def __init__(self, xmap=None, dept='Electronics and Computer Engineering', batch='2023-27'):
        self.doc = Document()
        self.dept, self.batch = dept, batch
        self.xmap = dict(xmap or {})          # old caption label -> new label (from the dry pass)
        self.newmap = {}                      # collected in this pass
        self.cite_order = []
        self.bibdb = None                     # set by caller: key -> markup string
        self.ch = 0                           # chapter counter
        self.ch_label = ''                    # '3' or 'A'
        self.h2 = self.h3 = 0
        self.fig_n = {}
        self.tab_n = {}
        self.deferred = {}                    # key -> list of blocks (moved to an appendix)
        self.warnings = []
        self.tag = 'own'
        self._subs = []
        self._num_counter = 0
        self._styles()
        self._page()

    # ------------------------------------------------------------------ set-up
    def _styles(self):
        st = self.doc.styles
        n = st['Normal']
        _set_font(n, size=12)
        n.paragraph_format.space_after = Pt(6)
        n.paragraph_format.space_before = Pt(0)
        n.paragraph_format.line_spacing = 1.15
        n.paragraph_format.alignment = J
        for name, size, before, after, brk in (('Heading 1', 18, 0, 14, True), ('Heading 2', 14, 14, 6, False), ('Heading 3', 12.5, 10, 4, False)):
            s = st[name]
            _set_font(s, size=size, bold=True, italic=False, color='000000')
            s.paragraph_format.space_before = Pt(before)
            s.paragraph_format.space_after = Pt(after)
            s.paragraph_format.keep_with_next = True
            s.paragraph_format.alignment = L
            s.paragraph_format.line_spacing = 1.0
            s.paragraph_format.page_break_before = brk
        # front-matter heading (listed in the TOC through its outline level, no page break of its own)
        from docx.enum.style import WD_STYLE_TYPE
        fh = st.add_style('FrontHeading', WD_STYLE_TYPE.PARAGRAPH)
        fh.base_style = st['Normal']
        _set_font(fh, size=16, bold=True)
        fh.paragraph_format.alignment = L
        fh.paragraph_format.space_after = Pt(10)
        fh.paragraph_format.page_break_before = True
        fh.paragraph_format.keep_with_next = True
        fh.element.get_or_add_pPr().append(parse_xml(f'<w:outlineLvl {nsdecls("w")} w:val="0"/>'))
        for name in ('FigCaption', 'TabCaption'):
            s = st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            s.base_style = st['Normal']
            _set_font(s, size=10.5)
            s.paragraph_format.alignment = C if name == 'FigCaption' else L
            s.paragraph_format.space_before = Pt(4 if name == 'FigCaption' else 10)
            s.paragraph_format.space_after = Pt(8 if name == 'FigCaption' else 3)
            s.paragraph_format.line_spacing = 1.0
            s.paragraph_format.keep_with_next = (name == 'TabCaption')
        tf = st.add_style('TOCText', WD_STYLE_TYPE.PARAGRAPH)
        tf.base_style = st['Normal']
        _set_font(tf, size=12)
        for lv, ind in ((1, 0), (2, 0.3), (3, 0)):
            s = st[f'TOC {lv}'] if f'TOC {lv}' in [x.name for x in st] else st.add_style(f'TOC {lv}', WD_STYLE_TYPE.PARAGRAPH)
            s.base_style = st['Normal']
            _set_font(s, size={1: 12, 2: 11.5, 3: 10.5}[lv], bold=(lv == 1))
            s.paragraph_format.left_indent = Inches(ind)
            s.paragraph_format.space_after = Pt({1: 4, 2: 2, 3: 1.5}[lv])
            s.paragraph_format.alignment = L
            s.paragraph_format.line_spacing = 1.0
        for nm in ('Table of Figures',):
            s = st[nm] if nm in [x.name for x in st] else st.add_style(nm, WD_STYLE_TYPE.PARAGRAPH)
            s.base_style = st['Normal']
            _set_font(s, size=11.5)
            s.paragraph_format.space_after = Pt(3)
            s.paragraph_format.alignment = L
            s.paragraph_format.line_spacing = 1.0

    def _page(self):
        s = self.doc.sections[0]
        self._geometry(s)
        self._border(s)
        # title page: no footer
        self._numfmt(s, None, None)

    def _geometry(self, s):
        s.page_width, s.page_height = Twips(12240), Twips(15840)
        s.top_margin, s.bottom_margin = Twips(1015), Twips(1134)
        s.left_margin, s.right_margin = Twips(1440), Twips(1134)
        s.header_distance, s.footer_distance = Twips(567), Twips(0)

    def _border(self, s):
        sp = s._sectPr
        for e in sp.findall(qn('w:pgBorders')):
            sp.remove(e)
        xml = (f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">' + ''.join(
            f'<w:{k} w:val="single" w:sz="6" w:space="24" w:color="{BORDER}"/>' for k in ('top', 'left', 'bottom', 'right')) + '</w:pgBorders>')
        el = parse_xml(xml)
        mar = sp.find(qn('w:pgMar'))
        mar.addnext(el)

    def _numfmt(self, s, fmt, start):
        sp = s._sectPr
        for e in sp.findall(qn('w:pgNumType')):
            sp.remove(e)
        if fmt is None:
            return
        el = OxmlElement('w:pgNumType')
        el.set(qn('w:fmt'), fmt)
        if start is not None:
            el.set(qn('w:start'), str(start))
        # schema order: pgNumType goes after pgBorders / lnNumType and before cols
        cols = sp.find(qn('w:cols'))
        if cols is not None:
            cols.addprevious(el)
        else:
            sp.append(el)

    def _footer(self, s):
        s.footer.is_linked_to_previous = False
        f = s.footer
        p = f.paragraphs[0]
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        pPr = p._p.get_or_add_pPr()
        pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:top w:val="thinThickSmallGap" w:sz="24" w:space="1" w:color="622423"/></w:pBdr>'))
        pf = p.paragraph_format
        pf.left_indent = Twips(-567)
        pf.right_indent = Twips(-115)
        pf.alignment = L
        pf.space_after = Pt(0)
        pf.line_spacing = 1.0
        pf.tab_stops.add_tab_stop(Twips(10065), WD_TAB_ALIGNMENT.RIGHT)
        r = p.add_run(f'Department of {self.dept}   {self.batch} Batch')
        _set_font(r, size=11, bold=True)
        r = p.add_run('\tPage ')
        _set_font(r, size=11)
        add_field(p, 'PAGE', '1', size=11)

    def new_section(self, fmt, start):
        s = self.doc.add_section(WD_SECTION.NEW_PAGE)
        self._geometry(s)
        self._border(s)
        self._numfmt(s, fmt, start)
        self._footer(s)
        return s

    # ------------------------------------------------------------------ text helpers
    def fix(self, text):
        """caption-label remapping: {ref:TAG|old} and bare 'old' labels of the document being transplanted"""
        text = re.sub(r'\{ref:([^|}]+)\|([^}]+)\}', lambda m: self.xmap.get(m.group(1) + '|' + m.group(2), '??'), text)
        text = re.sub(r'(?<![\w.])(Table|Fig\.) (?=(?:Table|Fig\.) )', '', text)
        for a, b in GLOBAL_SUBS:
            text = text.replace(a, b)
        if self.tag != 'own':
            text = strip_xrefs(text)
        if not self.xmap:
            return text
        pref = self.tag + '|'
        keys = [k for k in self.xmap if k.startswith(pref)] if self.tag != 'own' else []
        for k in sorted(keys, key=len, reverse=True):
            old = k[len(pref):]
            text = re.sub(r'(?<![\w.])' + re.escape(old) + r'(?![\w\-]|\.\d)', lambda m, v=self.xmap[k]: v, text)
        if self.tag != 'own':
            for k, v in sorted(self.xmap.items(), key=lambda kv: -len(kv[0])):
                tg, old = k.split('|', 1)
                if tg in ('own', 'POC', 'BRIEF', self.tag):
                    continue
                if re.match(r'(Table|Fig\.) (9|[12]\d|3[01])[.\-]', old):
                    text = re.sub(r'(?<![\w.])' + re.escape(old) + r'(?![\w\-]|\.\d)', lambda m, v=v: v, text)
        for pat, rp in self._subs:
            text = re.sub(pat, rp, text)
        text = re.sub(r'\{ref:([^|}]+)\|([^}]+)\}', lambda m: self.xmap.get(m.group(1) + '|' + m.group(2), '??'), text)
        return text

    def cite(self, keys):
        nums = []
        for k in keys:
            if self.bibdb is not None and k not in self.bibdb:
                raise KeyError(f'unknown reference key {k}')
            if k not in self.cite_order:
                self.cite_order.append(k)
            nums.append(self.cite_order.index(k) + 1)
        nums = sorted(set(nums))
        out, i = [], 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            if j - i >= 2:
                out.append(f'[{nums[i]}]–[{nums[j]}]')
            else:
                out.extend(f'[{n}]' for n in nums[i:j + 1])
            i = j + 1
        return ', '.join(out)

    def expand_cites(self, text):
        return re.sub(r'\{c:([a-z0-9_,\s]+)\}', lambda m: self.cite([k.strip() for k in m.group(1).split(',')]), text)

    def remap_local(self, text, cmap):
        if not cmap:
            return text

        def rep(m):
            body = m.group(1)
            nums = []
            for part in re.split(r'\s*,\s*', body):
                if re.fullmatch(r'\d+\s*[–\-]\s*\d+', part):
                    a, b = re.split(r'\s*[–\-]\s*', part)
                    nums.extend(range(int(a), int(b) + 1))
                elif part.isdigit():
                    nums.append(int(part))
                else:
                    return m.group(0)
            if not all(n in cmap for n in nums):
                return m.group(0)
            return self.cite([cmap[n] for n in nums])
        return re.sub(r'\[(\d+(?:\s*[,–\-]\s*\d+)*)\]', rep, text)

    def _runs_from_markup(self, par, text, size=None, bold=None, italic=None, mono=False):
        text = self.expand_cites(self.fix(text))
        pos = 0
        for m in INLINE.finditer(text):
            if m.start() > pos:
                self._run(par, text[pos:m.start()], size, bold, italic, mono)
            tok = m.group(0)
            if tok.startswith('**'):
                self._run(par, tok[2:-2], size, True, italic, mono)
            elif tok.startswith('[['):
                r = self._run(par, '[' + tok[2:-2] + ']', size, bold, italic, mono)
                rpr = r._r.get_or_add_rPr()
                hl = OxmlElement('w:highlight'); hl.set(qn('w:val'), 'yellow'); rpr.append(hl)
            elif tok.startswith('^{'):
                r = self._run(par, tok[2:-1], size, bold, italic, mono); r.font.superscript = True
            elif tok.startswith('_{'):
                r = self._run(par, tok[2:-1], size, bold, italic, mono); r.font.subscript = True
            else:
                self._run(par, tok[1:-1], size, bold, True, mono)
            pos = m.end()
        if pos < len(text):
            self._run(par, text[pos:], size, bold, italic, mono)

    def _run(self, par, text, size=None, bold=None, italic=None, mono=False):
        r = par.add_run(text)
        if mono:
            _set_font(r, name='Consolas', size=size, bold=bold, italic=italic)
        else:
            _set_font(r, size=size, bold=bold, italic=italic)
        return r

    # ------------------------------------------------------------------ block builders
    def para(self, text='', align=None, size=None, bold=None, italic=None, after=None, before=None, keep_next=False,
             indent=None, style=None, space_line=None):
        p = self.doc.add_paragraph(style=style)
        if text:
            self._runs_from_markup(p, text, size=size, bold=bold, italic=italic)
        pf = p.paragraph_format
        if align is not None:
            pf.alignment = align
        if after is not None:
            pf.space_after = Pt(after)
        if before is not None:
            pf.space_before = Pt(before)
        if keep_next:
            pf.keep_with_next = True
        if indent is not None:
            pf.left_indent = Inches(indent)
        if space_line:
            pf.line_spacing = space_line
        return p

    def paras(self, *texts, **kw):
        for t in texts:
            self.para(t, **kw)

    def bullets(self, items, size=None, after=3):
        for it in items:
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Inches(0.3)
            pf.first_line_indent = Inches(-0.2)
            pf.space_after = Pt(after)
            pf.alignment = J
            self._run(p, '•  ', size)
            self._runs_from_markup(p, it, size=size)
        self.doc.paragraphs[-1].paragraph_format.space_after = Pt(8)

    def numbered(self, items, size=None, after=3):
        for i, it in enumerate(items, 1):
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Inches(0.35)
            pf.first_line_indent = Inches(-0.3)
            pf.space_after = Pt(after)
            pf.alignment = J
            self._run(p, f'{i}.  ', size)
            self._runs_from_markup(p, it, size=size)
        self.doc.paragraphs[-1].paragraph_format.space_after = Pt(8)

    def equation(self, text, label=None):
        p = self.doc.add_paragraph()
        p.paragraph_format.alignment = C
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.space_before = Pt(2)
        self._runs_from_markup(p, text, italic=False)
        if label:
            self._run(p, f'      ({label})')
        return p

    def page_break(self):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.add_run().add_break(WD_BREAK.PAGE)

    # ---- headings with numbering
    def chapter(self, title, label=None):
        """label None -> next number; 'A' -> appendix letter"""
        if label is None:
            self.ch += 1
            self.ch_label = str(self.ch)
            text = f'{self.ch}  {title}'
        else:
            self.ch_label = label
            text = f'Appendix {label}  {title}'
        self.h2 = self.h3 = 0
        self.fig_n.setdefault(self.ch_label, 0)
        self.tab_n.setdefault(self.ch_label, 0)
        return self.doc.add_paragraph(text, style='Heading 1')

    def unnumbered_chapter(self, title):
        self.ch_label = ''
        return self.doc.add_paragraph(title, style='Heading 1')

    def front_heading(self, title):
        return self.doc.add_paragraph(title, style='FrontHeading')

    def h(self, level, title, key=None):
        if level == 2:
            self.h2 += 1
            self.h3 = 0
            t = f'{self.ch_label}.{self.h2}  {title}'
            if key:
                self.newmap['own|' + key] = f'{self.ch_label}.{self.h2}'
            return self.doc.add_paragraph(t, style='Heading 2')
        if level == 3:
            self.h3 += 1
            t = f'{self.ch_label}.{self.h2}.{self.h3}  {title}'
            if key:
                self.newmap['own|' + key] = f'{self.ch_label}.{self.h2}.{self.h3}'
            return self.doc.add_paragraph(t, style='Heading 3')
        # level >= 4: bold run-in heading, not in the TOC
        p = self.doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.alignment = L
        self._runs_from_markup(p, title, bold=True, italic=True)
        return p

    def h2_(self, t):
        return self.h(2, t)

    def h3_(self, t):
        return self.h(3, t)

    # ---- numbering of captions
    def next_label(self, kind):
        d = self.fig_n if kind == 'fig' else self.tab_n
        key = self.ch_label or '0'
        d[key] = d.get(key, 0) + 1
        return f'{key}.{d[key]}'

    def caption(self, kind, text, old=None):
        label = self.next_label(kind)
        word = 'Fig.' if kind == 'fig' else 'Table'
        full = f'{word} {label}'
        text = re.sub(r'^[—–\-:]\s*', '', text)
        if old:
            self.newmap[self.tag + '|' + old] = full
        p = self.doc.add_paragraph(style='FigCaption' if kind == 'fig' else 'TabCaption')
        r = self._run(p, f'{full}  ', 10.5, True)
        self._runs_from_markup(p, text, size=10.5, bold=(kind == 'tab'))
        # hidden TC entry: the lists of figures / tables are built from these (TOC with switch f = F or T)
        plain = self.expand_cites(self.fix(text))
        plain = re.sub(r'\*\*|\^\{|_\{|[{}"\\]', '', plain)
        plain = re.sub(r'\s+', ' ', plain).strip()
        if len(plain) > 115:
            cut = plain[:115].rsplit(' ', 1)[0]
            plain = cut + ' ...'
        sw = '\\f ' + ('F' if kind == 'fig' else 'T') + ' \\l 3'
        add_field(p, 'TC "' + full + '  ' + plain + '" ' + sw, '', size=1)
        return p

    def figure(self, src, caption, width=None, old=None, max_h=8.2):
        if isinstance(src, (str, os.PathLike)):
            blob = open(src, 'rb').read()
        else:
            blob = src
        blob, _c = crop_title(blob)
        im = Image.open(io.BytesIO(blob))
        wpx, hpx = im.size
        w = min(width or TEXT_W_IN, TEXT_W_IN)
        if hpx / wpx * w > max_h:
            w = max_h * wpx / hpx
        p = self.doc.add_paragraph()
        p.paragraph_format.alignment = C
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.0
        p.add_run().add_picture(io.BytesIO(blob), width=Inches(w))
        self.caption('fig', caption, old=old)

    # ---- tables
    def table(self, rows, caption=None, old=None, widths=None, size=None, header=True, kv=False, align=None, small_after=True):
        rows = [[self.expand_cites(self.fix(str(c))) for c in r] for r in rows]
        ncols = max(len(r) for r in rows)
        rows = [r + [''] * (ncols - len(r)) for r in rows]
        if caption:
            self.caption('tab', caption, old=old)
        nrows = len(rows)
        if size is None:
            size = {1: 10.5, 2: 10, 3: 10, 4: 9.5, 5: 9, 6: 8.5, 7: 8, 8: 7.5, 9: 7.5}.get(ncols, 7)
            if nrows > 30:
                size -= 0.5
        t = self.doc.add_table(rows=nrows, cols=ncols)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        table_borders(t)
        cell_margins(t)
        fixed_layout(t)
        # column widths
        if widths is None:
            wts = []
            for c in range(ncols):
                col = [len(rows[r][c]) for r in range(nrows)]
                avg = sum(col) / len(col)
                mx = min(max(col), 70)
                longest_word = max((len(w) for r in range(nrows) for w in rows[r][c].split()), default=3)
                wts.append(max(0.6 * avg + 0.4 * mx, min(longest_word, 14) * 0.9, 4))
            tot = sum(wts)
            widths = [TEXT_W_IN * w / tot for w in wts]
            minw = []
            for c in range(ncols):
                lw = max((len(w_) for r_ in range(nrows) for w_ in re.split(r'[\s/]+', rows[r_][c])), default=3)
                minw.append(min(lw, 9) * size * 0.50 / 72.0 + 0.12)
            widths = [max(w, m) for w, m in zip(widths, minw)]
            for _ in range(6):
                tot = sum(widths)
                if tot <= TEXT_W_IN + 1e-6:
                    break
                flex = [i for i in range(ncols) if widths[i] > minw[i] + 1e-6]
                excess = tot - TEXT_W_IN
                fsum = sum(widths[i] - minw[i] for i in flex) or 1.0
                for i in flex:
                    widths[i] -= excess * (widths[i] - minw[i]) / fsum
            tot = sum(widths)
            widths = [w * TEXT_W_IN / tot for w in widths]
        grid = t._tbl.tblGrid
        for i, gc in enumerate(grid.findall(qn('w:gridCol'))):
            gc.set(qn('w:w'), str(int(widths[i] * 1440)))
        for ri, row in enumerate(t.rows):
            cant_split(row)
            is_head = header and ri == 0 and not kv
            if is_head:
                repeat_header(row)
            for ci, cell in enumerate(row.cells):
                cell.width = Inches(widths[ci])
                txt = rows[ri][ci]
                cell.text = ''
                par = cell.paragraphs[0]
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.line_spacing = 1.0
                par.paragraph_format.alignment = (align[ci] if align else L)
                lines = txt.split('\n')
                for li, line in enumerate(lines):
                    if li > 0:
                        par = cell.add_paragraph()
                        par.paragraph_format.space_after = Pt(0)
                        par.paragraph_format.line_spacing = 1.0
                        par.paragraph_format.alignment = (align[ci] if align else L)
                    bold = is_head or (kv and ci == 0)
                    self._runs_from_markup(par, line.replace('*', '∗') if False else line, size=size, bold=bold)
                if is_head:
                    shade(cell, HEAD_FILL)
                elif kv and ci == 0:
                    shade(cell, KV_FILL)
        for row in t.rows[:2]:
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.keep_with_next = True
        if small_after:
            sp = self.doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(4)
            sp.paragraph_format.line_spacing = 0.6
        return t

    def note(self, text, title=None, code=False, fill=None, size=None):
        text = self.expand_cites(self.fix(text))
        t = self.doc.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        table_borders(t, color='BFBFBF')
        cell_margins(t, 60, 60, 100, 100)
        fixed_layout(t)
        t._tbl.tblGrid.findall(qn('w:gridCol'))[0].set(qn('w:w'), str(int(TEXT_W_IN * 1440)))
        c = t.rows[0].cells[0]
        c.width = Inches(TEXT_W_IN)
        shade(c, fill or (CODE_FILL if code else NOTE_FILL))
        c.text = ''
        par = c.paragraphs[0]
        sz = size or (8.5 if code else 10.5)
        lines = text.split('\n')
        first = True
        if title:
            par.paragraph_format.space_after = Pt(2)
            self._run(par, title, sz, True)
            first = False
        for line in lines:
            if not first:
                par = c.add_paragraph()
            first = False
            par.paragraph_format.space_after = Pt(0 if code else 2)
            par.paragraph_format.line_spacing = 1.0
            par.paragraph_format.alignment = L if code else J
            if code:
                self._run(par, line, sz, mono=True)
            else:
                self._runs_from_markup(par, line, size=sz)
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)
        sp.paragraph_format.line_spacing = 0.6
        return t

    # ------------------------------------------------------------------ transplant
    CODE_TOK = ('{', '}', '$ ', 'cd ', 'python ', 'def ', 'idf.py', '->', 'PASS', 'FAIL', 'GET /', 'POST /', '[button]', '--- ', '  "', 'import ', 'npm ', 'copy-item', '#')

    def render(self, blocks, base=2, cmap=None, drop_sections=(), drop_notes=(), drop_tables=(), defer=None, skip_h=(), kv_if=('Objective',),
               rename=None, img_width=None, first_h_base=None, max_img_h=8.0, note_code=None, strip_first_note=False, tag=None, subs=None, drop_figs=(), defer_figs=None):
        """blocks from fr_blocks.extract(); base = report heading level for source H1.
        defer: {old_caption_label: appendix_key} tables moved to self.deferred[appendix_key]
        drop_sections: heading titles (source) whose whole section is skipped."""
        defer = defer or {}
        rename = rename or {}
        old_tag = self.tag
        if tag:
            self.tag = tag
        self._subs = list(subs or [])
        # pre-pass: caption numbering for fix() is handled by xmap from the dry run
        i, n = 0, len(blocks)
        skip_until_level = None
        pending_cap = None
        num_state = 0
        in_list = None
        while i < n:
            b = blocks[i]
            kind = b[0]
            if skip_until_level is not None:
                if kind == 'h' and b[1] <= skip_until_level:
                    skip_until_level = None
                else:
                    i += 1
                    continue
            if kind == 'h':
                lvl, title = b[1], b[2]
                if any(title.startswith(d) for d in drop_sections):
                    skip_until_level = lvl
                    i += 1
                    continue
                if title in skip_h:
                    i += 1
                    continue
                title = rename.get(title, title)
                self.h(base + lvl - 1, self.remap_local(title, cmap))
                i += 1
                continue
            if kind == 'p':
                style, runs = b[1], b[2]
                text = self._runs_to_markup(runs)
                text = self.remap_local(text, cmap)
                if style == 'List Bullet':
                    self.bullets([text], after=2)
                elif style == 'List Number':
                    # numbering restarts after any non-list block
                    if i == 0 or blocks[i - 1][0] != 'p' or blocks[i - 1][1] != 'List Number':
                        num_state = 0
                    num_state += 1
                    p = self.doc.add_paragraph()
                    pf = p.paragraph_format
                    pf.left_indent = Inches(0.35)
                    pf.first_line_indent = Inches(-0.3)
                    pf.space_after = Pt(3)
                    pf.alignment = J
                    self._run(p, f'{num_state}.  ')
                    self._runs_from_markup(p, text)
                else:
                    self.para(text)
                i += 1
                continue
            if kind == 'cap':
                # caption belongs to the table that follows (tables) or the picture that precedes (figures: handled with img)
                if b[1] == 'table':
                    pending_cap = b
                    i += 1
                    continue
                # orphan figure caption (picture missing in the source): skipped
                i += 1
                continue
            if kind == 'img':
                nxt = blocks[i + 1] if i + 1 < n else None
                w = b[2] if not img_width else min(b[2] or img_width, img_width)
                if nxt and nxt[0] == 'cap' and nxt[1] == 'fig' and nxt[2] in drop_figs:
                    i += 2
                    continue
                if nxt and nxt[0] == 'cap' and nxt[1] == 'fig' and defer_figs and nxt[2] in defer_figs:
                    self.deferred.setdefault(defer_figs[nxt[2]], []).append(('img', b[1], nxt, w, self.tag))
                    self._pointer(nxt[2], defer_figs[nxt[2]])
                    i += 2
                    continue
                if nxt and nxt[0] == 'cap' and nxt[1] == 'fig':
                    self.figure(b[1], self.remap_local(nxt[3], cmap), width=w, old=nxt[2], max_h=max_img_h)
                    i += 2
                else:
                    self.figure(b[1], '', width=w, max_h=max_img_h) if False else self._bare_image(b[1], w, max_img_h)
                    i += 1
                continue
            if kind == 'tbl':
                rows = [[self.remap_local(c, cmap) for c in r] for r in b[1]]
                cap = pending_cap
                pending_cap = None
                first = b[1][0][0] if b[1] and b[1][0] else ''
                if cap and cap[2] in drop_tables:
                    i += 1
                    continue
                if first == 'Field' and len(b[1]) > 1 and b[1][0][:2] == ['Field', 'Detail']:
                    i += 1
                    continue
                kv = first in kv_if
                if cap and cap[2] in defer:
                    self.deferred.setdefault(defer[cap[2]], []).append(('tbl', rows, cap, kv, self.tag))
                    self._pointer(cap[2], defer[cap[2]])
                    # leave a pointer sentence in place
                    i += 1
                    continue
                self.table(rows, caption=self.remap_local(cap[3], cmap) if cap else None, old=cap[2] if cap else None, kv=kv)
                i += 1
                continue
            if kind == 'note':
                text = b[1]
                if any(text.startswith(d) for d in drop_notes):
                    i += 1
                    continue
                lines = text.split('\n')
                is_code = (note_code if note_code is not None else (len(lines) > 1 and any(tok in text for tok in self.CODE_TOK)))
                if not is_code and len(lines) > 1 and len(lines[0]) < 120:
                    self.note('\n'.join(lines[1:]), title=self.remap_local(lines[0], cmap))
                else:
                    self.note(self.remap_local(text, cmap) if not is_code else text, code=is_code)
                i += 1
                continue
            i += 1
        self.tag = old_tag
        self._subs = []

    APPX = {'design': 'E', 'flow': 'E', 'supp': 'L', 'poc': 'G'}

    def _pointer(self, old, key):
        lab = self.xmap.get(self.tag + '|' + old, '??')
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.alignment = L
        self._run(p, f'{lab} is reproduced in Appendix {self.APPX[key]}.', 10.5, italic=True)

    def _bare_image(self, blob, w, max_h):
        blob, _c = crop_title(blob)
        im = Image.open(io.BytesIO(blob))
        wpx, hpx = im.size
        w = min(w or TEXT_W_IN, TEXT_W_IN)
        if hpx / wpx * w > max_h:
            w = max_h * wpx / hpx
        p = self.doc.add_paragraph()
        p.paragraph_format.alignment = C
        p.paragraph_format.space_after = Pt(6)
        p.add_run().add_picture(io.BytesIO(blob), width=Inches(w))

    def flush_deferred(self, key, intro=None):
        for blk in self.deferred.get(key, []):
            if blk[0] == 'tbl':
                _, rows, cap, kv, tg = blk
                self.tag = tg
                self.table(rows, caption=cap[3] if cap else None, old=cap[2] if cap else None, kv=kv)
            else:
                _, blob, cap, w, tg = blk
                self.tag = tg
                self.figure(blob, cap[3], width=w, old=cap[2])
        self.tag = 'own'

    @staticmethod
    def _runs_to_markup(runs):
        out = []
        for t, bold, ital, sup, sub, mono in runs:
            t = t.replace('*', '∗')
            t = re.sub(r'\[\[', '[​[', t)
            if sup:
                out.append('^{' + t + '}')
            elif sub:
                out.append('_{' + t + '}')
            elif bold and ital:
                out.append('**' + t + '**')
            elif bold:
                out.append('**' + t + '**')
            elif ital:
                out.append('*' + t + '*') if t.strip() else out.append(t)
            else:
                out.append(t)
        s = ''.join(out)
        s = s.replace('****', '')
        return s

    # ------------------------------------------------------------------ bibliography
    def bibliography(self, db):
        for i, k in enumerate(self.cite_order, 1):
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Inches(0.5)
            pf.first_line_indent = Inches(-0.5)
            pf.space_after = Pt(5)
            pf.line_spacing = 1.0
            pf.alignment = J
            self._run(p, f'[{i}]\t', 11)
            pf.tab_stops.add_tab_stop(Inches(0.5))
            self._markup_plain(p, db[k], 11)

    def _markup_plain(self, par, text, size):
        pos = 0
        for m in re.finditer(r'\*(.+?)\*', text):
            if m.start() > pos:
                self._run(par, text[pos:m.start()], size)
            self._run(par, m.group(1), size, italic=True)
            pos = m.end()
        if pos < len(text):
            self._run(par, text[pos:], size)

    def toc(self, instr, placeholder):
        from docx.enum.text import WD_LINE_SPACING
        p = self.doc.add_paragraph()
        p.paragraph_format.alignment = L
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        p.paragraph_format.line_spacing = Pt(1)
        add_field(p, instr, placeholder, size=1)
        return p

    def save(self, path):
        self.doc.save(path)
