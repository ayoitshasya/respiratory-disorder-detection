"""Minimal IEEE-conference-style two-column layout in python-docx (US Letter, Times New Roman 10 pt, 3.5 in columns, 0.25 in gap)."""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

FONT = "Times New Roman"


def _set_font(run, size=10, bold=None, italic=None, small_caps=None):
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if small_caps:
        run.font.small_caps = True


class IEEE:
    def __init__(self, footer_text=""):
        self.d = Document()
        s = self.d.sections[0]
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        s.left_margin = s.right_margin = Inches(0.625)
        s.top_margin, s.bottom_margin = Inches(0.75), Inches(0.9)
        st = self.d.styles["Normal"]
        st.font.name = FONT
        st._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        st.font.size = Pt(10)
        st.paragraph_format.space_after = Pt(0)
        self.fig_n = self.tab_n = 0
        if footer_text:
            fp = s.footer.paragraphs[0]
            fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = fp.add_run(footer_text)
            _set_font(r, 8, italic=True)
        self._two_col = False

    # ---------------------------------------------------------------- layout
    def start_columns(self):
        sec = self.d.add_section(WD_SECTION.CONTINUOUS)
        sec.left_margin = sec.right_margin = Inches(0.625)
        sec.top_margin, sec.bottom_margin = Inches(0.75), Inches(0.9)
        cols = sec._sectPr.xpath("./w:cols")
        el = cols[0] if cols else OxmlElement("w:cols")
        el.set(qn("w:num"), "2")
        el.set(qn("w:space"), "360")
        if not cols:
            sec._sectPr.append(el)
        self._two_col = True

    def para(self, text="", size=10, bold=False, italic=False, align="j", before=0, after=0, indent_first=0.0, keep=False, left=0.0, hanging=0.0, color=None):
        p = self.d.add_paragraph()
        pf = p.paragraph_format
        pf.space_before, pf.space_after = Pt(before), Pt(after)
        pf.line_spacing = 1.0
        if indent_first:
            pf.first_line_indent = Inches(indent_first)
        if left:
            pf.left_indent = Inches(left)
        if hanging:
            pf.first_line_indent = Inches(-hanging)
        pf.keep_with_next = keep
        p.alignment = {"j": WD_ALIGN_PARAGRAPH.JUSTIFY, "c": WD_ALIGN_PARAGRAPH.CENTER, "l": WD_ALIGN_PARAGRAPH.LEFT, "r": WD_ALIGN_PARAGRAPH.RIGHT}[align]
        self._runs(p, text, size, bold, italic, color)
        return p

    def _runs(self, p, text, size=10, bold=False, italic=False, color=None):
        """*italic* and **bold** inline markup."""
        import re
        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if not tok:
                continue
            if tok.startswith("**"):
                r = p.add_run(tok[2:-2])
                _set_font(r, size, True, italic)
            elif tok.startswith("*"):
                r = p.add_run(tok[1:-1])
                _set_font(r, size, bold, True)
            else:
                r = p.add_run(tok)
                _set_font(r, size, bold, italic)
            if color:
                r.font.color.rgb = RGBColor(*color)

    # ---------------------------------------------------------------- front matter
    def title(self, text):
        self.para(text, size=22, bold=False, align="c", after=8)

    def authors(self, people, affil):
        t = self.d.add_table(rows=1, cols=len(people))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, (name, role) in enumerate(people):
            c = t.rows[0].cells[i]
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = c.paragraphs[0].add_run(name)
            _set_font(r, 11)
            p2 = c.add_paragraph()
            p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p2.add_run(role)
            _set_font(r, 9, italic=True)
            p3 = c.add_paragraph()
            p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p3.add_run(affil)
            _set_font(r, 9)
        self.para("", after=6)

    def abstract(self, text, keywords):
        self.para("**Abstract—**" + text, size=9, bold=True, align="j", after=4, left=0.0)
        self.para("**Index Terms—**" + keywords, size=9, bold=True, italic=False, align="j", after=8)

    # ---------------------------------------------------------------- headings
    def h1(self, roman, text):
        self.para(f"{roman}.  {text.upper()}", size=10, align="c", before=8, after=3, keep=True)

    def h2(self, letter, text):
        self.para(f"{letter}.  {text}", size=10, italic=True, align="l", before=4, after=2, keep=True)

    def body(self, text):
        return self.para(text, size=10, indent_first=0.17, after=2)

    def bullet(self, text):
        return self.para("•  " + text, size=10, left=0.2, hanging=0.15, after=1)

    # ---------------------------------------------------------------- floats
    def figure(self, path, caption, width_in=3.4):
        with Image.open(path) as im:
            w, h = im.size
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(4)
        p.add_run().add_picture(path, width=Inches(width_in))
        self.fig_n += 1
        self.para(f"Fig. {self.fig_n}.  {caption}", size=8, align="j", after=6)

    def table(self, rows, caption, widths_in=None, size=7.5, header_rows=1):
        self.tab_n += 1
        roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"][self.tab_n - 1]
        self.para(f"TABLE {roman}", size=8, align="c", before=4, keep=True)
        self.para(caption.upper(), size=8, align="c", after=2, keep=True)
        n = max(len(r) for r in rows)
        t = self.d.add_table(rows=len(rows), cols=n)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        widths_in = widths_in or [3.4 / n] * n
        for ri, row in enumerate(rows):
            for ci in range(n):
                c = t.rows[ri].cells[ci]
                c.width = Inches(widths_in[ci])
                c.paragraphs[0].text = ""
                p = c.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                txt = row[ci] if ci < len(row) else ""
                self._runs(p, str(txt), size, bold=(ri < header_rows))
                if ri < header_rows:
                    c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="E8E8E8"/>'))
        self.para("", size=4, after=4)

    def references(self, lines):
        self.h1("", "References") if False else self.para("REFERENCES", size=10, align="c", before=8, after=3, keep=True)
        for ln in lines:
            self.para(ln, size=8, align="j", left=0.28, hanging=0.28, after=1)

    def save(self, path):
        self.d.save(path)
