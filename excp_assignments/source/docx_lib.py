"""Shared python-docx helpers for the ExCP assignment documents."""
from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml, OxmlElement
from PIL import Image
import os

PROJECT = "PulmoScan – AI-Based Respiratory Disorder Detection Using Audio and Sensors"
INSTITUTE = "K. J. Somaiya College of Engineering"
STUDENT = "Somin Shah (LY EXCP)"
GROUP = "Hasya Abburi (LY IT) · Tanisha Lohiya (LY IT) · Somin Shah (LY EXCP) · Preksha Bhandari (LY EXCP)"

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x55, 0x55, 0x55)
HDR_FILL = "1F3A5F"
ALT_FILL = "F3F6FA"


def set_cell_bg(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    for e in tcPr.findall(qn("w:shd")):
        tcPr.remove(e)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def set_cell_margins(cell, top=40, bottom=40, left=70, right=70):
    tcPr = cell._tc.get_or_add_tcPr()
    m = OxmlElement("w:tcMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        e = OxmlElement(f"w:{k}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        m.append(e)
    tcPr.append(m)


def set_repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    e = OxmlElement("w:tblHeader")
    e.set(qn("w:val"), "true")
    trPr.append(e)


def no_split(row):
    trPr = row._tr.get_or_add_trPr()
    e = OxmlElement("w:cantSplit")
    e.set(qn("w:val"), "true")
    trPr.append(e)


def add_field(run, instr):
    f1 = OxmlElement("w:fldChar")
    f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = instr
    f2 = OxmlElement("w:fldChar")
    f2.set(qn("w:fldCharType"), "end")
    run._r.append(f1)
    run._r.append(it)
    run._r.append(f2)


class Doc:
    def __init__(self, task_no, title, landscape=False, margins_cm=1.9, base_pt=10):
        self.d = Document()
        self.task_no = task_no
        self.title = title
        self.base = base_pt
        sec = self.d.sections[0]
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        if landscape:
            sec.orientation = WD_ORIENT.LANDSCAPE
            sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
        for side in ("left_margin", "right_margin"):
            setattr(sec, side, Cm(margins_cm))
        sec.top_margin, sec.bottom_margin = Cm(1.9), Cm(1.8)
        self._styles()
        self._header_footer(sec)
        self.fig_n = 0
        self.tab_n = 0

    # ---------------------------------------------------------------- styles
    def _styles(self):
        st = self.d.styles
        n = st["Normal"]
        n.font.name = "Calibri"
        n._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        n.font.size = Pt(self.base)
        n.paragraph_format.space_after = Pt(4)
        n.paragraph_format.line_spacing = 1.08
        for name, size, color, before, after in (("Heading 1", 15, NAVY, 14, 5), ("Heading 2", 12.5, NAVY, 10, 3), ("Heading 3", 11, GREY, 8, 2)):
            h = st[name]
            h.font.name = "Calibri"
            h._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
            h._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
            h._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
            h.font.size = Pt(size)
            h.font.bold = True
            h.font.color.rgb = color
            h.paragraph_format.space_before = Pt(before)
            h.paragraph_format.space_after = Pt(after)
            h.paragraph_format.keep_with_next = True
        for name in ("List Bullet", "List Number"):
            st[name].font.size = Pt(self.base)
            st[name].paragraph_format.space_after = Pt(2)

    def _header_footer(self, sec):
        hp = sec.header.paragraphs[0]
        hp.text = ""
        r = hp.add_run(f"Task {self.task_no}: {self.title}   |   PulmoScan   |   {STUDENT}")
        r.font.size = Pt(8)
        r.font.color.rgb = GREY
        pPr = hp._p.get_or_add_pPr()
        b = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="1" w:color="AAAAAA"/></w:pBdr>')
        pPr.append(b)
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run("Page ")
        r.font.size = Pt(8)
        r2 = fp.add_run()
        r2.font.size = Pt(8)
        add_field(r2, "PAGE")
        r3 = fp.add_run(" of ")
        r3.font.size = Pt(8)
        r4 = fp.add_run()
        r4.font.size = Pt(8)
        add_field(r4, "NUMPAGES")

    # ---------------------------------------------------------------- text
    def usable_width_cm(self):
        s = self.d.sections[-1]
        return (s.page_width - s.left_margin - s.right_margin) / 360000.0

    def h1(self, t):
        return self.d.add_heading(t, 1)

    def h2(self, t):
        return self.d.add_heading(t, 2)

    def h3(self, t):
        return self.d.add_heading(t, 3)

    def p(self, text="", bold=False, italic=False, size=None, color=None, align=None, after=None, keep=False):
        para = self.d.add_paragraph()
        self._runs(para, text, bold, italic, size, color)
        if align == "center":
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if after is not None:
            para.paragraph_format.space_after = Pt(after)
        if keep:
            para.paragraph_format.keep_with_next = True
        return para

    def _runs(self, para, text, bold=False, italic=False, size=None, color=None):
        """**bold** inline markup supported."""
        parts = text.split("**")
        for i, seg in enumerate(parts):
            if not seg:
                continue
            r = para.add_run(seg)
            r.bold = bold or (i % 2 == 1)
            r.italic = italic
            if size:
                r.font.size = Pt(size)
            if color:
                r.font.color.rgb = color
        return para

    def bullets(self, items, style="List Bullet"):
        for it in items:
            para = self.d.add_paragraph(style=style)
            self._runs(para, it)

    def numbered(self, items):
        self.bullets(items, "List Number")

    def callout(self, title, text_lines, fill="FFF8DC", border="C9A100"):
        t = self.d.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        c = t.rows[0].cells[0]
        set_cell_bg(c, fill)
        set_cell_margins(c, 80, 80, 120, 120)
        tcPr = c._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:left w:val="single" w:sz="24" w:color="{border}"/>'
                              f'<w:top w:val="nil"/><w:bottom w:val="nil"/><w:right w:val="nil"/></w:tcBorders>'))
        c.paragraphs[0].text = ""
        if title:
            r = c.paragraphs[0].add_run(title)
            r.bold = True
            r.font.size = Pt(self.base)
            first = False
        else:
            first = True
        for ln in text_lines:
            para = c.paragraphs[0] if first else c.add_paragraph()
            first = False
            para.paragraph_format.space_after = Pt(2)
            self._runs(para, ln, size=self.base - 0.5)
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)

    # ---------------------------------------------------------------- tables
    def table(self, rows, widths_cm=None, header=True, size=None, caption=None, align=None, zebra=True, bold_first_col=False,
              highlight=None):
        """rows: list of lists (first row header). widths in cm. highlight: {(r,c): hex} fills."""
        size = size or (self.base - 1.5)
        if caption:
            self.tab_n += 1
            cp = self.d.add_paragraph()
            r = cp.add_run(f"Table {self.task_no}.{self.tab_n}  {caption}")
            r.bold = True
            r.font.size = Pt(self.base - 1)
            r.font.color.rgb = NAVY
            cp.paragraph_format.keep_with_next = True
            cp.paragraph_format.space_after = Pt(2)
        ncol = max(len(r_) for r_ in rows)
        t = self.d.add_table(rows=len(rows), cols=ncol)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        if widths_cm is None:
            w = self.usable_width_cm() / ncol
            widths_cm = [w] * ncol
        else:
            tot = sum(widths_cm)
            ww = self.usable_width_cm()
            if tot > ww:
                widths_cm = [x * ww / tot for x in widths_cm]
        # table grid widths
        tblGrid = t._tbl.tblGrid
        for i, gc in enumerate(tblGrid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths_cm[i] * 567)))
        for ri, row in enumerate(rows):
            tr = t.rows[ri]
            no_split(tr)
            for ci in range(ncol):
                cell = tr.cells[ci]
                cell.width = Cm(widths_cm[ci])
                set_cell_margins(cell)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER if (header and ri == 0) else WD_CELL_VERTICAL_ALIGNMENT.TOP
                txt = row[ci] if ci < len(row) else ""
                cell.paragraphs[0].text = ""
                lines = str(txt).split("\n")
                for li, ln in enumerate(lines):
                    para = cell.paragraphs[0] if li == 0 else cell.add_paragraph()
                    para.paragraph_format.space_after = Pt(0)
                    para.paragraph_format.line_spacing = 1.0
                    if align and align[ci] == "c":
                        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    elif align and align[ci] == "r":
                        para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    isb = (header and ri == 0) or (bold_first_col and ci == 0)
                    self._runs(para, ln, bold=isb, size=size, color=RGBColor(255, 255, 255) if (header and ri == 0) else None)
                if header and ri == 0:
                    set_cell_bg(cell, HDR_FILL)
                elif highlight and (ri, ci) in highlight:
                    set_cell_bg(cell, highlight[(ri, ci)])
                elif zebra and ri % 2 == 0:
                    set_cell_bg(cell, ALT_FILL)
        if header:
            set_repeat_header(t.rows[0])
        keep_rows = range(len(rows) - 1) if len(rows) <= 15 else range(min(2, len(rows)))
        for ri in keep_rows:
            for cell in t.rows[ri].cells:
                for para in cell.paragraphs:
                    para.paragraph_format.keep_with_next = True
        self.d.add_paragraph().paragraph_format.space_after = Pt(3)
        return t

    # ---------------------------------------------------------------- figures
    def image(self, path, width_cm=None, caption=None, max_h_cm=None):
        with Image.open(path) as im:
            w, h = im.size
        uw = self.usable_width_cm()
        wc = min(width_cm or uw, uw)
        if max_h_cm and wc * h / w > max_h_cm:
            wc = max_h_cm * w / h
        para = self.d.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = bool(caption)
        para.paragraph_format.space_after = Pt(2)
        para.add_run().add_picture(path, width=Cm(wc))
        if caption:
            self.fig_n += 1
            cp = self.d.add_paragraph()
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = cp.add_run(caption)
            r.italic = True
            r.font.size = Pt(self.base - 1)
            r.font.color.rgb = GREY
            cp.paragraph_format.space_after = Pt(8)

    def page_break(self):
        self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def new_section(self, landscape):
        sec = self.d.add_section(WD_SECTION.NEW_PAGE)
        if landscape:
            sec.orientation = WD_ORIENT.LANDSCAPE
            sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
        else:
            sec.orientation = WD_ORIENT.PORTRAIT
            sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(1.9 if not landscape else 1.5)
        sec.top_margin, sec.bottom_margin = Cm(1.9), Cm(1.8)
        return sec

    # ---------------------------------------------------------------- cover block
    def cover(self, task_title, brief, artefact, contribution_lines, files=None):
        p = self.d.add_paragraph()
        r = p.add_run(f"TASK {self.task_no}")
        r.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = GREY
        p.paragraph_format.space_after = Pt(0)
        p = self.d.add_paragraph()
        r = p.add_run(task_title)
        r.bold = True
        r.font.size = Pt(22)
        r.font.color.rgb = NAVY
        p.paragraph_format.space_after = Pt(2)
        p = self.d.add_paragraph()
        r = p.add_run(PROJECT)
        r.font.size = Pt(11)
        r.font.color.rgb = GREY
        rows = [["Field", "Detail"],
                ["Institution", INSTITUTE],
                ["Submitted by", STUDENT],
                ["Project group", GROUP],
                ["Dataset / platform", "ICBHI 2017 Respiratory Sound Database (5,319 cycles, 101 patients, patient-level split) · ESP32-S3 device (PulmoScan Rev A / A.1) · Flask + React dashboard"],
                ["Mandatory artifact", artefact]]
        if files:
            rows.append(["Companion files", files])
        self.table(rows, [3.6, self.usable_width_cm() - 3.6], size=self.base - 1, bold_first_col=True, zebra=False)
        self.callout("What this task asked for", brief, fill="EEF3FA", border="1F3A5F")
        self.callout("My own contribution (individual statement – edit before submitting)", contribution_lines, fill="FFF4B8", border="C9A100")

    def save(self, path):
        self.d.save(path)
