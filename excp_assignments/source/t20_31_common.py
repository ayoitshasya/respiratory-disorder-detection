"""Shared helpers for the Task 20-31 documents: facts read from the real logs, figure style, build + PDF export."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t15_19_common import *   # noqa: F401,F403  (Doc, EX, SYS, A, LOGS, jload, read, code, loc ...)
import tools_render

T21 = LOGS + r"\t21"
T31 = LOGS + r"\t31"
TODAY = "24 October 2026"
SCRATCH = r"C:\Users\somin\AppData\Local\Temp\claude\d--respiratory-disorder-detection-main\7ec8174a-43ee-41a0-8179-454f12bc59d3\scratchpad"

# categorical slots 1-4 of the reference palette (light surface), text stays in ink colours
C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
INK, INK2, GRID = "#1a1a19", "#52514e", "#d9d8d2"


def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "figure.dpi": 100, "savefig.dpi": 200, "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK})
    return plt


def jt(name):
    """json from logs/t21 (or t31 if prefixed 't31/')."""
    base = T31 if name.startswith("t31/") else T21
    return jload(os.path.join(base, name.replace("t31/", "")))


def csv_rows(path):
    import csv
    with open(path, encoding="utf-8") as f:
        return list(csv.reader(f))


def finish(d, docx_name, png=True):
    """save the docx in excp_assignments, export PDF with Word, report page count, render PNGs to the scratch folder for checking."""
    path = os.path.join(EX, docx_name)
    d.save(path)
    pdf, n = tools_render.to_pdf(path)
    print("saved", docx_name, "->", os.path.basename(pdf), n, "pages", round(os.path.getsize(pdf) / 1e6, 2), "MB")
    if png:
        out = os.path.join(SCRATCH, "render_" + docx_name[:8])
        tools_render.render(pdf, out, None, 0.9)
        print("  png:", out)
    return pdf, n


AI_NOTE = ("Edit so it matches exactly what you did, and add any AI-assistance disclosure your course requires.")


def add_toc(d, levels="1-2"):
    """Word table-of-contents field; filled in when Word exports the PDF (tools_render.to_pdf updates all fields)."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    p = d.d.add_paragraph()
    r = p.add_run()
    b = OxmlElement("w:fldChar")
    b.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = rf'TOC \o "{levels}" \h \z \u'
    sp = OxmlElement("w:fldChar")
    sp.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "Table of contents - updated when the document is opened in Word (F9) or exported to PDF."
    e = OxmlElement("w:fldChar")
    e.set(qn("w:fldCharType"), "end")
    for el in (b, it, sp, t, e):
        r._r.append(el)
