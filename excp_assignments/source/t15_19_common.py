"""Shared helpers for the Task 15-19 documents: code blocks, file inventories, facts read from the real logs."""
import csv
import json
import math
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(__file__))
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Pt, RGBColor
import docx_lib
from docx_lib import Doc, set_cell_bg, set_cell_margins

ROOT = r"D:\respiratory-disorder-detection-main"
EX = ROOT + r"\excp_assignments"
SYS = EX + r"\system"
A = EX + r"\assets"
LOGS = EX + r"\logs"
BACKEND = ROOT + r"\respiratory-dashboard\backend"
FRONT = ROOT + r"\respiratory-dashboard\frontend\src"


def code(d, text, size=7.2, caption=None, max_lines=None):
    """monospace code block in a shaded single-cell table (one paragraph per line, no spacing)."""
    lines = text.rstrip("\n").split("\n")
    if max_lines:
        lines = lines[:max_lines]
    if caption:
        cp = d.d.add_paragraph()
        r = cp.add_run(caption)
        r.bold = True
        r.font.size = Pt(d.base - 1)
        r.font.color.rgb = docx_lib.NAVY
        cp.paragraph_format.keep_with_next = True
        cp.paragraph_format.space_after = Pt(2)
    t = d.d.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    c = t.rows[0].cells[0]
    set_cell_bg(c, "F6F8FA")
    set_cell_margins(c, 60, 60, 100, 100)
    c.paragraphs[0].text = ""
    for i, ln in enumerate(lines):
        para = c.paragraphs[0] if i == 0 else c.add_paragraph()
        para.paragraph_format.space_after = Pt(0)
        para.paragraph_format.line_spacing = 1.0
        run = para.add_run(ln.replace("\t", "    ") if ln else " ")
        run.font.name = "Consolas"
        run._element.rPr.rFonts.set(docx_lib.qn("w:eastAsia"), "Consolas")
        run.font.size = Pt(size)
    d.d.add_paragraph().paragraph_format.space_after = Pt(3)


def loc(path):
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def read(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def excerpt(path, start, end=None, strip_blank=False):
    """text from the first line containing `start` up to (excluding) the first later line containing `end`."""
    lines = read(path).split("\n")
    i = next(k for k, l in enumerate(lines) if start in l)
    j = len(lines)
    if end:
        j = next((k for k, l in enumerate(lines) if k > i and end in l), len(lines))
    out = lines[i:j]
    return "\n".join(l for l in out if l.strip()) if strip_blank else "\n".join(out)


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def net_lengths():
    sys.path.insert(0, SYS + r"\pcb")
    d = pickle.load(open(SYS + r"\pcb\out\board.pkl", "rb"))
    out = {}
    for t in d["tracks"]:
        out[t["net"]] = out.get(t["net"], 0.0) + sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(t["pts"], t["pts"][1:]))
    return out, d


def placement_rows():
    with open(SYS + r"\pcb\out\placement.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# the document helper only understands **bold**; remove stray backticks used for commands
_orig_runs = Doc._runs


def _runs_nobt(self, para, text, *a, **k):
    return _orig_runs(self, para, text.replace("`", ""), *a, **k)


Doc._runs = _runs_nobt
