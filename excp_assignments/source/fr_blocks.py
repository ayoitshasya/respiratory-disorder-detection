"""Block extractor for the final report: reads a task .docx and returns a normalised list of blocks.

Block kinds
  ('h', level, text)                      heading (numeric prefix removed)
  ('p', style, runs)                      paragraph; style in Normal | List Bullet | List Number; runs = [(text, bold, italic, sup, sub, mono)]
  ('cap', kind, old_label, text)          caption of a table ('table') or figure ('fig')
  ('img', bytes, width_in)                picture
  ('tbl', rows)                           table; rows = list of list of str (merged cells de-duplicated)
  ('note', text)                          single-cell table (call-out box)
"""
import re
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

CAP_RE = re.compile(r'^(Table|Fig\.|Figure)\s*([0-9A-Za-z]+[.\-–][0-9A-Za-z]+|[0-9]+)\.?\s*(.*)$', re.S)
NUM_PREFIX = re.compile(r'^\s*(Part\s+[A-Z]\s+|Appendix\s+[A-Z]\.?\s+|(?!O\d)[A-Z]?\d+(\.\d+)*\.?\s+)')
EMU_IN = 914400.0
NS_A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
NS_R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
NS_WP = '{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}'


def _runs(p):
    out = []
    for r in p.runs:
        t = r.text
        if not t:
            continue
        f = r.font
        mono = bool(f.name and f.name.lower() in ('consolas', 'courier new', 'cascadia mono', 'lucida console'))
        out.append((t, bool(r.bold), bool(r.italic), bool(f.superscript), bool(f.subscript), mono))
    return out


def _images(p, doc):
    res = []
    for blip in p._element.iter(NS_A + 'blip'):
        rid = blip.get(NS_R + 'embed')
        if not rid:
            continue
        part = doc.part.related_parts[rid]
        width = None
        node = blip
        # climb to the drawing to find the extent
        el = blip
        while el is not None and el.tag not in (NS_WP + 'inline', NS_WP + 'anchor'):
            el = el.getparent()
        if el is not None:
            ext = el.find(NS_WP + 'extent')
            if ext is not None:
                width = int(ext.get('cx')) / EMU_IN
        res.append((part.blob, width))
    return res


def extract(path):
    doc = Document(path)
    blocks = []
    body = doc.element.body
    for ch in body.iterchildren():
        if ch.tag.endswith('}p'):
            p = Paragraph(ch, doc)
            for blob, w in _images(p, doc):
                blocks.append(('img', blob, w))
            text = p.text.strip()
            if not text:
                continue
            sname = p.style.name
            if sname.startswith('Heading'):
                lvl = int(sname.split()[-1])
                blocks.append(('h', lvl, NUM_PREFIX.sub('', text, count=1).strip()))
                continue
            if sname.startswith('toc'):
                continue
            m = CAP_RE.match(text)
            if m and len(text) < 300 and (p.runs and (p.runs[0].bold or p.runs[0].italic)):
                kind = 'table' if m.group(1) == 'Table' else 'fig'
                blocks.append(('cap', kind, f"{m.group(1)} {m.group(2)}", m.group(3).strip()))
                continue
            style = sname if sname in ('List Bullet', 'List Number') else 'Normal'
            blocks.append(('p', style, _runs(p)))
        elif ch.tag.endswith('}tbl'):
            t = Table(ch, doc)
            rows = []
            for r in t.rows:
                seen, cells = [], []
                for c in r.cells:
                    if c._tc in seen:
                        continue
                    seen.append(c._tc)
                    cells.append(c.text.strip())
                rows.append(cells)
            if len(rows) >= 1 and all(len(r) == 1 for r in rows):
                blocks.append(('note', '\n'.join(r[0] for r in rows)))
            else:
                blocks.append(('tbl', rows))
    return blocks


def outline(blocks):
    for i, b in enumerate(blocks):
        if b[0] == 'h':
            print(f"{i:4d} {'  ' * (b[1] - 1)}H{b[1]} {b[2][:90]}")
        elif b[0] == 'cap':
            print(f"{i:4d}      [{b[1]}] {b[2]} {b[3][:70]}")
        elif b[0] == 'img':
            print(f"{i:4d}      [IMG {b[2] and round(b[2], 1)}in]")
        elif b[0] == 'tbl':
            print(f"{i:4d}      [TBL {len(b[1])}x{len(b[1][0])}] {' | '.join(b[1][0])[:80]}")
        elif b[0] == 'note':
            print(f"{i:4d}      [NOTE] {b[1][:80]}")


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    outline(extract(sys.argv[1]))
