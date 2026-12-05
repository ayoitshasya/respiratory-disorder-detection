"""Build the final B.Tech project report (Somaiya Vidyavihar University format).

    python t_final_report.py            -> ../PulmoScan_Final_Project_Report.docx   (then run fr_word_export.ps1 -Update to fill TOC / lists and export the PDF)

Two passes: the first collects caption numbers, the second writes the document with all cross-references resolved.
Content comes from the task documents (via fr_src / fr_blocks), the Sem 7 brief and the ESP32 proof-of-concept report, plus text written for this report.
"""
import os, sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fr_bib, fr_front, fr_ch1, fr_ch2, fr_ch3a, fr_ch3b, fr_ch45, fr_app, fr_figs
from fr_lib import Report

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, '..', 'assets', 'final')
OUT = os.path.join(HERE, '..', 'PulmoScan_Final_Project_Report.docx')
DEPT = 'Electronics and Computer Engineering'
BATCH = '2023-27'


def build(xmap):
    r = Report(xmap, dept=DEPT, batch=BATCH)
    r.bibdb = {k: fr_bib.entry(k) for k in fr_bib.KEYS}
    # ---- front matter
    fr_front.title_page(r, os.path.join(ASSETS, 'somaiya_logo_top.png'), os.path.join(ASSETS, 'somaiya_logo_kjsce.png'))
    r.new_section('lowerRoman', 2)
    fr_front.certificates(r)
    fr_front.abstract(r)
    fr_front.contents(r)
    fr_front.nomenclature(r)
    # ---- body
    r.new_section('decimal', 1)
    fr_ch1.build(r)
    fr_ch2.build(r)
    fr_ch3a.build(r)
    fr_ch3b.build(r)
    fr_ch45.build4(r)
    fr_ch45.build5(r)
    r.unnumbered_chapter('Bibliography')
    r.para('References are numbered in order of first citation. Every entry was checked against a Crossref or arXiv record; the review of Chapter 2 cites all 40 papers of the comparison.', size=11, italic=True)
    r.bibliography(r.bibdb)
    fr_app.build(r)
    fr_app.acknowledgements(r)
    return r


def main():
    r1 = build({})
    r2 = build(r1.newmap)
    unresolved = [k for k in r2.xmap if False]
    r2.save(OUT)
    print('saved', OUT)
    print('captions', len(r2.newmap), ' citations', len(r2.cite_order))
    unused = [k for k in fr_bib.KEYS if k not in r2.cite_order]
    print('bibliography entries not cited (dropped):', unused)
    import re
    from docx import Document
    d = Document(OUT)
    txt = '\n'.join(p.text for p in d.paragraphs) + '\n'.join(c.text for t in d.tables for row in t.rows for c in row.cells)
    print('unresolved refs (??):', txt.count('??'))
    for m in re.finditer(r'.{50}\?\?.{30}', txt):
        print('   ', m.group(0).replace('\n', ' '))


if __name__ == '__main__':
    main()
