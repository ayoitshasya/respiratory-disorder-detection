"""Export .docx -> .pdf with Microsoft Word (COM) and render pages to PNG for visual checking.
usage: python tools_render.py <file.docx> [--pages 1,2,3] [--no-png]"""
import sys, os
import win32com.client
import fitz


def to_pdf(docx):
    docx = os.path.abspath(docx)
    pdf = os.path.splitext(docx)[0] + ".pdf"
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(docx, ReadOnly=True)
        doc.Fields.Update()
        doc.ExportAsFixedFormat(pdf, 17)       # wdExportFormatPDF
        n = doc.ComputeStatistics(2)           # wdStatisticPages
        doc.Close(False)
    finally:
        word.Quit()
    return pdf, n


def render(pdf, outdir, pages=None, zoom=1.1):
    os.makedirs(outdir, exist_ok=True)
    for f in os.listdir(outdir):
        if f.endswith('.png'):
            os.remove(os.path.join(outdir, f))
    d = fitz.open(pdf)
    out = []
    for i, pg in enumerate(d, 1):
        if pages and i not in pages:
            continue
        pix = pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        p = os.path.join(outdir, f"p{i:02d}.png")
        pix.save(p)
        out.append(p)
    return out


if __name__ == "__main__":
    f = sys.argv[1]
    pages = None
    if "--pages" in sys.argv:
        pages = [int(x) for x in sys.argv[sys.argv.index("--pages") + 1].split(",")]
    pdf, n = to_pdf(f)
    print("PDF:", pdf, "pages:", n)
    if "--no-png" not in sys.argv:
        scratch = r"C:\Users\somin\AppData\Local\Temp\claude\d--respiratory-disorder-detection-main\7ce0b09f-a2ae-44f3-aae5-8cf507a42a11\scratchpad\render_" + os.path.basename(f)[:6]
        for p in render(pdf, scratch, pages):
            print(p)
