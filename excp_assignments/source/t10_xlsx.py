"""Builds Task10_Data_Recording_Template.xlsx from t10_data.M (formulas compute results and PASS/FAIL)."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter as L
from openpyxl.formatting.rule import CellIsRule
import t10_data as T

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
OUT = EX + r"\Task10_Data_Recording_Template.xlsx"
ROWS = 20
HDR = PatternFill("solid", fgColor="1F3A5F")
INP = PatternFill("solid", fgColor="FFFBE6")
CAL = PatternFill("solid", fgColor="EAF1FB")
thin = Side(style="thin", color="BBBBBB")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
WH = Font(color="FFFFFF", bold=True)

wb = Workbook()
ws = wb.active
ws.title = "README"
lines = ["PulmoScan \u2013 experimental data-recording template (Task 10)", "",
         "How to use", "1. Fill the Run_Log sheet once per session (date, operator, board ID, firmware commit, model version, instruments).",
         "2. Open the sheet of the measure you are running (HM-x = hardware, SM-x = software). Yellow cells are for raw readings; blue cells are calculated.",
         "3. Results, PASS/FAIL and the per-sheet verdict are computed automatically from the acceptance thresholds in the protocol.",
         "4. Never overwrite a raw reading: strike through, add a new row and explain in Notes. Deviations from the protocol go in the Deviation column of Run_Log.",
         "5. The Summary sheet collects the verdicts. Save a dated copy after every session and keep the original raw files (WAV, scope screenshots) next to it.",
         "", "Colour code: yellow = enter data \u00b7 blue = formula \u00b7 green PASS \u00b7 red FAIL", "Units are in the column headers. Thresholds are the ones printed in the protocol (Task10_Experimental_Test_Protocol.docx)."]
for i, t in enumerate(lines, 1):
    ws.cell(i, 1, t)
ws["A1"].font = Font(size=14, bold=True)
ws["A3"].font = Font(bold=True)
ws.column_dimensions["A"].width = 130

lg = wb.create_sheet("Run_Log")
heads = ["Session ID", "Date", "Start time", "Operator", "Board / unit ID", "Hardware rev", "Firmware commit", "Model version / checkpoint", "Ambient T [\u00b0C]", "Humidity [%]",
         "Instruments + calibration dates", "Measures run (IDs)", "Deviation from protocol", "Raw-data folder / SHA-256"]
for c, h in enumerate(heads, 1):
    x = lg.cell(1, c, h)
    x.fill, x.font, x.alignment, x.border = HDR, WH, Alignment(wrap_text=True, vertical="center"), BOX
    lg.column_dimensions[L(c)].width = 22
for r in range(2, 32):
    for c in range(1, len(heads) + 1):
        lg.cell(r, c).fill = INP
        lg.cell(r, c).border = BOX
lg.row_dimensions[1].height = 34

verdict_cells = {}
for m in T.M:
    s = wb.create_sheet(m["id"])
    nraw = len(m["raw"])
    checks = m["checks"]
    meta = [("Measure", f'{m["id"]} \u2013 {m["title"]}'), ("Objective", m["objective"]), ("Equipment / tool", m["tool"]), ("Input", m["input"]), ("Test condition", m["condition"]),
            ("Sample size / trials", m["n"]), ("Unit", m["unit"]), ("Calculation", m["calc"]), ("Acceptance", m["accept"])]
    for i, (k, v) in enumerate(meta, 1):
        s.cell(i, 1, k).font = Font(bold=True)
        s.cell(i, 2, v)
        s.merge_cells(start_row=i, start_column=2, end_row=i, end_column=2 + nraw + 2 * len(checks))
        s.cell(i, 2).alignment = Alignment(wrap_text=True, vertical="top")
        s.row_dimensions[i].height = 15 if len(v) < 110 else (30 if len(v) < 220 else 45)
    s["B1"].font = Font(bold=True, size=12)
    hr = 11
    cols = ["Trial", "Date / time"] + m["raw"]
    for ch in checks:
        cols += [f'{ch["name"]} [{ch["unit"]}]' if ch["unit"] else ch["name"]]
        if ch["kind"] != "report":
            cols += ["Pass?"]
    cols += ["Notes"]
    for c, h in enumerate(cols, 1):
        x = s.cell(hr, c, h)
        x.fill, x.font, x.alignment, x.border = HDR, WH, Alignment(wrap_text=True, vertical="center", horizontal="center"), BOX
        s.column_dimensions[L(c)].width = 18 if c > 2 else (8 if c == 1 else 17)
    s.row_dimensions[hr].height = 44
    s.column_dimensions[L(len(cols))].width = 34
    r0, r1 = hr + 1, hr + ROWS
    pass_cols, res_cols = [], []
    for r in range(r0, r1 + 1):
        s.cell(r, 1, r - r0 + 1)
        for c in range(1, len(cols) + 1):
            s.cell(r, c).border = BOX
        for c in range(2, 3 + nraw):
            s.cell(r, c).fill = INP
        s.cell(r, len(cols)).fill = INP
        col = 3 + nraw
        letters = {f"c{i}": L(3 + i) for i in range(nraw)}
        rng = f"{L(3)}{r}:{L(2 + nraw)}{r}"
        for ch in checks:
            f = ch["f"].format(r=r, **letters)[1:]
            s.cell(r, col, f'=IF(COUNTA({rng})<{nraw},"",{f})')
            s.cell(r, col).fill = CAL
            s.cell(r, col).number_format = "0.000"
            rc = f"{L(col)}{r}"
            if r == r0:
                res_cols.append(L(col))
            col += 1
            if ch["kind"] != "report":
                k = ch["kind"]
                if k == "max":
                    cond = f'{rc}<={ch["a"]}'
                elif k == "min":
                    cond = f'{rc}>={ch["a"]}'
                elif k == "range":
                    cond = f'AND({rc}>={ch["a"]},{rc}<={ch["b"]})'
                else:
                    cond = f"{rc}=0"
                s.cell(r, col, f'=IF({rc}="","",IF({cond},"PASS","FAIL"))')
                s.cell(r, col).fill = CAL
                s.cell(r, col).alignment = Alignment(horizontal="center")
                if r == r0:
                    pass_cols.append(L(col))
                col += 1
    # statistics block
    sr = r1 + 2
    for j, (lab, fn) in enumerate((("Mean", "AVERAGE"), ("SD (sample)", "STDEV"), ("Min", "MIN"), ("Max", "MAX"))):
        s.cell(sr + j, 2, lab).font = Font(bold=True)
        for rc_ in res_cols:
            s[f"{rc_}{sr + j}"] = f'=IFERROR({fn}({rc_}{r0}:{rc_}{r1}),"")'
            s[f"{rc_}{sr + j}"].number_format = "0.000"
            s[f"{rc_}{sr + j}"].fill = CAL
    vr = sr + 5
    s.cell(vr, 2, "VERDICT").font = Font(bold=True, size=12)
    if pass_cols:
        fails = "+".join(f'COUNTIF({pc}{r0}:{pc}{r1},"FAIL")' for pc in pass_cols)
        passes = "+".join(f'COUNTIF({pc}{r0}:{pc}{r1},"PASS")' for pc in pass_cols)
        s.cell(vr, 3, f'=IF(({fails})>0,"FAIL",IF(({passes})=0,"not run","PASS"))')
    else:
        s.cell(vr, 3, "report only")
    s.cell(vr, 3).font = Font(bold=True, size=12)
    verdict_cells[m["id"]] = f"'{m['id']}'!C{vr}"
    green = PatternFill("solid", bgColor="C6EFCE", fgColor="C6EFCE")
    red = PatternFill("solid", bgColor="FFC7CE", fgColor="FFC7CE")
    rng_all = f"A{r0}:{L(len(cols))}{r1}"
    s.conditional_formatting.add(rng_all, CellIsRule(operator="equal", formula=['"PASS"'], fill=green))
    s.conditional_formatting.add(rng_all, CellIsRule(operator="equal", formula=['"FAIL"'], fill=red))
    s.conditional_formatting.add(f"C{vr}", CellIsRule(operator="equal", formula=['"PASS"'], fill=green))
    s.conditional_formatting.add(f"C{vr}", CellIsRule(operator="equal", formula=['"FAIL"'], fill=red))
    s.freeze_panes = s.cell(hr + 1, 3)

sm = wb.create_sheet("Summary", 2)
for c, h in enumerate(["ID", "Measure", "Domain", "Acceptance (short)", "Verdict", "Session ID", "Remarks"], 1):
    x = sm.cell(1, c, h)
    x.fill, x.font, x.border = HDR, WH, BOX
for i, m in enumerate(T.M, 2):
    sm.cell(i, 1, m["id"])
    sm.cell(i, 2, m["title"])
    sm.cell(i, 3, "Hardware" if m["domain"] == "HW" else "Software")
    sm.cell(i, 4, m["accept"])
    sm.cell(i, 5, "=" + verdict_cells[m["id"]])
    for c in range(1, 8):
        sm.cell(i, c).border = BOX
        sm.cell(i, c).alignment = Alignment(wrap_text=True, vertical="top")
    sm.cell(i, 6).fill = INP
    sm.cell(i, 7).fill = INP
for col, w in zip("ABCDEFG", (8, 42, 11, 80, 12, 14, 36)):
    sm.column_dimensions[col].width = w
n = len(T.M) + 1
sm.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="equal", formula=['"PASS"'], fill=PatternFill("solid", bgColor="C6EFCE", fgColor="C6EFCE")))
sm.conditional_formatting.add(f"E2:E{n}", CellIsRule(operator="equal", formula=['"FAIL"'], fill=PatternFill("solid", bgColor="FFC7CE", fgColor="FFC7CE")))
sm.cell(n + 2, 2, "Measures with verdict PASS").font = Font(bold=True)
sm.cell(n + 2, 5, f'=COUNTIF(E2:E{n},"PASS")&" / "&COUNTA(A2:A{n})')
sm.cell(n + 3, 2, "Measures with verdict FAIL").font = Font(bold=True)
sm.cell(n + 3, 5, f'=COUNTIF(E2:E{n},"FAIL")')
wb.save(OUT)
print("saved", OUT, len(T.M), "measures")
