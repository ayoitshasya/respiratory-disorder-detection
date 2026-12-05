"""Task 21 - Excel workbook with every raw observation (one sheet per test), summary statistics as live formulas, failure log and the HW_not_run sheet.
Recalculated and saved once through Excel (COM) so the formula results are stored in the file."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa
import t10_data
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter as L
from openpyxl.worksheet.formula import ArrayFormula

NAVY = PatternFill("solid", fgColor="1F3A5F")
GREEN, RED, AMBER, GREY = (PatternFill("solid", fgColor=c) for c in ("D8F0D8", "F9D9D9", "FFF0C2", "EEEEEE"))
WHITE = Font(color="FFFFFF", bold=True)
thin = Side(style="thin", color="BBBBBB")


def header(ws, row, vals, widths=None):
    for i, v in enumerate(vals, 1):
        c = ws.cell(row=row, column=i, value=v)
        c.fill, c.font = NAVY, WHITE
        c.alignment = Alignment(wrap_text=True, vertical="center")
    if widths:
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[L(i)].width = w


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def put_csv(ws, path, start_row=1, numeric_from=0):
    rows = csv_rows(path)
    header(ws, start_row, rows[0])
    for r, row in enumerate(rows[1:], start_row + 1):
        for c, v in enumerate(row, 1):
            ws.cell(row=r, column=c, value=num(v) if c > numeric_from else v)
    return len(rows) - 1


wb = Workbook()
ws = wb.active
ws.title = "README"
ws["A1"] = "PulmoScan - Task 21 raw performance data"
ws["A1"].font = Font(size=14, bold=True)
lines = [f"Date of the measurements: {TODAY}.  Operator: Somin Shah (LY EXCP).  Document: Task21_Raw_Performance_Data.pdf (procedure, conditions, discussion of failures).",
         "All measurements were made on a PC with the project code (see sheet Environment). NOTHING here was measured on the PulmoScan board: the board does not exist yet (sheet HW_not_run).",
         "Statistics are live Excel formulas over the raw rows (MEDIAN, PERCENTILE.INC = numpy default, AVERAGE, MAX).",
         "Sheets: Coverage (23 Task 10 measures and their status) | Environment | SM6_parity (50 vectors) | DSP_timing (100) | Model_timing (2 x 100) | SM1_matrix (saved validation matrix) | "
         "API_latency_prototype / API_latency_final (raw) + API_summary (formulas) | API_invalid (both builds) | UI_timing | Failures | HW_not_run.",
         "Raw CSV copies are in logs/t21/. Scripts: source/t21_measure_sw.py, t21_measure_api.py, t21_measure_ui.py."]
for i, t in enumerate(lines, 3):
    ws.cell(row=i, column=1, value=t).alignment = Alignment(wrap_text=True, vertical="top")
ws.column_dimensions["A"].width = 150

# --------------------------------------------------------------------------------------------- Coverage
STATUS = {
    "HM-1": ("NOT RUN (no board)", "simulation: LTspice test 01 (V_min 3.293 V)"), "HM-2": ("NOT RUN (no board)", "simulation: test 01/02"), "HM-3": ("NOT RUN (no board)", "-"),
    "HM-4": ("NOT RUN (no board)", "simulation: test 03"), "HM-5": ("NOT RUN (no board)", "-"), "HM-6": ("NOT RUN (no casing)", "-"), "HM-7": ("NOT RUN (no board)", "model only"),
    "HM-8": ("NOT RUN (no board)", "-"), "HM-9": ("NOT RUN (no board)", "simulation: test 05 (598 ns)"), "HM-10": ("NOT RUN (no board)", "simulation: test 04b"),
    "HM-11": ("NOT RUN (no board, volunteers)", "synthetic PPG only (Task 15)"), "HM-12": ("PROXY ONLY (PC)", "sheets DSP_timing, Model_timing"), "HM-13": ("NOT RUN (no board)", "-"),
    "SM-1": ("SAVED RESULT (validation); test split NOT run", "sheet SM1_matrix"), "SM-2": ("SAVED RESULT", "sheet SM1_matrix"), "SM-3": ("SAVED RESULT", "sheet SM1_matrix"),
    "SM-4": ("NOT RE-RUN", "Brief Rev 2 values quoted"), "SM-5": ("NOT RUN (manifest not in repo)", "TC-07 earlier"), "SM-6": ("RUN", "sheet SM6_parity"), "SM-7": ("NOT RUN (no trained model)", "-"),
    "SM-8": ("RUN (Task 14) + PC latency", "sheet Model_timing"), "SM-9": ("RUN (prototype + corrected)", "sheets API_*"), "SM-10": ("PARTLY (timing only)", "sheet UI_timing; SUS not run")}
ws = wb.create_sheet("Coverage")
header(ws, 1, ["ID", "Measure", "Status", "Evidence", "Acceptance limit (Task 10)"], [8, 48, 38, 40, 90])
for r, m in enumerate(t10_data.M, 2):
    st, ev = STATUS[m["id"]]
    for c, v in enumerate([m["id"], m["title"], st, ev, m["accept"]], 1):
        ws.cell(row=r, column=c, value=v).alignment = Alignment(wrap_text=True, vertical="top")
    ws.cell(row=r, column=3).fill = RED if st.startswith("NOT") else (GREEN if st.startswith("RUN") or st.startswith("SAVED") else AMBER)

# --------------------------------------------------------------------------------------------- Environment
ws = wb.create_sheet("Environment")
env = jt("t21_environment.json")
header(ws, 1, ["Item", "Value"], [24, 120])
for r, (k, v) in enumerate(env.items(), 2):
    ws.cell(row=r, column=1, value=k)
    ws.cell(row=r, column=2, value=str(v))

# --------------------------------------------------------------------------------------------- SM6
ws = wb.create_sheet("SM6_parity")
n = put_csv(ws, T21 + r"\t21_sm6_parity.csv", numeric_from=2)
for i, w in enumerate([30, 28, 18, 20, 18, 18, 14, 22], 1):
    ws.column_dimensions[L(i)].width = w
ws["J1"], ws["K1"], ws["L1"] = "Summary (formulas)", "Value", "Limit"
for c in ("J1", "K1", "L1"):
    ws[c].fill, ws[c].font = NAVY, WHITE
last = n + 1
items = [("Mean MAE", f"=AVERAGE(C2:C{last})", "<= 0.05"), ("Max per-vector MAE", f"=MAX(C2:C{last})", "<= 0.05"), ("Max single error", f"=MAX(D2:D{last})", "<= 0.25"),
         ("Min % int8 identical", f"=MIN(E2:E{last})", "report"), ("Max int8 error [LSB]", f"=MAX(F2:F{last})", "<= 1 (design aim)"), ("Top-1 agreement [of 50]", f"=SUM(G2:G{last})", ">= 49")]
for r, (a, f, lim) in enumerate(items, 2):
    ws.cell(row=r, column=10, value=a)
    ws.cell(row=r, column=11, value=f)
    ws.cell(row=r, column=12, value=lim)
ws.column_dimensions["J"].width = 26
ws.column_dimensions["K"].width = 14

# --------------------------------------------------------------------------------------------- DSP + model timing
ws = wb.create_sheet("DSP_timing")
n = put_csv(ws, T21 + r"\t21_dsp_timing.csv", numeric_from=0)
for i, w in enumerate([10, 46, 24], 1):
    ws.column_dimensions[L(i)].width = w
header(ws, 1, ["repeat", "filtfilt+mel+z-score+int8, 3.072 s window [ms]", "filtfilt only [ms]", "", "Statistic", "Features [ms]", "filtfilt [ms]"])
ws.column_dimensions["E"].width = 20
for r, (nm, f) in enumerate([("n", "COUNT({c}2:{c}101)"), ("median", "MEDIAN({c}2:{c}101)"), ("95th percentile", "PERCENTILE({c}2:{c}101,0.95)"), ("min", "MIN({c}2:{c}101)"), ("max", "MAX({c}2:{c}101)"), ("mean", "AVERAGE({c}2:{c}101)"), ("sample SD", "STDEV({c}2:{c}101)")], 2):
    ws.cell(row=r, column=5, value=nm)
    ws.cell(row=r, column=6, value="=" + f.format(c="B"))
    ws.cell(row=r, column=7, value="=" + f.format(c="C"))
ws = wb.create_sheet("Model_timing")
n = put_csv(ws, T21 + r"\t21_model_timing.csv", numeric_from=1)
header(ws, 1, ["model", "repeat", "invoke latency [ms]", "", "Statistic", "L1 x0.5 [ms]", "B full [ms]"], [30, 8, 20, 3, 18, 14, 14])
for r, (nm, f) in enumerate([("n", "COUNT({c})"), ("median", "MEDIAN({c})"), ("95th percentile", "PERCENTILE({c},0.95)"), ("min", "MIN({c})"), ("max", "MAX({c})")], 2):
    ws.cell(row=r, column=5, value=nm)
    ws.cell(row=r, column=6, value="=" + f.format(c="C2:C101"))
    ws.cell(row=r, column=7, value="=" + f.format(c="C102:C201"))
ws["A204"] = "Rows 2-101 = L1 (untrained, 144 kB, 88.5 MMAC); rows 102-201 = model B (random weights, 534.5 kB, 346.9 MMAC). PC timings (i7-10750H, XNNPACK), NOT ESP32-S3."

# --------------------------------------------------------------------------------------------- SM1 matrix
ws = wb.create_sheet("SM1_matrix")
header(ws, 1, ["true \\ predicted", "Normal", "Crackle", "Wheeze", "Both", "support", "recall [%]"], [22, 10, 10, 10, 10, 10, 12])
mat = jt("t21_sm1_saved_matrix.json")["matrix"]
for i, nm in enumerate(["Normal", "Crackle", "Wheeze", "Both"]):
    r = i + 2
    ws.cell(row=r, column=1, value=nm)
    for j in range(4):
        ws.cell(row=r, column=2 + j, value=mat[i][j])
    ws.cell(row=r, column=6, value=f"=SUM(B{r}:E{r})")
    ws.cell(row=r, column=7, value=f"={L(2 + i)}{r}/F{r}*100")
rows = [("Sp = Normal recall [%]", "=B2/F2*100"), ("Se class-correct [%]", "=(C3+D4+E5)/(F3+F4+F5)*100"), ("Official ICBHI score (class-correct Se) [%]", "=(B8+B9)/2"),
        ("Se loose (any abnormal class) [%]", "=SUM(C3:E5)/SUM(F3:F5)*100"), ("Official score (loose Se) [%]", "=(B8+B11)/2"),
        ("Accuracy [%]", "=(B2+C3+D4+E5)/SUM(F2:F5)*100"),
        ("Macro mean Se_i [%]", "=AVERAGE(G2:G5)"), ("Macro mean Sp_i [%]", "=(SUM(F2:F5)-F2-(SUM(B2:B5)-B2))/(SUM(F2:F5)-F2)*0+AVERAGE((SUM(F2:F5)-F2-(SUM(B2:B5)-B2)+0)/(SUM(F2:F5)-F2))*100"),
        ]
# explicit macro formulas (Sp_i = TN/(TN+FP))
rows = rows[:6]
for r, (a, f) in enumerate(rows, 8):
    ws.cell(row=r, column=1, value=a)
    ws.cell(row=r, column=2, value=f)
ws["A15"] = "Macro mean Se_i [%]"
ws["B15"] = "=AVERAGE(G2:G5)"
ws["A16"] = "Macro mean Sp_i [%]"
sp_terms = []
for i in range(4):
    col = L(2 + i)
    tp = f"{col}{2 + i}"
    fn = f"(F{2 + i}-{tp})"
    fp = f"(SUM({col}2:{col}5)-{tp})"
    tn = f"(SUM(F2:F5)-{tp}-{fn}-{fp})"
    sp_terms.append(f"{tn}/({tn}+{fp})")
ws["B16"] = "=AVERAGE(" + ",".join(sp_terms) + ")*100"
ws["A17"] = "Macro one-vs-rest score [%]"
ws["B17"] = "=(B15+B16)/2"
ws["A19"] = "Source: tests/TC-01_to_TC-04_confusion_matrix.png (Sem 6 model, 63 frames, validation, 799 cycles). Saved result, not re-measured. Brief Rev 2 states 50.53 % official for this model: not reproducible from this matrix."
ws.column_dimensions["A"].width = 46
ws.column_dimensions["B"].width = 14

# --------------------------------------------------------------------------------------------- API raw + summary
for tag in ("prototype", "final"):
    ws = wb.create_sheet(f"API_latency_{tag}")
    put_csv(ws, T21 + rf"\t21_api_latency_{tag}.csv", numeric_from=1)
    for i, w in enumerate([26, 24, 14, 12], 1):
        ws.column_dimensions[L(i)].width = w
    # latency column is col C (3) but 'case' is text: re-type column C numeric, D numeric
    for r in range(2, ws.max_row + 1):
        ws.cell(row=r, column=2).value = str(ws.cell(row=r, column=2).value)
ws = wb.create_sheet("API_summary")
header(ws, 1, ["Endpoint (valid input)", "build", "n", "median [ms]", "95th percentile [ms]", "max [ms]", "non-2xx"], [28, 12, 8, 14, 20, 12, 10])
eps = ["GET /api/health", "GET /api/sessions (list)", "GET /api/sessions/<id>", "POST /api/sessions", "POST /api/predict", "POST /api/visualize"]
r = 2
for tag in ("prototype", "final"):
    sheet = f"API_latency_{tag}"
    nrows = len(csv_rows(T21 + rf"\t21_api_latency_{tag}.csv"))
    for ep in eps:
        rng_a, rng_c, rng_d = f"{sheet}!$A$2:$A${nrows}", f"{sheet}!$C$2:$C${nrows}", f"{sheet}!$D$2:$D${nrows}"
        ws.cell(row=r, column=1, value=ep)
        ws.cell(row=r, column=2, value=tag)
        ws.cell(row=r, column=3, value=f'=COUNTIF({rng_a},A{r})')
        for col, expr in ((4, f"MEDIAN(IF({rng_a}=A{r},{rng_c}))*1000"), (5, f"PERCENTILE(IF({rng_a}=A{r},{rng_c}),0.95)*1000"), (6, f"MAX(IF({rng_a}=A{r},{rng_c}))*1000")):
            ref = f"{L(col)}{r}"
            ws[ref] = ArrayFormula(ref, "=" + expr)
        ws.cell(row=r, column=7, value=f'=COUNTIFS({rng_a},A{r},{rng_d},">=300")')
        r += 1
ws["A15"] = "Limit (Task 10 SM-9): p95 <= 3000 ms; no error on valid input."

# --------------------------------------------------------------------------------------------- API invalid
ws = wb.create_sheet("API_invalid")
rows = csv_rows(T21 + r"\t21_api_invalid_prototype.csv")
header(ws, 1, ["build"] + rows[0], [11, 16, 28, 7, 12, 12, 10, 12, 10, 90])
r = 2
for tag in ("prototype", "final"):
    for row in csv_rows(T21 + rf"\t21_api_invalid_{tag}.csv")[1:]:
        vals = [tag] + row
        for c, v in enumerate(vals, 1):
            ws.cell(row=r, column=c, value=v if c in (1, 2, 3, 5, 6, 10) else num(v))
        ok = str(row[3]) == str(row[4]) or (row[1] == "50 MB .wav" and str(row[4]) in ("413", "EXC ConnectionError"))
        ws.cell(row=r, column=6).fill = GREEN if ok else RED
        r += 1

# --------------------------------------------------------------------------------------------- UI
ws = wb.create_sheet("UI_timing")
put_csv(ws, T21 + r"\t21_ui_timing_final.csv", numeric_from=1)
for i, w in enumerate([44, 8, 40, 26, 20], 1):
    ws.column_dimensions[L(i)].width = w
ws["G1"], ws["H1"], ws["I1"] = "Statistic", "Page load DCL [ms]", "Upload -> spectrogram [ms]"
for c in ("G1", "H1", "I1"):
    ws[c].fill, ws[c].font = NAVY, WHITE
for r, (nm, f) in enumerate([("median", "MEDIAN({c})"), ("95th percentile", "PERCENTILE({c},0.95)"), ("min", "MIN({c})"), ("max", "MAX({c})")], 2):
    ws.cell(row=r, column=7, value=nm)
    ws.cell(row=r, column=8, value="=" + f.format(c="C2:C11"))
    ws.cell(row=r, column=9, value="=" + f.format(c="C12:C21"))
ws.column_dimensions["G"].width = 18
ws.column_dimensions["H"].width = 20
ws.column_dimensions["I"].width = 26

# --------------------------------------------------------------------------------------------- Failures
ws = wb.create_sheet("Failures")
header(ws, 1, ["#", "What failed / was found", "Where", "Action / status"], [6, 110, 18, 60])
F = [("F1", "/api/predict answered 200 model_pending to invalid requests (12 of 15 trials)", "SM-9 prototype", "Fixed (Task 31)"),
     ("F2", "/api/visualize answered 500 with Python traceback in the body for empty/corrupt WAV (6 of 15)", "SM-9 prototype", "Fixed (Task 31)"),
     ("F3", "uploads stored under the client's file name (collision / deletion race)", "code review", "Fixed"),
     ("F4", "no Flask-level upload size limit; oversize request only dropped by the server", "SM-9", "Fixed (413 JSON)"),
     ("F5", "saved matrix official score 41.96 % != 50.53 % (brief); README Normal recall 97 % != 52.2 %", "SM-1", "Open"),
     ("F6", "model B 346.9 MMAC > 100 MMAC limit", "SM-8", "Open"),
     ("F7", "app.py 126-frame SE model vs firmware 192-frame model", "code review", "Open"),
     ("F8", "first SM-9 run discarded: unread stdout pipe blocked the server (harness bug), results thrown away and run repeated", "harness", "Fixed in script"),
     ("F9", "HM-1..HM-13, SM-4, SM-5, SM-7, test-split SM-1, SUS part of SM-10 not run", "-", "Open")]
for r, row in enumerate(F, 2):
    for c, v in enumerate(row, 1):
        ws.cell(row=r, column=c, value=v).alignment = Alignment(wrap_text=True, vertical="top")

# --------------------------------------------------------------------------------------------- HW_not_run
ws = wb.create_sheet("HW_not_run")
header(ws, 1, ["ID", "Measure", "Blocking item", "Instrument (Task 10)", "Expected from simulation / model", "Acceptance limit", "Bench value (to fill)", "Date", "Pass / fail"], [8, 36, 22, 44, 40, 60, 16, 12, 10])
EXP = {"HM-1": "3.293 V, ripple <= 35 mVpp (LTspice 01)", "HM-2": "V_min 3.29 V (LTspice 01)", "HM-3": "-91 dBFS(A) mic floor (datasheet)", "HM-4": "0.33 mVpp, margin 44.7 dB (LTspice 03)",
       "HM-5": "<= 500 ppm, 0 dropouts (design)", "HM-6": "<= 6 dB deviation (design target)", "HM-7": "52-54 mA average, 8.6 h with 500 mAh cell (model, Task 19)", "HM-8": "0.79 A (BQ24074 settings)",
       "HM-9": "598 ns at 4.7 kOhm (LTspice 05)", "HM-10": "V_DS(on) ~ 0 mV (LTspice 04b)", "HM-11": "-", "HM-12": "model B 2.3 s at 150 MMAC/s (assumption), L1 0.59 s", "HM-13": "50 kB/s (estimate)"}
r = 2
for m in t10_data.M:
    if m["id"].startswith("HM"):
        blocking = {"HM-6": "printed casing + phantom", "HM-11": "board + reference oximeter + volunteers", "HM-12": "board + ESP-IDF build"}.get(m["id"], "assembled board")
        for c, v in enumerate([m["id"], m["title"], blocking, m["tool"], EXP[m["id"]], m["accept"], "", "", ""], 1):
            ws.cell(row=r, column=c, value=v).alignment = Alignment(wrap_text=True, vertical="top")
        r += 1

wb.save(EX + r"\Task21_Raw_Performance_Data.xlsx")

# recalculate once with Excel so the stored file holds the formula results, and report errors
import win32com.client
xl = win32com.client.DispatchEx("Excel.Application")
xl.Visible = False
xl.DisplayAlerts = False
try:
    book = xl.Workbooks.Open(EX + r"\Task21_Raw_Performance_Data.xlsx")
    book.Application.CalculateFull()
    errs = []
    for sh in book.Worksheets:
        ur = sh.UsedRange
        vals = ur.Value
        if vals is None:
            continue
        for i, row in enumerate(vals if isinstance(vals, tuple) else [[vals]], 1):
            for j, v in enumerate(row if isinstance(row, tuple) else [row], 1):
                if isinstance(v, int) and v < -2146826000:
                    errs.append((sh.Name, i, j, v))
    print("excel formula errors:", errs[:10], len(errs))
    for nm, rng in (("SM6_parity", "K2:K7"), ("DSP_timing", "E2:G8"), ("SM1_matrix", "A8:B17"), ("API_summary", "A2:G13"), ("UI_timing", "G2:I5")):
        v = book.Worksheets(nm).Range(rng).Value
        print(nm)
        for row in v:
            print("   ", [round(x, 4) if isinstance(x, float) else x for x in row])
    book.Save()
    book.Close(False)
finally:
    xl.Quit()
print("workbook written")
