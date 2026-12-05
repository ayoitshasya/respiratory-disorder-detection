"""Task 22 - Results graphs and calculations (Word/PDF) + Task22_Calculation_Workbook.xlsx (editable budget calculation).
All numbers come from logs/t22_results.json (written by t22_calc.py from the Task 21 raw data)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa

R = jload(LOGS + r"\t22_results.json")
sm6, dsp, tf, api, inv, clf, bud, ui = R["sm6"], R["dsp"], R["tflite_pc"], R["api"], R["invalid"], R["clf"], R["budget"], R["ui"]
B, L1, L2, L3, A63 = (bud["models"][k] for k in ("B 192f  (Rev A, adopted)", "L1 192f width x0.5", "L2 192f width x0.5, separable conv", "L3 192f width x0.25", "A  63f  (Sem6 reference)"))
sw = jt("t21_sw_summary.json")

d = Doc(22, "Results graphs and calculations")
d.cover(
    "Results graphs and calculations",
    ["Turn the measured data into numbered tables, graphs and figures. Calculate the selected performance values; label units and test conditions. Describe the observed results without unsupported claims.",
     "Submit a results-section PDF, the calculation method and the underlying data."],
    "Results section (this PDF) · calculation method (§2, source/t22_calc.py) · underlying data (Task21_Raw_Performance_Data.xlsx, logs/t21/*.csv, logs/t22_results.json) · Task22_Calculation_Workbook.xlsx (editable budget calculation with live formulas).",
    ["Somin Shah (LY EXCP) – hardware-side member. I chose the performance quantities, wrote the calculation script that derives every number below from the raw data of Task 21, drew the figures, and checked that the Excel formulas reproduce the script (they agree to the printed precision). "
     "The model-quality numbers of Sem 6/7 were produced by the ML members and are used here as recorded. [" + AI_NOTE + "]",
     "Hardware performance values (voltage, current, noise, run-time, ESP32-S3 timing) are **not** in this section because no board has been built; section 6 says exactly which quantities are missing."],
    files="source/t22_calc.py, t22_doc.py · assets/fig22_*.png · logs/t22_results.json · Task22_Calculation_Workbook.xlsx")

d.h1("1  Overview of the results")
d.p(f"All measurements were made on one PC on {TODAY} (conditions: Task 21 §2). **Test conditions are repeated under every table.** Quantities, their units and whether they were measured today, read back from an earlier result, or calculated from an assumption:")
rows = [["Quantity", "Value", "Unit", "Origin"],
        ["Firmware vs Python feature error, mean MAE over 50 vectors", f"{sm6['mae']['mean']:.1e}", "z-score units", "measured today (PC)"],
        ["Firmware vs Python feature error, worst single element", f"{sm6['worst_maxerr']:.4f}", "z-score units", "measured today (PC)"],
        ["Feature chain, 3.072 s window (median, n = 100)", f"{dsp['feat']['median']:.2f}", "ms", "measured today (PC, not ESP32-S3)"],
        ["TFLite int8 inference, L1 / B (median, n = 100)", f"{tf['L1']['median']:.1f} / {tf['B']['median']:.1f}", "ms", "measured today (PC, not ESP32-S3)"],
        ["Compute of model B / L1", f"{B['mmac']:.1f} / {L1['mmac']:.1f}", "MMAC per window", "measured in Task 14 (TFLite conversion)"],
        ["Real-time duty of B / L1 at 150 MMAC/s, 0.15 s DSP, 1.536 s cadence", f"{B['duty_total'] * 100:.0f} / {L1['duty_total'] * 100:.0f}", "%", "**calculated from assumed throughput**"],
        ["API latency /api/visualize (median / p95, corrected build)", f"{api['final']['POST /api/visualize']['median'] * 1000:.0f} / {api['final']['POST /api/visualize']['p95'] * 1000:.0f}", "ms", "measured today (localhost)"],
        ["Invalid uploads answered as documented (prototype → corrected)", f"{inv['prototype']['as_documented']} → {inv['final']['as_documented']} of 30", "trials", "measured today"],
        ["Official ICBHI score, saved validation matrix (63 frames)", f"{clf['official_strict'] * 100:.2f}", "%", "computed from a saved matrix"],
        ["Macro one-vs-rest score, same matrix", f"{clf['macro'] * 100:.2f}", "%", "computed from a saved matrix"],
        ["Official score Sem 7 Arm B (192 frames, 3 seeds)", "53.86 ± 0.34", "%", "quoted from Brief Rev 2 (validation)"]]
d.table(rows, [7.8, 3.0, 2.6, 3.8], caption="Headline quantities", size=7.8, align=["l", "r", "l", "l"])

# ================================================================================ 2 method
d.h1("2  Calculation method")
d.p("Each formula below is implemented once in source/t22_calc.py and, for the quantities that matter most, as a live formula in the Excel workbooks (which were recalculated in Excel and agree with the script).")
rows = [["Quantity", "Formula", "Notes"],
        ["Median, 95th percentile", "numpy.percentile(x, q), linear interpolation between order statistics = Excel MEDIAN / PERCENTILE.INC", "n stated in every table; with n = 30 the p95 rests on the two largest values"],
        ["Feature error (SM-6)", "e = |F_C − F_py| per element of the 128 × 192 z-scored log-mel matrix; MAE = mean(e); max error = max(e)", "z-score units (dimensionless); the int8 comparison counts steps of 1/16"],
        ["int8 agreement", "share of elements with identical int8 value; max |q_C − q_ref| in LSB", "scale 1/16, zero point 0"],
        ["Latency", "t = t_end − t_start (perf_counter), request sent → whole response received", "first request after start-up reported separately (cold start)"],
        ["Official ICBHI score", "Sp = TN_Normal / N_Normal;  Se = (correct Crackle + Wheeze + Both) / (N_Crackle + N_Wheeze + N_Both);  Score = (Se + Sp) / 2", "“loose” Se counts any abnormal prediction for an abnormal cycle; shown for comparison"],
        ["Macro one-vs-rest score", "Se_i = TP_i/(TP_i+FN_i), Sp_i = TN_i/(TN_i+FP_i) for the 4 classes; Score = (mean Se_i + mean Sp_i)/2", "the metric used in Sem 6/7; inflated by the true-negative term"],
        ["Class recall", "TP_i / N_i", "row-normalised confusion matrix"],
        ["Real-time duty", "t_win = t_DSP + MMAC / throughput;  duty = t_win / 1.536 s", "t_DSP = 0.15 s and throughput = 150 MMAC/s are Task 10 **assumptions**; sensitivity shown in Table 22.6"],
        ["Spread over seeds", "mean ± sample SD (n − 1) over 3 seeds", "quoted from Brief Rev 2, raw ledger not available"]]
d.table(rows, [3.3, 8.6, 5.3], caption="Formulas", size=7.6)
d.h3("Worked examples")
cm = clf
d.bullets([f"**Sp** = 264 / 506 = {cm['Sp'] * 100:.2f} %.  **Se (class-correct)** = (42 + 39 + 12) / (204 + 60 + 29) = 93 / 293 = {cm['Se_strict'] * 100:.2f} %.  **Official** = ({cm['Sp'] * 100:.2f} + {cm['Se_strict'] * 100:.2f}) / 2 = **{cm['official_strict'] * 100:.2f} %**.",
           f"**Macro:** mean Se_i = {cm['macro_se'] * 100:.2f} %, mean Sp_i = {cm['macro_sp'] * 100:.2f} % → ({cm['macro_se'] * 100:.2f} + {cm['macro_sp'] * 100:.2f}) / 2 = **{cm['macro'] * 100:.2f} %**. The 20-point gap comes from the true-negative term: Wheeze has 739 negatives among 799 cycles, so its Sp_i stays high whatever the model does.",
           f"**Duty of model B:** t_infer = {B['mmac']:.1f} MMAC / 150 MMAC/s = {B['t_model_s']:.2f} s; t_win = 0.15 + {B['t_model_s']:.2f} = {B['t_model_s'] + 0.15:.2f} s; duty = {B['t_model_s'] + 0.15:.2f} / 1.536 = **{B['duty_total'] * 100:.0f} %** (model alone: {B['duty_model'] * 100:.0f} %).",
           f"**Duty of L1:** {L1['mmac']:.1f} / 150 = {L1['t_model_s']:.2f} s; (0.15 + {L1['t_model_s']:.2f}) / 1.536 = **{L1['duty_total'] * 100:.0f} %**."])

# ================================================================================ 3 firmware
d.h1("3  Firmware signal chain")
d.h2("3.1  Pre-processing parity (SM-6)")
rows = [["Group (10 vectors each)", "mean MAE [z]", "largest max error [z]"]]
for g, v in sm6["by_group"].items():
    rows.append([g, f"{v['mae_mean']:.1e}", f"{v['maxerr_max']:.4f}"])
rows.append(["**all 50 vectors**", f"{sm6['mae']['mean']:.1e}", f"{sm6['worst_maxerr']:.4f}  ({sm6['worst']})"])
d.table(rows, [6.0, 4.5, 6.7], caption="Feature error of the C firmware core against the Python training pipeline. Conditions: 3.072 s synthetic vectors, 16 kHz int16, pulmo_core.dll (zig cc -O2) vs scipy 1.16 / librosa 0.11; limit MAE ≤ 0.05, max ≤ 0.25", size=8, align=["l", "r", "r"])
d.image(A + r"\fig22_1_parity.png", width_cm=15.5, caption="Fig. 22-1  Largest feature error per test vector (log scale). All 50 vectors are at least 9× below the 0.25 limit; the worst is the DC-offset stress vector.")
d.p(f"**Observed:** the largest single-element error over all 50 vectors is {sm6['worst_maxerr']:.3f} z-score units, 9 times below the limit; the int8 features differ by at most {sm6['lsb_max']} LSB and are identical in at least {sm6['int8_identical_min']:.1f} % of elements. "
    "Stress signals (clipping, DC, near-silence) are not worse than breath-like signals. **Not shown:** that the model classifies correctly – the audio is synthetic and the weights random.")

d.h2("3.2  Processing time on the PC (HM-12 proxy)")
rows = [["Operation (PC)", "n", "median [ms]", "p95 [ms]", "min [ms]", "max [ms]"],
        ["Feature chain, 3.072 s window (filtfilt + mel + z-score + int8)", "100", f"{dsp['feat']['median']:.2f}", f"{dsp['feat']['p95']:.2f}", f"{dsp['feat']['min']:.2f}", f"{dsp['feat']['max']:.2f}"],
        ["filtfilt alone", "100", f"{dsp['filt']['median']:.2f}", f"{dsp['filt']['p95']:.2f}", f"{dsp['filt']['min']:.2f}", f"{dsp['filt']['max']:.2f}"],
        ["TFLite int8, L1 (88.5 MMAC)", "100", f"{tf['L1']['median']:.2f}", f"{tf['L1']['p95']:.2f}", f"{tf['L1']['min']:.2f}", f"{tf['L1']['max']:.2f}"],
        ["TFLite int8, B (346.9 MMAC)", "100", f"{tf['B']['median']:.2f}", f"{tf['B']['p95']:.2f}", f"{tf['B']['max'] and tf['B']['min']:.2f}", f"{tf['B']['max']:.2f}"]]
d.table(rows, [7.4, 1.0, 2.0, 1.8, 2.0, 2.0], caption="Timing on an Intel i7-10750H (2.6 GHz, 12 threads), Windows 11, mains power, Python 3.13, TFLite XNNPACK. Test condition: one window, 5 warm-up calls, then 100 timed calls", size=7.8, align=["l", "r", "r", "r", "r", "r"])
d.image(A + r"\fig22_2_timing.png", width_cm=15.5, caption="Fig. 22-2  (a) distribution of the feature-chain time; (b) TFLite invoke time of L1 and B, each dot one call, bar = median.")
d.p(f"**Observed:** the PC runs the feature chain in about {dsp['feat']['median']:.0f} ms and the models in {tf['L1']['median']:.0f}–{tf['B']['median']:.0f} ms; model B is {tf['B']['median'] / tf['L1']['median']:.1f}× slower than L1 for {B['mmac'] / L1['mmac']:.1f}× the MACs. "
    "The tail (up to 2× the median) is OS scheduling. **Not shown:** any ESP32-S3 timing; a desktop core is faster than the 240 MHz LX7 by orders of magnitude, so these values cannot be used to claim real-time capability on the device.")

d.h2("3.3  Model budget and calculated real-time duty")
rows = [["Model", "Params", "int8 [kB]", "Arena [kB]", "MMAC", "t_infer at 150 MMAC/s [s]", "duty with 0.15 s DSP [%]", "meets limits (≤ 600 kB, ≤ 100 MMAC, ≤ 1024 kB)"]]
for nm, m, p in (("A 63 frames (Sem 6)", A63, 522763), ("B 192 frames (Rev A)", B, 522763), ("L1 width ×0.5", L1, 131851), ("L2 + separable conv", L2, 46843), ("L3 width ×0.25", L3, 33547)):
    ok = m["size_kb"] <= 600 and m["mmac"] <= 100 and m["arena_kb"] <= 1024
    rows.append([nm, f"{p:,}", f"{m['size_kb']:.1f}", f"{m['arena_kb']:.0f}", f"{m['mmac']:.1f}", f"{m['t_model_s']:.2f}", f"{m['duty_total'] * 100:.0f}", "yes" if ok else "**no**"])
d.table(rows, [3.0, 1.6, 1.5, 1.5, 1.3, 2.4, 2.4, 3.6], caption="Compute budget (size, arena, MMAC measured in Task 14 from the converted int8 TFLite files; times calculated). Condition: 128 × 192 input, throughput 150 MMAC/s and DSP 0.15 s are assumptions", size=7.6, align=["l", "r", "r", "r", "r", "r", "r", "c"])
sw_rows = [["Assumed throughput [MMAC/s]", "60", "100", "150", "200", "300"]]
for k, nm in (("B 192f  (Rev A, adopted)", "B"), ("L1 192f width x0.5", "L1"), ("L2 192f width x0.5, separable conv", "L2")):
    sw_rows.append([f"duty of {nm} [%]"] + [f"{bud['sweep'][t][k] * 100:.0f}" for t in ("60", "100", "150", "200", "300")])
d.table(sw_rows, [5.2, 2.2, 2.2, 2.2, 2.2, 2.2], caption="Sensitivity of the duty to the unmeasured throughput (duty > 100 % = cannot keep up with a 1.536 s cadence)", size=8, align=["l"] + ["r"] * 5,
        highlight={(1, c): "F9D9D9" for c in (1, 2, 3, 4)} | {(1, 5): "D8F0D8", (2, 1): "FFF0C2"})
d.image(A + r"\fig22_6_budget.png", width_cm=15.5, caption="Fig. 22-3  (a) compute per window against the 100 MMAC limit; (b) calculated duty against the assumed ESP32-S3 throughput. The 150 MMAC/s line is the Task 10 assumption, not a measurement.")
be = lambda m: m / (1.536 - 0.15)
d.p(f"**Observed / calculated:** only the compact variants fit the budget. Model B cannot keep up with the 1.536 s cadence below about {be(B['mmac']):.0f} MMAC/s; L1 needs at least {be(L1['mmac']):.0f} MMAC/s; L2 and L3 are comfortable but have not been trained. The conclusion depends entirely on a throughput number that HM-12 has not yet measured.")

# ================================================================================ 4 software
d.h1("4  Backend and dashboard")
d.h2("4.1  Latency of valid requests (SM-9)")
rows = [["Endpoint", "n", "median [ms]", "p95 [ms]", "max [ms]", "median [ms]", "p95 [ms]", "max [ms]"], ["", "", "prototype", "", "", "corrected", "", ""]]
for ep in ["GET /api/health", "GET /api/sessions (list)", "GET /api/sessions/<id>", "POST /api/predict", "POST /api/sessions", "POST /api/visualize"]:
    p, f = api["prototype"][ep], api["final"][ep]
    rows.append([ep, str(f["n"])] + [f"{p[k] * 1000:.0f}" if p[k] * 1000 >= 10 else f"{p[k] * 1000:.1f}" for k in ("median", "p95", "max")] + [f"{f[k] * 1000:.0f}" if f[k] * 1000 >= 10 else f"{f[k] * 1000:.1f}" for k in ("median", "p95", "max")])
d.table(rows, [4.4, 1.0, 1.9, 1.9, 1.9, 1.9, 1.9, 1.9], caption="Request latency. Conditions: waitress 6 threads, Flask 3.1, localhost, one client, fresh database, no trained weights; /api/visualize: 30 WAVs (2–8 s, 16/22.05/44.1 kHz) × 5; other rows as in Task 21 §4.6", size=7.6, align=["l"] + ["r"] * 7)
d.image(A + r"\fig22_3_api_latency.png", width_cm=15.5, caption="Fig. 22-4  Latency per endpoint (log scale): dot = median, diamond = 95th percentile, line to the maximum. Prototype (amber) and corrected build (blue) overlap except for /api/predict, which now decodes the upload before answering.")
d.p(f"**Observed:** every valid request succeeded in both builds. The analysis endpoint /api/visualize takes {api['final']['POST /api/visualize']['median'] * 1000:.0f} ms median (p95 {api['final']['POST /api/visualize']['p95'] * 1000:.0f} ms), 6× below the 3 s limit; the slowest request in each series is the first one after start-up ({api['final']['POST /api/visualize']['max'] * 1000:.0f} ms). "
    f"/api/predict became about {api['final']['POST /api/predict']['median'] / api['prototype']['POST /api/predict']['median']:.0f}× slower in the median ({api['prototype']['POST /api/predict']['median'] * 1000:.1f} → {api['final']['POST /api/predict']['median'] * 1000:.1f} ms) because it now validates and decodes the upload first (the price of correct error handling). "
    "Session ingest (~67 ms) is dominated by the WAV copy and the SQLite commit.")

d.h2("4.2  Behaviour on invalid input")
rows = [["Build", "as documented", "wrong status (200)", "HTTP 500 + traceback", "total"],
        ["prototype", str(inv["prototype"]["as_documented"]), str(inv["prototype"]["wrong_status_200"]), str(inv["prototype"]["http_500_traceback"]), "30"],
        ["corrected", str(inv["final"]["as_documented"]), str(inv["final"]["wrong_status_200"]), str(inv["final"]["http_500_traceback"]), "30"]]
d.table(rows, [3.0, 3.4, 3.8, 4.2, 2.0], caption="Outcome of 30 invalid trials per build (5 cases × 3 repeats × 2 endpoints; cases: no file, .mp3, empty .wav, corrupt .wav, 50 MB .wav)", size=8, align=["l", "r", "r", "r", "r"],
        highlight={(1, 2): "FFF0C2", (1, 3): "F9D9D9", (2, 1): "D8F0D8"})
d.image(A + r"\fig22_4_invalid.png", width_cm=15.0, caption="Fig. 22-5  Outcome of invalid uploads, prototype vs corrected build.")
d.p("**Observed:** the prototype answered 18 of 30 invalid trials wrongly (12 times 200 instead of 400 on /api/predict; 6 times 500 with a Python traceback on /api/visualize). The corrected build answers all 30 as documented. "
    "The 50 MB upload is refused by closing the connection (server limit 16 MB) in both builds; this counts as rejected.")

d.h2("4.3  Dashboard timing (SM-10, part)")
rows = [["Measurement (Edge headless, localhost, n = 10)", "median [ms]", "p95 [ms]", "min [ms]", "max [ms]"],
        ["Page load, DOMContentLoaded, empty cache", f"{ui['load_dcl']['median']:.0f}", f"{ui['load_dcl']['p95']:.0f}", f"{ui['load_dcl']['min']:.0f}", f"{ui['load_dcl']['max']:.0f}"],
        ["Select 6 s WAV → spectrogram visible", f"{ui['upload_to_spectrogram']['median']:.0f}", f"{ui['upload_to_spectrogram']['p95']:.0f}", f"{ui['upload_to_spectrogram']['min']:.0f}", f"{ui['upload_to_spectrogram']['max']:.0f}"]]
d.table(rows, [7.6, 2.4, 2.4, 2.4, 2.4], caption="Front-end timing, JS bundle {:.0f} kB".format(ui["js_kb"]), size=8, align=["l", "r", "r", "r", "r"])
d.p(f"**Observed:** the page is interactive after about {ui['load_dcl']['median']:.0f} ms; analysing a 6 s recording takes a median of {ui['upload_to_spectrogram']['median'] / 1000:.2f} s from the click, but the p95 ({ui['upload_to_spectrogram']['p95'] / 1000:.1f} s) is more than twice the median because the first upload of a fresh browser session is slower (10 samples cannot separate warm-up from noise). Usability with real users was **not** measured.")

# ================================================================================ 5 classification
d.h1("5  Classification result (saved, not re-measured)")
rows = [["true \\ predicted", "Normal", "Crackle", "Wheeze", "Both", "N", "recall [%]"]]
for i, n in enumerate(["Normal", "Crackle", "Wheeze", "Both"]):
    m = jt("t21_sm1_saved_matrix.json")["matrix"][i]
    rows.append([n] + [str(x) for x in m] + [str(int(clf["support"][i])), f"{clf['recall'][i] * 100:.1f}"])
d.table(rows, [3.0, 2.0, 2.0, 2.0, 2.0, 1.8, 2.4], caption="Saved confusion matrix, Sem 6 model, 63-frame window, validation split (799 cycles, 19 patients)", size=8, align=["l"] + ["r"] * 6, bold_first_col=True)
rows = [["Metric", "Value [%]", "Comment"],
        ["Sp (Normal recall)", f"{clf['Sp'] * 100:.2f}", "264 / 506"], ["Se, class-correct", f"{clf['Se_strict'] * 100:.2f}", "93 / 293"],
        ["**Official ICBHI score**", f"**{clf['official_strict'] * 100:.2f}**", "below the 50 % floor"], ["Official score, loose Se", f"{clf['official_loose'] * 100:.2f}", "any abnormal class counted"],
        ["Macro one-vs-rest", f"{clf['macro'] * 100:.2f}", "the figure quoted in Sem 6 (62.26 %)"], ["Accuracy", f"{clf['accuracy'] * 100:.1f}", "an all-Normal predictor gets 63.3 %"]]
d.table(rows, [5.4, 2.8, 9.0], caption="Scores computed from the matrix above", size=8, align=["l", "r", "l"])
d.image(A + r"\fig22_5_classification.png", width_cm=15.5, caption="Fig. 22-6  (a) row-normalised confusion matrix; (b) official score by configuration (validation). Dots: the three seeds of Arm A; bar ends: mean ± SD. Sem 7 values are quoted from Brief Rev 2.")
d.p("**Observed:** the saved matrix gives an official score of 41.96 %, not the 50.53 % stated in the brief for the same model, and Normal recall is 52.2 %, not 97 % as the README says; both mismatches are unresolved. "
    "Under the brief’s three-seed protocol the 192-frame configuration scores 53.86 ± 0.34 % against 46.65 ± 7.07 % at 63 frames; one of the three 63-frame seeds (37.16 %) is far below the floor. "
    "These are **validation** results; the pre-registered single test evaluation has not been run, so no test score exists.")

# ================================================================================ 6 limits
d.h1("6  Quantities that are missing")
d.table([["Quantity", "Why missing", "How it will be obtained"],
         ["Rail voltage, ripple, brown-out margin, mic noise floor, I²S integrity, currents, run-time, charging, SPL, BLE rate (HM-1…HM-10, HM-13)", "board not built", "Task 10 workbook sheets HM-1…HM-13, same procedure"],
         ["ESP32-S3 inference and DSP time, memory (HM-12)", "no board, no ESP-IDF build", "benchmark build + UART log; replaces the 150 MMAC/s assumption"],
         ["SpO₂ / HR agreement (HM-11)", "no sensor, no volunteers", "10 volunteers × 3 readings with consent"],
         ["Held-out test score; int8 vs float agreement; seed variability re-run", "no trained checkpoints / data in the repository", "ML members: pre-registered single evaluation; export the three Arm B checkpoints"],
         ["Usability (SUS, task success)", "no users recruited", "5 users, protocol SM-10"]], [8.0, 4.2, 5.0], caption="Not in this results section, and why", size=7.8)

d.h1("7  Underlying data and reproduction")
d.bullets(["Raw rows: Task21_Raw_Performance_Data.xlsx (sheets SM6_parity, DSP_timing, Model_timing, SM1_matrix, API_latency_*, API_invalid, UI_timing) and logs/t21/*.csv.",
           "Calculations: `python source/t22_calc.py` regenerates logs/t22_results.json and assets/fig22_*.png; `python source/t22_doc.py` rebuilds this document.",
           "Budget calculation with editable assumptions (throughput, DSP time, cadence): Task22_Calculation_Workbook.xlsx."])

finish(d, "Task22_Results_Graphs_and_Calculations.docx")

# ------------------------------------------------------------------------------------------------ workbook
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

wb = Workbook()
ws = wb.active
ws.title = "Budget"
NAVY = PatternFill("solid", fgColor="1F3A5F")
INP = PatternFill("solid", fgColor="FFF4B8")
ws["A1"] = "Real-time budget of the candidate models (change the yellow cells)"
ws["A1"].font = Font(bold=True, size=13)
ws["A3"], ws["B3"], ws["C3"] = "Assumed ESP32-S3 throughput [MMAC/s]", 150, "Task 10 assumption - replace by HM-12 measurement"
ws["A4"], ws["B4"], ws["C4"] = "DSP time per window [s]", 0.15, "Task 10 assumption (PC: %.4f s)" % (dsp["feat"]["median"] / 1000)
ws["A5"], ws["B5"], ws["C5"] = "Window cadence [s]", 1.536, "192 frames x 256 / 16 kHz / 2 (50 % overlap) - Task 13"
for c in ("B3", "B4", "B5"):
    ws[c].fill = INP
hdr = ["Model", "Params", "int8 size [kB]", "Arena [kB]", "MMAC (measured, Task 14)", "t_infer [s]", "t_window [s]", "duty [%]", "size ok", "MMAC ok", "arena ok", "all limits"]
for i, h in enumerate(hdr, 1):
    c = ws.cell(row=7, column=i, value=h)
    c.fill, c.font = NAVY, Font(color="FFFFFF", bold=True)
    c.alignment = Alignment(wrap_text=True)
for r, (nm, m, p) in enumerate((("A 63 frames (Sem 6)", A63, 522763), ("B 192 frames (Rev A)", B, 522763), ("L1 width x0.5", L1, 131851), ("L2 width x0.5 + separable", L2, 46843), ("L3 width x0.25", L3, 33547)), 8):
    vals = [nm, p, round(m["size_kb"], 1), m["arena_kb"], round(m["mmac"], 3), f"=E{r}/$B$3", f"=$B$4+F{r}", f"=G{r}/$B$5*100", f'=IF(C{r}<=600,"yes","NO")', f'=IF(E{r}<=100,"yes","NO")', f'=IF(D{r}<=1024,"yes","NO")',
            f'=IF(AND(I{r}="yes",J{r}="yes",K{r}="yes"),"yes","NO")']
    for c, v in enumerate(vals, 1):
        ws.cell(row=r, column=c, value=v)
ws["A14"] = "Limits: size <= 600 kB, MMAC <= 100, arena <= 1024 kB (Task 10 SM-8). duty > 100 % = cannot keep up with the cadence."
ws["A15"] = "Break-even throughput for a model [MMAC/s] = MMAC / (cadence - DSP time):"
ws["A16"], ws["B16"] = "model B", "=E9/($B$5-$B$4)"
ws["A17"], ws["B17"] = "model L1", "=E10/($B$5-$B$4)"
for i, w in enumerate([36, 12, 14, 12, 22, 12, 14, 10, 9, 9, 9, 11], 1):
    ws.column_dimensions[chr(64 + i)].width = w
ws2 = wb.create_sheet("Scores")
ws2["A1"] = "Official and macro score from a confusion matrix (paste your own matrix into B3:E6)"
ws2["A1"].font = Font(bold=True, size=13)
for j, h in enumerate(["true \\ pred", "Normal", "Crackle", "Wheeze", "Both", "N", "recall %"], 1):
    c = ws2.cell(row=2, column=j, value=h)
    c.fill, c.font = NAVY, Font(color="FFFFFF", bold=True)
mm = jt("t21_sm1_saved_matrix.json")["matrix"]
for i, n in enumerate(["Normal", "Crackle", "Wheeze", "Both"]):
    r = 3 + i
    ws2.cell(row=r, column=1, value=n)
    for j in range(4):
        c = ws2.cell(row=r, column=2 + j, value=mm[i][j])
        c.fill = INP
    ws2.cell(row=r, column=6, value=f"=SUM(B{r}:E{r})")
    ws2.cell(row=r, column=7, value=f"={chr(66 + i)}{r}/F{r}*100")
ws2["A9"], ws2["B9"] = "Sp [%]", "=B3/F3*100"
ws2["A10"], ws2["B10"] = "Se class-correct [%]", "=(C4+D5+E6)/(F4+F5+F6)*100"
ws2["A11"], ws2["B11"] = "Official score [%]", "=(B9+B10)/2"
ws2["A12"], ws2["B12"] = "Se loose [%]", "=SUM(C4:E6)/SUM(F4:F6)*100"
ws2["A13"], ws2["B13"] = "Official score, loose Se [%]", "=(B9+B12)/2"
terms_se, terms_sp = [], []
for i in range(4):
    col = chr(66 + i)
    tp = f"{col}{3 + i}"
    fn = f"(F{3 + i}-{tp})"
    fp = f"(SUM({col}3:{col}6)-{tp})"
    tn = f"(SUM(F3:F6)-{tp}-{fn}-{fp})"
    terms_se.append(f"{tp}/F{3 + i}")
    terms_sp.append(f"{tn}/({tn}+{fp})")
ws2["A14"], ws2["B14"] = "Macro mean Se_i [%]", "=AVERAGE(" + ",".join(terms_se) + ")*100"
ws2["A15"], ws2["B15"] = "Macro mean Sp_i [%]", "=AVERAGE(" + ",".join(terms_sp) + ")*100"
ws2["A16"], ws2["B16"] = "Macro score [%]", "=(B14+B15)/2"
ws2.column_dimensions["A"].width = 34
wb.save(EX + r"\Task22_Calculation_Workbook.xlsx")
import win32com.client
xl = win32com.client.DispatchEx("Excel.Application")
xl.Visible = False
xl.DisplayAlerts = False
try:
    bk = xl.Workbooks.Open(EX + r"\Task22_Calculation_Workbook.xlsx")
    bk.Application.CalculateFull()
    print("Budget:", [[round(x, 3) if isinstance(x, float) else x for x in row] for row in bk.Worksheets("Budget").Range("A8:L12").Value])
    print("breakeven B, L1:", bk.Worksheets("Budget").Range("B16").Value, bk.Worksheets("Budget").Range("B17").Value)
    print("Scores:", [[round(x, 3) if isinstance(x, float) else x for x in row] for row in bk.Worksheets("Scores").Range("A9:B16").Value])
    bk.Save()
    bk.Close(False)
finally:
    xl.Quit()
