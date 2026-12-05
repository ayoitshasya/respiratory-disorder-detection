import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from docx_lib import Doc
import t10_data as T

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"

d = Doc(10, "Experimental test protocol")
d.cover(
    "Experimental test protocol",
    ["Use the previously submitted methodology to write a test protocol that can be executed and repeated.",
     "For each performance measure specify equipment or tool, input, test condition, sample size or trials, unit, calculation, acceptance threshold and a blank raw-data sheet.",
     "**Hardware:** electrical or physical measurement methods.  **Software:** test inputs, expected outputs and profiling or usability methods.",
     "Submit the new protocol and data-recording template; do not resubmit the methodology chapter."],
    "New protocol (this document) + data-recording template (Task10_Data_Recording_Template.xlsx, one sheet per measure with automatic results and PASS/FAIL).",
    ["Somin Shah (LY EXCP) \u2013 I wrote the hardware bench measures HM-1 to HM-13 (electrical, acoustic, power, thermal, timing) from the Rev A design, the LTspice/Python verification and my Task 14 results, "
     "and the software measures SM-1 to SM-10 from the Semester 7 brief (official ICBHI score, seed protocol, leakage checks, quantisation, API and usability tests). "
     "I built the Excel template, checked its formulas with sample data in Excel, and wrote and dry-ran the five analysis scripts on synthetic recordings with known properties.",
     "The ML experiments themselves (training, evaluation) are carried out by the IT members; the hardware measures need the first assembled board. [Edit so it matches exactly what you did.]"],
    files="Task10_Data_Recording_Template.xlsx \u00b7 source/protocol_tools/*.py (analysis scripts) \u00b7 logs/protocol_dryrun/ (dry-run data and console output)")

d.h1("1  Scope and link to the methodology")
d.p("This protocol turns the project\u2019s existing methodology into steps that another person can execute and repeat. The methodology itself is **not restated**; it is used as follows:")
rows = [["Methodology element (already submitted)", "How this protocol uses it"],
        ["Simulation-first hardware verification (LTspice benches + analytical model)", "Every bench measure HM-x has the simulated value as its expected result and compares measurement with simulation (HM-1, 2, 4, 8, 9, 10)"],
        ["Patient-independent data split; official ICBHI score; three-seed decision rule; single pre-registered test evaluation", "SM-1 to SM-5 (the test split is evaluated once, no tuning afterwards)"],
        ["Pre-processing recipe: Butterworth 100\u20132000 Hz, log-mel 128 \u00d7 192, hop 256", "HM-5, HM-6, SM-6 (hardware and firmware reproduce the same recipe)"],
        ["Deployment constraints: int8 model, ESP32-S3 with PSRAM", "HM-12, SM-7, SM-8 (measured size, MACs, latency, memory)"],
        ["Dashboard + Flask API", "SM-9 (latency, errors), SM-10 (usability, front-end profile)"]]
d.table(rows, [7.0, 10.2], caption="Where the methodology is used", size=8.5)

d.h1("2  General conditions (apply to every measure)")
d.h2("2.1  Environment, personnel and instruments")
d.bullets([T.GENERAL["environment"],
           "**Roles:** one operator runs the measure and fills the sheet; a second person (reviewer) checks the set-up photo/diagram and signs the sign-off sheet. For software runs the reviewer re-executes the script from the recorded commit.",
           "**Board under test:** each board has an ID written on the PCB; the firmware commit hash, model checkpoint and hardware revision are recorded in Run_Log before the first reading."])
rows = [["Instrument", "Accuracy / setting", "Check before use"]] + [list(x) for x in T.GENERAL["instruments"]]
d.table(rows, [6.0, 5.6, 5.6], caption="Instruments", size=8.5)
d.h2("2.2  Repeatability rules")
d.numbered(["**Same procedure every time:** follow the numbered steps on the measure card; any change is a deviation and is written in Run_Log.",
            "**Independent trials:** power-cycle the board (or re-seat the probe / chestpiece) between trials so that set-up errors show up as spread, not as a hidden constant.",
            "**Pre-defined sample size:** the number of trials on each card is fixed before the first reading; stopping early or adding trials after seeing results is not allowed (extra trials may be added only as a separate, labelled series).",
            "**Fixed seeds and versions for software runs:** seeds 0, 1, 2; Python 3.13 and the versions in requirements.txt; the repository commit is recorded.",
            "**No data deletion:** a wrong reading is struck through and a new row added with the reason; raw files (WAV, scope screenshots, JSON) are stored read-only with their SHA-256.",
            "**Order effects:** where two conditions are compared (e.g. idle vs capture), alternate the order on successive trials.",
            "**Rounding:** record instrument resolution; compute with full precision and round only for the report (2 significant digits more than the threshold)."])
d.h2("2.3  Pass/fail policy, deviations, safety and ethics")
d.bullets(["A measure **passes** only if every trial of every check on its card passes; one failing trial makes the verdict FAIL and is investigated (repeat only after the cause is understood and written down).",
           "A FAIL is a result, not an error: it is reported with the raw data. Thresholds are not changed after seeing results; a change needs a new protocol version.",
           "**LiPo safety:** protected cells only, fire-safe tray, current-limited supplies, no unattended charging above 0.5 C.",
           "**Human subjects (HM-11, SM-10):** written informed consent, subject codes only (no names), right to withdraw; SpO\u2082/HR results are not used for any diagnostic statement. Approval of the college ethics contact is recorded in Run_Log.",
           "**Clinical claims:** none. ICBHI recordings are used under the dataset licence; no patient data leave the machine."])

d.new_section(True)
d.h1("3  Measure matrix")
d.p("One row per performance measure. IDs HM = hardware, SM = software; the same IDs are used in the Excel template and in the bring-up plan of Task 13.")
rows = [["ID", "Measure", "Equipment / tool", "Input", "Test condition", "Trials", "Unit", "Calculation", "Acceptance threshold"]]
for m in T.M:
    rows.append([m["id"], m["title"], m["tool"], m["input"], m["condition"], m["n"], m["unit"], m["calc"], m["accept"]])
d.table(rows, [1.0, 2.6, 3.9, 3.4, 3.0, 2.2, 1.5, 4.3, 4.0], caption="Performance measures, methods and thresholds", size=6.8)

d.new_section(False)
d.h1("4  Hardware protocol cards")
d.p("Each card lists the objective, the procedure, the expected result from simulation or earlier work, and a **blank raw-data sheet** (first rows shown; continue on the Excel sheet of the same ID).")


def raw_sheet(m, max_rows=6):
    heads = ["Trial", "Date / time"] + m["raw"] + [f'{c["name"]}' + (f' [{c["unit"]}]' if c["unit"] else "") for c in m["checks"]] + ["Pass?", "Notes"]
    n = min(m["n_rows"], max_rows)
    rows = [heads] + [[str(i + 1)] + [""] * (len(heads) - 1) for i in range(n)]
    ncol = len(heads)
    w = d.usable_width_cm()
    widths = [0.9, 1.9] + [(w - 0.9 - 1.9 - 1.1 - 2.2) / (ncol - 4)] * (ncol - 4) + [1.1, 2.2]
    d.table(rows, widths, size=7, zebra=False, header=True)


def card(m):
    d.h2(f'{m["id"]}  {m["title"]}')
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(m["procedure"], 1))
    exp = m["expected"] or ("Simulation / design value: see objective." if m["domain"] == "HW" else "")
    rows = [["Objective", m["objective"]], ["Equipment / tool", m["tool"]], ["Input", m["input"]], ["Condition", m["condition"]],
            ["Trials", m["n"]], ["Unit", m["unit"]], ["Calculation", m["calc"]], ["Acceptance", m["accept"]]]
    if m["expected"]:
        rows.append(["Expected output", m["expected"]])
    rows.append(["Procedure", steps])
    d.table(rows, [2.6, 14.6], header=False, size=8, bold_first_col=True, zebra=False)
    d.p("Raw-data sheet (blank):", bold=True, size=8.5, keep=True)
    raw_sheet(m)


for m in T.M:
    if m["domain"] == "HW":
        card(m)
d.new_section(False)
d.h1("5  Software protocol cards")
for m in T.M:
    if m["domain"] == "SW":
        card(m)

d.h1("6  Execution plan")
rows = [["Phase", "Measures", "Needs", "Can start", "Est. effort"],
        ["0 Dry run of tools", "tools for HM-3, 5, 6, SM-9", "PC only", "**Done** (section 7)", "done"],
        ["1 Software checks", "SM-5, SM-8; SM-2/3 on saved matrices", "repository, Python", "now", "0.5 day"],
        ["2 Board bring-up", "HM-1, HM-2, HM-9, HM-10", "assembled board, scope", "when PCB arrives", "1 day"],
        ["3 Audio chain", "HM-3, HM-4, HM-5, HM-6", "board, quiet box, sweep source", "after phase 2", "1.5 days"],
        ["4 Power and thermal", "HM-7, HM-8", "profiler, charged/discharged cells", "after phase 2", "1 day (+ charge cycles)"],
        ["5 Integration", "HM-12, HM-13, SM-6", "firmware port, phone/PC BLE", "after firmware port", "1.5 days"],
        ["6 Model evaluation", "SM-1, SM-3, SM-4, SM-7", "GPU/Colab, features, checkpoints", "after training (3 seeds)", "1 day + training"],
        ["7 Application", "SM-9 (with weights), SM-10, HM-11", "weights file, 5 users, 10 volunteers", "after phase 6 / ethics note", "1.5 days"]]
d.table(rows, [3.6, 4.0, 4.4, 3.2, 2.0], caption="Execution order", size=8)

d.h1("7  Dry run of the analysis tools (evidence that the protocol is executable)")
d.p("Before any hardware exists, the analysis scripts were run on synthetic recordings whose properties are known, to prove that they return the right numbers:")
d.image(A + r"\t10_dryrun_tools.png", caption="Fig. 10-1  Console capture of the three signal-analysis tools on synthetic files (text rendered to an image; original in logs/protocol_dryrun/).", width_cm=16.5)
rows = [["Tool (measure)", "Known property of the test file", "Recovered by the tool", "Verdict"],
        ["t10_tone_check.py (HM-5)", "+120 ppm frequency error, one 5 ms dropout", "120.0 ppm; 1 discontinuity", "Correct"],
        ["t10_noise_floor.py (HM-3)", "white noise \u221280 dBFS rms (A-weighted \u2248 \u221281), 217 Hz line at \u2212100 dBFS rms = \u221297 dBFS peak", "\u221281.23 dBFS(A); line \u221297.0 dBFS at 217.0 Hz", "Correct (line reported as sine peak amplitude)"],
        ["t10_response.py (HM-6)", "1st-order low-pass at 1200 Hz", "high corner 1260 Hz (1/3-octave resolution); deviation 1.5 dB in 100\u20131000 Hz", "Correct within resolution"]]
d.table(rows, [3.8, 5.6, 5.0, 2.8], caption="Known versus recovered values", size=8)
d.image(A + r"\t10_dryrun_api.png", caption="Fig. 10-2  SM-9 dry run against the real Flask app (in-process test client, no weights file present).", width_cm=16.5)
d.callout("Finding from the dry run (affects SM-9)",
          ["Without the weights file, /api/predict returns **200 {model_pending: true}** even when no file or an .mp3 is sent, because the model check runs before the input validation in app.py. "
           "The invalid-input expectations of SM-9 (HTTP 400) can therefore only be tested once the weights file is present; /api/visualize validates correctly (400 for .txt) and the uploads/ folder stays empty."],
          fill="FFF4E5", border="C9772B")

d.h1("8  Data-recording template")
d.bullets(["**Task10_Data_Recording_Template.xlsx** \u2013 sheets: README, Run_Log (session metadata), Summary (verdict per measure), and one sheet per measure (HM-1 \u2026 SM-10).",
           "Yellow cells take raw readings; blue cells are formulas (results, PASS/FAIL per trial, mean, SD, min, max and an overall VERDICT). 20 trial rows per sheet; copy a row down for more.",
           "Formulas were tested in Excel with sample data: e.g. HM-1 with 3.30 V / 9 mVpp \u2192 PASS and 3.40 V / 60 mVpp \u2192 FAIL; HM-7 with 0.04 / 55 / 150 mA \u2192 I_avg 53.5 mA, 33.6 h; SM-1 counts \u2192 Se, Sp and Score.",
           "The blank sheets printed in sections 4 and 5 are the paper version of the same tables."])
d.h2("Sign-off sheet (blank)")
rows = [["Session ID", "Date", "Measures run", "Operator (name, signature)", "Reviewer (name, signature)", "Deviations? (Y/N, ref.)"],
        ["", "", "", "", "", ""], ["", "", "", "", "", ""], ["", "", "", "", "", ""]]
d.table(rows, [2.2, 2.0, 3.6, 3.6, 3.6, 2.2], size=8, zebra=False)
d.save(EX + r"\Task10_Experimental_Test_Protocol.docx")
print("saved task 10")
