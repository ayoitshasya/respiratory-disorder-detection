"""Task 28 - Signed final technical report (Word source + PDF). Signature blocks are left blank on purpose."""
import glob
import os
import re
import sys
import statistics as st

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa
import csv
import t09_data as T
from refs import Cite, REFS
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx_lib import GREY, NAVY

R = jload(LOGS + r"\t22_results.json")
clf, bud, api, inv, sm6, dsp, tfp, ui = R["clf"], R["budget"], R["api"], R["invalid"], R["sm6"], R["dsp"], R["tflite_pc"], R["ui"]
B, L1, L2, L3, A63 = (bud["models"][k] for k in ("B 192f  (Rev A, adopted)", "L1 192f width x0.5", "L2 192f width x0.5, separable conv", "L3 192f width x0.25", "A  63f  (Sem6 reference)"))
cite = Cite()
pcb = jload(SYS + r"\pcb\out\checks.json")
fit = jload(SYS + r"\cad\out\fit_check.json")
bom = list(csv.reader(open(EX + r"\design_files\bom_revA1.csv", encoding="utf-8")))[1:]
ROOT_ = ROOT


def n_loc(patterns):
    return sum(loc(f) for pat in patterns for f in glob.glob(pat))


LOC = {"firmware core (C)": n_loc([SYS + r"\firmware\components\pulmo_core\*.[ch]", SYS + r"\firmware\components\pulmo_core\include\*.h"]),
       "firmware hardware layer + main": n_loc([SYS + r"\firmware\components\pulmo_hal_esp32\*.[ch]", SYS + r"\firmware\main\*.c"]),
       "PC test bench and parity test": n_loc([SYS + r"\firmware\host\*.[cp]*"]),
       "device simulator + SD importer": n_loc([SYS + r"\device_sim\*.py"]),
       "backend session store / API / export": n_loc([BACKEND + r"\session_*.py", BACKEND + r"\export_labelled.py"]),
       "backend tests": n_loc([BACKEND + r"\tests\*.py"]),
       "dashboard Sessions view": n_loc([FRONT + r"\components\SessionsView.*"]),
       "deployment package": n_loc([SYS + r"\deploy\*.py"])}

ARM_A, ARM_B = 46.65, 53.86


def fnum(x):
    m = re.match(r"\s*([\d.]+)", str(x))
    return float(m.group(1)) if m else None


rows_lit = [r for r in T.R if r["flags"].get("official") and fnum(r["score"])]
scratch = [r for r in rows_lit if r["pre"] == "none"]
pre = [r for r in rows_lit if r["pre"] not in ("none", "n.r.")]

d = Doc(28, "Signed final technical report", margins_cm=2.0)

# ------------------------------------------------------------------------------------------------ title page
for _ in range(3):
    d.p("")
d.p("K. J. Somaiya College of Engineering", size=12, color=GREY)
d.p("Final Technical Report", size=14, color=GREY)
d.p("PulmoScan", size=34, bold=True, color=NAVY, after=0)
d.p("AI-Based Respiratory Disorder Detection Using Audio and Sensors", size=16, color=NAVY, after=10)
d.p("Window-corrected lung-sound classification, an ESP32-S3 auscultation device design, and a verified server and dashboard", size=11.5, italic=True, after=16)
d.table([["Group member", "Programme", "Signature"],
         ["Hasya Abburi", "LY IT", ""], ["Tanisha Lohiya", "LY IT", ""], ["Somin Shah", "LY EXCP", ""], ["Preksha Bhandari", "LY EXCP", ""]],
        [6.0, 3.5, 7.5], size=10, zebra=False)
d.p(f"Version of {TODAY}  ·  Project repository (ML code): github.com/ayoitshasya/respiratory-disorder-detection", size=9.5, color=GREY)
d.callout("Status of this document", [
    "**Signatures:** the signature cells above and the declaration in Appendix A are **blank on purpose** – each member must sign. The editable source is Task28_Final_Technical_Report.docx; sign the printed PDF or insert a signature image into the DOCX and re-export.",
    "**What this report claims.** Verified: the C firmware core, the pre-processing parity with the training pipeline, the backend, the dashboard, the deployment package, the simulations. **Not built, not measured:** the PulmoScan board, the casing, all hardware performance, the held-out test score. Where a number is a validation, simulated, assumed or quoted value, the text says so."],
    fill="FFF4B8", border="C9A100")
d.page_break()

d.p("Contents", size=15, bold=True, color=NAVY, after=6)
add_toc(d)
d.page_break()

# ------------------------------------------------------------------------------------------------ members
d.h1("Group members and individual contributions")
d.p("Every member submits this report separately and states their own contribution (course rule). The table below is a **draft assembled from the repository and the earlier task submissions**; each member must correct and complete their own row before signing. Rows marked [to be completed] contain only what the repository evidence allows me to say.")
rows = [["Member", "Programme", "Contribution (draft – to be confirmed by the member)"],
        ["Hasya Abburi", "LY IT", "[to be completed by the member] Machine-learning pipeline and experiments of Sem 6/7 (the repository belongs to the account ayoitshasya): multitask CNN, evaluation, the Sem 7 window experiment and multi-seed protocol, Sem 7 brief."],
        ["Tanisha Lohiya", "LY IT", "[to be completed by the member] Software side of the project (ML models and/or dashboard, backend and frontend code written by the IT members)."],
        ["Somin Shah", "LY EXCP", "Hardware design and system integration: Rev A.1 schematic-level design, pin map, BOM, PCB layout generation and checks, casing CAD and fit check, firmware core in C and its tests, device simulator, session store/API/Sessions view and the deployment package, simulation validation (Task 14), the test protocol and its software execution (Tasks 10, 21), measurements, calculations and analysis (Tasks 22, 23, 25), the defect fixes in Task 31, and this report’s text. [Edit so it matches exactly what you did; add any AI-assistance disclosure.]"],
        ["Preksha Bhandari", "LY EXCP", "[to be completed by the member] Hardware-side work of the group."]]
d.table(rows, [3.2, 2.0, 12.0], caption="Contributions", size=8, bold_first_col=True)
d.p("**AI assistance.** Large parts of the generators, tests and documents of Tasks 15–31 were produced with an AI coding assistant working from the author’s repository and instructions; every number in this report is read from files produced by the scripts listed in Appendix B, and the AI-prepared text must be reviewed by the author before signing. Adjust this paragraph to the disclosure rules of your course.", size=9, italic=True)
d.page_break()

# ------------------------------------------------------------------------------------------------ abstract
d.h1("Abstract")
d.p(f"PulmoScan is a research project that takes automatic lung-sound classification from a trained network towards a battery-powered ESP32-S3 auscultation device. The work comprises (i) a from-scratch CNN for the four ICBHI 2017 sound classes with a patient-independent split, "
    f"(ii) a C firmware core that reproduces the training pre-processing and runs the session logic, (iii) a Flask backend and React dashboard that store, display and label sessions, and (iv) the design of the device: power, microphone, PCB layout and casing. "
    f"Measured results: widening the analysis window from 63 to 192 frames raised the official validation score from {ARM_A:.2f} ± 7.07 % to {ARM_B:.2f} ± 0.34 % (3 seeds each); the firmware features match the training pipeline within one int8 step on all {sm6['n']} test vectors; "
    f"the adopted model needs {B['mmac']:.1f} MMAC per window and does not meet the real-time budget (calculated duty {B['duty_total'] * 100:.0f} % at an assumed 150 MMAC/s), whereas the half-width variant ({L1['mmac']:.1f} MMAC, {L1['duty_total'] * 100:.0f} %) is untrained; "
    f"the backend answered {inv['final']['as_documented']} of 30 invalid inputs as documented after three defects found by the test protocol were fixed (prototype: {inv['prototype']['as_documented']} of 30). "
    "The classification score is inside the range of from-scratch systems in the literature (47.0–56.8 %) and 1.4–9.7 points below pre-trained systems. The board and casing exist only as design files and simulations; no hardware performance was measured, and no held-out test score exists.")

# ------------------------------------------------------------------------------------------------ 1
d.h1("1  Introduction")
d.h2("1.1  Problem and intended user")
d.p("Chest auscultation is the first step in assessing respiratory disease, but it requires a trained listener, a quiet room and, for follow-up, a record that can be compared over time. Crackles (short explosive sounds of 5–100 ms) and wheezes (continuous musical sounds) are the key findings. "
    "A low-cost recorder with an on-device classifier and a way to store and label recordings could support screening and teaching where specialists are scarce. The intended users of the prototype are students, researchers and, later, trained health workers; it is not a diagnostic device.")
d.h2("1.2  Objectives")
d.bullets(["O1 classify Normal / Crackle / Wheeze / Both on ICBHI with patient-independent evaluation;", "O2 predict a patient diagnosis class from the same audio (auxiliary head);", "O3 capture audio and context signals with a quality gate on a portable device;",
           "O4 run the classifier on the ESP32-S3 in real time (< 2 s per window);", "O5 store sessions and transfer them to a backend;", "O6 provide a dashboard to view, analyse and label sessions;", "O7 design and verify the hardware (power, microphone, PCB, casing);", "O8 evaluate rigorously and compare with the literature."])
d.p("(The objective wording is reconstructed from the project title, the Sem 7 brief and the test protocol; it is the same list as in Task 25.)", size=8.5, italic=True)
d.h2("1.3  Scope and contributions of this report")
d.p("This report documents the work of Semesters 6–7 and the tasks of the ExCP course: a 40-paper review and comparison (§2), methodology (§3), design (§4), implementation (§5), tests (§6), results (§7), discussion (§8) and conclusion (§9). New in this submission relative to the earlier task documents: "
    "the software test protocol was executed (§6), it exposed three defects in the prototype backend that were fixed and re-tested (§6.4), and all results were recomputed from raw data by script (§7).")

# ------------------------------------------------------------------------------------------------ 2 literature
d.h1("2  Literature review and comparison (40 papers)")
d.p(f"The review covers 40 papers on respiratory and lung-sound analysis, centred on ICBHI {cite('rocha')}, in chronological order (the same table as Task 9, whose Excel version also records dataset, split, features, pre-training and what each paper implies for the project’s measurements). "
    "Values are as recorded in Task 9 from abstracts and from the published comparison tables of later papers; “n.r.” = not reported in the sources checked; “(unverified)” = taken second-hand. The table is deliberately compact; full bibliographic details of the papers used in the comparison are in the References.")
d.new_section(landscape=True)
short = lambda s_, n=105: (s_ if len(s_) <= n else s_[:n].rsplit(" ", 1)[0] + " …")
rows = [["#", "Author(s), venue", "Year", "Method (short)", "Se / Sp / Score [%] or other value", "Pre-training", "Size / platform"]]
for r in T.R:
    vals = []
    if r["se"] != "n.r." and r["se"] != "n/a":
        vals.append(f"Se {r['se']}")
    if r["sp"] != "n.r." and r["sp"] != "n/a":
        vals.append(f"Sp {r['sp']}")
    if r["score"] not in ("n.r.", "n/a"):
        vals.append(f"Score {r['score']}")
    if r["other"] not in ("n.r.", "n/a"):
        vals.append(r["other"])
    rows.append([str(r["no"]), short(r["author"], 70), str(r["year"]), short(r["method"], 118), "; ".join(vals) if vals else "n.r.", short(r["pre"], 22), short(f"{r['size']} / {r['plat']}".replace("n.r. / n.r.", "n.r.").replace("n/a / n/a", "n/a"), 40)])
d.table(rows, [0.8, 5.0, 1.0, 8.6, 5.2, 2.2, 3.6], caption="The 40 reviewed papers (chronological)", size=6.4, align=["c", "l", "c", "l", "l", "l", "l"])
d.new_section(landscape=False)
d.h2("2.1  What the review shows")
rows_t = [["Group (official split, test set)", "n", "Score range [%]", "median [%]", "Se range [%]", "Sp range [%]"]]
for nm, g in (("From scratch / no pre-training", scratch), ("Pre-trained (ImageNet, AudioSet, LAION)", pre)):
    sc_ = [fnum(r["score"]) for r in g]
    rows_t.append([nm, str(len(g)), f"{min(sc_):.1f}–{max(sc_):.1f}", f"{st.median(sc_):.1f}", f"{min(fnum(r['se']) for r in g):.1f}–{max(fnum(r['se']) for r in g):.1f}", f"{min(fnum(r['sp']) for r in g):.1f}–{max(fnum(r['sp']) for r in g):.1f}"])
d.table(rows_t, [6.0, 1.0, 3.0, 2.0, 2.6, 2.6], caption="Official-split results in the 40 papers (those reporting Se, Sp and Score; the other papers are reviews, datasets, other tasks or non-comparable protocols)", size=8, align=["l", "r", "r", "r", "r", "r"])
d.bullets([f"**Metric and protocol decide comparability.** Accuracies of 95 % and above {cite('abadade')} come from disease-level tasks or splits that are not patient-independent; on the official four-class sound task the best from-scratch systems reach about 57 % and pre-trained transformers 62–64 % {cite('bae', 'kim24bts')}.",
           f"**Pre-training dominates.** The ten pre-trained systems score 55.3–63.5 % (median 59.9 %), the six from-scratch ones 47.0–56.8 %; the largest backbone (AST, ≈ 87 M parameters {cite('ast')}) is about 166 times the size of the project’s model.",
           f"**Sensitivity versus specificity.** The same Score hides very different behaviour: {cite('yang20')} reach Sp 81.3 % with Se 17.8 %, others the opposite.",
           f"**Edge deployment is rarely measured.** Only {cite('acharya')} and {cite('abadade')} target low-power hardware, and neither reports latency, memory in kB or energy; only two papers report a spread over seeds.",
           f"**Domain shift matters.** Device-specific and metadata-aware training {cite('gairola', 'kim24sg', 'moummad')} improves results, which motivates the device’s SD-card corpus and per-session metadata."])
d.h2("2.2  Comparison with the project’s measured results")
d.image(A + r"\fig23_2_ranked.png", width_cm=11.0, caption="Fig. 28-1  Official score of the 18 official-split papers and of the project (validation values; see Task 23).")
d.p(f"Sem 7 Arm B ({ARM_B:.2f} ± 0.34 %, validation) is above four of the six from-scratch systems, level with LungAttn {cite('li21')} (53.90 %) and below ARSC-Net (56.76 %); it is 1.4–9.7 points below every pre-trained system. "
    f"Its specificity ({64.0:.1f} %) is lower than that of 17 of the 18 papers, while its derived sensitivity (≈ {2 * ARM_B - 64.0:.1f} %) is higher than that of five of six from-scratch systems. The saved Sem 6 matrix gives {clf['official_strict'] * 100:.2f} %, below all 18. "
    "Likely reasons (class weighting towards sensitivity, no pre-training, 2,891 training cycles, the window defect) and sources of error (validation instead of test, three seeds, second-hand literature values) are analysed in Task 23 and §8.")
d.image(A + r"\fig23_1_se_sp.png", width_cm=10.5, caption="Fig. 28-2  Sensitivity against specificity of the official-split papers and of PulmoScan.")

# ------------------------------------------------------------------------------------------------ 3 methodology
d.h1("3  Methodology")
d.h2("3.1  Overall approach")
d.p("The project follows a simulation-first, evidence-first approach: every quantitative claim has a defined test (Task 10: 13 hardware and 10 software measures with equipment, input, conditions, number of trials, calculation and acceptance limit), results are recorded with their test conditions, and failures are reported. "
    "The hardware design was verified by an analytical model and five LTspice benches before any board; the software was verified on a PC with the real code behind a hardware-abstraction table.")
d.h2("3.2  Data, split and metric")
d.p(f"ICBHI 2017 {cite('rocha')}: 5,319 cycles, 101 patients. Patient-level split 63 / 19 / 19 patients, which is 2,891 / 799 / 1,629 cycles (54 / 15 / 31 %); the test set has not been evaluated. Class shares: training 56.8 % Normal, 21.7 % Crackle, 14.5 % Wheeze, 7.0 % Both; validation 63.3 % Normal. "
    "The challenge score is (Se + Sp)/2 with Sp on Normal and Se pooled over the abnormal classes; a macro one-vs-rest score used earlier in the project is reported separately and never compared with the literature.")
d.h2("3.3  Pre-processing and model")
d.p(f"16 kHz mono; 4th-order Butterworth band-pass 100–2000 Hz, applied forward and backward (zero phase, scipy filtfilt); log-mel spectrogram with 128 bins, n_fft 2048, hop 256, 50–2000 Hz, power-to-dB, per-sample z-score {cite('librosa')}. "
    "Model: four convolution blocks (32, 64, 128, 256 filters) with batch normalisation, max pooling, global average pooling, a shared dense layer and two heads (sound 4 classes, diagnosis 7 classes); 522,763 parameters; focal loss with class weights; early stopping on the validation score. Parameter count does not depend on the number of input frames.")
d.h2("3.4  Window experiment and seed protocol")
d.p("The training script cropped every spectrogram to 63 frames (1.0 s) although the mean cycle lasts 2.7 s: 100 % of cycles were truncated and 62 % of the audio was not seen, pathological classes more than Normal. Arms A (63 frames) and B (192 frames) were trained with seeds 0, 1, 2 under a decision rule fixed in writing before the runs (difference of means larger than the pooled SD). Further arms (pooling variant, 256 frames) failed the rule.")
d.h2("3.5  Firmware, backend and dashboard")
d.p("The firmware core is portable C (no operating-system calls): quality gate, DSP, int8 quantisation, decision rule, session state machine, meta.json writer, PPG algorithm. A table of function pointers (HAL) separates it from the hardware; on the PC the table is filled by a simulator. "
    f"The backend (Flask, SQLite with eight tables and constraints) validates uploads and stores sessions; the dashboard (React) has an Analyse and a Sessions view. Device inference would use TensorFlow Lite Micro {cite('tflm')}.")
d.h2("3.6  Test methodology")
d.p("Hardware tests (HM) are bench measures with instruments and limits; software tests (SM) use fixed inputs and seeds. Repeated observations: n is fixed per test before measuring (e.g. 100 timing repeats, 30 valid and 30 invalid API trials, 50 parity vectors). Percentiles by linear interpolation. Results are reported as measured, including failures, in §6 and §7.")

# ------------------------------------------------------------------------------------------------ 4 design
d.h1("4  System design")
d.h2("4.1  Architecture")
d.image(A + r"\fig18_1_interface.png", width_cm=16.5, caption="Fig. 28-3  End-to-end interface diagram. Green: real code run on a PC; amber: simulated stand-ins for hardware that is not built; red: model with random weights.")
d.image(A + r"\fig11_1_hardware_block.png", width_cm=15.0, caption="Fig. 28-4  Hardware block diagram (Rev A.1).")
d.h2("4.2  Hardware design")
d.p("ESP32-S3-WROOM-1-N16R8 (240 MHz, 8 MB PSRAM) as the single processor; ICS-43434 24-bit I²S MEMS microphone behind a 1 cm³ sealed chest-bell cavity; MAX30102 pulse/SpO₂ sensor and LSM6DSO IMU on I²C; BQ24074 charger and TPS63021 buck-boost giving a 3.3 V rail from a 1S LiPo; "
    "a dedicated TPS7A2030 3.0 V low-noise LDO for the microphone; logic-level AO3400A FET and a magnetic buzzer; WS2812B status LED; microSD over SPI; USB-C. "
    f"The BOM has {len(bom)} lines. Three changes follow from the simulations: logic-level buzzer FET (the 2N7002 dropped 1.44 V), TPS7A2030 instead of the 3.3 V part, compact model instead of the 347 MMAC model.")
d.image(A + r"\fig13_1_power_circuit.png", width_cm=14.0, caption="Fig. 28-5  Power and microphone-supply circuit of Rev A.1.")
d.h2("4.3  PCB and casing")
d.p(f"A generator script lays out the 72 × 50 mm board ({pcb['parts']} parts, {pcb['nets']} nets, {pcb['pads']} pads) and writes a KiCad file. Independent checks: {pcb['nets']} nets connected, {len(pcb['open_nets'])} open nets, {pcb['shorts']} shorts, minimum copper clearance {pcb['min_clearance_mm']} mm, {pcb['vias']} vias, {pcb['tracks']} tracks. "
    f"These checks were run by a script, **not** by KiCad DRC, and the footprints are simplified. The parametric casing (CadQuery) passes {len(fit['checks'])} automated fit checks; the 2,000 mAh cell of the first design does not fit and a ≈ 500 mAh cell (about 8.6 h duty-cycled, calculated) is used.")
d.image(A + r"\fig16_10_pcb_top.png", width_cm=11.0, caption="Fig. 28-6  Generated PCB layout, top copper.")
d.image(A + r"\fig19_3_exploded.png", width_cm=12.5, caption="Fig. 28-7  Casing, exploded view.")
d.h2("4.4  Firmware workflow")
d.image(A + r"\fig12_3_state.png", width_cm=15.0, caption="Fig. 28-8  Device state machine: BOOT, IDLE, CAPTURE, ANALYSE, RESULT, SYNC, SLEEP, FAULT; errors E-MIC, E-INF, E-SD, E-PPG, E-GAUGE.")
d.h2("4.5  Data design and interfaces")
d.p("A session on the card is a folder S000x/ with rec.wav (6.144 s, 16 kHz, 16-bit) and meta.json (device, battery, SpO₂, HR, motion flag, status VALID / INVALID / FAULT, three windows with probabilities). The backend stores sessions, recordings, windows, predictions, diagnosis predictions and append-only labels in SQLite with foreign keys and CHECK constraints; each WAV has a SHA-256.")
d.image(A + r"\fig12_7b_er.png", width_cm=14.0, caption="Fig. 28-9  Entity-relationship diagram of the session database.")
d.h2("4.6  User interface")
d.image(A + r"\fig16_2_sessions_valid.png", width_cm=13.5, caption="Fig. 28-10  Sessions view of the dashboard.")

# ------------------------------------------------------------------------------------------------ 5 implementation
d.h1("5  Implementation")
rows = [["Component", "Lines", "What it contains", "Verified by"]]
what = {"firmware core (C)": ("pulmo_dsp / logic / session / json / tables, headers", "46 checks + parity test (PC)"),
        "firmware hardware layer + main": ("ESP-IDF drivers (I²S, I²C, SPI, LED, buzzer, BLE) and app_main", "**not compiled** (no ESP-IDF)"),
        "PC test bench and parity test": ("test_core.c, build_host.py, test_dsp_vs_python.py", "runs on the PC"),
        "device simulator + SD importer": ("device_sim.py, import_sd.py, model builder", "integration run"),
        "backend session store / API / export": ("SQLite store, validation, REST API, labelled export", "20 tests (incl. validation)"),
        "backend tests": ("session tests, firmware contract test, upload-validation tests", "20 tests pass"),
        "dashboard Sessions view": ("React list/detail/label view", "screenshots, timing"),
        "deployment package": ("run_server, smoke test, release packager, Docker/systemd files", "smoke test 15 checks; Docker **not built**")}
for k, v in LOC.items():
    rows.append([k, str(v), what[k][0], what[k][1]])
d.table(rows, [5.0, 1.4, 6.8, 4.2], caption="Code written for the system (physical lines, counted by script)", size=8, align=["l", "r", "l", "l"])
d.p("Existing group code that was modified: respiratory-dashboard/backend/app.py (+3 lines for the session blueprint; upload validation rewritten for Task 31, see §6.4) and frontend/src/App.jsx (about 20 lines: Analyse | Sessions navigation). The rest of the ML pipeline (scripts/train_multitask.py, src/, pytorch_models/) is the ML members’ code and was not changed.")
d.h2("5.1  How a measurement runs through the system")
d.numbered(["CAP pressed: the I²S DMA fills a 10.75 s ring buffer; three 3.072 s windows with 50 % overlap are cut out.", "Each window passes the quality gate (RMS between −78 and −6 dBFS, clipping ≤ 0.1 %, IMU motion); three failures give INVALID.",
            "Zero-phase band-pass, log-mel 128 × 192, z-score, int8 quantisation; the model returns four sound and seven diagnosis probabilities per window.", "The mean of valid windows, multiplied by the class weights [0.8, 0.5, 2.0, 10.0], gives the class; LED and buzzer show it.",
            "rec.wav and meta.json are written to the card; later import_sd.py posts each folder to /api/sessions; the backend validates, hashes and stores it; the dashboard lists it."])

# ------------------------------------------------------------------------------------------------ 6 tests
d.h1("6  Tests")
d.h2("6.1  Test protocol and what could be executed")
d.p("The protocol (Task 10) defines 13 hardware (HM-1…HM-13) and 10 software measures (SM-1…SM-10). Without the board, **none of the hardware measures could be executed**. Of the software measures SM-6 (parity), SM-8 (size, MACs), SM-9 (API) and the timing part of SM-10 were run; SM-1…SM-3 were computed from a saved matrix; "
    "SM-4, SM-5, SM-7 and the usability part of SM-10 were not run (no data, checkpoints or users). The full coverage table with reasons is in Task 21 §3.")
d.h2("6.2  Automated suites")
rows = [["Suite", "Result", "Date"],
        ["C firmware core (46 checks: DSP, quality gate, session FSM, faults, PPG, WAV, JSON)", "46 / 46 pass", TODAY],
        ["DSP parity vs scipy / librosa (50 vectors)", f"max error {sm6['worst_maxerr']:.3f} z; int8 ≤ {sm6['lsb_max']} LSB", TODAY],
        ["Backend unit tests (sessions, contract with firmware, upload validation)", "20 / 20 pass", TODAY],
        ["Deployment smoke test", "15 / 15 pass", TODAY],
        ["Storage check (constraints, hashes, backup/restore, 1,000-session load)", "27 / 27 pass; 66 ms per session", TODAY],
        ["Integration run (5 simulated sessions, 7 invalid requests)", "all as expected", "16 Oct 2026"]]
d.table(rows, [10.0, 4.6, 2.6], caption="Regression suites", size=8)
d.h2("6.3  Measurement conditions")
d.p("Intel i7-10750H laptop, Windows 11, mains power, Python 3.13, NumPy 2.2, SciPy 1.16, TensorFlow 2.20, Edge (headless) for browser tests, waitress with 6 threads; synthetic audio only; one client. All timing numbers are PC timings, not ESP32-S3 timings.")
d.h2("6.4  Defects found by the tests, and their correction")
d.p(f"Executing SM-9 against the prototype showed that **{inv['prototype']['wrong_status_200']} of 30** invalid trials were answered with HTTP 200 instead of 400 (/api/predict validated the upload only after checking for model weights), **{inv['prototype']['http_500_traceback']}** answered with HTTP 500 and a Python traceback in the response (corrupt or empty WAV on /api/visualize), "
    "and uploads were stored under the client’s file name (two users uploading the same name could overwrite or delete each other’s file). All three were corrected in app.py (validate first, 400 invalid_audio, generic 500, unique internal file name, 16 MB limit with JSON 413), four unit tests were added, and the series was repeated: "
    f"{inv['final']['as_documented']} of 30 invalid trials now answer as documented, none returns a traceback, no file is left in uploads/. A first SM-9 run was discarded because the test harness itself blocked the server (unread output pipe); this is recorded in Task 21.")

# ------------------------------------------------------------------------------------------------ 7 results
d.h1("7  Results")
d.p("All values below come from logs/t22_results.json, produced by source/t22_calc.py from the raw data of Task 21 (xlsx and CSV). Conditions are as in §6.3.")
d.h2("7.1  Classification (saved validation results)")
d.image(A + r"\fig22_5_classification.png", width_cm=15.0, caption="Fig. 28-11  Saved validation matrix of the Sem 6 model and official score by configuration (Sem 7 values quoted from Brief Rev 2).")
d.table([["Quantity", "Value"],
         ["Sem 6 saved matrix: Sp / Se (class-correct) / official score", f"{clf['Sp'] * 100:.1f} % / {clf['Se_strict'] * 100:.1f} % / {clf['official_strict'] * 100:.2f} %"],
         ["Same matrix, macro one-vs-rest score", f"{clf['macro'] * 100:.2f} %"],
         ["Sem 7 Arm A (63 frames), 3 seeds, official", f"{ARM_A:.2f} ± 7.07 % (seeds 54.12, 48.67, 37.16)"],
         ["Sem 7 Arm B (192 frames), 3 seeds, official / macro", f"{ARM_B:.2f} ± 0.34 % / 63.26 ± 1.36 %"],
         ["Arm B Normal / Wheeze recall", "64.0 % / 36.7 %"],
         ["Held-out test score", "not evaluated"]], [9.0, 8.2], caption="Classification results", size=8)
d.h2("7.2  Firmware parity and timing")
d.image(A + r"\fig22_1_parity.png", width_cm=14.0, caption="Fig. 28-12  Largest feature error per test vector, C firmware vs python training pipeline (limit 0.25).")
d.image(A + r"\fig22_2_timing.png", width_cm=14.5, caption="Fig. 28-13  Processing time on the PC: C feature chain and int8 models (not ESP32-S3).")
d.h2("7.3  Model budget")
d.image(A + r"\fig22_6_budget.png", width_cm=14.5, caption="Fig. 28-14  Compute per window and calculated real-time duty at an assumed throughput.")
d.table([["Model", "Params", "int8 [kB]", "MMAC", "Duty at 150 MMAC/s [%]"],
         ["A, 63 frames (Sem 6)", "522,763", f"{A63['size_kb']:.1f}", f"{A63['mmac']:.1f}", f"{A63['duty_total'] * 100:.0f}"], ["B, 192 frames (Rev A)", "522,763", f"{B['size_kb']:.1f}", f"{B['mmac']:.1f}", f"{B['duty_total'] * 100:.0f}"],
         ["L1, width ×0.5", "131,851", f"{L1['size_kb']:.1f}", f"{L1['mmac']:.1f}", f"{L1['duty_total'] * 100:.0f}"], ["L2, + separable conv", "46,843", f"{L2['size_kb']:.1f}", f"{L2['mmac']:.1f}", f"{L2['duty_total'] * 100:.0f}"],
         ["L3, width ×0.25", "33,547", f"{L3['size_kb']:.1f}", f"{L3['mmac']:.1f}", f"{L3['duty_total'] * 100:.0f}"]], [5.4, 2.4, 2.6, 2.4, 4.4], caption="Size and compute (measured in Task 14; duty calculated with DSP 0.15 s and cadence 1.536 s – both assumptions)", size=8, align=["l", "r", "r", "r", "r"])
d.h2("7.4  Backend and dashboard")
d.image(A + r"\fig22_3_api_latency.png", width_cm=14.5, caption="Fig. 28-15  API latency of valid requests (prototype and corrected build).")
d.image(A + r"\fig22_4_invalid.png", width_cm=13.5, caption="Fig. 28-16  Outcome of 30 invalid uploads per build.")
d.p(f"/api/visualize: median {api['final']['POST /api/visualize']['median'] * 1000:.0f} ms, p95 {api['final']['POST /api/visualize']['p95'] * 1000:.0f} ms over 150 requests (limit 3 s); session ingest median {api['final']['POST /api/sessions']['median'] * 1000:.0f} ms; dashboard load {ui['load_dcl']['median']:.0f} ms (DOMContentLoaded, empty cache); "
    f"upload-to-spectrogram median {ui['upload_to_spectrogram']['median'] / 1000:.2f} s.")
d.h2("7.5  Hardware design values (simulation, not measurement)")
d.table([["Quantity", "Simulated value", "Limit / note"],
         ["+3V3 rail minimum during 520 mA load steps (470 µF)", "3.293 V", "≥ 3.00 V"], ["Buck-boost output over 3.0–4.3 V battery", "3.300 V, flat", "plain buck leaves regulation below 3.57 V"],
         ["Microphone-rail noise at the pin", "0.33 mVpp (44.7 dB below mic floor)", "dedicated LDO"], ["I²C rise time, 4.7 kΩ, 150 pF", "598 ns", "standard mode only"],
         ["Buzzer FET on-state drop (logic-level, Rev A.1)", "≈ 0 mV (2N7002: 1.44 V)", "–"], ["Run-time with ≈ 500 mAh cell, duty-cycled", "≈ 8.6 h (calculated)", "continuous capture ≈ 3.3 h"]],
        [8.0, 5.0, 4.2], caption="Hardware values from LTspice (Task 14) and calculation – not bench measurements", size=8)

# ------------------------------------------------------------------------------------------------ 8 discussion
d.h1("8  Discussion")
d.h2("8.1  Meaning of the results")
d.bullets([f"The window correction is the one change in the project that passed a pre-registered decision rule; it also removed a failure mode (one of three 63-frame seeds below the floor). It cost no parameters.",
           f"Against the literature the model behaves like a from-scratch system of its size; the gap to pre-trained systems is the price of the memory budget. Its operating point (high sensitivity, low specificity) is a consequence of class weighting and should be set deliberately for the intended use.",
           f"The central engineering finding is negative: the adopted model costs {B['mmac']:.0f} MMAC and does not fit real time on the ESP32-S3; compression is a requirement, and the compact candidates are untrained.",
           "The test protocol paid for itself: executing only its software part found three real defects in a backend that had passed its original tests."])
d.h2("8.2  Limitations and sources of error")
d.bullets(["No hardware measurement exists; nothing was fabricated, soldered, powered or printed. Do not read the simulated values as performance.",
           "All classification numbers are validation numbers; the held-out test score is missing, and the brief expects it to be lower (48–54 %).",
           f"Three seeds; Both has 29 validation cycles (one cycle = 3.4 points of recall); the saved matrix ({clf['official_strict'] * 100:.2f} %) and the brief (50.53 %) disagree for the Sem 6 model; README Normal recall 97 % is not supported by the matrix (52.2 %).",
           "Firmware, backend and dashboard were tested with synthetic audio, a random-weight model and a simulated device; the ESP-IDF hardware layer was never compiled; the Docker image was never built.",
           "Literature values are second-hand (Task 9); the comparison mixes validation and test results and is therefore indicative, not conclusive.",
           "app.py still builds a 126-frame SE-block model while the firmware model uses 192 frames without SE blocks; weights of one cannot be loaded into the other."])
d.h2("8.3  Ethics and safety")
d.p("No patient or volunteer data were collected; ICBHI is a public database. The device and software are not medical devices and must not be used for diagnosis. The LiPo cell requires a protection circuit; the manual (Task 26) lists the safety rules.")

# ------------------------------------------------------------------------------------------------ 9 conclusion
d.h1("9  Conclusion and future work")
d.p("**Completed and verified:** objectives O5, O6 and O8 in software; the firmware core and its parity with the training pipeline (part of O3); the hardware design with simulation and generated PCB/casing (part of O7). "
    f"**Partly:** O1 (53.86 % validation, no test score), O2, O3, O7. **Not achieved:** O4, real-time inference on the device – the requirement was quantified and the adopted model shown not to meet it.")
d.p("**Proposed future work (not done):** (1) the single pre-registered test evaluation; (2) train L1/L2 for three seeds and compare with B; (3) reconcile the 41.96 / 50.53 / 62.26 % scores and fix the README; (4) align app.py with the firmware model and load trained weights; (5) build the Rev A.1 board and run HM-1…HM-10; "
    "(6) compile the firmware and measure ESP32-S3 latency, memory and power (HM-12, HM-7); (7) print the casing and measure the coupler response (HM-6); (8) usability study with 5 users; (9) device- and patient-specific tuning with the SD-card corpus; (10) clinical validation under ethics approval. Targets and tests are in Task 25.")

# ------------------------------------------------------------------------------------------------ references
d.h1("References")
for line in cite.listing():
    d.p(line, size=8.5, after=2)
d.p("Entries marked CHECK: title, authors, venue and year were confirmed by web search on %s; page numbers or DOI were not and should be completed from the publisher page. The other 25 papers of the 40-paper table (see §2, Table 28.2) are identified by author, venue and year as recorded in Task 9; their full titles were not re-verified for this report." % TODAY, size=8, italic=True)

# ------------------------------------------------------------------------------------------------ appendices
d.h1("Appendix A  Declaration and signatures")
d.p("We declare that the work described in this report was carried out by the members of the group named below, that the data, results and sources are reported as they were obtained, that simulated, assumed and quoted values are identified as such, and that no hardware measurement is claimed that was not made.")
d.table([["Name", "Programme", "Signature", "Date"], ["Hasya Abburi", "LY IT", "", ""], ["Tanisha Lohiya", "LY IT", "", ""], ["Somin Shah", "LY EXCP", "", ""], ["Preksha Bhandari", "LY EXCP", "", ""], ["Guide / faculty (if required)", "", "", ""]],
        [5.4, 3.0, 6.0, 2.8], size=10, zebra=False)
d.h1("Appendix B  Files and how to reproduce")
rows = [["Item", "Where"],
        ["This report (editable / PDF)", "Task28_Final_Technical_Report.docx / .pdf; generator source/t28_doc.py"],
        ["Raw performance data", "Task21_Raw_Performance_Data.xlsx, logs/t21/ (measurement scripts source/t21_measure_*.py)"],
        ["Calculations and figures", "source/t22_calc.py → logs/t22_results.json, assets/fig22_*.png; Task22_Calculation_Workbook.xlsx"],
        ["Literature table, 40 papers", "Task09_Half_Pyramid_Comparison_Table.xlsx; source/t09_data.py"],
        ["Test protocol and recording workbook", "Task10_Experimental_Test_Protocol.pdf, Task10_Data_Recording_Template.xlsx"],
        ["Design files", "design_files/ (pin map, BOM, netlist, schema, API spec, draw.io sources); system/pcb/out/*.kicad_pcb; system/cad/out/*.step *.stl"],
        ["Code", "system/firmware, system/device_sim, system/deploy, respiratory-dashboard/backend (session_*.py, tests), frontend SessionsView"],
        ["Rebuild the numbers", "python source/t21_measure_sw.py; t21_measure_api.py --tag final; t21_measure_ui.py --tag final; python source/t22_calc.py"],
        ["Run everything on a PC", "system/README.md (quick start); python system/deploy/smoke_test.py"]]
d.table(rows, [5.0, 12.2], caption="Files", size=8)
d.h1("Appendix C  Defect and open-issue register")
rows = [["#", "Item", "Status"],
        ["1", "/api/predict answered 200 to invalid requests", "fixed, tested"], ["2", "/api/visualize 500 + traceback for corrupt WAV", "fixed, tested"], ["3", "uploads stored under client file name", "fixed, tested"], ["4", "no Flask-level size limit", "fixed (16 MB, JSON 413)"],
        ["5", "saved matrix 41.96 % vs brief 50.53 % vs README Normal recall 97 %", "open"], ["6", "model B 346.9 MMAC > 100 MMAC", "open (compact variants untrained)"], ["7", "app.py 126-frame SE model vs firmware 192-frame model", "open"],
        ["8", "hardware layer never compiled, Docker never built, board/casing not built", "open"], ["9", "held-out test evaluation not run", "open"], ["10", "microSD socket orientation (J2) and battery size (Task 13)", "fixed in Rev A.1 / casing"]]
d.table(rows, [0.8, 12.0, 4.4], caption="Defects and open issues", size=8)
finish(d, "Task28_Final_Technical_Report.docx")
