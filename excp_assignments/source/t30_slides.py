"""Task 30 - Viva defense slides: editable PPTX + PDF, built with PowerPoint (COM). Speaker notes hold the talking points and likely questions."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa
import win32com.client
from PIL import Image

R = jload(LOGS + r"\t22_results.json")
clf, bud, api, inv, sm6, dsp, tfp, ui = R["clf"], R["budget"], R["api"], R["invalid"], R["sm6"], R["dsp"], R["tflite_pc"], R["ui"]
B, L1 = bud["models"]["B 192f  (Rev A, adopted)"], bud["models"]["L1 192f width x0.5"]


def rgb(r, g, b):
    return r + g * 256 + b * 65536


NAVY, BLUE, ORANGE, GREEN, GREYT, LIGHT, RED, AMBER = rgb(31, 58, 95), rgb(42, 120, 214), rgb(235, 104, 52), rgb(27, 175, 122), rgb(82, 81, 78), rgb(243, 246, 250), rgb(192, 57, 43), rgb(237, 161, 0)
W, H = 960, 540
app = win32com.client.Dispatch("PowerPoint.Application")
pres = app.Presentations.Add(WithWindow=False)
pres.PageSetup.SlideWidth, pres.PageSetup.SlideHeight = W, H
n_slide = [0]


def new(title, notes="", kicker=None):
    n_slide[0] += 1
    s = pres.Slides.Add(n_slide[0], 12)       # ppLayoutBlank
    bar = s.Shapes.AddShape(1, 0, 0, W, 8)
    bar.Fill.ForeColor.RGB = NAVY
    bar.Line.Visible = False
    t = s.Shapes.AddTextbox(1, 40, 22, W - 80, 56)
    t.TextFrame.WordWrap = True
    r = t.TextFrame.TextRange
    r.Text = title
    r.Font.Name, r.Font.Size, r.Font.Bold, r.Font.Color.RGB = "Calibri", 30, True, NAVY
    if kicker:
        k = s.Shapes.AddTextbox(1, 40, 70, W - 80, 24)
        k.TextFrame.TextRange.Text = kicker
        k.TextFrame.TextRange.Font.Size, k.TextFrame.TextRange.Font.Color.RGB, k.TextFrame.TextRange.Font.Name = 14, GREYT, "Calibri"
    f = s.Shapes.AddTextbox(1, 40, H - 28, W - 80, 20)
    f.TextFrame.TextRange.Text = f"PulmoScan · K. J. Somaiya College of Engineering · viva {TODAY} · {n_slide[0]}"
    f.TextFrame.TextRange.Font.Size, f.TextFrame.TextRange.Font.Color.RGB, f.TextFrame.TextRange.Font.Name = 10, GREYT, "Calibri"
    if notes:
        s.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = notes
    return s


def text(s, items, left=40, top=100, width=W - 80, height=380, size=20, bullets=True, color=None, bold_first=False):
    tb = s.Shapes.AddTextbox(1, left, top, width, height)
    tb.TextFrame.WordWrap = True
    tr = tb.TextFrame.TextRange
    tr.Text = "\r".join(items)
    tr.Font.Name, tr.Font.Size = "Calibri", size
    tr.Font.Color.RGB = color or rgb(26, 26, 25)
    tr.ParagraphFormat.SpaceAfter = 6
    if bullets:
        tr.ParagraphFormat.Bullet.Visible = True
        tr.ParagraphFormat.Bullet.Character = 8226
        tb.TextFrame.Ruler.Levels(1).FirstMargin = 0
        tb.TextFrame.Ruler.Levels(1).LeftMargin = 20
    return tb


def pic(s, path, left, top, width, height):
    with Image.open(path) as im:
        w, h = im.size
    sc = min(width / w, height / h)
    pw, ph = w * sc, h * sc
    return s.Shapes.AddPicture(path, 0, -1, left + (width - pw) / 2, top + (height - ph) / 2, pw, ph)


def box(s, left, top, width, height, title, body, fill=LIGHT, tcolor=NAVY, size=16):
    sh = s.Shapes.AddShape(5, left, top, width, height)
    sh.Fill.ForeColor.RGB = fill
    sh.Line.ForeColor.RGB = rgb(200, 205, 215)
    tf = sh.TextFrame
    tf.WordWrap = True
    tf.MarginLeft = tf.MarginRight = 12
    tf.VerticalAnchor = 1
    tr = tf.TextRange
    tr.Text = title + "\r" + body
    tr.Font.Name, tr.Font.Size, tr.Font.Color.RGB = "Calibri", size, rgb(26, 26, 25)
    tr.ParagraphFormat.Alignment = 1
    p1 = tr.Paragraphs(1)
    p1.Font.Bold, p1.Font.Size, p1.Font.Color.RGB = True, size + 3, tcolor
    return sh


def table(s, rows, left, top, width, height, col_w=None, size=13, header=NAVY):
    nr, nc = len(rows), len(rows[0])
    sh = s.Shapes.AddTable(nr, nc, left, top, width, height)
    t = sh.Table
    for c in range(nc):
        if col_w:
            t.Columns(c + 1).Width = col_w[c]
    for r in range(nr):
        for c in range(nc):
            cell = t.Cell(r + 1, c + 1)
            tr = cell.Shape.TextFrame.TextRange
            tr.Text = rows[r][c]
            tr.Font.Name, tr.Font.Size = "Calibri", size
            tr.Font.Bold = (r == 0)
            if r == 0:
                cell.Shape.Fill.ForeColor.RGB = header
                tr.Font.Color.RGB = rgb(255, 255, 255)
            else:
                cell.Shape.Fill.ForeColor.RGB = LIGHT if r % 2 == 0 else rgb(255, 255, 255)
                tr.Font.Color.RGB = rgb(26, 26, 25)
    return sh


# ------------------------------------------------------------------------------------------------ 1 title
s = pres.Slides.Add(1, 12)
n_slide[0] = 1
bg = s.Shapes.AddShape(1, 0, 0, W, H)
bg.Fill.ForeColor.RGB = NAVY
bg.Line.Visible = False
t = s.Shapes.AddTextbox(1, 60, 130, W - 120, 120)
t.TextFrame.WordWrap = True
t.TextFrame.TextRange.Text = "PulmoScan"
t.TextFrame.TextRange.Font.Size, t.TextFrame.TextRange.Font.Bold, t.TextFrame.TextRange.Font.Color.RGB, t.TextFrame.TextRange.Font.Name = 60, True, rgb(255, 255, 255), "Calibri"
t2 = s.Shapes.AddTextbox(1, 60, 235, W - 120, 120)
t2.TextFrame.WordWrap = True
t2.TextFrame.TextRange.Text = "AI-Based Respiratory Disorder Detection Using Audio and Sensors\rFinal viva – problem, method, measured results, limits"
t2.TextFrame.TextRange.Font.Size, t2.TextFrame.TextRange.Font.Color.RGB, t2.TextFrame.TextRange.Font.Name = 24, rgb(225, 232, 245), "Calibri"
t3 = s.Shapes.AddTextbox(1, 60, 400, W - 120, 100)
t3.TextFrame.WordWrap = True
t3.TextFrame.TextRange.Text = "Hasya Abburi (LY IT) · Tanisha Lohiya (LY IT) · Somin Shah (LY EXCP) · Preksha Bhandari (LY EXCP)\rK. J. Somaiya College of Engineering · " + TODAY
t3.TextFrame.TextRange.Font.Size, t3.TextFrame.TextRange.Font.Color.RGB, t3.TextFrame.TextRange.Font.Name = 16, rgb(200, 212, 235), "Calibri"
s.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = ("Opening (30 s): PulmoScan is a lung-sound classifier plus a recorder design plus a server and dashboard. Today I will separate three things clearly: what was MEASURED, what was SIMULATED or ASSUMED, and what is NOT DONE. "
                                                               "The board has not been built, so there is no hardware measurement in this talk.")

# ------------------------------------------------------------------------------------------------ 2 problem
s = new("Problem and intended user", "Say: auscultation needs a trained listener and a quiet room; crackles are 5-100 ms bursts, wheezes are continuous tones. Goal: a cheap recorder with an on-device classifier and a way to store and label recordings. "
        "Users: students, researchers and later trained health workers. NOT a diagnostic device. Likely question: 'Why on-device?' - privacy, no connectivity, instant feedback; but this is the objective we did not achieve.")
text(s, ["Chest auscultation is the first step in assessing respiratory disease – but it needs a trained listener and a quiet room",
         "Crackles (5–100 ms bursts) and wheezes (continuous tones) are the key findings",
         "Idea: a low-cost contact stethoscope that records, checks signal quality, classifies on the device and stores sessions for review and labelling",
         "Users: students, researchers, later trained health workers – **research prototype, not a medical device**".replace("**", "")],
     size=22, top=110)
box(s, 40, 400, 880, 90, "Classes (ICBHI 2017)", "Normal · Crackle · Wheeze · Both  –  5,319 cycles, 101 patients, patient-level split 63 / 19 / 19 patients", size=16)

# ------------------------------------------------------------------------------------------------ 3 objectives
s = new("Objectives and where we stand", "Go through the rows quickly; the point is that status words are earned: Achieved = built and verified by a stated test. O4 (real time on the device) is NOT achieved: we showed the adopted model does not meet the budget. "
        "Q: 'What is your main achievement?' - the window correction (+7.2 points, seed spread 7.07 -> 0.34), the verified software chain, and the finding that the model must be compressed.")
table(s, [["#", "Objective", "Status", "Evidence"],
          ["O1", "4-class lung-sound classification (ICBHI)", "Partly", "53.86 ± 0.34 % official, validation; no test score"],
          ["O2", "Diagnosis head (7 classes)", "Partly", "implemented; no official-split result"],
          ["O3", "Capture + quality gate on device", "Partly", "C core: 46 checks, parity ≤ 1 LSB; no hardware"],
          ["O4", "Real-time on ESP32-S3", "Not achieved", f"model B {B['mmac']:.0f} MMAC; calculated duty {B['duty_total'] * 100:.0f} %"],
          ["O5", "Store + transfer sessions", "Achieved (software)", "27 storage checks; import; 1,000-session test"],
          ["O6", "Dashboard", "Achieved (software)", "20 tests; usability not tested"],
          ["O7", "Hardware design + verification", "Partly", "simulations, generated PCB, casing fit; nothing built"],
          ["O8", "Rigorous evaluation + literature", "Achieved (method)", "23-measure protocol, 40-paper review"]],
      40, 100, 880, 380, col_w=[40, 300, 150, 390], size=14)

# ------------------------------------------------------------------------------------------------ 4 literature
s = new("Literature gap: 40 papers reviewed", "Key facts: 18 of the 40 papers report official-split Score with Se and Sp. From-scratch systems 47.0-56.8 %; pre-trained 55.3-63.5 %. AST has ~87 M parameters, 166x our model. Only two papers target low-power hardware and neither reports latency, memory in kB or energy. "
        "Only two report a spread over seeds. Accuracy-only 95 %+ results come from non-patient-independent splits and are not comparable (Brief section 10). Q: 'Why not use a pre-trained model?' - it cannot fit an ESP32-S3.")
text(s, ["18 of 40 papers give official-split Score with Se and Sp – the basis for a fair comparison",
         "From scratch: 47.0–56.8 %   ·   pre-trained (ImageNet / AudioSet / LAION): 55.3–63.5 %",
         "Best backbones are ≈ 87 M parameters (AST) – about 166× our 0.52 M-parameter model",
         "Edge papers (2 of 40) report **no latency, memory in kB or energy**".replace("**", ""),
         "Only 2 papers report a spread over seeds; accuracies of 95 %+ rest on splits that are not patient-independent"],
     size=21, top=105)
box(s, 40, 400, 880, 90, "Gap this project addresses", "measured, patient-independent results on a model small enough for a microcontroller – with the compute budget stated and failures reported", fill=rgb(255, 244, 184), size=16)

# ------------------------------------------------------------------------------------------------ 5 architecture
s = new("System architecture", "Walk left to right: chest bell and microphone, C firmware core, model, SD card, import, backend, dashboard. Colour code: green = real code run on a PC; amber = simulated stand-ins for hardware; red = model with random weights. "
        "Q (hardware member): 'How can the firmware be tested without the board?' - a table of function pointers (HAL); on the PC a simulator fills it; the same C source goes into the ESP-IDF image.")
pic(s, A + r"\fig18_1_interface.png", 40, 90, 880, 420)

# ------------------------------------------------------------------------------------------------ 6 hardware
s = new("Hardware design (Rev A.1) – designed and simulated, not built", "Parts: ESP32-S3-WROOM-1-N16R8; ICS-43434 MEMS mic; MAX30102; LSM6DSO; BQ24074; TPS63021 buck-boost; TPS7A2030 mic LDO; logic-level AO3400A; WS2812B; microSD; USB-C. "
        "Simulation results: rail min 3.293 V; mic-rail noise 0.33 mVpp; I2C 598 ns (standard mode); buzzer FET 1.44 V drop removed. PCB checks by script, not KiCad DRC. The 2,000 mAh battery does not fit; the casing uses a ~500 mAh cell. "
        "Q: 'Did you measure the noise floor?' - No. It is HM-3 in the protocol and needs the board.")
pic(s, A + r"\fig16_10_pcb_top.png", 40, 95, 430, 400)
pic(s, A + r"\fig19_3_exploded.png", 490, 95, 430, 260)
text(s, ["Rail min 3.293 V (sim.) · mic-rail noise 0.33 mVpp (sim.)", f"PCB: {83} parts, 45 nets, 0 shorts (script check)", "Casing: 12 fit checks pass; nothing printed"], left=490, top=365, width=430, height=130, size=15)

# ------------------------------------------------------------------------------------------------ 7 implementation
s = new("Implementation: what was written and how it is tested", "Numbers are physical lines counted by script. Emphasise: hardware layer is NOT compiled (no ESP-IDF), Docker NOT built. Everything else ran. The 20 backend tests include a contract test: the meta.json produced by the real C code is accepted by the backend validator - this found a real bug (-180 dBFS silence level).")
table(s, [["Component", "Size", "Verification"],
          ["Firmware core (C)", "≈ 900 lines", "46 checks + parity vs scipy/librosa"],
          ["Device simulator + SD importer", "≈ 490 lines", "integration run (5 sessions, 7 bad requests)"],
          ["Backend session store / API", "≈ 540 lines", "20 unit tests, 27 storage checks"],
          ["Dashboard Sessions view", "≈ 330 lines", "screenshots, timing"],
          ["Deployment package", "≈ 290 lines", "smoke test: 15 checks"],
          ["ESP-IDF hardware layer", "≈ 800 lines", "**not compiled**".replace("**", "")]],
      40, 110, 880, 300, col_w=[300, 160, 420], size=16)

# ------------------------------------------------------------------------------------------------ 8 method
s = new("Method: the window defect and the seed rule", "Finding of Sem 7: training cropped every spectrogram to 63 frames (1.0 s) while the mean cycle is 2.7 s - 100 % of cycles truncated, 62 % of audio unseen, pathological classes more than Normal. "
        "192 frames recover 92.9 %. Decision rule fixed in writing before the runs: difference of means larger than pooled SD, three seeds. Arms C (GAP+GMP) and D (256 frames) failed the rule. "
        "Q: 'Is the improvement real?' - validated over 3 seeds against a pre-registered rule; but it is a validation result; test not yet run.")
pic(s, A + r"\fig24_2_window.png", 40, 100, 470, 360)
text(s, ["63 frames = 1.0 s; mean cycle = 2.7 s → 62 % of every cycle was never seen", "192 frames (3.1 s) recover 92.9 % at **zero** extra parameters".replace("**", ""), "Rule fixed in advance: Δmean > pooled SD, seeds 0, 1, 2", "Official score: 46.65 ± 7.07 % → 53.86 ± 0.34 %", "Two further arms failed the rule"], left=530, top=105, width=400, height=380, size=18)

# ------------------------------------------------------------------------------------------------ 9 classification
s = new("Result 1 – classification (validation)", "Everything on this slide is a VALIDATION result. The saved matrix gives 41.96 % official (macro 62.26 %); the brief states 50.53 % for the same model - unresolved. README says Normal recall 97 %, matrix says 52.2 %. "
        "Q: 'Why is macro 62 % but official 42 %?' - macro averages four one-vs-rest problems; true negatives of small classes inflate specificity; official score uses Normal recall and pooled abnormal recall.")
pic(s, A + r"\fig22_5_classification.png", 40, 95, 880, 360)
text(s, [f"Saved matrix: Sp {clf['Sp'] * 100:.1f} %, Se {clf['Se_strict'] * 100:.1f} %, official {clf['official_strict'] * 100:.2f} %, macro {clf['macro'] * 100:.2f} %  – the earlier “62 %” was the macro score", "**No test-set score yet** – the one pre-registered evaluation is still to be run".replace("**", "")], top=455, height=70, size=15, left=40, width=880)

# ------------------------------------------------------------------------------------------------ 10 parity
s = new("Result 2 – firmware features equal the training pipeline", f"Method: 50 synthetic vectors (ICBHI audio is not in the repo): 10 each normal/crackle/wheeze/both-like + 10 stress. C core vs scipy filtfilt + librosa mel. Result: largest element error {sm6['worst_maxerr']:.3f} z-score units (limit 0.25), int8 within 1 LSB, top-1 identical 50/50. "
        f"Caveat: random-weight model; shows arithmetic equality, not correct classification. PC timing: feature chain {dsp['feat']['median']:.1f} ms median; not ESP32-S3.")
pic(s, A + r"\fig22_1_parity.png", 40, 95, 560, 300)
text(s, [f"50 vectors, 3.072 s each", f"worst element error {sm6['worst_maxerr']:.3f} (limit 0.25)", f"int8 differences ≤ {sm6['lsb_max']} LSB", f"C chain on PC: {dsp['feat']['median']:.1f} ms (median of 100)", "audio synthetic, weights random → proves the arithmetic, not the diagnosis"], left=620, top=105, width=310, height=330, size=17)

# ------------------------------------------------------------------------------------------------ 11 budget
s = new("Result 3 – the adopted model does not fit the device", f"Model B: 346.9 MMAC per window (design limit 100), 534.5 kB int8, arena ~960 kB. At an ASSUMED 150 MMAC/s and 0.15 s DSP: duty {B['duty_total'] * 100:.0f} % of the 1.536 s cadence. Break-even ~250 MMAC/s. L1 (half width): 88.5 MMAC, calculated duty {L1['duty_total'] * 100:.0f} %, untrained. "
        "The throughput and DSP time are assumptions: HM-12 on the board will replace them. Q: 'Is 150 MMAC/s realistic?' - It is an assumption stated as such; the sensitivity table shows the conclusion for 60 to 300 MMAC/s.")
pic(s, A + r"\fig22_6_budget.png", 40, 95, 880, 360)
text(s, ["Model B: 346.9 MMAC → calculated duty 160 % (assumed 150 MMAC/s)  ·  L1: 88.5 MMAC → 48 %, **untrained**".replace("**", ""), "Compression is a requirement, not an option"], top=455, height=70, size=15, left=40, width=880)

# ------------------------------------------------------------------------------------------------ 12 backend
s = new("Result 4 – the test protocol found three real defects", "Executing only the software part of the protocol (SM-9) against the prototype backend: 12 of 30 invalid trials got HTTP 200 instead of 400; 6 got HTTP 500 with a Python traceback in the body; uploads stored under the client's file name (collision). "
        "All fixed, 4 unit tests added; repeated: 30 of 30 as documented. Also say: my first run hung because my test harness did not read the server's output pipe - I discarded it and said so. Latency: /api/visualize median 0.43 s, p95 0.48 s, limit 3 s.")
pic(s, A + r"\fig22_4_invalid.png", 40, 100, 560, 190)
text(s, [f"Prototype: {inv['prototype']['as_documented']} of 30 invalid trials answered as documented", f"Corrected: {inv['final']['as_documented']} of 30; no traceback leaks; no file left behind", f"Analysis latency median {api['final']['POST /api/visualize']['median'] * 1000:.0f} ms, p95 {api['final']['POST /api/visualize']['p95'] * 1000:.0f} ms (limit 3 s)", "Discarded run: my harness blocked the server – reported, repeated"], left=40, top=300, width=880, height=200, size=17)
pic(s, A + r"\fig22_3_api_latency.png", 610, 95, 320, 210)

# ------------------------------------------------------------------------------------------------ 13 comparison
s = new("Comparison with the literature", "Arm B 53.86 % is above 4 of 6 from-scratch systems, level with LungAttn 53.90, below ARSC-Net 56.76; 1.4-9.7 points below pre-trained ones. Specificity 64.0 % is lower than 17 of 18 papers; derived sensitivity ~43.7 % is higher than 5 of 6 from-scratch systems - class weighting trades Sp for Se. "
        "Caveats: validation vs test; 3 seeds; literature values second-hand; Se of Arm B derived from Normal recall and the score. Q: 'Why is yours lower than AST?' - no pre-training, 2,891 training cycles, size budget.")
pic(s, A + r"\fig23_1_se_sp.png", 40, 95, 520, 400)
text(s, ["From scratch: 47.0–56.8 % → ours 53.86 %: **inside the band**".replace("**", ""), "Pre-trained: 55.3–63.5 % → 1.4–9.7 points **below**".replace("**", ""), "Specificity 64.0 %: lower than 17 of 18 papers", "Sensitivity ≈ 43.7 % (derived): above 5 of 6 from-scratch systems", "Model 166× smaller than AST"], left=580, top=105, width=350, height=380, size=17)

# ------------------------------------------------------------------------------------------------ 14 limitations
s = new("Limitations – what we cannot claim", "Be direct: no hardware measurement; no test score; no trained deployable model; synthetic audio and simulated device; literature values second-hand. The seven open issues are in the report's Appendix C. "
        "Q: 'What would you do first with another month?' - run the test evaluation, train L1, build the board and measure HM-12.")
text(s, ["**No hardware measurement**: board and casing not built – no voltage, noise, current, run-time, ESP32-S3 timing".replace("**", ""), "**No held-out test score**; validation numbers are optimistic (a student model fell from 64.4 % to 48.6 %)".replace("**", ""), "**No trained deployable model**: L1/L2 exist but are untrained; the demo model has random weights".replace("**", ""),
         "Synthetic audio, simulated device; ESP-IDF layer never compiled; Docker never built", "Saved matrix 41.96 % vs brief 50.53 % vs README “97 %” – unresolved", "Literature numbers copied from abstracts and later tables"], size=20, top=105)

# ------------------------------------------------------------------------------------------------ 15 future
s = new("Future work (proposed – not done)", "Each item has a target and a test in the protocol: P1 test evaluation (SM-1), P2 train L1 (SM-4, SM-8), P3 reconcile scores, P4 align app.py, P5 build board (HM-1..10), P6 ESP32-S3 benchmark (HM-12), P7 casing and run-time (HM-6, HM-7), P8 usability (SM-10), P9 patient tuning, P10 clinical validation.")
table(s, [["Next step", "Target", "Test"],
          ["Single pre-registered test evaluation", "official score, Se, Sp; expect 48–54 %", "SM-1"],
          ["Train L1 / L2 (3 seeds)", "within 2 points of B at ≤ 100 MMAC", "SM-4, SM-8"],
          ["Build Rev A.1, measure power and noise", "limits of Task 10", "HM-1 … HM-10"],
          ["Flash firmware, measure ESP32-S3", "t_DSP + t_infer ≤ 1 s", "HM-12"],
          ["Usability study, 5 users", "success ≥ 90 %, SUS ≥ 68", "SM-10"],
          ["Patient-specific tuning, clinical validation", "needs ethics approval", "new protocol"]],
      40, 110, 880, 330, col_w=[360, 360, 160], size=16)

# ------------------------------------------------------------------------------------------------ 16 contributions
s = new("Who did what – each member explains their own part", "Each member: 60 seconds on own work and be ready for questions on it. THE TABLE IS A DRAFT: edit before the viva so it states exactly what each member did.")
table(s, [["Member", "Contribution (edit!)", "Ask me about"],
          ["Hasya Abburi (IT)", "[to be completed] ML pipeline and experiments, Sem 7 window study", "model, metric, seeds"],
          ["Tanisha Lohiya (IT)", "[to be completed] software: models / dashboard / backend", "dashboard, API"],
          ["Somin Shah (EXCP)", "hardware design, firmware core, simulator, session store, deployment, simulations, tests and measurements (Tasks 9–31), defect fixes", "hardware, firmware, tests, budget"],
          ["Preksha Bhandari (EXCP)", "[to be completed] hardware-side work", "hardware"]],
      40, 110, 880, 300, col_w=[210, 480, 190], size=15)

# ------------------------------------------------------------------------------------------------ 17 demo
s = new("Demonstration", "Play Task31_Final_Demonstration.mp4 (about 3 minutes) or run live: python system/deploy/smoke_test.py, then start_server.ps1 and show Analyse and Sessions. Say that the device in the demo is simulated.")
text(s, ["Video: Task31_Final_Demonstration.mp4 – setup, one complete operation from input to output, casing, measured evidence", "Live alternative: start_server.ps1 → http://localhost:5000 → Analyse a WAV → Sessions → label", "The device in the demo is **simulated**; the model has **random weights**".replace("**", "")], size=22, top=120)

# ------------------------------------------------------------------------------------------------ 18-19 Q&A
s = new("Backup: likely questions (1/2)", "Short answers; the numbers are in the report.")
table(s, [["Question", "Answer"],
          ["Why is official score 42 % when you said 62 %?", "62 % is the macro one-vs-rest score, inflated by true negatives; official = (Sp + Se)/2 with Sp on Normal."],
          ["Is 53.86 % a test result?", "No: validation, 3 seeds. The test split has not been evaluated."],
          ["How do you know the firmware matches training?", "50 vectors: max error 0.027 z, int8 within 1 LSB vs scipy + librosa."],
          ["Why does model B not fit?", "346.9 MMAC; at an assumed 150 MMAC/s it needs 2.3 s per window vs 1.536 s cadence."],
          ["What did testing find?", "3 backend defects (HTTP 200 for bad input, 500 + traceback, filename collision) – fixed and re-tested."]],
      40, 100, 880, 380, col_w=[330, 550], size=15)
s = new("Backup: likely questions (2/2)", "Hardware-side answers.")
table(s, [["Question", "Answer"],
          ["Did you measure anything on hardware?", "No. The board is not built. HM-1…HM-13 are specified with limits; simulation values only."],
          ["Why a dedicated LDO for the microphone?", "Simulated 44.7 dB margin below the mic floor; supply noise would otherwise limit the capture."],
          ["Why logic-level FET for the buzzer?", "2N7002 dropped 1.44 V of 3.3 V into 8 Ω in simulation; AO3400A ≈ 0."],
          ["Battery?", "2,000 mAh did not fit with microSD and bell; ≈ 500 mAh cell, ≈ 8.6 h duty-cycled (calculated)."],
          ["What is still assumed?", "150 MMAC/s ESP32-S3 throughput, 0.15 s DSP, BQ24074 constants, BLE rate."]],
      40, 100, 880, 380, col_w=[330, 550], size=15)

out = EX + r"\Task30_Viva_Defense_Slides.pptx"
pres.SaveAs(out, 24)
pres.SaveAs(EX + r"\Task30_Viva_Defense_Slides.pdf", 32)
n = pres.Slides.Count
pres.Close()
app.Quit()
print("saved", out, n, "slides")
import fitz
doc = fitz.open(EX + r"\Task30_Viva_Defense_Slides.pdf")
o = os.path.join(SCRATCH, "render_slides")
os.makedirs(o, exist_ok=True)
for i, pg in enumerate(doc, 1):
    pg.get_pixmap(matrix=fitz.Matrix(0.9, 0.9)).save(os.path.join(o, f"s{i:02d}.png"))
print("png", o, len(doc))
