"""Task 25 - Evidence-based conclusion and future work (Word/PDF)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa

R = jload(LOGS + r"\t22_results.json")
clf, bud, api, inv, sm6, dsp, ui = R["clf"], R["budget"]["models"], R["api"], R["invalid"], R["sm6"], R["dsp"], R["ui"]
B, L1 = bud["B 192f  (Rev A, adopted)"], bud["L1 192f width x0.5"]

d = Doc(25, "Evidence-based conclusion")
d.cover(
    "Evidence-based conclusion and future work",
    ["Answer each project objective using measured evidence. State the final achievement, limitations and specific future improvements. Separate proposed future work from functions already completed.",
     "Submit the conclusion and future-work section as a PDF."],
    "Conclusion and future-work section (this PDF): objective-by-objective answer with the evidence, final achievement, limitations, and a separate list of proposed work.",
    ["Somin Shah (LY EXCP) – hardware-side member. I wrote the objective-by-objective answers from the measurements of Tasks 14–22 and 31 (my own measurements of the firmware core, models, backend and dashboard, and the simulation results), and separated what exists from what is proposed. "
     "The model-training evidence (Sem 6/7) was produced by the ML members. [" + AI_NOTE + "]",
     "The objective wording in §1 is **my reconstruction** from the project title, the Sem 7 brief and the Task 10 protocol; replace it with the exact objectives of your approved synopsis if they differ (the evidence tables stay valid)."])

d.h1("1  Objectives, the answer in one line each")
d.p(f"Dated {TODAY}. Status words: **Achieved** = built and verified by the stated test; **Partly** = built, verification incomplete or result below target; **Not achieved** = no working result. "
    "“Verified on the PC” means the real code ran on a PC; nothing in this project has been verified on the PulmoScan hardware, because the board has not been built.")
rows = [["#", "Objective (reconstructed)", "Status", "Measured evidence (section 2)"],
        ["O1", "Classify lung-sound events (Normal / Crackle / Wheeze / Both) from audio on ICBHI with patient-independent evaluation", "**Partly**",
         f"official score 53.86 ± 0.34 % (Arm B, validation, 3 seeds); saved Sem 6 matrix {clf['official_strict'] * 100:.2f} %; no test-set score; below all pre-trained systems of the literature"],
        ["O2", "Secondary output: patient diagnosis class (7 classes) from the same audio", "**Partly**", "head exists in the model; only evidence is TC-10 (COPD recall 97 % in a COPD-dominated set); no official-split number; no new measurement"],
        ["O3", "Capture audio and context signals (SpO₂, HR, motion) with a quality gate on a portable device", "**Partly**",
         f"firmware core verified on the PC: 46 checks, feature parity ≤ {sm6['lsb_max']} int8 LSB over {sm6['n']} vectors; sensors, microphone and board not built/measured"],
        ["O4", "Run the classifier on the ESP32-S3 in real time (< 2 s per window, fits memory)", "**Not achieved (yet)**",
         f"model B: {B['mmac']:.1f} MMAC, calculated duty {B['duty_total'] * 100:.0f} % at an assumed 150 MMAC/s; L1 ({L1['mmac']:.1f} MMAC, {L1['duty_total'] * 100:.0f} %) is untrained; no ESP32-S3 timing exists"],
        ["O5", "Store sessions reliably and transfer them to a backend", "**Achieved** (software)", "27 storage checks pass; 1,000 sessions stored; SD-card import; 7 invalid uploads rejected without changing the database; hashes, backup/restore verified"],
        ["O6", "Provide a dashboard to upload / view / label sessions and show results", "**Achieved** (software), usability **not tested**",
         f"Analyse + Sessions views; page load {ui['load_dcl']['median']:.0f} ms; analysis median {api['final']['POST /api/visualize']['median'] * 1000:.0f} ms; 20 backend tests; no user study"],
        ["O7", "Design the hardware (power, microphone, PCB, casing) and verify the design", "**Partly**", "Rev A.1 schematic-level design, LTspice benches pass, PCB layout generated with independent checks, casing fit check passes; nothing fabricated or printed"],
        ["O8", "Evaluate rigorously and compare with the literature", "**Achieved** (method), results limited",
         "official metric adopted, seed protocol, leakage check, 23-measure test protocol, 40-paper comparison; held-out test evaluation still pending"]]
hl = {}
for i, r in enumerate(rows[1:], 1):
    hl[(i, 2)] = "D8F0D8" if "Achieved" in r[2] and "Not" not in r[2] else ("F9D9D9" if "Not achieved" in r[2] else "FFF0C2")
d.table(rows, [0.9, 5.4, 2.4, 8.5], caption="Objectives and status", size=7.6, highlight=hl)

d.h1("2  Evidence for each objective")
d.h2("O1  Lung-sound classification – Partly")
d.bullets([f"**Measured (saved, validation):** Sem 7 Arm B (192-frame window): official score 53.86 ± 0.34 %, macro 63.26 ± 1.36 %, Normal recall 64.0 %, Wheeze 36.7 % (Brief Rev 2, 3 seeds). Arm A (63 frames): 46.65 ± 7.07 %, one seed at 37.16 %. The window extension is the one change that passed the pre-registered decision rule.",
           f"**Measured (saved matrix, Sem 6 model):** Sp {clf['Sp'] * 100:.1f} %, Se {clf['Se_strict'] * 100:.1f} %, official score {clf['official_strict'] * 100:.2f} %, macro {clf['macro'] * 100:.2f} %; the brief’s 50.53 % for this model is not reproducible from the matrix.",
           "**Against the literature (Task 23):** inside the from-scratch band (47.0–56.8 %), above 4 of 6 such systems; 1.4–9.7 points below the 10 pre-trained systems; specificity (64.0 %) lower than 17 of 18 papers while derived sensitivity (≈ 43.7 %) is high.",
           "**Limitation:** every number is a validation number; the single pre-registered test evaluation (1,629 cycles, 19 patients) has not been run, and the brief itself expects 48–54 %. Per-class recall of Crackle (20.6 % in the saved matrix) and Both (n = 29) is weak."])
d.h2("O2  Diagnosis head – Partly")
d.p("The shared-backbone diagnosis head is implemented and reached 97 % COPD recall in the saved report, but COPD is 793 of the 920 ICBHI recordings, so the figure mostly reflects class prevalence. No patient-independent official-split diagnosis result was measured in this series. The dashboard shows the diagnosis output only when a trained model is installed.")
d.h2("O3  Capture and quality gating – Partly")
d.bullets([f"C core tests on the PC (re-run {TODAY}): 46 checks, 0 failed – quality gate (silence, clipping, noise), session state machine with fault codes, meta.json writer, WAV header, PPG algorithm on synthetic signals (72 bpm, SpO₂ within 1 %).",
           f"Feature extraction parity with the training pipeline: mean MAE {sm6['mae']['mean']:.1e}, worst element {sm6['worst_maxerr']:.3f} z-score units, int8 within 1 LSB on all {sm6['n']} vectors (limit 0.25).",
           "**Limitation:** the microphone, MAX30102, IMU, SD card and LED exist only as a simulated hardware layer; the ESP-IDF build of the hardware layer was never compiled; no real signal was captured."])
d.h2("O4  Real-time on-device inference – Not achieved")
d.p(f"Model B costs {B['mmac']:.1f} MMAC per window (limit 100), int8 size {B['size_kb']:.1f} kB, arena {B['arena_kb']:.0f} kB. At the assumed 150 MMAC/s plus 0.15 s DSP the duty is {B['duty_total'] * 100:.0f} % of the 1.536 s cadence (cannot keep up; break-even about 250 MMAC/s). "
    f"The half-width L1 ({L1['mmac']:.1f} MMAC, {L1['size_kb']:.0f} kB, calculated duty {L1['duty_total'] * 100:.0f} %) fits, but it is untrained: there is no deployable accuracy number. The PC runs B in about 11 ms and L1 in about 4 ms, which says nothing about the ESP32-S3. "
    "The honest result for this objective is: the requirement was quantified, the adopted model was shown not to meet it, and a candidate that should meet it was defined.")
d.h2("O5 / O6  Storage, backend and dashboard – Achieved in software")
d.bullets([f"Backend: 20 unit tests pass; 15 deployment checks pass; 1,000-session storage test 66 ms per session; all {inv['final']['as_documented']} of 30 invalid-input trials answered as documented after the fixes (the prototype failed 18 of 30: HTTP 200 instead of 400, HTTP 500 with traceback).",
           f"Latency (single client, localhost): /api/visualize median {api['final']['POST /api/visualize']['median'] * 1000:.0f} ms, p95 {api['final']['POST /api/visualize']['p95'] * 1000:.0f} ms (limit 3 s); session ingest median {api['final']['POST /api/sessions']['median'] * 1000:.0f} ms.",
           "Integration run: 5 simulated device sessions imported, 7 invalid requests rejected, database unchanged by every rejection; deployment as one process (API + dashboard), data persists across restart.",
           "**Limitations:** simulated device input; no trained weights, so /api/predict returns model_pending; no usability test with real users; Docker image never built; single-client load only."])
d.h2("O7  Hardware design – Partly")
d.p("Simulation benches (Task 14): +3V3 rail minimum 3.293 V with 470 µF (limit 3.00 V), buck-boost holds 3.300 V across the LiPo range, microphone-rail noise 0.33 mVpp (44.7 dB below the microphone floor), I²C rise time 598 ns at 4.7 kΩ (standard mode only), logic-level buzzer FET removes the 1.44 V drop. "
    "PCB layout generated with 45 nets connected, 0 shorts, minimum clearance 0.141 mm (independent script check, not KiCad DRC); casing: 12 automated fit checks pass. The 2,000 mAh battery of the Task 13 design does not fit; the casing uses a ~500 mAh cell (about 8.6 h duty-cycled, calculated). **Nothing was fabricated, soldered, powered or printed.**")
d.h2("O8  Evaluation method – Achieved, results limited")
d.p("The project corrected its own metric (macro score → official ICBHI score), adopted a three-seed decision rule, found and fixed a 62 % input-window loss, verified patient-level splitting, wrote a 23-measure test protocol (Task 10) and executed the software part of it (Task 21). The limitation is that the strongest evidence, the held-out test evaluation, and all hardware measurements are still missing.")

d.h1("3  Final achievement")
d.callout("What PulmoScan is today, in one paragraph", [
    "PulmoScan is a **verified software system with an unbuilt device**: a firmware core in C whose signal chain reproduces the training pipeline to within one int8 step, a backend and dashboard that store, show and label sessions and reject bad input, a model whose best validated score (53.86 %) is competitive for a from-scratch network of this size but not for pre-trained ones, "
    "and a hardware design that passes its simulations and checks. The central engineering finding is negative and useful: the adopted model is too large for the device (346.9 MMAC), which turns compression from an option into a requirement."], fill="EEF3FA", border="1F3A5F")

d.h1("4  Limitations (what the evidence cannot support)")
d.bullets(["No hardware measurement exists. Do not claim real-time operation, battery life, microphone noise, SpO₂ accuracy or enclosure performance.",
           "No test-set result: the 53.86 % is a validation figure with an expected optimistic bias; the saved-matrix 41.96 % and the brief’s 50.53 % disagree.",
           "No trained deployable model: the L1 candidate and the on-device pipeline have never been run together with real weights.",
           "Synthetic audio and a simulated device were used for all firmware and backend tests; no patient, volunteer or clinical data were collected; the system is not a medical device and makes no diagnostic claim.",
           "Literature numbers are second-hand (Task 9) and the comparison mixes validation and test results."])

d.h1("5  Proposed future work (NOT done)")
d.p("Everything in this section is **proposed**. None of it exists yet. Each item names the measurable target and the test (from Task 10) that would show it is done.")
rows = [["#", "Proposed improvement", "Target / acceptance", "Test", "Depends on"],
        ["P1", "Run the single pre-registered test evaluation of the three Arm B checkpoints", "report official Score, Se, Sp, per-class recall; expect 48–54 %", "SM-1, SM-3", "ML members’ checkpoints and features"],
        ["P2", "Train L1 (and L2/L3) for 3 seeds with the 192-frame window and compare with B", "official Score within 2 points of B at ≤ 100 MMAC", "SM-4, SM-8", "GPU, ICBHI features"],
        ["P3", "Reconcile 41.96 % vs 50.53 % vs 62.26 %; fix README (Normal recall)", "one documented number per model, reproduced from a checkpoint", "SM-1, SM-2", "original checkpoint"],
        ["P4", "Align app.py with the firmware model (192 frames, no SE blocks) and load real weights", "backend prediction equals the TFLite model on 50 vectors", "SM-7", "P2"],
        ["P5", "Build the Rev A.1 board (and fix the three known BOM/layout items: logic-level buzzer FET, TPS7A2030, microSD orientation)", "HM-1…HM-10 within the limits of Task 10", "HM-1…HM-10", "components, soldering"],
        ["P6", "Compile and flash the firmware with ESP-IDF; measure DSP and inference time and memory on the ESP32-S3", "t_DSP + t_infer ≤ 1 s; PSRAM ≤ 4 MB; free SRAM ≥ 100 kB", "HM-12", "P2, P5"],
        ["P7", "Print the casing; measure the coupler response and run-time with the 500 mAh cell", "deviation ≤ 6 dB over 100–1000 Hz; run-time ≥ 8 h continuous capture", "HM-6, HM-7", "P5"],
        ["P8", "Usability study with 5 users and SUS; Lighthouse on the production build", "task success ≥ 90 %, SUS ≥ 68", "SM-10", "volunteers"],
        ["P9", "Patient-specific tuning and device-specific fine-tuning with the SD-card corpus", "gain over the untuned model on held-out patients", "SM-1, SM-4", "labelled device data, ethics approval"],
        ["P10", "Clinical validation against a reference oximeter / auscultation by clinicians", "SpO₂ ARMS ≤ 3 points; agreement with clinician labels", "HM-11, new protocol", "ethics approval"]]
d.table(rows, [0.8, 5.6, 4.4, 2.0, 4.4], caption="Proposed future work", size=7.5)
d.h1("6  Already completed, for contrast")
d.p("Completed and verified (section 2): firmware core and its tests on the PC; feature parity with the training pipeline; backend with session storage, import, labelling, validation and deployment package; dashboard views; test protocol and its software execution; design files, simulations, PCB layout generation and casing fit check. "
    "Completed but only as design or simulation: all hardware. Not completed: everything listed in section 5.")
finish(d, "Task25_Evidence_Based_Conclusion.docx")
