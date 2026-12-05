import os, sys, json, shutil
sys.path.insert(0, os.path.dirname(__file__))
from docx_lib import Doc

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"
HW = r"D:\LY_Project_hardware\ltspice"
for i, nm in enumerate(["Test1_V_rail_plot", "Test2_plot", "Test3_plot", "Test4_plot", "Test5_plot"], 1):
    shutil.copy(HW + "\\" + nm + ".png", A + f"\\ltspice_test{i}_original_screenshot.png")
val = json.load(open(EX + r"\logs\t14_model_validation.json"))
dsp = json.load(open(EX + r"\logs\t14_dsp_validation.json"))
B = val["B 192f  (Rev A, adopted)"]
Aa = val["A  63f  (Sem6 reference)"]
L1 = val["L1 192f width x0.5"]
L2 = val["L2 192f width x0.5, separable conv"]
L3 = val["L3 192f width x0.25"]

d = Doc(14, "Simulation validation record")
d.cover(
    "Simulation validation record",
    ["Validate the most uncertain project function before final integration.",
     "**Hardware:** show a circuit simulation, programmable-logic simulation, breadboard test or equivalent.  **Software:** show a working proof of concept for core processing.",
     "Submit test input, observed output, screenshots or short video, and what the test confirmed."],
    "Simulation validation record for PulmoScan: LTspice + analytical circuit simulation (hardware) and a working signal-processing / model proof of concept (software), all re-run for this submission.",
    ["Somin Shah (LY EXCP) \u2013 I re-ran the five LTspice benches from the Rev A verification in batch mode and checked them against the stored logs, found and fixed a measurement flaw in bench 04, "
     "wrote and simulated the Rev A.1 logic-level buzzer-driver bench (04b), and measured the real size, MAC count and activation memory of the CNN with TensorFlow/TFLite. "
     "I then fed the measured values back into the project\u2019s analytical hardware model and wrote the DSP and metric proof-of-concept scripts that run the repository\u2019s own preprocessing code.",
     "The original five benches, the analytical model and the Rev A verification report were produced earlier by the hardware sub-team (shared files); the new work is the re-run, the corrections, bench 04b and all of the software validation. [Edit so it matches exactly what you did.]"],
    files="logs/ltspice_rerun/*.cir + .log + .raw \u00b7 logs/t14_*.json / .txt \u00b7 source/t14_*.py \u00b7 assets/t14_*.png \u00b7 logs/model_B_192f_int8.tflite")

d.h1("1  What was validated and why")
d.p("Every function in PulmoScan can be listed with its risk. I picked the one where a wrong assumption would force a redesign after PCB fabrication: **real-time on-device classification** \u2013 "
    "can the ESP32-S3 filter the microphone signal, build the spectrogram and run the CNN within its memory and time budget? The hardware sub-circuits that feed this function (power rail, microphone supply, I\u00b2C bus, buzzer) are validated in the same record.")
rows = [["Candidate function", "Uncertainty before this task", "Cost if wrong", "Can it be simulated now?", "Chosen?"],
        ["On-device inference: memory + real-time latency", "High \u2013 Rev A budget used a 60 MMAC / 300 kB placeholder, never measured", "Redesign of model or MCU after PCB", "Yes \u2013 TensorFlow/TFLite measurement + analytical model", "**Yes (primary)**"],
        ["DSP front end (filter, log-mel, 192-frame window)", "Medium \u2013 window defect found in Sem 7", "Wrong features \u2192 wrong class", "Yes \u2013 repository code on known test signal", "**Yes**"],
        ["Evaluation metric (ICBHI score)", "Medium \u2013 non-standard formula found in Sem 7", "Wrong claims", "Yes \u2013 saved confusion matrix", "**Yes**"],
        ["Power rails, mic supply, I\u00b2C, buzzer driver", "Medium \u2013 behavioural models", "Brown-out, noise, weak alarm", "Yes \u2013 LTspice benches", "**Yes (hardware)**"],
        ["Acoustic coupling / domain shift", "Very high", "Model fails on real device audio", "No \u2013 needs the built chestpiece and a recording session", "No (planned bench test, Task 10)"],
        ["BLE throughput, real SpO\u2082 accuracy", "Medium", "Slow sync, wrong vitals", "No \u2013 needs hardware", "No"]]
d.table(rows, [3.6, 4.2, 2.9, 4.0, 2.4], caption="Selection of the function to validate", size=8)

# ===================================================================================== HARDWARE
d.h1("2  Hardware validation (circuit simulation)")
d.h2("2.1  Method and test inputs")
d.bullets(["**LTspice (ADI LTspice, batch mode `-b`)** on the five netlists of the Rev A verification, copied unchanged to logs/ltspice_rerun/. Every run produced a .log (measurements) and a .raw (waveforms).",
           "**New bench 04b** \u2013 identical to bench 04 except for the Rev A.1 change: logic-level N-FET (level-1 model, Vto = 1.0 V, Rds(on) \u2248 40 m\u03a9 at Vgs = 3.3 V, Ciss \u2248 630 pF, AO3400 class).",
           "**Correction to bench 04 and 04b** \u2013 added `.meas FIND V(d) AT=2.4072m` (end of an ON half-cycle) because the existing `MIN V(d)` measurement returns the drain voltage at the instant the coil current is still ~0 (67 \u00b5V\u2013196 \u00b5V), not the on-state drop.",
           "**Analytical model** python/pulmoscan_sim.py re-run with measured model figures (section 3.2)."])
d.h2("2.2  Test input, observed output and verdict")
rows = [["ID", "Test input (swept parameter)", "Observed output (re-run today)", "Pass line", "Verdict"],
        ["H1", "+3V3 rail, 120 \u2192 520 mA bursts (4 \u00b5s / 12 \u00b5s); C_bulk = 10, 100, 220, 470, 1000 \u00b5F",
         "V_min = 3.2730, 3.2870, 3.2910, 3.2931, 3.2943 V; droop 27.0 / 13.0 / 9.0 / 6.9 / 5.7 mV; ripple 35.1 / 13.6 / 8.8 / 6.4 / 5.2 mVpp", "V_min > 3.00 V; ripple < 50 mVpp", "PASS (all). Identical to stored log"],
        ["H2", "V_bat swept 3.0\u20134.3 V, 150 mA, three ideal 3.3 V regulators",
         "Buck leaves regulation at 3.567 V, LDO at 3.467 V; buck-boost flat 3.300 V", "flat 3.3 V over full LiPo range", "PASS \u2013 buck-boost confirmed. Identical"],
        ["H3", "AC sweep 1 Hz\u201310 MHz, 1 V ripple into mic LDO model",
         "Feed-through \u221259.1 / \u221252.7 / \u221239.9 / \u221229.9 / \u221229.9 dB at 100 Hz / 217 Hz / 1 kHz / 300 kHz / 2.4 MHz \u2192 supply-induced mic output \u2248 \u2212135.7 dBFS, 44.7 dB below the \u221291 dBFS floor",
         "\u2265 10 dB below floor", "PASS. Identical"],
        ["H4", "Rev A buzzer: 2N7002, R_coil = 8, 16, 32, 100 \u03a9, 2.7 kHz",
         "On-state drop (new measurement) 1.441 / 0.978 / 0.579 / 0.209 V; P_FET 79.1 / 43.5 / 18.3 / 2.8 mW; flyback spike 4.23 / 4.17 / 4.11 / 4.04 V",
         "drop < 0.33 V; P < 150 mW; spike < 40 V", "Spike PASS, power PASS, **drop FAIL for R_coil \u2264 32 \u03a9**"],
        ["H4b", "Rev A.1 buzzer: logic-level FET, same coil values",
         "On-state drop 15.9 / 9.8 / 5.1 / 1.6 mV; P_FET 1.10 / 0.53 / 0.19 / 0.025 mW; coil peak current 318 / 195 / 103 / 33 mA; spike 4.31 / 4.22 / 4.13 / 4.04 V",
         "same", "**PASS (all)** \u2013 fix confirmed: drop 90\u00d7 smaller, 8 \u03a9 coil current +53 %"],
        ["H5", "I\u00b2C pull-up R_p = 1, 2.2, 4.7, 10 k\u03a9, C_bus = 150 pF",
         "t_r = 127.4 / 280.1 / 598.2 / 1270 ns (formula 0.8473\u00b7R\u00b7C: 127 / 280 / 597 / 1271 ns); I_OL 3.30 / 1.50 / 0.70 / 0.33 mA",
         "t_r \u2264 1000 ns (100 kHz); \u2264 300 ns (400 kHz)", "4.7 k\u03a9: PASS at 100 kHz, FAIL at 400 kHz; 2.2 k\u03a9 passes both"]]
d.table(rows, [1.0, 4.3, 7.1, 2.7, 2.4], caption="Hardware simulation record", size=7.8)
d.image(A + r"\t14_ltspice_buzzer_compare.png", caption="Fig. 14-1  New simulation: V(drain) and coil current for the 2N7002 (left) and the logic-level FET (right); waveforms parsed from the .raw files written by today\u2019s LTspice batch runs.", width_cm=17)
d.callout("Finding H-A  (measurement flaw in the Rev A verification)",
          ["The Rev A report states that bench 04 was \u2018corrected to MIN V(d)\u2019. Re-running it shows MIN V(d) = 0.067\u20130.196 mV for every coil value \u2013 it records the instant the FET turns on, not the on-state drop. "
           "The table in the report used I_pk \u00d7 R_ds(on) instead, so its numbers are right but were not actually measured. The FIND-at-end-of-ON measurement added here gives 1.441 V for 8 \u03a9, matching 207 mA \u00d7 6.7 \u03a9 = 1.39 V to within model detail."],
          fill="FFF4E5", border="C9772B")
d.p("**Original GUI screenshots** from the 7 Sep 2026 LTspice sessions (kept as evidence; the numbers above reproduce them exactly):", keep=True)
for i, cap in enumerate(["Test 1 \u2013 +3V3 rail for five bulk-capacitor values", "Test 2 \u2013 buck-boost versus buck versus LDO", "Test 3 \u2013 mic-rail feed-through (PSRR)", "Test 4 \u2013 buzzer drain voltage and coil current", "Test 5 \u2013 I\u00b2C rising edges"], 1):
    d.image(A + f"\\ltspice_test{i}_original_screenshot.png", caption=f"Fig. 14-{1+i}  Original LTspice screenshot: {cap}.", width_cm=13.5, max_h_cm=7.2)

d.h2("2.3  Part-number and specification checks made while validating")
d.bullets(["**Mic LDO part number.** The Rev A sheet lists TPS7A2033PDBVR as the \u20183.0 V\u2019 microphone LDO. Distributor listings identify TPS7A2033 as the **3.3 V** option and TPS7A2030 as the 3.0 V option. "
           "On a 3.3 V rail a 3.3 V LDO has no headroom, so Rev A.1 specifies **TPS7A2030PDBVR**. (Confirm against the TI ordering table before purchase.)",
           "**WS2812B-2020 supply.** One datasheet revision gives V_DD = 3.7\u20135.3 V with V_IH = 0.7 V_DD, the V6 revision 3.3\u20135.3 V with V_IH = 0.55 V_DD. Operation from a 3.0\u20134.2 V LiPo-derived rail depends on the revision purchased \u2013 listed as risk R-3 in Task 13."])

# ===================================================================================== SOFTWARE
d.h1("3  Software validation (working proof of concept)")
d.h2("3.1  Proof of concept A \u2013 signal-processing chain on a known test signal")
d.p("**Test input.** A synthetic 2.71 s breathing cycle (the ICBHI mean) at 16 kHz: band-limited breath noise with an inspiration/expiration envelope, a 420 Hz wheeze with vibrato (0.5\u20132.3 s), "
    "**eight crackle bursts** (8 ms, 700 Hz) between 1.50 s and 2.50 s, and three interferers the filter must remove (45 Hz heart, 50 Hz hum, 5 kHz equipment tone). "
    "The script imports the repository\u2019s own src/preprocessing.py (Butterworth, duration clamp, mel spectrogram, pad/crop) \u2013 no re-implementation.")
d.image(A + r"\t14_dsp_validation.png", caption="Fig. 14-7  Proof of concept A: input, filtered signal, filter response, mel features, crackle visibility (generated by source/t14_dsp_validation.py).", width_cm=16.5)
d.image(A + r"\t14_console_dsp.png", caption="Fig. 14-8  Console capture of the run (text rendered to an image; the original text is in logs/t14_dsp_validation_console.txt).", width_cm=15.5)
rows = [["Check", "Expected", "Observed", "Confirmed?"],
        ["Pass band", "100\u20132000 Hz unchanged", "300 Hz and 1 kHz: 0.00 / \u22120.01 dB; band energy change \u22120.01 dB", "Yes"],
        ["Rejection below 100 Hz", "heart / hum removed", "50 Hz: \u221250.7 dB; band energy \u221247.2 dB", "Yes"],
        ["Rejection above 2 kHz", "equipment tone removed", "5 kHz: \u221292.4 dB; band energy \u221232.4 dB", "Yes"],
        ["Edge behaviour", "\u22123 dB at the cut-offs (nominal)", "100 Hz and 2 kHz: **\u22126.02 dB** because filtfilt applies the 4th-order filter twice (zero-phase, effective 8th order)", "Yes \u2013 new fact: lung energy at the very edges is halved"],
        ["Feature shape", "128 mel bins \u00d7 frames; zero mean, unit variance", f"(128, 170) for 2.71 s; mean {dsp['mel_mean']:.3f}, std {dsp['mel_std']:.3f}; {dsp['mel_ms_pc']:.0f} ms on a PC (warm)", "Yes"],
        ["Padding to 192 frames", "170 < 192 \u2192 22 zero frames", "pad_or_truncate returns (128, 192); 13 % of the window is padding", "Yes"],
        ["Window defect (Brief \u00a75)", "63 frames see only the first 1.008 s = 37 % of the cycle", "0 of 8 crackles inside the 63-frame view; all 8 inside the 192-frame view; coverage 37 % \u2192 100 %", "**Yes \u2013 defect reproduced and fix confirmed**"],
        ["Crackle resolution", "n_fft 2048 = 128 ms window longer than a crackle", f"Only {dsp['short_window']['matched_long']} of 8 crackles resolved at n_fft 2048; {dsp['short_window']['matched']} of 8 at n_fft 512 (32 ms)", "Yes \u2013 supports backlog item: add a short-window channel"]]
d.table(rows, [3.3, 4.2, 7.0, 3.0], caption="Proof of concept A \u2013 what the test confirmed", size=8)

d.h2("3.2  Proof of concept B \u2013 can the CNN run on the ESP32-S3?")
d.p("**Test input.** The architecture of scripts/train_multitask.py (four 3\u00d73 conv blocks 32-64-128-256 with batch-norm, global average pooling, Dense 256, sound and diagnosis heads) is rebuilt in TensorFlow at several frame counts, "
    "converted to a fully int8 TFLite flatbuffer with a representative dataset, and inspected layer by layer. Random weights are used on purpose: size, MACs and tensor shapes do not depend on trained values.")
d.image(A + r"\t14_console_model.png", caption="Fig. 14-9  Console capture: measured parameters, MACs, int8 size and arena for each variant.", width_cm=16.5)
rows = [["Variant", "Params", "MMAC / window", "int8 size [kB]", "Arena [kB]", "Time @150 MMAC/s", "Duty @50 % overlap"],
        ["A \u2013 63 frames (Sem 6)", f"{Aa['params']:,}", f"{Aa['mmac']:.1f}", f"{Aa['tflite_int8_kb']:.1f}", f"{Aa['arena_peak_kb']:.0f}", f"{Aa['mmac']/150:.2f} s", f"{(Aa['mmac']/150)/(1.008*0.5)*100:.0f} %  (window 1.008 s, cadence 0.504 s)"],
        ["**B \u2013 192 frames (Rev A, adopted)**", f"{B['params']:,}", f"**{B['mmac']:.1f}**", f"{B['tflite_int8_kb']:.1f}", f"**{B['arena_peak_kb']:.0f}**", f"**{B['mmac']/150:.2f} s**", f"**{(B['mmac']/150)/1.536*100:.0f} % \u2192 FAIL**"],
        ["L1 \u2013 width \u00d70.5", f"{L1['params']:,}", f"{L1['mmac']:.1f}", f"{L1['tflite_int8_kb']:.1f}", f"{L1['arena_peak_kb']:.0f}", f"{L1['mmac']/150:.2f} s", f"{(L1['mmac']/150)/1.536*100:.0f} % \u2192 pass"],
        ["L2 \u2013 \u00d70.5 + separable conv", f"{L2['params']:,}", f"{L2['mmac']:.1f}", f"{L2['tflite_int8_kb']:.1f}", f"{L2['arena_peak_kb']:.0f}", f"{L2['mmac']/150:.2f} s", f"{(L2['mmac']/150)/1.536*100:.0f} % \u2192 pass"],
        ["L3 \u2013 width \u00d70.25", f"{L3['params']:,}", f"{L3['mmac']:.1f}", f"{L3['tflite_int8_kb']:.1f}", f"{L3['arena_peak_kb']:.0f}", f"{L3['mmac']/150:.2f} s", f"{(L3['mmac']/150)/1.536*100:.0f} % \u2192 pass"]]
d.table(rows, [3.7, 1.8, 2.0, 2.0, 1.7, 2.3, 4.0], caption="Measured model figures (source/t14_model_validation.py)", size=8, align=["l", "r", "r", "r", "r", "r", "l"])
d.image(A + r"\t14_model_feasibility.png", caption="Fig. 14-10  Compute, memory and real-time duty of the variants against the assumptions in the Rev A analytical model.", width_cm=17)
d.p("Per-layer breakdown of model B (MACs): conv1 7.1 M, conv2 113.2 M, conv3 113.2 M, conv4 113.2 M, dense layers 0.1 M = **346.9 MMAC**. The first convolution creates the largest tensor, 128 \u00d7 192 \u00d7 32 = 768 kB at int8, "
    "so the arena peaks at about 960 kB at the first max-pool (768 kB in + 192 kB out). Parameters (522,763) agree with the Sem 7 brief, as does the memory conclusion that the model cannot live in internal SRAM; the flatbuffer is 534.5 kB rather than 510.5 kB because it includes tensor metadata and quantisation parameters.")
d.h3("Effect on the project\u2019s own analytical model")
rows = [["Quantity (python/pulmoscan_sim.py)", "Rev A placeholders", "With measured model B", "With candidate L1"],
        ["Model MMAC / throughput", "60 / 150 MMAC/s", "346.9 / 150", "88.5 / 150"],
        ["Time per classification", "0.40 s", "2.31 s", "0.59 s"],
        ["Real-time duty (window every 1.536 s)", "26 % \u2013 PASS", "**151 % \u2013 FAIL** (160 % with 0.15 s DSP)", "38 % \u2013 PASS"],
        ["Energy per classification", "125 mJ", "725 mJ", "185 mJ"],
        ["PSRAM used (of 8192 kB)", "1148 kB", "1833 kB", "962 kB"],
        ["Internal SRAM used (of 512 kB)", "154 kB", "154 kB", "154 kB"],
        ["Throughput needed for duty \u2264 100 %", "\u2013", "\u2265 \u2248 250 MMAC/s (not credible for PSRAM-bound conv layers)", "\u2265 \u2248 65 MMAC/s"]]
d.table(rows, [5.7, 3.4, 4.7, 3.4], caption="Analytical model re-run (source/t14_resim_with_measured_model.py)", size=8.5)
d.callout("Finding S-A  (most important result of this task)",
          ["The adopted 192-frame CNN costs **346.9 MMAC per window, 5.8\u00d7 the 60 MMAC placeholder** in the Rev A model. At the assumed ESP-NN throughput of 150 MMAC/s one window takes 2.3 s, which is longer than the 1.536 s cadence "
           "(duty 151 %) and longer than the TC-12 requirement of < 2 s. The Rev A hardware itself is unaffected (the N16R8 module still has the memory), but **the final model must be smaller**: a half-width variant (L1) "
           "needs 88.5 MMAC and passes with 38 % duty. L1 has **not been trained**, so its accuracy is unknown; the next step is to train it with the three-seed protocol and compare against the 53.86 % official score of model B. "
           "The 150 MMAC/s throughput itself is still an assumption and must be measured on the first board."], fill="FDE8E8", border="B03A3A")

d.h2("3.3  Proof of concept C \u2013 evaluation metric on the saved confusion matrix")
d.p("**Test input.** The 4 \u00d7 4 validation confusion matrix saved in tests/TC-01_to_TC-04_confusion_matrix.png (n = 799: Normal 506, Crackle 204, Wheeze 60, Both 29).")
rows = [["Metric", "Computed from the matrix", "Value in project documents", "Status"],
        ["Macro one-vs-rest balanced accuracy (what the code computes)", "**62.26 %**", "62.26 % (README, Brief)", "Reproduced exactly"],
        ["Official ICBHI: Sp = Normal recall", "264 / 506 = 52.17 %", "\u2013", "\u2013"],
        ["Official ICBHI: Se = correct abnormal class / all abnormal", "93 / 293 = 31.74 %", "\u2013", "\u2013"],
        ["Official ICBHI score = (Se + Sp) / 2", "**41.96 %**  (59.88 % if any-abnormal counts as correct)", "50.53 % (Brief \u00a73.3)", "**Not reproduced \u2013 open item**"],
        ["All-Normal predictor", "macro 50.0 %, official 50.0 %", "50 % (TC-08)", "Reproduced"],
        ["Normal recall", "264 / 506 = 52.2 %", "97 % (README results table)", "**Inconsistent** \u2013 the saved matrix is not the model the README describes, or the README figure is wrong"]]
d.table(rows, [5.3, 4.3, 3.4, 3.8], caption="Metric validation", size=8.5)
d.p("What this confirms: the macro formula in the code reproduces the headline 62.26 % and the all-Normal floor of 50 %, as the Sem 7 brief says. What it could **not** confirm: the brief\u2019s official-score figure of 50.53 % for the same model. "
    "With the official definition the saved matrix gives 41.96 %, and neither of the two pooling readings I tried (41.96 % class-correct, 59.88 % any-abnormal) gives 50.53 %, so the checkpoint behind the brief\u2019s number (or the matrix in tests/) needs to be identified. "
    "This does not change the conclusion that the macro metric overstates performance; it changes by how much.")

# ===================================================================================== SUMMARY
d.h1("4  What the validation confirmed, refuted and left open")
rows = [["Function", "Result", "Evidence", "Action before final integration"],
        ["+3V3 rail under RF bursts", "Confirmed", "H1: V_min \u2265 3.273 V", "None; re-check with real Wi-Fi/BLE load step"],
        ["Buck-boost topology", "Confirmed", "H2", "None"],
        ["Mic supply noise", "Confirmed (conservative model)", "H3: 44.7 dB margin", "Check with TI PSpice model; **use TPS7A2030**"],
        ["Buzzer driver", "Refuted for 2N7002, confirmed for logic-level FET", "H4 vs H4b", "**Adopt logic-level FET in Rev A.1**"],
        ["I\u00b2C pull-ups", "Confirmed for 100 kHz", "H5", "Keep 4.7 k\u03a9; measure bus capacitance"],
        ["DSP chain + window fix", "Confirmed", "PoC A", "Port filter + log-mel to fixed point and re-test against Python reference"],
        ["On-device inference real-time", "**Refuted for model B**", "PoC B: 2.3 s vs 1.5 s window", "**Train/evaluate compact model (L1-class); measure MMAC/s on first board**"],
        ["Memory fit", "Confirmed with PSRAM; arena 960 kB not 300 kB", "PoC B", "Place arena in PSRAM; budget bandwidth"],
        ["Official ICBHI metric", "Partly reproduced", "PoC C", "Reconcile 41.96 % vs 50.53 % and 97 % vs 52 % Normal recall"]]
d.table(rows, [4.0, 4.2, 3.9, 5.1], caption="Validation outcome", size=8.5)

d.h2("4.1  Effect on the project\u2019s test cases (tests/test_cases.md)")
rows = [["Test case", "Previous status", "Status after this validation"],
        ["TC-05 Butterworth filter", "Pass", "Pass, now with measured gains (\u221250.7 dB at 50 Hz, \u22126 dB at cut-offs, \u221292 dB at 5 kHz)"],
        ["TC-06 Mel shape (128, 63, 1)", "Pass", "Superseded: current design is (128, 192, 1); shape check reproduced (128, 192) incl. 22 padded frames"],
        ["TC-08 ICBHI floor", "Pass", "Pass, reproduced (50 % for the all-Normal predictor under both formulas)"],
        ["TC-09 ESP32 memory fit", "Pending", "int8 = 534.5 kB > 520 kB internal SRAM \u2192 **fails without PSRAM**, passes in 8 MB PSRAM; arena \u2248 960 kB"],
        ["TC-12 latency < 2 s per window", "Pending", "Model B: est. 2.46 s \u2192 **fail**; L1: est. 0.74 s \u2192 pass (estimates until measured on hardware)"]]
d.table(rows, [4.5, 2.5, 10.2], caption="Project test-case status", size=8.5)

d.h1("5  Limitations")
d.bullets(["LTspice regulators are behavioural stand-ins (sizing only); digital ICs are load currents; all runs at 27 \u00b0C.",
           "The 150 MMAC/s ESP-NN throughput, the 0.15 s DSP time, currents and BLE rate are estimates. The MAC counts, sizes and shapes are measured.",
           "Test signals are synthetic; no real ICBHI audio or trained weights are in the workspace (data/ holds result images only), so classification accuracy of any variant is **not** validated here.",
           "The int8 conversion used random weights and 20 random calibration tensors; size and compute are unaffected, accuracy after quantisation is not assessed."])
d.h1("6  How to reproduce")
d.bullets(["`python source/t14_model_validation.py`  \u2192 logs/t14_model_validation.json (5 model variants, TFLite conversion).",
           "`python source/t14_resim_with_measured_model.py`  \u2192 analytical model with measured figures and throughput sweep.",
           "`python source/t14_dsp_validation.py`  \u2192 DSP and metric proof of concept, assets/t14_dsp_validation.png.",
           "`LTspice.exe -b logs/ltspice_rerun/0X_*.cir` for X = 1\u20135 and 04b_*.cir  \u2192 .log / .raw next to each netlist; `python source/t14_figures.py` builds Fig. 14-1, 14-8\u201314-10."])
d.save(EX + r"\Task14_Simulation_Validation_Record.docx")
print("saved task 14")
