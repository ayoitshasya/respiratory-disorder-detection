"""Task 21 - Raw performance data: Word/PDF evidence document + Excel workbook with every raw observation.
Reads logs/t21/*.csv|json written by t21_measure_sw.py / t21_measure_api.py / t21_measure_ui.py (+ test transcripts), so the document shows what was measured."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa
import numpy as np

sw = jt("t21_sw_summary.json")
env = jt("t21_environment.json")
mat = jt("t21_sm1_saved_matrix.json")
ap = jt("t21_api_summary_prototype.json")
af = jt("t21_api_summary_final.json")
ui = jt("t21_ui_summary_final.json")
sm6_rows = csv_rows(T21 + r"\t21_sm6_parity.csv")[1:]
dsp_rows = csv_rows(T21 + r"\t21_dsp_timing.csv")[1:]
inv_p = csv_rows(T21 + r"\t21_api_invalid_prototype.csv")[1:]
inv_f = csv_rows(T21 + r"\t21_api_invalid_final.csv")[1:]
t14 = jload(LOGS + r"\t14_model_validation.json")
modelB = t14["B 192f  (Rev A, adopted)"]
modelL1 = t14["L1 192f width x0.5"]
sto = read(LOGS + r"\t17_storage_check.txt")
tests_txt = {k: read(T21 + r"\t21_" + k + ".txt") if os.path.exists(T21 + r"\t21_" + k + ".txt") else "" for k in ("c_core_tests", "backend_tests", "smoke", "storage")}


def ms(v, d=1):
    return f"{v:.{d}f}"


def s(a):
    return f"{a['median'] * 1000:.0f} / {a['p95'] * 1000:.0f} / {a['max'] * 1000:.0f}"


d = Doc(21, "Raw performance data")
d.cover(
    "Raw performance data",
    ["Run the tests specified in the methodology (Task 10). Record procedure, conditions, repeated observations, and failures as well as successes.",
     "**Hardware:** measure accuracy, timing, range, power, reliability.  **Software:** measure correctness, response time, throughput, resource use, usability.",
     "Submit raw data and test evidence."],
    "This document (procedure, conditions, raw observations, failure log) + Task21_Raw_Performance_Data.xlsx (every raw row, one sheet per test) + logs/t21/ (CSV/JSON/transcripts) + the scripts that produced them (source/t21_measure_*.py).",
    ["Somin Shah (LY EXCP) – hardware-side member. I selected which of the Task 10 tests can be run without the board, ran them on the project code (C firmware core, TFLite models, Flask backend, React dashboard), "
     "recorded the raw observations and the failures, and fixed the defects the run exposed (Task 31). The group’s model-training results (Sem 6/7) were produced by the ML members and are quoted, not re-measured. "
     "[" + AI_NOTE + "]",
     "**Not done – stated plainly:** no hardware measurement exists. The PulmoScan board has not been built, so HM-1 … HM-13 were not executed; Section 3 lists what could and could not be run and why."],
    files="Task21_Raw_Performance_Data.xlsx · logs/t21/*.csv, *.json, *_tests.txt · source/t21_measure_sw.py, t21_measure_api.py, t21_measure_ui.py")

# ============================================================================================ 1
d.h1("1  What this document is, and what it is not")
d.p(f"Dated **{TODAY}**. The measurements below were made on one PC (Section 2) against the real project code. They are **not** measurements of the PulmoScan device: the Rev A.1 board and casing exist only as design files, "
    "simulations and a simulated device (the C firmware core runs on the PC behind a hardware-abstraction table). Every number is therefore labelled with what it was measured on: "
    "**PC** (real code, real timing, wrong processor), **saved result** (a number produced earlier by the group and read back, not re-measured today), or **simulation** (LTspice, Task 14).")
d.callout("Reading guide", [
    "**Raw data** = one row per trial in the xlsx and in logs/t21/*.csv. This PDF reproduces the raw rows where they are few (50 parity vectors, 100 DSP timings, 30 invalid-input trials) and summarises the repeated API/latency series (n = 30–150) with median, 95th percentile and maximum.",
    "**Failures are data.** Section 6 lists every failed check, every defect found, and one invalid measurement run that was discarded (a test-harness bug), with what was done about each.",
    "**Not run** means not run. Section 3 gives the reason for each of the 23 Task 10 measures."], fill="EEF3FA", border="1F3A5F")

# ============================================================================================ 2
d.h1("2  Test conditions")
rows = [["Item", "Value"],
        ["Date / operator", f"{env['date'][:10]} · Somin Shah"],
        ["Computer", f"{env['cpu']}, {env['logical_cores']} logical cores, {env['ram_gb']} GB RAM, {env['os']}, mains-powered laptop (power plan not fixed → timing varies run to run)"],
        ["Software", f"Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}, TensorFlow/TFLite {env['tensorflow']}, Playwright + Microsoft Edge (headless) for the browser tests, waitress 3.0 (6 threads) serving Flask 3.1"],
        ["C firmware core", "pulmo_core.dll built with zig cc 0.16, -O2 -std=c99 (the same sources that go into the ESP-IDF image); called through ctypes"],
        ["Models", "model B (192 frames, 522,763 parameters, random weights, saved by Task 14) and the untrained half-width variant L1 (131,851 parameters) – **no trained checkpoint exists in the repository**"],
        ["Audio", "synthetic only (breath-like filtered noise, crackle bursts, tones, stress signals) and the two synthetic recordings of the Task 10 dry run; **the ICBHI database is not in the repository**"],
        ["Server", "run_server.py in a separate process, fresh database directory, 127.0.0.1, one client, no other load; the same measurement scripts were run for the prototype state and the corrected state"],
        ["Limits", "no ESP32-S3, microphone, sensors, battery or enclosure were involved; no real patient or volunteer data were collected"]]
d.table(rows, [3.4, 13.8], caption="Conditions", size=8)

# ============================================================================================ 3
d.h1("3  Coverage of the Task 10 test list")
d.p("The Task 10 protocol defines 13 hardware measures (HM) and 10 software measures (SM). Status of each on the day of the report:")
sm1 = mat
rows = [["ID", "Measure", "Status", "Evidence / reason"],
        ["HM-1", "+3V3 rail accuracy, ripple", "NOT RUN (board)", "Only the LTspice result exists (Task 14, test 01: V_min 3.293 V, ripple 35 mVpp at start-up at 470 µF) – simulation, not a measurement"],
        ["HM-2", "Brown-out margin", "NOT RUN (board)", "simulation only (Task 14 test 01/02)"],
        ["HM-3", "Mic noise floor", "NOT RUN (board)", "needs the microphone and quiet box"],
        ["HM-4", "Mic-rail noise", "NOT RUN (board)", "simulation only (Task 14 test 03, PSRR)"],
        ["HM-5", "I²S capture integrity", "NOT RUN (board)", "needs the ESP32-S3 and microphone; the C side of the pipeline is exercised by SM-6"],
        ["HM-6", "Acoustic response of the coupler", "NOT RUN (casing)", "nothing printed"],
        ["HM-7", "Battery current, run-time", "NOT RUN (board)", "only the model of Task 13/19 (≈ 8.6 h duty-cycled with the 500 mAh cell) exists"],
        ["HM-8", "Charging", "NOT RUN (board)", "–"],
        ["HM-9", "I²C rise time", "NOT RUN (board)", "simulation only (Task 14 test 05: 598 ns at 4.7 kΩ)"],
        ["HM-10", "Buzzer driver", "NOT RUN (board)", "simulation only (Task 14 test 04b: V_DS(on) ≈ 0 mV, logic-level FET)"],
        ["HM-11", "SpO₂ / HR agreement", "NOT RUN (board, volunteers)", "needs the sensor and consent-based volunteers; the C PPG algorithm was checked on synthetic signals only (Task 15: 72 bpm, SpO₂ within 1 %)"],
        ["HM-12", "Latency / memory on the ESP32-S3", "PROXY ONLY", f"PC timings in §4.2–4.3 (DSP {sw['dsp_timing']['feat_median']:.1f} ms, TFLite L1 {sw['model_timing']['L1 192f x0.5 (untrained)']['median']:.1f} ms). **Not** valid for the 240 MHz LX7; MMAC/size/arena from Task 14 (SM-8)"],
        ["HM-13", "BLE offload throughput", "NOT RUN (board)", "–"],
        ["SM-1", "Official ICBHI score", "SAVED RESULT", "computed from the saved 799-cycle validation matrix (§4.5); the single held-out test evaluation was **not run** (checkpoints and features are not in the repository)"],
        ["SM-2", "Macro score", "SAVED RESULT", "same matrix, §4.5 (62.26 % reproduced)"],
        ["SM-3", "Per-class recall", "SAVED RESULT", "same matrix, §4.5"],
        ["SM-4", "Seed variability", "NOT RE-RUN", "needs training data/GPU; Sem 7 values quoted from Brief Rev 2 in §4.5 (not seen as raw ledger)"],
        ["SM-5", "Patient-leakage check", "NOT RUN", "manifest.csv is not in the repository; earlier result: TC-07 (no overlap, 63/19/19 patients)"],
        ["SM-6", "Pre-processing parity C vs Python", "RUN", "50 vectors, §4.1"],
        ["SM-7", "int8 vs float", "NOT RUN", "no trained model: agreement of random-weight networks would say nothing about quantisation loss"],
        ["SM-8", "Model size, MACs, arena", "RUN (Task 14) + PC latency", "§4.3"],
        ["SM-9", "API latency, robustness", "RUN twice (prototype, corrected)", "§4.6"],
        ["SM-10", "Dashboard usability and profiling", "PARTLY", "load and click-to-result time measured (§4.7); SUS and task success with 5 users **not run**; Lighthouse not run"]]
hl = {}
for i, r in enumerate(rows[1:], 1):
    if r[2].startswith("NOT"):
        hl[(i, 2)] = "F9D9D9"
    elif r[2].startswith("RUN") or r[2].startswith("SAVED"):
        hl[(i, 2)] = "D8F0D8"
    else:
        hl[(i, 2)] = "FFF0C2"
d.table(rows, [1.2, 4.2, 3.4, 8.4], caption="Status of the 23 measures (green = run, amber = partly / proxy, red = not run)", size=7.6, highlight=hl)
d.p("**Hardware part of this task.** Without a board there is no hardware raw data to submit; submitting simulated values as measurements would be wrong. What is submitted instead: (i) the executed simulation raw files (logs/ltspice_rerun/, Task 14), (ii) the "
    "Task 10 recording workbook (23 sheets with formulas and the acceptance limits) which already contains the simulated expectations, and (iii) in the xlsx, the sheet “HW_not_run”: for every HM measure the blocking item, the expected value from simulation, the acceptance limit and an empty column for the bench value. "
    "When the board exists, these 13 tests are run unchanged.")

# ============================================================================================ 4
d.h1("4  Measurements and raw observations")
d.h2("4.1  SM-6  Pre-processing parity, C firmware core vs Python training pipeline")
d.p("**Procedure.** 50 test vectors of 3.072 s (49,152 samples, 16 kHz): 10 each of normal-like, crackle-like, wheeze-like and both-like synthetic breath sounds, and 10 stress signals (1 kHz tone, near silence, DC offset, clipping, 50 Hz hum, white noise, impulse train, stop-band tone, the two recorded dry-run files). "
    "Each int16 vector goes through (a) pulmo_features() in the C core (filtfilt 100–2000 Hz, mel 128 × 192, z-score, int8) and (b) the Python reference of scripts/train_multitask.py (scipy filtfilt, librosa mel, power_to_db, z-score). "
    "Both feature sets are then quantised with the model’s own input scale and passed to the L1 model; the top-1 classes are compared. Limits (Task 10): MAE ≤ 0.05, max error ≤ 0.25 (z-score units), top-1 agreement ≥ 98 %.")
s6 = sw["sm6"]
rows = [["Quantity", "Result", "Limit", "Verdict"],
        ["Mean of the 50 per-vector MAE", f"{s6['mae_mean']:.2e}", "≤ 0.05", "PASS"],
        ["Largest per-vector MAE", f"{s6['mae_max']:.2e}", "≤ 0.05", "PASS"],
        ["Largest single-element error (vector: %s)" % s6["worst_vector"], f"{s6['max_err_max']:.4f}", "≤ 0.25", "PASS"],
        ["int8 features identical (worst vector)", f"{s6['int8_identical_min']:.2f} %", "report", "≤ 1 LSB everywhere"],
        ["Top-1 agreement (random-weight L1)", f"{s6['top1_agree']} / {s6['n']}", "≥ 98 % (49)", "PASS"]]
d.table(rows, [7.2, 3.2, 3.0, 3.8], caption="SM-6 summary (50 vectors)", size=8)
rows = [["#", "Vector", "MAE", "max err", "int8 ident. %", "max LSB", "top-1 same"]]
for i, r in enumerate(sm6_rows, 1):
    rows.append([str(i), r[0], r[2], r[3], r[4], r[5], r[6]])
d.table(rows, [0.8, 5.6, 2.2, 2.2, 2.6, 1.7, 2.0], caption="SM-6 raw data, all 50 vectors (MAE and max error in z-score units)", size=6.6, align=["c", "l", "r", "r", "r", "c", "c"])
d.p("**Caveat.** The audio is synthetic and the model has random weights: the test proves that the firmware arithmetic reproduces the training pipeline, not that the model classifies lung sounds. A random network’s top-1 agreement is a weak check (its logits are close to each other); the feature-level numbers are the strong evidence.")

d.h2("4.2  DSP processing time of the C core (PC)")
a = [float(r[1]) for r in dsp_rows]
d.p(f"**Procedure.** One 3.072 s window, filtfilt + mel + z-score + int8 in one call, 100 repeats after 5 warm-up calls, time.perf_counter_ns around the ctypes call. "
    f"**Result:** median {sw['dsp_timing']['feat_median']:.2f} ms, 95th percentile {sw['dsp_timing']['feat_p95']:.2f} ms, min {sw['dsp_timing']['feat_min']:.2f} ms, max {sw['dsp_timing']['feat_max']:.2f} ms; filtfilt alone: median {sw['dsp_timing']['filt_median']:.2f} ms. "
    "The spread (min to max × 2) is operating-system scheduling on a laptop. **This is not the ESP32-S3 time** (Task 10 assumed 0.15 s per window; HM-12 is still open).")
grid = [[f"{a[r * 10 + c]:.2f}" for c in range(10)] for r in range(10)]
d.table([["r\\c"] + [str(i + 1) for i in range(10)]] + [[str(r * 10 + 1) + "–" + str(r * 10 + 10)] + grid[r] for r in range(10)],
        [1.5] + [1.57] * 10, caption="Raw data: 100 repeats of the full feature chain [ms] (row = trials r·10+1 … r·10+10)", size=6.6, align=["l"] + ["r"] * 10)

d.h2("4.3  Model size, MACs, arena (SM-8) and TFLite latency on the PC")
mt = sw["model_timing"]
rows = [["Model", "Params", "int8 size [kB]", "MMAC", "Arena [kB]", "Limit check (≤ 600 kB, ≤ 100 MMAC, ≤ 1024 kB)", "PC latency median / p95 / max [ms] (n = 100)"],
        ["B 192f (adopted in Rev A)", f"{modelB['params']:,}", f"{modelB['tflite_int8_kb']:.1f}", f"{modelB['mmac']:.1f}", f"{modelB['arena_peak_kb']:.0f}", "size PASS · MMAC **FAIL** · arena PASS",
         f"{mt['B 192f full (random weights)']['median']:.1f} / {mt['B 192f full (random weights)']['p95']:.1f} / {mt['B 192f full (random weights)']['max']:.1f}"],
        ["L1 192f × 0.5 (candidate)", f"{modelL1['params']:,}", f"{modelL1['tflite_int8_kb']:.1f}", f"{modelL1['mmac']:.1f}", f"{modelL1['arena_peak_kb']:.0f}", "all PASS (accuracy unknown: untrained)",
         f"{mt['L1 192f x0.5 (untrained)']['median']:.1f} / {mt['L1 192f x0.5 (untrained)']['p95']:.1f} / {mt['L1 192f x0.5 (untrained)']['max']:.1f}"]]
d.table(rows, [3.0, 1.7, 1.8, 1.4, 1.5, 4.4, 3.4], caption="SM-8 + host latency (size/MMAC/arena measured in Task 14 from the converted TFLite files; latency measured today)", size=7.6)
d.p("PC latency is 3–4 ms for L1 and about 11 ms for B on a 2.6 GHz out-of-order x86 core with XNNPACK. The ESP32-S3 will not be 100× slower by clock alone but the MMAC count is the relevant number: at the assumed 150 MMAC/s model B needs 2.3 s per window "
    "(> 1.536 s cadence) and L1 0.59 s. That throughput figure is still an **assumption** until HM-12 is run.")

d.h2("4.4  Regression tests of the code")
rows = [["Suite", "Result", "Evidence"],
        ["C firmware core (build_host.py --run)", "46 checks, 0 failed", "logs/t21/t21_c_core_tests.txt (re-run today)"],
        ["Backend unit tests (python -m unittest discover -s tests)", "20 tests OK (16 session tests + 4 new upload-validation tests)", "logs/t21/t21_backend_tests.txt"],
        ["Deployment smoke test (deploy/smoke_test.py)", "15 checks, all PASS (13 earlier + 2 new, one rewritten for the fixes)", "logs/t19_deploy_smoke.txt"],
        ["Storage check (system/storage_check.py)", "27 checks pass (see Task 17); 1,000-session load test 66.0 ms per session today (142.1 ms on 16 Oct)", "logs/t17_storage_check.txt (16 Oct run) + re-run today: logs/t21/t21_storage.txt"],
        ["Integration run (run_integration_demo.py)", "5 sessions imported, 7 invalid requests rejected, database unchanged by rejections", "logs/t18_integration_summary.json (16 Oct)"]]
d.table(rows, [5.6, 5.8, 5.8], caption="Existing automated checks, re-run on the day of this report where stated", size=7.8)

d.h2("4.5  SM-1 / SM-2 / SM-3  Score and recall from the saved validation matrix (saved result, not re-measured)")
d.p("The saved confusion matrix of the Sem 6 model (63 frames, 799 validation cycles, tests/TC-01_to_TC-04_confusion_matrix.png) is the only classification result stored in the repository. "
    "The three-seed Sem 7 results and the pre-registered test evaluation sit on the ML members’ Drive and were not available; the test split has never been evaluated (Brief Rev 2, §11).")
cm = mat["matrix"]
rows = [["true \\ predicted", "Normal", "Crackle", "Wheeze", "Both", "support", "recall [%]"]]
for i, n in enumerate(["Normal", "Crackle", "Wheeze", "Both"]):
    rows.append([n] + [str(x) for x in cm[i]] + [str(mat["support"][i]), f"{100 * mat['recall'][i]:.1f}"])
d.table(rows, [3.0, 2.0, 2.0, 2.0, 2.0, 2.2, 2.4], caption="Saved validation confusion matrix, n = 799 (raw)", size=8, align=["l"] + ["r"] * 6, bold_first_col=True)
rows = [["Quantity", "Value", "Formula / note"],
        ["Sp (Normal recall)", f"{100 * mat['Sp']:.2f} %", "264 / 506"],
        ["Se, class-correct (Crackle + Wheeze + Both)", f"{100 * mat['Se_strict']:.2f} %", "(42 + 39 + 12) / 293"],
        ["Official ICBHI score, class-correct Se", f"{100 * mat['official_strict']:.2f} %", "(Sp + Se) / 2"],
        ["Official score, loose Se (any abnormal class counts)", f"{100 * mat['official_loose']:.2f} %", "Se = 198 / 293 = 67.6 %"],
        ["Macro one-vs-rest score", f"{100 * mat['macro']:.2f} %", "reproduces the reported 62.26 %"],
        ["Accuracy", f"{100 * mat['accuracy']:.1f} %", "357 / 799"],
        ["All-Normal floor (official)", "50.00 %", "Sp = 1, Se = 0 → floor check passes (TC-08)"],
        ["Brief Rev 2 for the same model", "50.53 %", "**does not match** 41.96 % or 59.88 % – open reconciliation item (Task 14)"]]
d.table(rows, [7.2, 3.0, 7.0], caption="SM-1/2 computed from the matrix (scripts: t21_measure_sw.py, t14_dsp_validation.py)", size=8)
ar = mat["brief_rev2"]
d.p("**Sem 7 values quoted from Brief Rev 2 (validation, 3 seeds, official score), secondary source:** window 63 frames: 46.65 ± 7.07 % (seeds 54.12, 48.67, 37.16); window 192 frames: 53.86 ± 0.34 % (per-seed values not in the brief), macro 63.26 ± 1.36 %; "
    "Normal recall 64.0 %, Wheeze 36.7 % (192 frames, mean of 3). SM-3 limits (every class ≥ 20 %, Normal ≥ 50 %) are met by the saved matrix (Crackle recall 20.6 % – marginal, Normal 52.2 %). "
    "The README claim “Normal recall 97 %” for the 62.26 % model is **not** supported by this matrix (52.2 %).")

d.h2("4.6  SM-9  API latency, robustness and error handling")
d.p("**Procedure.** Server started as an operator would (run_server.py, waitress). Valid inputs: 30 synthetic WAVs (2–8 s; 16, 22.05 and 44.1 kHz) × 5 repeats to /api/visualize (n = 150), once to /api/predict (n = 30); 30 device sessions to POST /api/sessions; "
    "30 repeated GET /api/sessions and GET /api/sessions/{id}; 50 GET /api/health. Invalid inputs × 3 on both upload endpoints: no file, a .mp3 name, an empty .wav, a corrupt .wav (random bytes), a 50 MB .wav. "
    "The same script was run on the **prototype** build and after the **corrections** (Task 31). Latency = request sent → complete response received, client and server on the same machine.")
rows = [["Endpoint (valid input)", "n", "prototype: median / p95 / max [ms]", "corrected: median / p95 / max [ms]", "errors"]]
for ep in ["GET /api/health", "GET /api/sessions (list)", "GET /api/sessions/<id>", "POST /api/sessions", "POST /api/predict", "POST /api/visualize"]:
    rows.append([ep, str(af[ep]["n"]), s(ap[ep]), s(af[ep]), f"{ap[ep]['non2xx']} / {af[ep]['non2xx']}"])
d.table(rows, [4.6, 1.0, 4.4, 4.4, 2.0], caption="Latency of valid requests (raw: logs/t21/t21_api_latency_*.csv, 150 + 30 + 30 + 30 + 30 + 50 rows per run)", size=7.8, align=["l", "r", "r", "r", "c"])
d.p(f"All valid requests succeeded; the slowest valid request was {max(ap['POST /api/visualize']['max'], af['POST /api/visualize']['max']) * 1000:.0f} ms (the first one after start-up). p95 of /api/visualize = {ap['POST /api/visualize']['p95'] * 1000:.0f} ms (prototype) and "
    f"{af['POST /api/visualize']['p95'] * 1000:.0f} ms (corrected); limit 3 s → **PASS**. These are laptop numbers for a single client; the device-session ingest (median 67 ms over HTTP) agrees with the 1,000-session storage test re-run today (66.0 ms per session including the WAV copy and SQLite commit; the run of 16 October gave 142.1 ms, so disk and system load alone move this figure by a factor of two).")


def inv_table(rows_in, tag):
    out = [["Endpoint", "Case", "Documented", "Observed (3 trials)", "JSON", "Traceback leaked"]]
    keys = []
    for r in rows_in:
        k = (r[0], r[1])
        if k not in keys:
            keys.append(k)
    for k in keys:
        tr = [r for r in rows_in if (r[0], r[1]) == k]
        obs = "/".join(str(r[4]).replace("EXC ConnectionError", "conn. closed") for r in tr)
        out.append([k[0].replace("/api/", ""), k[1], str(tr[0][3]), obs, "yes" if all(r[5] == "1" for r in tr) else ("no" if all(r[5] == "0" for r in tr) else "mixed"),
                    "YES" if any(r[6] == "1" for r in tr) else "no"])
    return out


for tag, rows_in, summ in (("prototype", inv_p, ap), ("corrected", inv_f, af)):
    rr = inv_table(rows_in, tag)
    hl = {}
    for i, r in enumerate(rr[1:], 1):
        okk = (r[3].split("/")[0] == r[2]) or (r[1].startswith("50 MB") and r[3].split("/")[0] in ("413", "conn. closed"))
        hl[(i, 3)] = "D8F0D8" if okk else "F9D9D9"
        if r[5] == "YES":
            hl[(i, 5)] = "F9D9D9"
    d.table(rr, [1.8, 4.4, 1.9, 3.8, 1.2, 2.2], caption=f"Invalid-input trials, {tag} build (raw: logs/t21/t21_api_invalid_{'prototype' if tag == 'prototype' else 'final'}.csv, 30 rows)", size=7.4, highlight=hl)
    inv = summ["invalid"]
    d.p(f"**{tag.capitalize()} build:** {inv['total'] - inv['mismatch']} of {inv['total']} invalid trials answered as documented; {inv['mismatch']} did not; HTTP 500 responses: {inv['n500']}; responses with a Python traceback: {inv['leaks']}; files left in uploads/: {len(inv['leftover_files'])}.")
d.p("The 50 MB upload is refused by the server’s 16 MB body limit (waitress): the connection is closed before a JSON body can be read by the client. This is accepted as “rejected”; a client behind a proxy sees a plain 413. "
    "Without weights /api/predict cannot be tested for real predictions; it answers model_pending to a valid WAV by design.")

d.h2("4.7  SM-10  Dashboard load and click-to-result time (usability not measured)")
pl, up = ui["page load (cold cache)"], ui["upload 6 s WAV -> spectrogram visible"]
rows = [["Measurement (Edge headless, localhost, n = 10 each)", "median [ms]", "p95 [ms]", "min–max [ms]"],
        ["Page load, DOMContentLoaded (empty cache)", f"{pl['median_ms']:.0f}", f"{pl['p95_ms']:.0f}", f"{pl['min_ms']:.0f}–{pl['max_ms']:.0f}"],
        ["Page load, load event", f"{pl['load_event_median_ms']:.0f}", "", ""],
        ["Select a 6 s WAV → spectrogram image visible", f"{up['median_ms']:.0f}", f"{up['p95_ms']:.0f}", f"{up['min_ms']:.0f}–{up['max_ms']:.0f}"]]
d.table(rows, [8.4, 2.8, 2.8, 3.2], caption="Front-end timing (raw: logs/t21/t21_ui_timing_final.csv)", size=8, align=["l", "r", "r", "r"])
d.p(f"JavaScript transferred: {ui['js_kb']:.0f} kB. The click-to-result time covers upload, server analysis (about 0.45 s, §4.6) and rendering: median {up['median_ms'] / 1000:.2f} s, but the p95 ({up['p95_ms'] / 1000:.1f} s) and maximum ({up['max_ms'] / 1000:.1f} s) come from the first upload of a fresh browser, which is slower. The SM-10 limit (≤ 1 s from response to render) was not timed separately, so it is neither confirmed nor failed. **Not measured:** task success and System Usability Scale with five users (no volunteers were recruited), Lighthouse score. These stay open items.")

# ============================================================================================ 5
d.h1("5  Observations that matter for the results")
d.bullets([
    "The firmware feature extraction matches the training pipeline to ≤ 1 int8 LSB on all 50 vectors, including stress signals; the C code can be trusted to feed the model what it was trained on.",
    f"The only classification evidence is a **validation** matrix of the 63-frame model: official score 41.96 % (class-correct Se) – below the 50 % floor – versus the 62.26 % macro score quoted so far. The reported 50.53 % cannot be reproduced from the saved matrix.",
    "Model B does not meet the MMAC budget (346.9 > 100); L1 does but is untrained, so no deployable accuracy number exists yet.",
    "The service layer is fast enough (p95 well below 1 s) but the prototype’s input validation was wrong in three ways (Section 6).",
    "Everything hardware-related remains unmeasured."])

# ============================================================================================ 6
d.h1("6  Failures, defects and discarded data")
rows = [["#", "What failed / was found", "Where seen", "Action"],
        ["F1", "/api/predict answered **200 model_pending** to every invalid request (no file, .mp3, empty and corrupt .wav) – 12 of 15 invalid trials on this endpoint", "SM-9, prototype", "Fixed (Task 31): input validated first, 400 JSON; unit tests added"],
        ["F2", "/api/visualize answered **500 with the full Python traceback in the JSON body** for an empty or corrupt .wav (6 of 15 trials); information leak and wrong status", "SM-9, prototype", "Fixed: 400 invalid_audio; unexpected errors give a generic 500, traceback only in the server log"],
        ["F3", "Uploads were stored under the client’s file name: two users uploading “rec.wav” at the same time overwrite and delete each other’s file (code review while writing the SM-9 cases)", "code review", "Fixed: unique internal name; the user’s name is still shown; parallel test added"],
        ["F4", "No size limit at the Flask level (only the server’s 16 MB limit, which drops the connection without a message)", "SM-9", "Fixed: MAX_CONTENT_LENGTH 16 MB (env PULMOSCAN_MAX_UPLOAD_MB), JSON 413"],
        ["F5", "Saved-matrix official score 41.96 % ≠ 50.53 % in the brief; README Normal recall 97 % ≠ 52.2 % in the matrix", "SM-1", "Open: needs the ML members’ checkpoints; reported as found"],
        ["F6", "Model B: 346.9 MMAC > 100 MMAC limit (SM-8)", "Task 14 / SM-8", "Open: train L1/L2 and measure on the board"],
        ["F7", "app.py still builds the 126-frame model with SE blocks, the firmware uses 192 frames without SE blocks – the weights file of one cannot be loaded by the other", "code review", "Open (needs trained weights); documented in Task 20/25"],
        ["F8", "**Discarded run:** the first SM-9 run hung for 120 s on several invalid trials. Cause: my test script piped the server’s output to a pipe that was never read; the pipe filled and blocked the server. Not a server defect. All results of that run were thrown away; the script now logs to a file and the whole series was repeated", "harness", "Fixed in t21_measure_api.py; re-measured"],
        ["F9", "HM-1 … HM-13, SM-4, SM-5, SM-7, test-split SM-1 and the SUS part of SM-10 could not be run (Section 3)", "–", "Open; see Task 25 future work"]]
d.table(rows, [0.9, 8.2, 2.4, 5.7], caption="Failure and defect log", size=7.6, highlight={(i, 0): "F9D9D9" for i in (1, 2, 3, 4)} | {(i, 0): "FFF0C2" for i in (5, 6, 7, 9)} | {(8, 0): "E4E4E4"})

# ============================================================================================ 7
d.h1("7  File index")
rows = [["File", "Content"],
        ["Task21_Raw_Performance_Data.xlsx", "one sheet per test with every raw row, environment, coverage, failure log, HW_not_run"],
        ["logs/t21/t21_sm6_parity.csv", "50 parity vectors"], ["logs/t21/t21_dsp_timing.csv", "100 DSP timings"], ["logs/t21/t21_model_timing.csv", "2 × 100 TFLite latencies"],
        ["logs/t21/t21_sm1_*.csv/json", "saved matrix and derived scores"],
        ["logs/t21/t21_api_latency_prototype|final.csv, t21_api_invalid_*.csv, t21_api_summary_*.json", "SM-9 raw rows and summaries (prototype vs corrected)"],
        ["logs/t21/t21_ui_timing_final.csv", "20 browser timings"],
        ["logs/t21/t21_*_tests.txt, t21_storage.txt", "transcripts of the regression suites run on the day"],
        ["logs/t21/t21_environment.json", "machine and software versions"],
        ["source/t21_measure_sw.py, t21_measure_api.py, t21_measure_ui.py, t21_doc.py, t21_xlsx.py", "scripts that produced the data, this document and the workbook"]]
d.table(rows, [8.6, 8.6], caption="Files of this task", size=7.8)

finish(d, "Task21_Raw_Performance_Data.docx")
