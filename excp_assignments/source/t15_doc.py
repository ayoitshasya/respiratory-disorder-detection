"""Task 15 - Core source code (Word document)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t15_19_common import *

sys.path.insert(0, BACKEND)
from session_store import SessionStore

FW = SYS + r"\firmware"
CORE = FW + r"\components\pulmo_core"
HAL = FW + r"\components\pulmo_hal_esp32"
par = jload(FW + r"\host\build\dsp_parity.json")
store = SessionStore(SYS + r"\demo_run\data")
sample = store.get_session(2)

d = Doc(15, "Core source code")
d.cover(
    "Core source code",
    ["Implement the project main function and explain how to run it.",
     "**Hardware:** submit microcontroller source code or FPGA HDL/configuration files.  **Software:** submit main processing or backend logic.",
     "Provide sample input and output, module descriptions and source files. Pseudocode alone is insufficient."],
    "Working source code of PulmoScan: ESP32-S3 firmware (C, ESP-IDF) with its PC test bench and device simulator, plus the Python backend logic that receives, validates and stores the device’s sessions.",
    ["Somin Shah (LY EXCP) – hardware-side member. I wrote the device firmware (portable core pulmo_core, ESP32-S3 hardware layer, app_main), its PC test bench, the device simulator and the "
     "session store / session API that connect the device to the existing dashboard backend. The original Flask prediction/visualisation endpoints (app.py), the preprocessing library, the model training "
     "and the React upload/analysis screens were written by the IT members and are reused unchanged except for three added lines in app.py. [Edit so it matches exactly what you did, and add any AI-assistance "
     "disclosure your course requires.]",
     "Not done here: the firmware has not been compiled with ESP-IDF or run on the board (no toolchain and no hardware in my environment). Everything that can be executed on a PC was executed; section 7 says exactly what."],
    files="system/firmware/ (C) · respiratory-dashboard/backend/{session_store.py, session_api.py, export_labelled.py, tests/} · system/device_sim/ · logs/ · source/t15_doc.py")

# ----------------------------------------------------------------------------------------------- 1
d.h1("1  What is submitted")
d.p("PulmoScan is a handheld lung-sound recorder: an ESP32-S3 captures 6 s of chest sound through an I²S microphone, checks the signal quality, converts it to the log-mel image the neural network expects, "
    "classifies it (Normal / Crackle / Wheeze / Both) and stores the recording and the result on an SD card. A PC backend imports those sessions, keeps them in a database and the React dashboard shows them. "
    "The task asks for the **main function** and the **core logic** of both halves.")
rows = [["Part", "Files (relative to excp_assignments/system/ unless noted)", "Language", "Lines", "Role"]]
inv = [("Firmware core (portable)", "firmware/components/pulmo_core/{include/pulmo_core.h, pulmo_dsp.c, pulmo_logic.c, pulmo_session.c, pulmo_json.c, pulmo_tables.c*}", "C99",
        sum(loc(CORE + "\\" + f) for f in ("include\\pulmo_core.h", "pulmo_dsp.c", "pulmo_logic.c", "pulmo_session.c", "pulmo_json.c")), "all decisions: DSP, quality gate, session state machine, class decision, meta.json"),
       ("Firmware hardware layer", "firmware/components/pulmo_hal_esp32/*.c *.cc, firmware/main/main.c", "C / C++ (ESP-IDF 5.2)",
        sum(loc(HAL + "\\" + f) for f in ("hal_audio.c", "hal_infer.cc", "hal_storage.c", "hal_ui.c", "hal_sensors.c", "hal_ble.c", "hal_esp32.c", "include\\hal_esp32.h", "include\\hal_internal.h")) + loc(FW + r"\main\main.c"),
        "I²S microphone, TFLite-Micro, SD card, LED / buzzer, I²C sensors, BLE, app_main()"),
       ("Firmware tests", "firmware/host/{test_core.c, test_dsp_vs_python.py, build_host.py}, firmware/tools/gen_tables.py", "C / Python",
        loc(FW + r"\host\test_core.c") + loc(FW + r"\host\test_dsp_vs_python.py") + loc(FW + r"\host\build_host.py") + loc(FW + r"\tools\gen_tables.py"), "46 scenario checks, parity against scipy/librosa, table generator"),
       ("Backend logic", "respiratory-dashboard/backend/{session_store.py, session_api.py, export_labelled.py}", "Python 3",
        loc(BACKEND + r"\session_store.py") + loc(BACKEND + r"\session_api.py") + loc(BACKEND + r"\export_labelled.py"), "validate, store, query, label, export device sessions; REST blueprint"),
       ("Backend tests", "respiratory-dashboard/backend/tests/test_sessions.py", "Python 3", loc(BACKEND + r"\tests\test_sessions.py"), "16 tests incl. a contract test against the C-written meta.json"),
       ("Device simulator", "device_sim/{device_sim.py, import_sd.py, make_demo_model.py}", "Python 3", loc(SYS + r"\device_sim\device_sim.py") + loc(SYS + r"\device_sim\import_sd.py") + loc(SYS + r"\device_sim\make_demo_model.py"),
        "runs the real C core through ctypes with simulated hardware; SD import tool"),
       ("Integration runner", "run_integration_demo.py, storage_check.py", "Python 3", loc(SYS + r"\run_integration_demo.py") + loc(SYS + r"\storage_check.py"), "end-to-end run and storage check (Tasks 17, 18)")]
for a, b, c_, n, r_ in inv:
    rows.append([a, b, c_, str(n), r_])
d.table(rows, [3.0, 6.6, 2.0, 1.1, 4.6], caption="Source inventory (lines include comments; * = generated by tools/gen_tables.py)", size=7.6)
d.p("Not written by me and reused as is: respiratory-dashboard/backend/app.py (predict/visualize/health), src/preprocessing.py, scripts/train_multitask.py, the React components. "
    "Changes to existing files: **app.py** +3 lines (register the session blueprint), **App.jsx** about 20 lines changed (Analyse | Sessions navigation); see Task 16.")

# ----------------------------------------------------------------------------------------------- 2
d.h1("2  How the code is organised")
d.p("The firmware is split so that everything that decides *what the device does* is plain C without any ESP-IDF or RTOS call (**pulmo_core**). Hardware is reached only through one function table, "
    "**pulmo_hal_t**. On the ESP32-S3 the table is filled by pulmo_hal_esp32 (I²S, SPI, TFLite-Micro...). On a PC the same table is filled with a synthetic microphone and a TFLite interpreter. "
    "This is what makes the main logic testable without the board.")
rows = [["Layer", "Runs on", "Contains", "Tested by"],
        ["main/main.c  app_main()", "ESP32-S3", "start-up, self-test, top-level state machine loop, button / timer events", "state machine: test_core.c section [3]; loop: not executed (needs hardware)"],
        ["pulmo_core  pulmo_run_session()", "ESP32-S3 and PC", "capture loop, quality gate, features, inference call, aggregation, result, logging", "test_core.c [4]-[7] (fake HAL), device_sim.py (real model)"],
        ["pulmo_core  DSP", "ESP32-S3 and PC", "zero-phase band-pass, real FFT, mel filter bank, dB, z-score, int8", "test_dsp_vs_python.py against scipy / librosa"],
        ["pulmo_hal_t table", "interface", "audio_start/stop/wait/buf, infer, vitals, ui_state, ui_result, store, millis", "both implementations"],
        ["pulmo_hal_esp32", "ESP32-S3 only", "i2s_std, esp_vfs_fat_sdspi, TFLite-Micro, led_strip, LEDC, I²C, NimBLE", "**not compiled here**"],
        ["session_store.py / session_api.py", "PC / server", "validate meta.json + WAV, SQLite rows, REST endpoints, labels, export", "test_sessions.py (16), run_integration_demo.py"]]
d.table(rows, [4.3, 2.4, 6.4, 4.2], caption="Layers", size=8)

# ----------------------------------------------------------------------------------------------- 3
d.h1("3  The main functions")
d.h2("3.1  Firmware: app_main()  (firmware/main/main.c)")
d.p("app_main initialises the hardware, runs the self-test of Task 12 Fig. 12-1a and then loops in the state machine of Fig. 12-3. Every transition is decided by the pure function pulmo_fsm_step(), "
    "so the loop only turns button presses and timers into events.")
code(d, excerpt(FW + r"\main\main.c", "void app_main(void)", None).split("\n        case PS_RESULT")[0] + "\n        ...", caption="main.c (excerpt: start-up, BOOT, IDLE and CAPTURE states)")
d.h2("3.2  Firmware: pulmo_run_session()  (pulmo_session.c) – one complete measurement")
code(d, excerpt(CORE + r"\pulmo_session.c", "    int k = 0;", "    if (hal->audio_stop)"), caption="pulmo_session.c (the capture / quality / analyse loop)")
d.p("The loop implements Fig. 12-1b: windows of 3.072 s are taken every 1.536 s from a continuous buffer; a window that fails the quality gate or the motion flag counts as a failed attempt "
    "(three failures → INVALID) and shows the hint “press firmly, keep still”; a window that passes is converted to features, classified, and counted; three valid windows end the capture.")
d.h2("3.3  Firmware: feature extraction  (pulmo_dsp.c)")
code(d, excerpt(CORE + r"\pulmo_dsp.c", "static void filtfilt_inplace", "void pulmo_filtfilt(const"), caption="Zero-phase Butterworth band-pass: odd extension, forward and backward pass (same algorithm as scipy.signal.sosfiltfilt)")
d.h2("3.4  Backend: ingesting a session  (session_store.py)")
code(d, excerpt(BACKEND + r"\session_store.py", "    def ingest(self, meta", "    def ingest_folder"), caption="SessionStore.ingest(): validate, de-duplicate, write rows and the WAV atomically", max_lines=70)
d.p("The backend entry point is unchanged: `python app.py` starts Flask on port 5000. app.py now registers the blueprint of session_api.py; the database is opened at start-up. "
    "`run_server.py` (Task 19) additionally serves the dashboard from the same process.")

# ----------------------------------------------------------------------------------------------- 4
d.h1("4  Module descriptions")
rows = [["Module (file)", "Main functions", "Input → output"],
        ["pulmo_dsp.c", "pulmo_dsp_init, pulmo_filtfilt, pulmo_features", "int16 PCM window (49 152 samples) → z-scored log-mel 128 × 192 as float and int8"],
        ["pulmo_logic.c", "pulmo_quality, pulmo_decide, pulmo_ppg_analyse, pulmo_motion_ok, pulmo_fsm_step", "window → {RMS dBFS, clip %, ok}; softmaxes → class; PPG samples → SpO₂ / HR; event → next state"],
        ["pulmo_session.c", "pulmo_run_session", "HAL table + config → filled pulmo_session_t (windows, result, status), return code"],
        ["pulmo_json.c", "pulmo_session_json, pulmo_wav_header", "session → meta.json text (schema 1); sample count → 44-byte WAV header"],
        ["pulmo_tables.c", "(generated)", "SOS coefficients and the sparse mel filter bank, produced from scipy / librosa by tools/gen_tables.py"],
        ["hal_audio.c", "hal_audio_start/stop/wait/buf", "I²S0 RX 16 kHz, 24 bit in 32-bit slot → int16 stream in PSRAM (10.75 s)"],
        ["hal_infer.cc", "hal_infer_init, hal_infer_run", "int8 mel → 4 + 7 softmax values; reads the .tflite from the ‘model’ partition; arena in PSRAM"],
        ["hal_storage.c", "hal_storage_init, hal_storage_save", "session → /sdcard/S0001/rec.wav + meta.json, sync.idx"],
        ["hal_sensors.c", "hal_sensors_init, hal_sensors_vitals", "MAX30102 FIFO, LSM6DSO, MAX17048 → vitals_t"],
        ["hal_ui.c / hal_ble.c / hal_esp32.c", "LED + buzzer patterns; GATT service; buttons, NVS, deep sleep", "state / result → RGB colour, beeps; result → BLE notification"],
        ["session_store.py", "validate_meta, inspect_wav, SessionStore.{ingest, list_sessions, get_session, set_label, active_model}", "meta.json + WAV bytes → database rows; queries as JSON"],
        ["session_api.py", "POST/GET /api/sessions, GET /audio, PUT /label, GET /api/models/active", "multipart upload → 201 / 400 / 409 JSON"],
        ["import_sd.py", "sync, upload", "SD folder + sync.idx → HTTP POST; failures stay in sync.idx"],
        ["device_sim.py", "Device.measure", "scenario (crackle / silence / ...) → SD-card folder via the real C core"]]
d.table(rows, [3.6, 5.4, 8.2], caption="Modules", size=7.8)

# ----------------------------------------------------------------------------------------------- 5
d.h1("5  How to run it")
d.h2("5.1  Requirements")
d.bullets(["Windows or Linux, Python 3.11+ with `pip install -r respiratory-dashboard/backend/requirements.txt tensorflow scipy soundfile` (tensorflow only for the simulator’s model and make_demo_model.py).",
           "A C compiler for the PC build: gcc/clang, or `pip install ziglang` (used here: `python -m ziglang cc`). Node 18+ for the dashboard.",
           "For the real device additionally: ESP-IDF 5.2+, an ESP32-S3-WROOM-1-N16R8 board with the Rev A.1 peripherals (not available to me)."])
d.h2("5.2  Run the firmware logic on a PC (no hardware)")
code(d, """cd excp_assignments/system/firmware
python tools/gen_tables.py                 # (already generated) SOS + mel tables from scipy / librosa
python host/build_host.py --run            # builds pulmo_core.dll + test_core.exe and runs 46 checks
python host/test_dsp_vs_python.py          # C features vs. the training pipeline (scipy + librosa)
cd ../device_sim
python make_demo_model.py                  # int8 L1 model with RANDOM weights -> models/*.tflite
python device_sim.py --scenario crackle --subject SUBJ-017 --sd-dir sd_card
python device_sim.py --scenario silence                       # sensor not on skin -> INVALID""", caption="Commands")
d.h2("5.3  Run the backend and the dashboard")
code(d, """cd respiratory-dashboard/backend
python -m unittest discover -s tests -v    # 16 tests
python app.py                              # Flask on http://localhost:5000  (database: backend/data/)
cd ../frontend && npm install && npm run dev      # dashboard on http://localhost:3000 (proxy to :5000)
cd ../../excp_assignments/system/device_sim
python import_sd.py --sd-dir sd_card --url http://127.0.0.1:5000        # move the card's sessions to the server
python ../run_integration_demo.py          # the whole chain with checks (Task 18)""", caption="Commands")
d.h2("5.4  Build and flash the real device  (written from the ESP-IDF documentation, NOT executed)")
code(d, """cd excp_assignments/system/firmware
idf.py set-target esp32s3
idf.py build                               # fetches esp-tflite-micro and led_strip (main/idf_component.yml)
idf.py -p COM5 flash monitor
esptool.py -p COM5 write_flash 0x310000 model.tflite      # int8 model into the 'model' partition (partitions.csv)""", caption="Commands")

# ----------------------------------------------------------------------------------------------- 6
d.h1("6  Sample input and output")
d.h2("6.1  Device simulator (input: synthetic crackle-like audio; output: console + SD card folder)")
tr = read(LOGS + r"\t18_integration_transcript.txt").split("\n")
i = next(k for k, l in enumerate(tr) if l.startswith("--- measurement 2"))
j = next(k for k, l in enumerate(tr) if l.startswith("--- measurement 3"))
code(d, "\n".join(l[4:] if l.startswith("    ") else l for l in tr[i:j] if l.strip()), caption="Console output of one measurement (measurement 2 of the Task 18 run)")
d.p("**Reading it:** three analysis windows passed the gate, each classified in ~3 ms on the PC (the ESP32-S3 time is unknown until measured). The class “Both” is **not meaningful**: the model "
    "weights are random and the project’s class weights [0.8, 0.5, 2.0, 10.0] turn any near-uniform output into “Both”. The audio is synthetic, not a patient recording.", )
meta = read(SYS + r"\demo_run\sd_card\S0002\meta.json")
import json as _j
code(d, _j.dumps(_j.loads(meta), indent=1)[:2600] + "\n ...", caption="meta.json written by the C code (pulmo_session_json), file S0002/meta.json", size=6.6)
d.h2("6.2  Backend (input: that folder; output: HTTP responses and database content)")
code(d, """POST /api/sessions   multipart: meta = meta.json, file = rec.wav
-> 201 {"success": true, "session_id": 2, "recording_id": 2, "n_windows": 3, "n_predictions": 3, "status": "VALID",
        "sha256": "cdfb2861733a...", "wav_path": "sessions/S0002_cdfb2861.wav"}

same upload again           -> 409 {"code": "duplicate_recording", "error": "this recording was already imported", "session_id": 2}
WAV with half the samples   -> 400 {"code": "invalid_upload", "field": "n_samples", "error": "meta n_samples=98304 but the WAV holds 49152 samples (truncated copy?)"}
status = "ALMOST"           -> 400 {"code": "invalid_upload", "field": "status", "error": "status must be one of ('VALID', 'INVALID', 'FAULT')"}""", caption="Requests and responses (from the integration run)")
r = sample["result"]
code(d, _j.dumps({"success": True, "session": {k: sample["session"][k] for k in ("session_id", "device_id", "subject_code", "started_at", "status", "spo2_pct", "hr_bpm", "battery_pct", "motion_ok")},
                  "windows": [{k: w[k] for k in ("idx", "start_ms", "rms_dbfs", "quality_ok", "p", "top_class")} for w in sample["windows"][:2]] + ["..."],
                  "result": {"class": r["class"], "confidence": r["confidence"], "mean_probabilities": r["mean_probabilities"]}}, indent=1, default=str), size=6.8,
     caption="GET /api/sessions/2 (excerpt, read from the demo database)")

# ----------------------------------------------------------------------------------------------- 7
d.h1("7  What was verified, and what was not")
rows = [["Check", "Result", "Evidence"],
        ["C test bench: quality gate, decision, state machine, session scenarios (valid, INVALID, motion, faults E-INF / E-MIC / E-SD), PPG maths, WAV header", "46 / 46 pass", "firmware/host/test_core.c, run by build_host.py --run"],
        ["Feature extraction in C vs. the training pipeline (scipy filtfilt + librosa log-mel, z-score, first 192 frames), 5 signals", "all pass: filter error ≤ %.0e of peak, feature error ≤ %.3f (z-score units), int8 values differ by ≤ 1 LSB (%.2f–%.2f %% identical)" % (
            max(x["filt_vs_sosfiltfilt"] for x in par if not x["signal"].startswith("DC")), max(x["feat_max_abs"] for x in par), min(x["int8_exact_pct"] for x in par), max(x["int8_exact_pct"] for x in par)), "firmware/host/build/dsp_parity.json"],
        ["Backend store and API", "16 / 16 tests pass, including a contract test that feeds the C-written meta.json to the Python validator", "respiratory-dashboard/backend/tests"],
        ["Whole chain: simulator → SD folder → import → HTTP → database → dashboard", "5 sessions imported, 7 invalid requests rejected, database unchanged by the rejections", "logs/t18_integration_transcript.txt (Task 18)"],
        ["Compile and run with ESP-IDF on the ESP32-S3", "**not done**", "no toolchain / board available; hal_*.c and main.c are unverified source"],
        ["Real microphone, ESP-NN speed, power", "**not done**", "Task 10 measurement IDs HM-3 … HM-12 describe how"]]
d.table(rows, [7.0, 6.0, 4.2], caption="Verification summary", size=7.8)
rows = [["Signal", "filter vs sosfiltfilt", "filter vs filtfilt (training)", "feature max |Δ|", "int8 identical", "int8 max"]]
for x in par:
    rows.append([x["signal"], "%.1e" % x["filt_vs_sosfiltfilt"], "%.1e" % x["filt_vs_filtfilt"], "%.4f" % x["feat_max_abs"], "%.2f %%" % x["int8_exact_pct"], "%d LSB" % x["int8_max_lsb"]])
d.table(rows, [5.6, 2.4, 2.8, 2.2, 2.2, 2.0], caption="DSP parity (C float32 vs Python float64), 3.072 s windows", size=7.8)
d.p("The DC-offset stress case (DC 100× the signal) is limited by float32 round-off in the filter (3.8e-4 of peak); the feature error there is still 0.048 and the int8 error 1 LSB. The microphone itself is AC-coupled (24 Hz internal high-pass).")

# ----------------------------------------------------------------------------------------------- 8
d.h1("8  Problems found while writing and testing the code")
d.bullets([
    "**Contract bug between firmware and backend, found by the integration run:** digital silence gave RMS = −180 dBFS in meta.json; the backend (valid range −140 … 0) correctly rejected the INVALID session with HTTP 400. "
    "Fixed in pulmo_quality() (level floored at −120 dBFS) and covered by a new test.",
    "**librosa 0.11 pads the STFT with zeros** (earlier versions reflect). The C code replicates the installed behaviour; if the model is trained with another librosa version the feature extraction must be re-checked.",
    "**Untrained model + the tuned class weights → always “Both”.** With near-uniform probabilities the weight 10 for “Both” dominates (0.28 × 10 vs 0.23 × 0.8). This is a property of the weights listed in app.py, not of the plumbing.",
    "**app.py is still configured for 126 frames and SE blocks** (Task 13 §3.6). The firmware uses 192 frames. app.py was not changed; the server-side model path stays `model_pending` until the 192-frame weights exist.",
    "**Compact model L1 and the ESP32-S3 budget are unchanged from Task 14:** the demo .tflite is only a stand-in (144.3 kB, random weights).",
])
d.h1("9  Limitations and next steps")
d.bullets(["Compile the firmware with ESP-IDF, fix whatever the compiler finds, flash the first board and run Task 10 HM-1 … HM-12.",
           "Replace models/L1_192f_int8_untrained.tflite with the trained, quantised model; update `THRESHOLD_WEIGHTS` on a hold-out split.",
           "BLE: result notification and control point are written; WAV offload and OTA model update are designed (Task 13 §3.5) but not implemented – the SD card is the transfer path.",
           "Respiratory rate is reported as null; a reliable value needs more than 6 s of audio."])
d.save(EX + r"\Task15_Core_Source_Code.docx")
print("saved task 15")
