"""Task 18 - End-to-end system integration (Word document)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t15_19_common import *

summ = jload(LOGS + r"\t18_integration_summary.json")
tr = read(LOGS + r"\t18_integration_transcript.txt").split("\n")


def seg(a, b=None):
    i = next(k for k, l in enumerate(tr) if l.startswith(a))
    j = next((k for k, l in enumerate(tr) if k > i and l.startswith(b)), len(tr)) if b else len(tr)
    return [l[4:] if l.startswith("    ") else l for l in tr[i:j] if l.strip()]


d = Doc(18, "End-to-end system integration")
d.cover(
    "End-to-end system integration",
    ["Connect the project’s implemented parts and demonstrate one complete operation from input to output.",
     "**Hardware:** show the controller or FPGA, inputs, outputs and any companion software working together.  **Software:** connect interface and core logic; show calls, validation, responses and data changes.",
     "Mandatory: integrated files, an interface diagram and a short demonstration video."],
    "Integrated files, interface diagram (Fig. 18-1) and a 92-second demonstration video of one complete operation: simulated device measurement → SD card → import → validated storage → dashboard → clinician label.",
    ["Somin Shah (LY EXCP) – hardware-side member. I connected the firmware logic, the SD-card format, the import tool, the new session endpoints and the Sessions screens of the dashboard, ran the integrated chain and recorded the evidence. "
     "The upload / analysis / prediction part of the dashboard and its backend are by the IT members. [Edit so it matches exactly what you did, and add any AI-assistance disclosure your course requires.]",
     "**What is real and what is simulated:** the hardware board is not built. The microphone, PPG/IMU sensors, LED, buzzer and SD card are simulated behind the firmware’s hardware table; the firmware **logic** (C), backend, database and dashboard are the real code. "
     "The audio is synthetic and the model weights are random. The video therefore has **no hardware segment**; §7 gives the shot list for it."],
    files="Task18_Integration_Demo.mp4 · assets/fig18_1_interface.png/.pdf · design_files/task18_interface_diagram.drawio · system/{run_integration_demo.py, device_sim/, firmware/, deploy/} · respiratory-dashboard/ · logs/t18_integration_{transcript.txt,summary.json}")

d.h1("1  The operation that is demonstrated")
d.p("**One complete operation:** a clinician presses CAP on the device; the device records 6 s of chest sound, checks the signal, converts it to the model input, classifies it three times, decides, shows the result and writes the session to its SD card. "
    "Later the card is read, the session is uploaded to the server, validated, stored, shown in the dashboard and labelled by the clinician. Five such measurements are made (three good, two bad) so that valid and invalid paths are both exercised.")
d.image(A + r"\fig18_1_interface.png", width_cm=17.2, caption="Fig. 18-1  Interface diagram (editable: design_files/task18_interface_diagram.drawio). Green = real code run in this task, yellow = simulated stand-in for hardware that is not built, violet = model with random weights.")

d.h1("2  Interfaces between the parts")
rows = [["Interface", "From → to", "Format / protocol", "Defined in", "Checked by"],
        ["Microphone", "ICS-43434 → ESP32-S3", "I²S, 16 kHz, 24 bit in 32-bit slots, left slot", "hal_audio.c, Task 13 pin map", "**simulated**; stream shape and level gate tested"],
        ["Quality / vitals / buttons", "sensors → core", "pulmo_vitals_t, motion flag, button events", "pulmo_core.h", "C test bench; PPG maths with synthetic data"],
        ["Hardware table", "core ↔ hardware", "pulmo_hal_t function pointers", "pulmo_core.h", "same core runs with fake and simulated tables"],
        ["Model", "core → TFLite", "int8 tensor (1, 128, 192, 1), two softmax heads", "hal_infer.cc, device_sim.py", "shape, quantisation and head order verified with the .tflite"],
        ["Session record", "core → SD card", "folder with rec.wav (16 kHz mono int16) + meta.json (schema 1)", "pulmo_json.c, sd_meta_example.json", "backend validator accepts the C-written file (contract test)"],
        ["Import", "SD folder → server", "HTTP POST multipart: meta + file", "import_sd.py, session_api.py", "integration run, 7 negative cases"],
        ["Storage", "API → database", "SQL (8 tables) + WAV file with SHA-256", "schema_sessions.sql, session_store.py", "Task 17 working check"],
        ["Dashboard", "server ↔ browser", "JSON, audio/wav; PUT label", "session_api.py, SessionsView.jsx", "screenshots and video recorded from the real UI"]]
d.table(rows, [2.6, 3.0, 4.6, 3.6, 3.4], caption="Interfaces", size=7.6)

d.h1("3  Integrated files")
rows = [["File / folder", "Role in the chain"],
        ["system/firmware/components/pulmo_core + host/build/pulmo_core.dll", "firmware logic (C), compiled for the PC with zig cc; the same sources go into the ESP-IDF build"],
        ["system/device_sim/device_sim.py, models/L1_192f_int8_untrained.tflite", "simulated hardware behind the table; TFLite stand-in for TFLite-Micro"],
        ["system/device_sim/import_sd.py", "SD card → server"],
        ["respiratory-dashboard/backend/{app.py, session_api.py, session_store.py, schema_sessions.sql}", "Flask API, validation, SQLite"],
        ["respiratory-dashboard/frontend/src/{App.jsx, components/SessionsView.jsx}", "dashboard with the Sessions tab"],
        ["system/run_integration_demo.py", "starts the backend, drives the device, imports, runs the negative tests, writes the transcript"],
        ["system/deploy/ (Task 19)", "one-process server that serves API and dashboard"]]
d.table(rows, [7.4, 9.8], caption="Files", size=8)

d.h1("4  How to repeat the run")
code(d, """# once
cd excp_assignments/system/firmware && python host/build_host.py          # builds pulmo_core.dll
cd ../device_sim && python make_demo_model.py                            # random-weight int8 model
# the run (starts and stops its own backend on port 5000)
cd .. && python run_integration_demo.py            # writes logs/t18_integration_transcript.txt + summary.json
python run_integration_demo.py --keep              # leave the backend running for the dashboard
cd ../../respiratory-dashboard/frontend && npm run dev     # then open http://localhost:3000 -> Sessions""", caption="Commands")

d.h1("5  Evidence: calls, validation, responses and data changes")
d.h2("5.1  Device side – a good measurement and a bad one")
code(d, "\n".join(seg("--- measurement 2", "--- measurement 3")), size=6.6, caption="Measurement 2 (scenario ‘crackle’): three windows pass the gate, SD folder written")
code(d, "\n".join(seg("--- measurement 4", "--- measurement 5")), size=6.6, caption="Measurement 4 (sensor not on the skin): all windows fail the quality gate → INVALID, no inference is run")
d.h2("5.2  Import, validation and responses")
code(d, "\n".join(seg("[2] import", "[3] validation")), size=6.6, caption="SD card → server (import_sd.py → POST /api/sessions)")
code(d, "\n".join(seg("[3] validation", "[4] backend")), size=6.3, caption="Invalid requests: each one must be rejected, and the database must not change")
d.h2("5.3  Data changes")
b, a_ = summ["rows_before"], summ["rows_after"]
rows = [["Table", "before import", "after import", "after the 7 rejected requests and the label", "change"]]
fin = summ["final_rows"]
for t in ("device", "model", "session", "recording", "window", "prediction", "diagnosis_pred", "label"):
    rows.append([t, str(b[t]), str(a_[t]), str(fin[t]), "+%d" % (fin[t] - b[t])])
d.table(rows, [3.6, 2.8, 2.8, 5.4, 2.6], caption="Row counts (read from the database by the run)", size=8, align=["l", "c", "c", "c", "c"])
d.p("Five sessions give 15 windows; only the 9 windows of the three good sessions have predictions (9 × 7 = 63 diagnosis rows). The two INVALID sessions are stored with their quality figures and audio – they are useful for improving the gate – but carry no prediction. "
    "The rejected requests changed nothing (checked by comparing all eight counts). Registering the first session created the device and model rows automatically.")
code(d, "\n".join(seg("[4] backend", "[5] the dashboard")), size=6.3, caption="Calls the dashboard makes, and what the API answers")
d.h2("5.4  What the clinician sees")
d.image(A + r"\fig16_2_sessions_valid.png", width_cm=15.0, caption="Fig. 18-2  Sessions tab after the import (session 1 selected; the label Crackle/COPD was attached with PUT /api/sessions/1/label during the run).")
d.image(A + r"\fig16_3_session_invalid.png", width_cm=12.5, caption="Fig. 18-3  An INVALID session from the same run: no classification is shown, because none was made.")
d.p("**Reading the result:** all valid sessions are classified “Both” with a confidence of about 28 %. That is the expected signature of random weights combined with the tuned class weights, not a finding about the synthetic audio. "
    "The integration proves that data moves correctly; it says nothing about diagnostic accuracy.")

d.h1("6  The demonstration video")
d.p("**Task18_Integration_Demo.mp4**, 1280 × 720, 91.6 s, no audio. The terminal scenes show the text printed by the run (read from the transcript, not re-typed); the browser scene is a screen recording of the real dashboard made with Playwright in Microsoft Edge, with captions.")
rows = [["Time", "Scene", "Content"],
        ["0:00 – 0:07", "Title", "what is real and what is simulated (stated on screen)"],
        ["0:07 – 0:15", "Interface diagram", "Fig. 18-1"],
        ["0:15 – 0:23", "Device, good measurement", "python device_sim.py – capture, quality gate, three windows, SD write, result"],
        ["0:23 – 0:29", "Device, bad measurement", "sensor not on skin: three failed windows, INVALID"],
        ["0:29 – 0:41", "Import and validation", "five sessions imported; invalid requests rejected with field-level messages"],
        ["0:41 – 1:24", "Dashboard", "session list, detail with windows and vitals, INVALID session, label entry and save, “Analyse in dashboard” through the existing pipeline"],
        ["1:24 – 1:32", "Summary", "checks passed and what remains for the real board"]]
d.table(rows, [2.6, 4.0, 10.6], caption="Video timeline", size=8)

d.h1("7  Hardware integration (still to do) and the shot list for the hardware video segment")
d.p("When the board exists the chain is the same with real parts behind the hardware table. Record these shots (each is also a row of the Task 17 evidence workbook):")
rows = [["#", "Shot", "What must be visible", "Pass criterion"],
        ["H1", "Board powered from USB, serial monitor open", "boot log with self-test result 0x00 (mic, MAX30102, MAX17048, SD)", "no E-code"],
        ["H2", "Chestpiece on a chest / on a speaker playing a recorded breath", "LED cyan while recording, magenta while analysing", "state sequence as in the simulator"],
        ["H3", "Result", "LED colour + buzzer for an abnormal class, monitor line with class and windows 3/3", "same fields as meta.json"],
        ["H4", "SD card in a PC", "folder S0001 with rec.wav (playable) and meta.json", "file sizes about 197 kB / 0.9 kB"],
        ["H5", "import_sd.py and the Sessions tab", "session appears, audio plays, windows table has the device’s inference time", "t_infer_us measured on the ESP32-S3 (Task 10 HM-12)"],
        ["H6", "Finger on the MAX30102", "SpO₂ / HR in the session header", "within 3 % / 3 bpm of a reference oximeter"]]
d.table(rows, [0.9, 4.2, 7.2, 4.9], caption="Hardware shots", size=8)

d.h1("8  Findings from integrating the parts")
d.bullets([
    "**Contract bug found only by the integrated run:** the C code reported −180 dBFS for digital silence; the backend accepts −140 … 0 and rejected the INVALID session (HTTP 400). Neither the C tests nor the Python tests alone could show it, because each side was correct by its own assumptions. "
    "Fixed (level floored at −120 dBFS), covered by a C test and re-run: the same session is now stored.",
    "**The class weights hide a weak model:** with near-uniform probabilities the weight 10 for “Both” decides the class. Dashboards and reports should show the mean probabilities next to the class, as the Sessions screen does.",
    "**The server model is not available** (no checkpoint in the repository): /api/predict answers model_pending, and the dashboard says so instead of failing.",
    "**Clock:** the device has no battery-backed clock; timestamps are valid only after a BLE TIME_SYNC (implemented in the firmware, not tested). The simulator uses the PC clock.",
    "**Offline behaviour:** if the server is unreachable import_sd.py keeps the session in sync.idx and reports it; nothing is lost.",
])
d.h1("9  Limits")
d.bullets(["Hardware-in-the-loop was not possible: timing on the ESP32-S3, I²S behaviour, SD write speed, power and acoustics are unmeasured.",
           "BLE transfer and OTA update are not part of this integration; the SD card is the transfer path.",
           "No authentication or TLS on the API (see Task 19 §2.4)."])
d.save(EX + r"\Task18_End_to_End_Integration.docx")
print("saved task 18")
