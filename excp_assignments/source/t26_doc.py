"""Task 26 - Illustrated user operating manual (Word/PDF): hardware (Rev A.1 device) + software (server and dashboard)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa

R = jload(LOGS + r"\t22_results.json")
api, ui = R["api"]["final"], R["ui"]

d = Doc(26, "User operating manual")
d.cover(
    "PulmoScan \u2013 user operating manual",
    ["Write setup, normal operation, example use, expected output, common errors and troubleshooting for a new user.",
     "**Hardware:** power, connections, safe operation, maintenance.  **Software:** installation or access, configuration, recovery steps.  Submit an illustrated user-manual PDF."],
    "Illustrated user manual (this PDF) for the PulmoScan Rev A.1 device and for the PulmoScan server + dashboard, with quick-reference card.",
    ["Somin Shah (LY EXCP) \u2013 hardware-side member. I wrote the manual from the design files (Tasks 12\u201319), the firmware code and the tests I ran (Tasks 21\u201322, 31): device states and error codes come from the firmware, the screenshots from the real dashboard, the server steps from the deployment package I verified. "
     "The dashboard itself was written by the IT members. [" + AI_NOTE + "]",
     "**Status of the two halves.** The software part describes steps that were executed and checked (installation script, server, dashboard, import, labelling, backup/restore tests). The hardware part describes the **designed** procedure for the Rev A.1 device: the board has not been built, so no step in Part A has been performed on a real unit and every expected value there is a design or simulation value."],
    files="assets/fig16_*, fig19_*, fig12_3 (illustrations) \u00b7 system/deploy/ (server package) \u00b7 Task19 document (casing, deployment)")

d.callout("Read this first", [
    "PulmoScan is a **research prototype for education**. It is **not a medical device**, has not been clinically validated and must **not** be used to diagnose, treat or rule out any condition. Its classification model currently has **no trained weights** installed, so any class it displays is meaningless until a trained model is loaded.",
    "Part A (device) is the operating procedure for the device **as designed**. Part B (server and dashboard) has been run and tested."], fill="FDE2E2", border="C0392B")

# =================================================================================================== PART A
d.h1("Part A  The PulmoScan device (Rev A.1)")
d.h2("A1  What it is, what is in the box")
d.p("A hand-held contact stethoscope: a chest bell with a MEMS microphone records 6.1 s of breathing sound, a finger sensor records pulse and SpO\u2082, the device checks the signal quality, classifies three overlapping 3.07 s windows with a small neural network, shows the result with a coloured light and a buzzer, "
    "and stores the recording on a microSD card. The card is later read on a PC and shown in the dashboard (Part B).")
d.image(A + r"\fig19_1_assembled_front.png", width_cm=9.0, caption="Fig. 26-1  Front of the casing: two buttons (orange CAP, green MODE), light-pipe LED, buzzer grille, finger cradle with sensor window, microSD slot in the lower edge.")
d.image(A + r"\fig19_2_assembled_back.png", width_cm=9.0, caption="Fig. 26-2  Back: the chest bell (6 mm proud) with the sound channel to the microphone.")
rows = [["Item", "Quantity", "Note"],
        ["PulmoScan device (PCB Rev A.1 in 3-D-printed casing, 72 \u00d7 50 mm board)", "1", "casing printed in PETG or PLA, four M2 screws"],
        ["LiPo cell 1S, 502540 class (\u2248 500 mAh) with protection circuit", "1", "the 2,000 mAh cell of the first design does not fit the casing (Task 19)"],
        ["microSD card (FAT32, 2 GB or larger)", "1", "2 GB holds about 10,000 sessions"],
        ["USB-C cable (data + power)", "1", "charging and firmware flashing"],
        ["Foam gasket ring \u00d8 4 / 1.6 mm, spare", "1", "seals the microphone channel"],
        ["Paper clip", "1", "to reach BOOT and RESET"]]
d.table(rows, [9.4, 2.0, 5.8], caption="Contents", size=8)

d.h2("A2  Safety")
d.bullets(["**Not a medical device.** Do not use the result for any health decision. Do not use on skin that is injured or on implanted devices.",
           "**Battery.** Use only the supplied protected 1S LiPo cell. Do not puncture, short, heat above 60 \u00b0C or charge unattended. If the cell swells, smells or gets hot: unplug, move away from flammable material and dispose of it as hazardous waste.",
           "**Electrical.** Run on 5 V USB or the battery only. Never connect mains-derived voltages to any pin. Unplug USB before opening the casing.",
           "**Static.** Handle the open board by its edges, wrist strap recommended; do not touch the microphone port.",
           "**Hygiene.** Wipe the chest bell with a 70 % isopropyl alcohol wipe between persons; do not immerse the device.",
           "**Sound.** The buzzer is designed for \u2265 65 dBA at 10 cm (not measured); do not hold it against the ear."])

d.h2("A3  Power")
rows = [["Source / state", "What happens", "Indication"],
        ["USB-C 5 V connected", "BQ24074 charger runs (design value 0.79 A, 5 h timer); the device can be used while charging", "charger state follows the chip, not the firmware"],
        ["Battery only", "3.3 V rail from a buck-boost converter holds across 3.0\u20134.3 V of the cell (simulated)", "LED green breathing = idle"],
        ["Battery < 10 % and no USB", "capture is blocked", "LED amber; below 5 % deep sleep"],
        ["Idle for 60 s", "deep sleep (design \u2248 40 \u00b5A)", "LED off; wake with CAP, MODE or USB"]]
d.table(rows, [4.0, 8.4, 4.8], caption="Power behaviour (design values; battery life and charge time are not yet measured \u2013 about 8.6 h duty-cycled is a calculated figure)", size=8)

d.h2("A4  Connections and controls")
d.image(A + r"\fig16_10_pcb_top.png", width_cm=11.5, caption="Fig. 26-3  Board top side (generated layout): USB-C and microSD on the lower edge, ESP32-S3 module with antenna at the top edge, buttons, LED and sensor cradle on the right. Not a photograph \u2013 the board has not been built.")
rows = [["Control / connector", "Position", "Use"],
        ["CAP (orange)", "front, right", "short press: start a measurement; during RESULT: back to idle; hold 3 s in FAULT: reboot"],
        ["MODE (green)", "front, right", "start the Bluetooth sync mode"],
        ["BOOT, RESET", "pin holes next to the buttons", "hold BOOT while pressing RESET to flash firmware (paper clip)"],
        ["RGB LED", "front, light pipe", "state and result colour, see A6"],
        ["Buzzer", "front grille", "result tones and error beeps"],
        ["USB-C", "left edge", "charging, firmware flashing, serial log"],
        ["microSD slot", "lower edge", "push-push card, label side towards the front"],
        ["Finger cradle (MAX30102)", "right corner of the front", "rest the fingertip flat, cover the window"],
        ["Chest bell", "back", "press flat against the skin"]]
d.table(rows, [4.0, 4.4, 8.8], caption="Controls and connectors", size=8)

d.h2("A5  Set-up and first power-up (designed procedure \u2013 not yet performed)")
d.numbered(["Inspect: casing closed with four screws, bell gasket present, no cracks.",
            "Insert the microSD card (FAT32). The device creates the folders itself.",
            "Connect USB-C to a 5 V charger or PC. The charger starts automatically. For the very first power-up of a new board follow the bring-up table of Task 13 (current-limited supply, rail checks) \u2013 that table is for the builder, not the user.",
            "Wait for the LED: blue (boot) \u2192 green breathing (idle). If it turns red, see A9.",
            "Optional: read the serial log (115200 baud on the USB port) \u2013 it prints each state and the result."])

d.h2("A6  Normal operation")
d.numbered(["Sit or stand still. Press the bell **flat and firmly** on the bare skin of the upper chest or back (or over thin clothing), away from hair.",
            "Place a fingertip on the sensor window (optional \u2013 pulse and SpO\u2082 are recorded if present).",
            "Press **CAP** once. LED cyan = recording. Breathe normally and keep still for about 6 seconds.",
            "LED magenta = computing (about 1 s per window when the compact model runs on the device \u2013 design target, not measured).",
            "Read the result (5 s): the light and the buzzer show the class; then the device returns to idle (green). The recording and its data are written to the card.",
            "Repeat at another position if wanted; a new session starts each time."])
rows = [["LED", "Meaning", "Sound"],
        ["blue (boot) / green breathing", "starting / ready", "\u2013"],
        ["cyan", "recording", "\u2013"],
        ["magenta", "computing", "\u2013"],
        ["green steady", "result: Normal", "none"],
        ["amber", "result: Crackle or Wheeze", "buzzer"],
        ["red", "result: Both crackle and wheeze", "buzzer"],
        ["white", "INVALID: the signal was not usable in 3 attempts", "2 short beeps"],
        ["blue blink (during recording)", "hint: press firmly and keep still, then it retries", "\u2013"],
        ["yellow flash / blink", "warning: SD problem (result shown, not stored) or sensor missing", "\u2013"],
        ["amber (idle)", "battery low", "\u2013"],
        ["red steady", "FAULT", "3 beeps"]]
d.table(rows, [4.6, 8.6, 4.0], caption="Light and sound codes (from the firmware, hal_ui.c and Task 12 Table 12.2)", size=8)
d.image(A + r"\fig12_3_state.png", width_cm=15.0, caption="Fig. 26-4  Device states: BOOT \u2192 IDLE \u2192 CAPTURE \u2192 ANALYSE \u2192 RESULT, with SLEEP, SYNC and FAULT.")
d.p("**Expected output.** After a valid measurement the card holds a folder S0001/ with rec.wav (6.144 s, 16 kHz, 16-bit mono, 196,652 bytes) and meta.json (session id, time, battery, SpO\u2082, heart rate, the three windows with their probabilities, status VALID). An INVALID session is stored too, with status INVALID and no class. "
    "This is exactly what the simulated device writes in the test of Task 18; on real hardware it has not been checked.")

d.h2("A7  Safe operation \u2013 checklist before each use")
d.bullets(["Casing intact, screws tight, no visible damage to the cable or the cell; no swelling.", "Bell clean, gasket seated.", "Card inserted; battery \u2265 20 % or USB connected.", "Subject informed and consenting; no use on children without a guardian\u2019s consent; no data leaves the card without the subject\u2019s agreement."])
d.h2("A8  Maintenance")
rows = [["Task", "How often", "How"],
        ["Clean the bell and casing", "after every person", "70 % isopropyl wipe; no liquids into openings"],
        ["Check the foam gasket", "monthly", "replace if flattened or torn; a leaking channel raises the noise floor"],
        ["Charge the battery", "when LED shows amber, and before storage", "store at about 50 % charge, cool and dry; do not leave connected for weeks"],
        ["Copy and clear the card", "after each session day", "import into the server (B6), keep a backup, then delete old sessions from the card"],
        ["Update firmware / model", "when a new release exists", "hold BOOT, press RESET, flash with `idf.py flash`; model file with `esptool.py write_flash 0x310000 model.tflite`"],
        ["Inspect the casing", "quarterly", "four M2 screws, cracks around the USB-C notch"]]
d.table(rows, [4.4, 4.6, 8.2], caption="Maintenance", size=8)
d.h2("A9  Troubleshooting the device")
rows = [["Symptom", "Likely cause", "What to do"],
        ["LED stays off, nothing happens", "battery empty / sleeping", "connect USB for 10 min, press CAP"],
        ["Red + 3 beeps right after start (E-MIC)", "microphone not delivering signal (silence or saturated) three times", "check the bell channel for blockage, reseat the casing, retry; if it repeats the board needs service"],
        ["Red + 3 beeps after recording (E-INF)", "inference failed or took longer than 2 s", "retry; if it repeats, the model on the device is too large \u2013 flash the compact model"],
        ["White + 2 short beeps (INVALID)", "signal too quiet, clipped, or the subject moved", "press firmly, stay still, avoid rubbing the bell on clothing, retry"],
        ["Yellow flash (E-SD)", "card missing, locked or not FAT32", "reinsert or reformat the card; the result is still shown but not stored"],
        ["Yellow blink at boot (E-PPG / E-GAUGE)", "finger sensor or fuel gauge not answering", "capture still works; pulse/SpO\u2082 missing or battery % approximate"],
        ["Amber light while idle", "battery < 10 %", "charge"],
        ["Class always the same", "the model has no trained weights (current state of the project)", "this is expected until a trained model is flashed; do not interpret the result"],
        ["Cannot flash firmware", "wrong boot mode", "hold BOOT, press RESET, release BOOT; use the USB-C port"]]
d.table(rows, [4.4, 5.6, 7.2], caption="Hardware troubleshooting (codes from Task 12 Table 12.2)", size=8)

# =================================================================================================== PART B
d.h1("Part B  The PulmoScan server and dashboard")
d.h2("B1  What it does")
d.p("One program (the server) runs the analysis service and shows the dashboard in a web browser. The **Analyse** page takes one WAV file and shows its waveform, spectrograms and, when a trained model is installed, the predicted class. "
    "The **Sessions** page lists the recordings imported from the device\u2019s microSD card, shows their details and lets a clinician add a label.")
d.h2("B2  Requirements and installation")
rows = [["Item", "Requirement"],
        ["Computer", "Windows 10/11, Linux or macOS; 4 GB RAM; 1 GB disk plus space for the recordings (about 193 kB per session)"],
        ["Software", "Python 3.11 or newer; Node.js 18 or newer only if the dashboard has to be built (the release already contains it)"],
        ["Browser", "Edge, Chrome or Firefox of the last two years"],
        ["Network", "none needed except to download packages the first time"]]
d.table(rows, [3.4, 13.8], caption="Requirements", size=8)
d.p("**Windows (tested):**")
code(d, "cd excp_assignments\\system\\deploy\npowershell -ExecutionPolicy Bypass -File start_server.ps1", size=8, caption="Install and start (first run creates .venv and installs the packages)")
d.p("Open **http://localhost:5000**. On Linux/macOS use `./start_server.sh`. Docker files exist but have **not** been built or tested. To check an installation run `python deploy/smoke_test.py`; it starts a throw-away server and runs 15 checks (expected last line: RESULT: ALL CHECKS PASSED).")
d.h2("B3  Configuration")
rows = [["Variable (or line in config.env)", "Default", "Meaning"],
        ["PULMOSCAN_PORT", "5000", "port of the server"],
        ["PULMOSCAN_HOST", "0.0.0.0", "use 127.0.0.1 to allow only this computer"],
        ["PULMOSCAN_DATA_DIR", "./data", "folder with pulmoscan.db and the stored WAV files \u2013 **back this up**"],
        ["PULMOSCAN_MAX_UPLOAD_MB", "16", "largest accepted upload"],
        ["highres_best.keras in the backend folder", "absent", "trained weights for /api/predict; without it the Analyse page shows \u201cModel in Training (model file not found)\u201d"]]
d.table(rows, [5.8, 2.6, 8.8], caption="Settings (copy config.example.env to config.env and edit)", size=8)

d.h2("B4  First use: analyse one recording")
d.numbered(["Open http://localhost:5000 \u2192 **Analyse**.", "Click the drop zone (or drag a .wav file onto it). Accepted: WAV, up to 16 MB. A recording of 2\u20138 s is typical.", "Wait: the page shows \u201cProcessing audio\u201d. The analysis takes about 0.5 s for a few seconds of audio on a laptop (measured median %.0f ms; first request after start-up up to 2.4 s)." % (api["POST /api/visualize"]["median"] * 1000),
            "Read the page from top to bottom: file information, waveform and envelopes, spectrograms (mel / MFCC tabs), and the prediction panel."])
d.image(A + r"\fig16_1_analyse_idle.png", width_cm=14.0, caption="Fig. 26-5  Analyse page, waiting for a file.")
d.image(A + r"\fig16_5_analyse_result.png", width_cm=14.0, caption="Fig. 26-6  Analyse page after a recording (stored session analysed). With no trained model the banner says so and the class shown is not a diagnosis.")
d.p("**Expected output:** file name, duration and sample rate; waveform; mel spectrogram image; a prediction panel with four sound-class probabilities and seven diagnosis probabilities, or the message that the model is not loaded (the case in this project today).")

d.h2("B5  Sessions page")
d.image(A + r"\fig16_2_sessions_valid.png", width_cm=14.0, caption="Fig. 26-7  Sessions: list on the left, detail on the right (device, battery, SpO\u2082, heart rate, the three windows with their probabilities, audio player).")
d.bullets(["Filter by status (VALID / INVALID / FAULT) and by subject code; click a session to open it.",
           "INVALID sessions show the reason (signal quality); they are kept for traceability.",
           "**Label:** choose sound class and diagnosis, type your clinician code, press **Save label**. Labels are never overwritten \u2013 a second label is added and the latest counts. Labelled sessions can be exported for retraining (export_labelled.py).",
           "**Analyse in dashboard** sends the stored recording through the Analyse pipeline."])
d.image(A + r"\fig16_4_label_saved.png", width_cm=12.5, caption="Fig. 26-8  Saving a label.")

d.h2("B6  Importing the device\u2019s microSD card")
code(d, "python device_sim/import_sd.py --sd-dir E:\\ --url http://localhost:5000", size=8, caption="Import every session folder on the card (E:\\ = the card)")
d.p("The importer uploads each S000x folder (rec.wav + meta.json). A session that is already in the database is answered with **409** and skipped, so the command can be repeated safely. A folder that fails validation is reported with the reason and stays on the card; the server rejects it without changing the database. "
    "The importer keeps a retry list (sync.idx) for sessions that could not be sent because the server was offline.")

d.h2("B7  Messages you may see and what to do")
rows = [["Message / code", "Where", "Meaning", "What to do"],
        ["\u201cInvalid file \u2014 only .wav files accepted\u201d (400)", "Analyse", "wrong file type", "export or convert the recording to WAV"],
        ["invalid_audio (400)", "Analyse", "file empty, damaged or shorter than 0.1 s", "record again; check the file plays in a normal player"],
        ["file_too_large (413) / connection closed", "Analyse", "larger than 16 MB", "trim the recording or raise PULMOSCAN_MAX_UPLOAD_MB"],
        ["\u201cModel in Training (model file not found)\u201d / model_pending", "Analyse, health", "no trained weights file", "copy highres_best.keras into the backend folder and install requirements-model.txt, then restart"],
        ["duplicate_recording (409)", "import", "this recording is already stored (same SHA-256)", "nothing \u2013 it is already in the database"],
        ["invalid_upload with a field name (400)", "import", "meta.json or the WAV does not match the rules (e.g. status, n_samples, sample rate 16 kHz, probabilities must sum to 1)", "the field name shows what is wrong; do not edit meta.json by hand, re-record"],
        ["not_found (404)", "Sessions", "session id does not exist", "refresh the list"],
        ["red error banner on Sessions", "Sessions", "the server cannot be reached", "start the server (B2); check the address and port"],
        ["page does not open", "browser", "server not running / port in use", "start_server.ps1; change PULMOSCAN_PORT if 5000 is taken"]]
d.table(rows, [4.2, 2.0, 5.4, 5.6], caption="Messages", size=7.6)

d.h2("B8  Backup, recovery and update")
code(d, "# stop the server first (Ctrl+C), then copy the whole data folder\ncopy-item excp_assignments\\system\\deploy\\data D:\\backup\\pulmoscan_2026-10-24 -Recurse\n\n# online backup while the server runs (SQLite backup API)\npython -c \"import sqlite3; s=sqlite3.connect('data/pulmoscan.db'); d=sqlite3.connect('backup.db'); s.backup(d)\"", size=7.6, caption="Back up")
d.numbered(["**Restore:** stop the server, replace the data folder (or pulmoscan.db) with the backup, start the server, open Sessions: the count must match.",
            "**Damaged WAV file:** every stored recording has a SHA-256 in the database; re-hashing detects corruption (checked in storage_check.py). Restore that file from the backup or from the card.",
            "**Update:** stop the server, replace the program folder (the data folder is separate and untouched), start; the database schema is updated idempotently. **Rollback:** restore the previous program folder.",
            "**Reset everything:** stop the server, delete the data folder; a new empty database is created at the next start."])
d.p("These steps were tested in the storage check (backup restore gives identical row counts; corruption of a stored WAV is detected) and in the smoke test (data survives a restart).")

d.h1("Quick-reference card")
rows = [["DEVICE (designed)", "SERVER"],
        ["1. Card in, USB or battery\n2. Bell flat on bare skin, finger on sensor\n3. Press CAP, keep still 6 s\n4. Green = Normal, amber = Crackle/Wheeze, red = Both, white = INVALID\n5. Card to PC \u2192 import\n\nRed + beeps = fault \u2192 retry / A9\nNot a medical device. Untrained model: ignore the class.",
         "1. start_server.ps1 \u2192 http://localhost:5000\n2. Analyse: drop a .wav, read the panels\n3. Sessions: open, label, save\n4. Import card: import_sd.py --sd-dir E:\\\n5. Back up the data folder\n\n400 = bad file \u00b7 409 = already stored \u00b7 413 = too large\nCheck: smoke_test.py \u2192 ALL CHECKS PASSED"]]
d.table(rows, [8.6, 8.6], caption="Quick reference", size=8.5)
finish(d, "Task26_User_Operating_Manual.docx")
