"""Task 17 - Assembly workmanship or data storage (Word document)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t15_19_common import *

res = jload(LOGS + r"\t17_storage_check.json")
log = read(LOGS + r"\t17_storage_check.txt").split("\n")
ld = res["load"]

d = Doc(17, "Assembly workmanship or data storage")
d.cover(
    "Assembly workmanship and data storage",
    ["**Hardware:** assemble the circuit. Where soldering is used, submit a photo showing the student soldering and clear photos of the finished joints. Otherwise show equivalent assembly and connection work.",
     "**Software:** implement database tables and scripts if used; otherwise implement and document the actual data-handling or storage method.",
     "Submit build evidence and a working check."],
    "Software: working SQLite data store with scripts and a passing working check (executed). Hardware: assembly work instruction, inspection criteria and an editable evidence workbook – **the photos themselves must still be taken by me**.",
    ["Somin Shah (LY EXCP) – hardware-side member. Software part: I implemented and tested the data store (schema deployment, import of the device’s SD-card sessions, validation, labelling, export, backup/restore check). "
     "Hardware part: I wrote the assembly plan and the inspection / measurement templates for the Rev A.1 board. **I have not yet assembled the board**; the photo log in Task17_Assembly_Evidence_Log.xlsx is empty and "
     "must be completed with my own photos before I submit. [Edit this box once the photos exist.]",
     "Honest status: no soldering photo, no finished-joint photo and no hardware measurement is contained in this package – only the plan and the templates for them."],
    files="Task17_Assembly_Evidence_Log.xlsx · respiratory-dashboard/backend/{session_store.py, schema_sessions.sql, export_labelled.py} · system/{storage_check.py, device_sim/import_sd.py} · logs/t17_storage_check.{txt,json} · source/t17_doc.py, t17_xlsx.py")

d.callout("Evidence that is still missing for the hardware part (do not submit without it)",
          ["1. A photo of **you soldering** (hands, iron and joint in one picture).  2. Close-ups of the **finished joints** (list in §1.4).  3. Bench power-up readings (§1.5).",
           "The workbook Task17_Assembly_Evidence_Log.xlsx has a row for each of these with an empty “file name / taken by / date” cell. Nothing in it has been filled in on your behalf."],
          fill="FDE7E7", border="B03A3A")

# ================================================================================================== HARDWARE
d.h1("1  Hardware: assembly of the circuit")
d.h2("1.1  What is assembled, and in which order")
d.p("Two builds are planned. **Build A** is the first prototype from breakout modules (through-hole header soldering, same GPIO numbers as the final board, so the firmware does not change). "
    "**Build B** is the Rev A.1 PCB of Task 16 (SMD, reflow plus hand rework). Build A is the realistic first step for a student lab; Build B follows when the footprints are finished and the boards are manufactured.")
rows = [["Build A – prototype on modules", "Build B – Rev A.1 PCB (Task 16 layout)"],
        ["ESP32-S3-DevKitC-1 (N16R8) + 1 × 40-pin headers soldered\nICS-43434, MAX30102, LSM6DSO, MAX17048 breakouts with headers\nmicroSD SPI breakout, WS2812B board, buzzer + AO3400A + 1N4148\nbench supply or LiPo + charger breakout; wiring table = sheet “Prototype wiring”",
         "83 parts: 0402 passives, SOT-23, VQFN-16 (U2), VSON-14 (U4), LGA / OLGA sensors, ESP32 module, USB-C, microSD, JST-PH, 4 tact switches\nhot-plate or oven reflow for the top side, hand soldering for J1, J2, BT1, headers, ESP32 module ground pad\nplan = Task 13 §2.9 bring-up steps 1–10"]]
d.table(rows, [8.6, 8.6], caption="The two builds", size=8)
d.h2("1.2  Soldering work instruction")
rows = [["Step", "Action", "Setting / criterion"],
        ["0", "Prepare: ESD mat and wrist strap, fume extraction, flux (no-clean or rosin), 0.5 mm Sn96.5/Ag3/Cu0.5 (SAC305) wire, solder paste for Build B, isopropanol, tweezers, magnifier 10×, multimeter", "lead-free process; clean tip before every joint"],
        ["1", "Bare-board check (Build B): resistance GND–+3V3, GND–SYS, GND–VBUS", "> 1 kΩ each"],
        ["2", "Paste printing and placement, smallest parts first (0402 → 0603 → ICs → connectors); polarity from the silkscreen and the placement table (system/pcb/out/placement.csv)", "stencil 0.12 mm; no paste on the microphone port hole"],
        ["3", "Reflow of the top side. Typical lead-free profile: preheat 150–180 °C for 60–120 s, time above 217 °C 45–90 s, peak 235–245 °C, ramp ≤ 3 °C/s", "**check each part’s datasheet limit** (ESP32 module, MAX30102, microSD socket) and keep the lowest"],
        ["4", "Hand soldering: iron 330–350 °C, conical or chisel 1.0 mm tip. Heat pad and lead together for 2–3 s, feed wire to the joint (not to the iron), remove wire, then iron; total ≤ 4 s per joint", "wetting as in §1.3; reflow bottom side J2 or hand-solder its pads"],
        ["5", "Through-hole parts last: headers J3/J4 (or the DevKit headers in Build A), battery connector", "fillet on both sides, pin protrusion ≤ 1.5 mm"],
        ["6", "Clean with isopropanol, inspect (§1.3), then power-up (§1.5). Never insert the battery before the 5 V checks pass", "current limit 200 mA for the first power-up"]]
d.table(rows, [1.1, 10.4, 5.7], caption="Work instruction", size=7.8)
d.h2("1.3  Workmanship criteria (what a good joint looks like)")
d.bullets(["**Wetting:** solder flows onto both pad and lead with a smooth, shiny, concave fillet and a low contact angle; a ball sitting on the pad (dull, high angle) is a cold joint – reheat with a little flux.",
           "**No bridges** between neighbouring pads, especially U2 / U4 (0.5 mm pitch), U7 / U9 (LGA) and the ESP32 module pad rows; remove with flux and solder wick.",
           "**Chips lie flat:** no tombstone, skew less than half a pad width.",
           "**Through-hole:** the hole is filled, fillet visible on the top side; leads trimmed.",
           "**Clean:** flux residue removed, nothing in or around the microphone port hole.",
           "These are the usual IPC-A-610 Class 2 acceptance ideas, written as a student checklist (sheet “Inspection checklist”); the standard itself should be consulted for borderline cases."])
d.h2("1.4  Photos required (evidence log)")
rows = [["ID", "Photo", "Requirement of the task"],
        ["P1", "You soldering: hands, iron and the joint in one picture", "“photo showing the student soldering”"],
        ["P2–P7", "Close-ups of the finished joints: USB-C, ESP32 module, QFN/VSON, microphone and sensors, passives and buttons, headers and battery connector", "“clear photos of the finished joints”"],
        ["P8–P9", "Whole board top and bottom", "build evidence"],
        ["P10–P12", "Power-up reading, I²C scan, 10 s microphone capture", "“working check”"]]
d.table(rows, [1.8, 9.8, 5.6], caption="Evidence required (workbook sheet “Photo log”)", size=8)
d.h2("1.5  Working check of the hardware (expected values; measurements still to be done)")
rows = [["ID", "Quantity", "Expected (design)", "Source"],
        ["M1", "VBUS on the board", "5.0 V ± 5 %", "USB supply, current limit 200 mA"],
        ["M2", "SYS", "4.4 … 5.0 V", "BQ24074 power path (Task 13)"],
        ["M3", "+3V3", "3.30 V ± 2 %, minimum 3.293 V under load step", "LTspice test 01 (Task 14)"],
        ["M4", "+3V0_MIC", "3.00 V (TPS7A2030, not the 3.3 V option)", "Task 14 §2.3"],
        ["M5", "+1V8", "1.80 V", "MIC5504-1.8"],
        ["M8", "I²C scan", "0x36, 0x57, 0x6A; rise time about 600 ns", "LTspice test 05"],
        ["M9", "Microphone noise floor", "≤ −85 dBFS(A)", "Task 10 HM-3"],
        ["M10", "Buzzer FET drop", "< 50 mV", "LTspice test 04b, Task 10 HM-10"]]
d.table(rows, [1.2, 4.4, 7.0, 4.6], caption="Expected values; the workbook sheet “Power-up measurements” has empty columns for the measured values", size=8)
d.p("**Assembly-related findings from the layout work (Task 16):** the microSD socket was rotated so that its mouth faces the board edge; land patterns for the multi-pin parts are simplified and must be replaced by the manufacturers’ patterns before "
    "paste stencils and placement files are made; the microphone port needs a 0.9 mm hole and a gasket; the BOM line for U4 (VSON-14, 3 × 4 mm) was checked against the distributor listing and is correct.")

# ================================================================================================== SOFTWARE
d.h1("2  Software: data storage")
d.h2("2.1  The storage method")
d.p("The device writes plain files; the server keeps a relational database. Both are described by the same record (Task 12 Fig. 12-7, Task 13 §3.4), and one tool moves data from one to the other.")
rows = [["Where", "What is stored", "Format", "Why"],
        ["Device microSD (FAT)", "per session folder S0001/: rec.wav (16 kHz, mono, int16, the whole captured stream) and meta.json (schema 1: identity, vitals, per-window quality and probabilities, result); sync.idx lists sessions not yet imported",
         "files", "no database engine on a microcontroller; a card can be read on any PC; a folder is a unit of copy / delete"],
        ["Server database", "device, model, session, recording, window, prediction, diagnosis_pred, label (8 tables) + view v_session_result; 3 indexes; foreign keys, CHECK and UNIQUE constraints", "SQLite 3, file pulmoscan.db",
         "single file, no server process, transactional, enough for a clinic’s volume"],
        ["Server audio", "sessions/S0001_<sha8>.wav: the WAV of every recording; its SHA-256 and relative path are in table recording", "files", "audio is large and immutable; the hash detects corruption and duplicate imports"]]
d.table(rows, [3.0, 7.0, 2.4, 4.8], caption="Where each kind of data lives", size=7.8)
code(d, """SD card                         Server
/sdcard/sync.idx                <data>/pulmoscan.db          (SQLite)
/sdcard/S0001/rec.wav     --->  <data>/sessions/S0001_2a3c4a13.wav
/sdcard/S0001/meta.json   --->  rows in device, session, recording, window, prediction, diagnosis_pred
(clinician) PUT /label    --->  row in label   (append-only; the newest label wins in exports)""", caption="Data flow")
d.h2("2.2  Tables and scripts")
d.p("The schema is the one designed in Task 13 (design_files/schema_sessions.sql, deployed unchanged as respiratory-dashboard/backend/schema_sessions.sql). It is applied idempotently every time the backend starts. Scripts:")
rows = [["Script", "Function"],
        ["backend/session_store.py", "creates the database from the SQL; validate_meta() and inspect_wav() check an upload; SessionStore.ingest() writes all rows and the file in one transaction (the file is removed again if the commit fails); list / get / label / model queries"],
        ["backend/session_api.py", "REST endpoints on top of the store (Task 15)"],
        ["device_sim/import_sd.py", "reads sync.idx, uploads each folder, removes imported or duplicate sessions from the list, records rejected ones in rejected.txt, keeps failures for the next run"],
        ["backend/export_labelled.py", "writes labelled_windows.csv: one row per quality-passed window of every labelled session, newest label wins – the manifest for on-device fine-tuning"],
        ["system/storage_check.py", "the working check below"]]
d.table(rows, [4.6, 12.6], caption="Scripts", size=8)
d.h2("2.3  Working check (executed)")
d.p("`python system/storage_check.py` builds a fresh database, imports the five real sessions written by the simulated device (Task 18), then tries to break it. Result: **ALL CHECKS PASSED** (%d checks). Full log: logs/t17_storage_check.txt." % len([1 for k, v in res.items() if isinstance(v, bool)]))
i = next(k for k, l in enumerate(log) if l.startswith("[1]"))
j = next(k for k, l in enumerate(log) if l.startswith("[3]"))
code(d, "\n".join(log[i:j]).replace("    ", "  "), size=6.8, caption="Steps 1–2: create from the SQL, import the device’s sessions")
i = j
j = next(k for k, l in enumerate(log) if l.startswith("[4]"))
code(d, "\n".join(log[i:j]), size=6.8, caption="Step 3: every constraint must reject bad data (PASS = it was rejected)")
i = j
j = next(k for k, l in enumerate(log) if l.startswith("[7]"))
code(d, "\n".join(log[i:j]), size=6.8, caption="Steps 4–6: cascade, views, integrity, backup/restore, export")
i = j
code(d, "\n".join(log[i:]), size=6.8, caption="Steps 7–8: load test and card capacity")
d.h2("2.4  Data-handling rules implemented")
rows = [["Rule", "Where enforced", "Shown by"],
        ["Nothing enters the database unvalidated: schema version, ID characters, ranges (SpO₂ 50–100 %, ...), 4 + 7 probabilities summing to 1, window index = position, prediction only for quality-passed windows", "validate_meta()", "step 3, tests in test_sessions.py"],
        ["WAV must be 16-bit PCM, mono, 16 kHz and hold exactly the number of samples the meta file claims (catches truncated copies)", "inspect_wav()", "Task 18 negative tests"],
        ["The same recording cannot be stored twice (SHA-256)", "recording.sha256 lookup, HTTP 409", "step 3"],
        ["Bad values cannot be written even by a buggy script: status, motion_ok, top_class, label ranges, unique window index, unique model", "CHECK / UNIQUE / FOREIGN KEY in the schema", "step 3 (11 statements rejected)"],
        ["A deleted session removes its recording, windows and predictions", "ON DELETE CASCADE", "step 4"],
        ["Audio is verified against its hash; a flipped byte is detected", "recording.sha256", "step 5"],
        ["Labels are never overwritten; the newest label is used for training data", "append-only table, export query", "step 6"],
        ["No names: only a clinician-assigned pseudonym (subject_code) and the clinician’s code are stored", "ID pattern in validate_meta()", "test “John Smith” is refused"],
        ["Backup: `sqlite3 .backup` (online) plus a copy of sessions/; restore = copy back", "SQLite backup API", "step 5: identical row counts"]]
d.table(rows, [8.6, 4.8, 3.8], caption="Rules and the evidence for them", size=7.8)
d.h2("2.5  Numbers")
rows = [["Quantity", "Value"],
        ["Database size for 1,000 sessions (3,000 windows, 3,000 predictions, 21,000 diagnosis rows)", "%.2f MB (about %d bytes per session)" % (ld["db_bytes"] / 1e6, ld["db_bytes"] / ld["sessions"])],
        ["Audio per session (6.144 s, 16 kHz, 16 bit)", "%.0f kB WAV, 193 kB with meta.json" % (ld["wav_bytes"] / ld["sessions"] / 1024)],
        ["Ingest time per session (validate + rows + file copy, Windows, SSD)", "%.0f ms" % (1000 * ld["seconds"] / ld["sessions"])],
        ["Queries on 1,000 sessions", "list of 500 sessions %d ms · one session with windows %.1f ms" % (ld["list_ms"], ld["get_ms"])],
        ["microSD capacity", "2 GB → 10,123 sessions · 8 GB → 40,495 · 32 GB → 161,982 (about 193 kB each)"]]
d.table(rows, [9.2, 8.0], caption="Measured / computed", size=8)
d.h2("2.6  Limits and next steps")
d.bullets(["SQLite allows one writer at a time: enough for one clinic; use PostgreSQL if several sites upload concurrently.",
           "No authentication and no encryption at rest: the data folder must be protected by the host (Task 19 §2.4).",
           "No schema-migration mechanism: add a `schema_version` table before the first change to the tables.",
           "The list query uses correlated sub-selects (%d ms for 500 rows); an aggregated view or cached counts is the fix if the list grows beyond a few thousand sessions." % ld["list_ms"],
           "Retention on the device (delete oldest synced sessions when the card is 90 % full) is designed in Task 13 §3.4 but not implemented in the firmware."])
d.save(EX + r"\Task17_Assembly_and_Data_Storage.docx")
print("saved task 17")
