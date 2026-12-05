import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from docx_lib import Doc

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"

d = Doc(12, "Workflow and state diagrams", landscape=True)
d.cover(
    "Workflow and state diagrams",
    ["Draw a complete flowchart including decisions, errors and repeated operations.",
     "Add UML, state, timing or data-flow diagrams where relevant. An ER diagram is required only if a database is used; otherwise show the actual data or state design.",
     "Submit editable diagrams, exported PDF or images, and brief explanations."],
    "Complete workflow and state diagrams of my actual project: device firmware flowcharts (3), backend flowchart, device state machine, timing diagrams (I\u00b2S + system), UML sequence, data-flow diagram, data design and ER diagram.",
    ["Somin Shah (LY EXCP) \u2013 I derived the device workflow, state machine, timing and error-handling design from the Rev A hardware sheet, my LTspice/Python verification results and the "
     "measured model figures (Task 14). I traced the backend flowchart line by line from respiratory-dashboard/backend/app.py and the data design from src/data_loader and the training scripts. "
     "I drew all diagrams with one script so that every PNG/PDF has a matching editable .drawio, .puml or .json source.",
     "The IT members (Hasya Abburi, Tanisha Lohiya) wrote the backend/dashboard code that Fig. 12-2 documents; the same figures may be uploaded by them. [Edit so it matches exactly what you did.]"],
    files="design_files/task12_workflow_state_dfd_er.drawio (8 pages) \u00b7 design_files/fig12_6_sequence.puml \u00b7 design_files/fig12_4a_timing_i2s.wavedrom.json \u00b7 assets/fig12_*.png/.pdf \u00b7 source/t12_*.py")

d.h1("1  Diagram set and how it fits together")
rows = [["Fig.", "Diagram", "Question it answers", "Editable source"],
        ["12-1a/b/c", "Flowchart \u2013 device firmware (3 parts)", "What does the device do from power-on to result, which decisions can fail, and which steps repeat?", "task12_\u2026.drawio pages 1\u20133"],
        ["12-2", "Flowchart \u2013 backend /api/predict", "How does the Flask service validate, process and answer one upload?", "page 4"],
        ["12-3", "State diagram \u2013 device + charger", "Which states exist, what moves the device between them?", "page 5"],
        ["12-4a/b", "Timing \u2013 I\u00b2S frame; system cycle", "When do things happen, and does the model keep up in real time?", ".wavedrom.json; t12_timing_sequence.py"],
        ["12-5", "Data-flow diagram, level 1", "What data moves between people, processes and stores?", "page 6"],
        ["12-6", "UML sequence", "Who talks to whom during one measurement?", "fig12_6_sequence.puml"],
        ["12-7a/b", "Data design (as built) + ER (proposed)", "How is data stored today and how would a session database look?", "pages 7\u20138"]]
d.table(rows, [2.3, 6.0, 11.0, 6.6], caption="Diagram index", size=8.5)
d.callout("Is a database used?",
          ["**No.** The implemented system stores everything as files (manifest.csv, .npy features, checkpoints, temporary uploads that the backend deletes after each request). "
           "Fig. 12-7a therefore shows the **actual data design**. Because the device and dashboard will need to keep per-session history for the fine-tuning workflow, Fig. 12-7b adds an ER diagram "
           "for a **proposed** SQLite session store; its DDL is in Task 13."], fill="E8F5E9", border="2F7D2F")

# ------------------------------------------------------------------ flowcharts
d.new_section(True)
d.h1("2  Flowcharts")
d.h2("2.1  Device firmware, part 1 \u2013 start-up, self-test and idle loop")
d.image(A + r"\fig12_1a_flow_startup.png", caption="Fig. 12-1a  Start-up, self-test, battery check and idle loop.", max_h_cm=12.2)
d.bullets(["**Decisions:** self-test OK? \u2192 battery \u2265 10 % or USB present? \u2192 CAP pressed? \u2192 idle longer than 60 s?",
           "**Errors:** failed self-test is retried (**repeated operation**, max 3 times) before the FAULT state; a low battery blocks capture and goes to deep sleep below 5 %.",
           "**Repeated operations:** init retry loop (\u00d73) and the idle polling loop (button/sensors every 100 ms)."])

d.new_section(False)
d.h2("2.2  Device firmware, part 2 \u2013 capture, quality gate and inference")
d.image(A + r"\fig12_1b_flow_capture.png", caption="Fig. 12-1b  Capture loop with quality gate, inference check and window aggregation.", max_h_cm=17.0)
d.bullets(["**Quality gate:** RMS inside the expected range, no clipping, motion below threshold. Failure gives a hint (blue blink) and the window is captured again; after 3 attempts the result is INVALID.",
           "**Inference check:** status OK and time < 2 s per window (the requirement in test case TC-12). Failure is a fault (E-INF), not a silent wrong answer.",
           "**Loop:** three windows of 3.072 s with 50 % overlap are averaged. Real-time feasibility of this loop is the subject of Fig. 12-4b and Task 14."])

d.h2("2.3  Device firmware, part 3 \u2013 result, logging and sync")
d.image(A + r"\fig12_1c_flow_result.png", caption="Fig. 12-1c  Result presentation, SD logging, BLE notification and return to idle.", max_h_cm=17.0)
d.bullets(["Abnormal classes sound the buzzer; INVALID shows white. Logging and sync failures never block the result (E-SD warning, \u2018pending sync\u2019 list in NVS).",
           "WAV offload is a background task, so the 5 s result display is not delayed by BLE throughput (estimated ~4 s for ~200 kB at 50 kB/s \u2013 to be measured)."])

d.h2("2.4  Backend \u2013 POST /api/predict")
d.image(A + r"\fig12_2_flow_backend.png", caption="Fig. 12-2  Backend flowchart traced from respiratory-dashboard/backend/app.py.", max_h_cm=19.5)
d.bullets(["**Decisions:** model file present (otherwise HTTP 200 with model_pending = true); file part present and .wav (otherwise 400).",
           "**Repeated operation:** the preprocessing chain runs once per TTA variant (5 variants), then one batched predict call.",
           "**Errors:** any exception returns 500 with message and traceback; the uploaded file is always deleted in the finally block."])

d.h2("2.5  Error handling summary")
rows = [["Code / status", "Where", "Detection", "Response", "User feedback"],
        ["E-MIC", "Device self-test", "I\u00b2S RMS = 0 or saturated for 100 ms", "Retry \u00d73 then FAULT", "RGB red, 3 beeps"],
        ["E-PPG", "Device self-test", "MAX30102 part-ID read fails", "Disable context layer; capture still allowed (warning)", "RGB yellow blink"],
        ["E-GAUGE", "Device self-test", "MAX17048 I\u00b2C NACK", "Fall back to USB-present rule", "RGB yellow blink"],
        ["E-SD", "Device self-test / logging", "Mount or write failure", "Result shown, not logged", "RGB yellow flash"],
        ["E-INF", "Device inference", "Allocation failure or > 2 s", "Abort cycle \u2192 FAULT", "RGB red, 3 beeps"],
        ["INVALID", "Device quality gate", "3 failed attempts", "Result = INVALID", "RGB white, 2 short beeps"],
        ["LOW-BAT", "Device battery check", "SoC < 10 % without USB", "Block capture; < 5 % \u2192 sleep", "RGB amber"],
        ["HTTP 400", "Backend", "No file / not .wav", "JSON error", "Dashboard shows message"],
        ["HTTP 200 model_pending", "Backend", "Model weights missing", "JSON message", "Dashboard shows \u2018model not loaded\u2019"],
        ["HTTP 500", "Backend", "Exception while processing", "JSON error + trace; temp file deleted", "Dashboard shows error"]]
d.table(rows, [3.2, 3.4, 3.6, 4.6, 3.6], caption="Errors, detection and response", size=8)

# ------------------------------------------------------------------ state
d.new_section(True)
d.h1("3  State diagram")
d.image(A + r"\fig12_3_state.png", caption="Fig. 12-3  Device state machine and concurrent charger region.", max_h_cm=11.0)
rows = [["State", "Entry actions", "Stays while", "Leaves when"],
        ["BOOT", "Init clocks, NVS, peripherals; run self-test", "self-test running", "OK \u2192 IDLE; 3 failures \u2192 FAULT"],
        ["IDLE", "RGB green breathing; BLE advertising; poll buttons + sensors", "nothing pressed", "CAP \u2192 CAPTURE (if SoC \u2265 10 %); MODE/central \u2192 SYNC; 60 s \u2192 SLEEP"],
        ["CAPTURE", "Start I\u00b2S DMA; snapshot vitals; fill 3.072 s windows", "quality gate failing and attempts < 3 (self-loop)", "3 windows OK \u2192 ANALYSE; 3 failures \u2192 RESULT(INVALID)"],
        ["ANALYSE", "DSP, log-mel, inference per window; aggregate", "inference running", "OK \u2192 RESULT; timeout/alloc fail \u2192 FAULT"],
        ["RESULT", "RGB colour, buzzer, OLED; write SD; notify BLE", "5 s", "timeout or CAP \u2192 IDLE"],
        ["SYNC", "BLE connected: offload pending sessions, OTA model", "transfer running", "done or 30 s timeout \u2192 IDLE"],
        ["SLEEP", "Deep sleep (\u224840 \u00b5A)", "no wake source", "CAP / MODE / USB \u2192 IDLE"],
        ["FAULT", "RGB red, beeps, log code", "10 s", "CAP held 3 s \u2192 BOOT (reboot); otherwise \u2192 SLEEP"],
        ["Charger region", "Driven by BQ24074 /PGOOD and /CHG (not by firmware)", "\u2013", "NO_USB \u2192 CHARGING \u2192 DONE; any \u2192 NO_USB when VBUS removed; TS/timer \u2192 CHG_FAULT"]]
d.table(rows, [2.8, 8.6, 5.8, 8.7], caption="State table", size=8)

# ------------------------------------------------------------------ timing
d.new_section(True)
d.h1("4  Timing diagrams")
d.h2("4.1  I\u00b2S receive frame (bit level)")
d.image(A + r"\fig12_4a_timing_i2s.png", caption="Fig. 12-4a  I\u00b2S receive timing of the ICS-43434 (editable WaveDrom source provided).", max_h_cm=9.0)
d.p("At 16 kHz sampling the bit clock is 64 \u00d7 16 kHz = 1.024 MHz (period 976.6 ns) and one frame lasts 62.5 \u00b5s. WS low selects the left slot; because L/R is tied to GND the microphone drives SD in that slot only "
    "and releases the line in the right slot, which is why an optional second microphone (L/R = +3V0_MIC) can share the same three wires. Data are MSB-first, delayed by one BCLK after the WS edge, 24 valid bits padded with zeros to 32. "
    "The ESP32-S3 I\u00b2S receiver is therefore configured as Philips standard, 32-bit slot, mono-left, and the DMA delivers 16 000 samples per second.")
d.h2("4.2  System timing of one measurement")
d.image(A + r"\fig12_4b_timing_system.png", caption="Fig. 12-4b  One capture\u2192analyse\u2192result cycle. Processing times are estimates; inference = MMAC \u00f7 150 MMAC/s.", max_h_cm=15.0)
rows = [["Quantity", "Value", "Basis"],
        ["Button debounce", "30 ms", "Design choice"],
        ["Window length / hop", "3.072 s / 1.536 s (50 % overlap)", "192 frames \u00d7 256 hop @ 16 kHz (Brief \u00a76)"],
        ["Windows ready", "3.10 s, 4.64 s, 6.17 s after press", "Computed"],
        ["DSP + log-mel per window", "\u2248 0.15 s (estimate)", "FFT/mel op count; to be measured on hardware"],
        ["Inference per window \u2013 candidate L1 (88.5 MMAC)", "0.59 s \u2192 result at 6.92 s", "Measured MACs (Task 14) \u00f7 assumed 150 MMAC/s"],
        ["Inference per window \u2013 Rev A model B (346.9 MMAC)", "2.31 s \u2192 result only at 10.5 s; queue grows", "Measured MACs \u00f7 assumed 150 MMAC/s"],
        ["Latency requirement TC-12", "< 2 s processing per window", "Pass for L1 (0.74 s); fail for B (2.46 s)"],
        ["Result hold / return to idle", "5 s", "Design choice"]]
d.table(rows, [8.5, 8.0, 9.4], caption="Timing figures used in Fig. 12-4b", size=8.5)

# ------------------------------------------------------------------ sequence
d.new_section(True)
d.h1("5  UML sequence diagram")
d.image(A + r"\fig12_6_sequence.png", caption="Fig. 12-6  Sequence of one measurement (editable PlantUML source: design_files/fig12_6_sequence.puml).", max_h_cm=13.6)
d.p("The loop frame is the repeated operation of Fig. 12-1b; the alt frame is the optional hand-over to the dashboard (planned: BLE or SD card). The dashboard path (POST /api/predict \u2192 model \u2192 JSON) is implemented today and has been used with uploaded ICBHI WAV files.")

# ------------------------------------------------------------------ DFD
d.new_section(True)
d.h1("6  Data-flow diagram")
d.image(A + r"\fig12_5_dfd.png", caption="Fig. 12-5  Level-1 data-flow diagram.", max_h_cm=13.8)
rows = [["Flow", "From \u2192 to", "Content", "Format"],
        ["lung sound, PPG, motion", "Patient \u2192 1.0", "Chest-wall sound, finger PPG, motion", "analogue/acoustic \u2192 I\u00b2S 24-bit, I\u00b2C"],
        ["PCM 16 kHz", "1.0 \u2192 2.0", "Audio window 3.072 s", "int16 array, 49,152 samples"],
        ["log-mel", "2.0 \u2192 3.0", "Feature image", "int8 tensor 128 \u00d7 192 \u00d7 1"],
        ["class probabilities", "3.0 \u2192 4.0", "4 sound + 7 diagnosis probabilities", "float / int8 vectors"],
        ["result", "4.0 \u2192 User", "LED colour, beeps, OLED text", "GPIO / PWM / I\u00b2C"],
        ["raw WAV + sensor snapshot", "1.0 \u2192 5.0", "Whole session audio and vitals", "WAV 16 kHz mono + JSON"],
        ["WAV + JSON", "5.0 \u2192 D2", "Session files", "FAT32 files"],
        ["device corpus / training data", "D2, ICBHI \u2192 6.0", "Labelled recordings", "WAV + manifest.csv"],
        ["trained int8 model", "6.0 \u2192 D3 \u2192 3.0", "Weights, versioned", ".tflite via OTA"]]
d.table(rows, [5.4, 4.8, 8.5, 7.2], caption="Data dictionary for Fig. 12-5", size=8.5)

# ------------------------------------------------------------------ data / ER
d.new_section(True)
d.h1("7  Data design and ER diagram")
d.image(A + r"\fig12_7a_data_design.png", caption="Fig. 12-7a  Actual data design (file-based).", max_h_cm=10.6)
d.p("The manifest columns are exactly those produced by the data loader (audio_file, audio_path, features_path, sound_label, diagnosis_label, patient_id, split). The split is by patient so that no patient appears in two splits; "
    "this was asserted programmatically in Semester 7. Feature files keep their native width (126\u2013501 frames) and are cropped or padded at load time \u2013 the root of the window defect (63 vs 192 frames).")
d.image(A + r"\fig12_7b_er.png", caption="Fig. 12-7b  Proposed ER diagram for the session store (SQL in Task 13).", max_h_cm=11.5)
d.bullets(["Patient identity is replaced by a pseudonymous **subject_code**; no names are stored on the device or in the database.",
           "LABEL is separate from SESSION so that the clinician can add or correct ground truth after the visit, which is what turns recordings into a fine-tuning corpus.",
           "MODEL links every PREDICTION to the exact int8 model version, supporting the pre-registered, reproducible evaluation approach used in Semester 7."])

d.h1("8  Editable sources and exports")
d.bullets(["**design_files/task12_workflow_state_dfd_er.drawio** \u2013 eight pages (flow a/b/c, backend flow, state, DFD, data design, ER); open with diagrams.net / draw.io.",
           "**design_files/fig12_6_sequence.puml** \u2013 PlantUML text; **design_files/fig12_4a_timing_i2s.wavedrom.json** \u2013 WaveDrom waveform.",
           "**assets/fig12_*.png and .pdf** \u2013 exported images / vector PDFs. **source/t12_diagrams.py, t12_timing_sequence.py** \u2013 generators."])
d.save(EX + r"\Task12_Workflow_and_State_Diagrams.docx")
print("saved task 12")
