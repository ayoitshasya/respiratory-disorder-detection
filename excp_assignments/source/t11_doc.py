import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
from docx_lib import Doc

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"
val = json.load(open(EX + r"\logs\t14_model_validation.json"))
B = val["B 192f  (Rev A, adopted)"]
L1 = val["L1 192f width x0.5"]

d = Doc(11, "System architecture block diagram", landscape=True)
d.cover(
    "System architecture block diagram",
    ["Draw a labelled system block diagram showing major parts, inputs, outputs and connections.",
     "**Hardware:** components, microcontroller, power and physical output.  **Software:** user interface, processing modules, services and storage.",
     "Submit an editable diagram, an exported PDF or image, and a brief explanation of each block."],
    "Block diagrams of my actual project, PulmoScan (device hardware + software stack): Fig. 11-1 hardware, Fig. 11-2 software, Fig. 11-3 system context.",
    ["Somin Shah (LY EXCP) \u2013 I drew the hardware block diagram (Fig. 11-1) from the Rev A hardware sheet and updated it to Rev A.1 using my own simulation findings "
     "(logic-level buzzer FET, microphone-LDO part number, measured inference load). I also drew the software diagram (Fig. 11-2) after reading the Flask backend, React dashboard and training scripts in the repository, "
     "and wrote the block explanations below. The device-firmware blocks are a design proposal \u2013 the repository does not yet contain firmware.",
     "Group members who share the same figures: Hasya Abburi and Tanisha Lohiya (IT: backend, dashboard, model training) and Preksha Bhandari (EXCP: hardware review).  "
     "[Edit these two sentences so they match exactly what you did.]"],
    files="design_files/task11_system_architecture.drawio (editable, 3 pages) \u00b7 assets/fig11_*.png and fig11_*.pdf (exports) \u00b7 source/t11_diagrams.py (generator)")

d.h1("1  System at a glance")
d.p("PulmoScan is a hand-held auscultation device. A coupled stethoscope chestpiece guides lung sound to a MEMS microphone; an ESP32-S3 filters the audio, builds a log-mel "
    "spectrogram and runs an int8 CNN that classifies each breathing cycle as Normal, Crackle, Wheeze or Both (a second head predicts one of seven diagnoses). "
    "A pulse-oximeter and IMU provide context (SpO\u2082, heart rate, motion) used to gate poor-quality captures. Results are shown locally (RGB LED, buzzer, optional OLED) "
    "and every session is written to a microSD card so that recordings made with the real device can later be used to fine-tune the model \u2013 the planned remedy for the "
    "free-field-versus-stethoscope domain shift documented in the Semester 7 brief.")
d.image(A + r"\fig11_3_context.png", caption="Fig. 11-3  System context: people, device, dashboard, training pipeline and data.", max_h_cm=11.5)

d.new_section(True)
d.h1("2  Hardware block diagram")
d.image(A + r"\fig11_1_hardware_block.png", caption="Fig. 11-1  PulmoScan Rev A.1 hardware block diagram (editable version: task11_system_architecture.drawio, page 1).", max_h_cm=15.2)

d.h2("2.1  Explanation of each hardware block")
rows = [["Block (ref)", "Function", "Inputs", "Outputs", "Key values / interface"],
        ["Chestpiece + coupler", "Collects chest-wall sound and delivers it to the mic through a sealed cavity so the capture path resembles the contact stethoscopes used for ICBHI.",
         "Chest-wall vibration", "Acoustic pressure at mic port", "\u00d844 mm diaphragm, 100\u20131000 Hz tuned; \u224840 mm silicone tube; ~1 cm\u00b3 cavity; foam gasket"],
        ["ICS-43434 (U8, U8b opt.)", "24-bit digital MEMS microphone; optional second unit records ambient noise for software noise gating.", "Sound pressure; 3.0 V supply; BCLK, WS", "I\u00b2S serial data (SD)", "SNR 65 dB(A); sensitivity \u221226 dBFS; L/R = GND \u2192 left slot (second mic: right slot)"],
        ["ESP32-S3-WROOM-1-N16R8 (U1)", "Runs capture, DSP, TFLite-Micro inference, UI logic, BLE and SD logging.", "I\u00b2S, I\u00b2C, GPIO, SPI, +3V3", "PWM, GPIO, SPI, BLE, USB", "240 MHz LX7 with 128-bit SIMD; 512 kB SRAM; 8 MB octal PSRAM; 16 MB flash"],
        ["MAX30102 (U7)", "Pulse oximeter / PPG: SpO\u2082, heart rate, PPG-derived respiratory rate (context, not the sound model).", "Finger on cradle; +1V8 core, +3V3 LED supply", "I\u00b2C data, /INT", "I\u00b2C 0x57; INT \u2192 IO7 (10 k\u03a9 pull-up)"],
        ["LSM6DSO (U9, opt.)", "Motion gating and posture/placement check.", "Acceleration / rotation", "I\u00b2C data, INT", "I\u00b2C 0x6A; INT \u2192 IO15"],
        ["MAX17048 (U3)", "Battery state-of-charge without an ADC pin or sense resistor.", "VBAT", "SoC %, voltage (I\u00b2C)", "I\u00b2C 0x36; ModelGauge"],
        ["microSD (J2)", "Stores raw 16 kHz WAV + JSON snapshot per session \u2192 fine-tuning corpus.", "SPI (CS, MOSI, SCK, MISO)", "Stored sessions", "SPI IO10\u201313; FAT32"],
        ["BLE 5 / USB-C data", "Result notification, WAV offload, OTA model update; programming and console.", "Firmware messages; USB D\u00b1", "Radio / USB", "PCB antenna with keep-out; USB D\u00b1 = IO19/20; UART0 = IO43/44"],
        ["WS2812B (DS1)", "Colour-coded state: idle, capturing, analysing, result class, fault.", "Single-wire data (IO48 + 100 \u03a9)", "Light", "Supply-voltage range depends on datasheet revision (see Task 13 risk R-3)"],
        ["Buzzer (MK1) + Q1 + D1", "Audible alert on abnormal result or fault.", "BUZ_PWM (IO14), 2.7 kHz", "Sound", "Rev A.1: logic-level FET (AO3400) replaces 2N7002; 1N4148W flyback; 100 \u03a9 gate, 100 k\u03a9 pull-down"],
        ["Buttons, OLED", "CAP starts a measurement, MODE starts BLE sync; OLED gives a text read-out (optional).", "Finger press; I\u00b2C", "GPIO levels; pixels", "BTN_CAP IO1, BTN_MODE IO2 (10 k\u03a9 pull-ups); SSD1306 0x3C"],
        ["USB-C (J1)", "5 V charge input and data port.", "5 V from host", "VBUS, D\u00b1", "ESD TPD4E05U06 + TVS SMAJ5.0A"],
        ["BQ24074 (U2)", "Power-path charger: runs the system from USB while charging the cell.", "VBUS, battery", "SYS (3.0\u20135.0 V), /CHG, /PGOOD", "R_ISET = R_ILIM = 1.13 k\u03a9 \u2192 0.79 A charge, 1.42 A input limit"],
        ["LiPo (BT1)", "Energy store.", "Charge current", "3.0\u20134.2 V", "1S 3.7 V 2000 mAh with protection circuit (PCM)"],
        ["TPS63021 (U4)", "Buck-boost: holds 3.3 V across the whole LiPo range (LTspice test 02).", "SYS", "+3V3 (2 A)", "L1 1.5 \u00b5H; bulk 470 \u00b5F + 220 \u00b5F + 2\u00d722 \u00b5F; EN 10 k\u03a9 to VIN"],
        ["Mic LDO (U5)", "Low-noise 3.0 V supply for the microphone only (supply noise \u2248 45 dB below mic floor).", "+3V3", "+3V0_MIC", "Rev A.1: TPS7A2030 (3.0 V). The Rev A sheet printed TPS7A2033, which is the 3.3 V option"],
        ["MIC5504-1.8 (U6)", "1.8 V core supply for MAX30102.", "+3V3", "+1V8", "300 mA"]]
d.table(rows, [3.6, 7.2, 3.9, 3.6, 7.6], caption="Hardware blocks", size=8)

d.new_section(True)
d.h1("3  Software block diagram")
d.image(A + r"\fig11_2_software_block.png", caption="Fig. 11-2  PulmoScan software architecture (editable version: task11_system_architecture.drawio, page 2).", max_h_cm=15.2)
d.h2("3.1  Explanation of each software block")
rows = [["Layer", "Block", "Responsibility", "Implementation / status"],
        ["Firmware", "I\u00b2S capture task", "DMA-fed 4 s ring buffer at 16 kHz; converts 24-bit samples to int16.", "Design only \u2013 no firmware in repository yet"],
        ["Firmware", "DSP + feature modules", "4th-order Butterworth 100\u20132000 Hz, then log-mel 128 \u00d7 192 (n_fft 2048, hop 256), z-score and int8 quantisation \u2013 same recipe as training.", "Reference implementation: src/preprocessing.py (Python). Fixed-point port to do"],
        ["Firmware", "Inference module", "TFLite-Micro int8 CNN with sound and diagnosis heads; arena in PSRAM.", "Model export: src/export_tflite.py. Measured size/MACs in Task 14"],
        ["Firmware", "Decision logic, UI, storage, BLE, power services", "Threshold weights, quality gate, LED/buzzer/OLED, FATFS session files, GATT service, sleep/charge management; coordinated by a state machine (Task 12, Fig. 12-3).", "Design only"],
        ["Backend", "REST API (Flask)", "POST /api/predict, POST /api/visualize, GET /api/health; CORS enabled.", "Implemented: respiratory-dashboard/backend/app.py"],
        ["Backend", "Preprocess, TTA, model service", "Resample, Butterworth, mel, z-score, crop/pad; five test-time-augmentation variants; averaged softmax multiplied by class threshold weights [0.8, 0.5, 2.0, 10.0].", "Implemented (app.py: preprocess_for_model, tta_augmentations, run_model)"],
        ["Backend", "Visualisation module", "Waveform, RMS envelope, spectral centroid, ZCR, MFCC and mel images returned as JSON / base64 PNG.", "Implemented (compute_* functions)"],
        ["Dashboard", "UploadZone, Recorder, WaveformPanel, SpectrogramPanel, PredictionPanel, MetadataBar, StatusBadge", "Upload or record audio, display waveform/spectrogram, show sound-class and diagnosis probabilities, audio statistics and pipeline status.", "Implemented: respiratory-dashboard/frontend/src/components"],
        ["Offline", "Data loader, preprocessing, training, evaluation, export", "Patient-level split (63/19/19 patients), cached .npy features, multitask CNN with focal loss, official ICBHI + macro metrics over three seeds, int8 export.", "Implemented: scripts/train_multitask.py, src/*.py (see Sem 7 brief \u00a79 for the duplicate-pipeline caveat)"],
        ["Storage", "uploads/, data/processed, checkpoints, SD corpus", "Temporary uploads (deleted after each request), manifest + features, model files and run ledger, device recordings.", "Files only \u2013 no database today (Task 12 shows the proposed SQLite store)"]]
d.table(rows, [2.2, 5.4, 11.5, 6.8], caption="Software blocks", size=8)

d.h1("4  Principal connections")
rows = [["From \u2192 to", "Signal / data", "Medium", "Rate or level"],
        ["Mic \u2192 ESP32-S3", "I\u00b2S BCLK, WS, SD (24-bit audio)", "3 wires, IO4/5/6", "BCLK = 64 \u00d7 16 kHz = 1.024 MHz; 3.0 V mic, 3.3 V MCU"],
        ["ESP32-S3 \u2194 MAX30102 / LSM6DSO / MAX17048 / OLED", "I\u00b2C + interrupt lines", "IO8/IO9 (+IO7, IO15)", "100 kHz; 4.7 k\u03a9 pull-ups; rise time 598 ns (LTspice test 05)"],
        ["ESP32-S3 \u2194 microSD", "SPI", "IO10\u201313", "up to 20 MHz (1-bit SPI mode)"],
        ["ESP32-S3 \u2192 RGB / buzzer / OLED", "Single-wire, PWM, I\u00b2C", "IO48, IO14, IO8/9", "2.7 kHz buzzer drive"],
        ["Buttons \u2192 ESP32-S3", "Active-low GPIO", "IO1, IO2", "10 k\u03a9 pull-up + 100 nF debounce"],
        ["BQ24074 \u2192 ESP32-S3", "/CHG, /PGOOD", "IO38, IO39", "open-drain, 100 k\u03a9 pull-ups"],
        ["Device \u2194 dashboard", "Result + WAV", "BLE GATT or SD card (planned)", "WAV \u2248 200 kB per 3-window session"],
        ["Dashboard \u2192 Flask API", "multipart .wav \u2192 JSON", "HTTP, port 5000", "single request per file"],
        ["Training \u2192 device", "int8 .tflite", "BLE OTA", "model must fit PSRAM and meet latency budget"]]
d.table(rows, [6.0, 6.0, 5.2, 8.7], caption="Connections between blocks", size=8)

d.h1("5  Measured facts that shaped this architecture")
d.p("Before drawing the final diagrams I measured the model that the diagrams assume (Task 14). Two of the Rev A budget numbers were placeholders and turned out to be wrong; the architecture therefore "
    "carries a compact on-device model and keeps the full model on the dashboard backend.")
rows = [["Quantity", "Placeholder in Rev A model", "Measured", "Consequence for the architecture"],
        ["Parameters / int8 size", "522,763 / 510.5 kB", f"{B['params']:,} / {B['tflite_int8_kb']:.1f} kB", "Fits PSRAM; does not fit internal SRAM \u2192 N16R8 module is required"],
        ["MACs per 3.07 s window", "60 MMAC", f"{B['mmac']:.1f} MMAC", f"2.3 s per window at the assumed 150 MMAC/s \u2192 151 % real-time duty (fail)"],
        ["Activation arena", "300 kB", f"\u2248{B['arena_peak_kb']:.0f} kB", "Arena must live in PSRAM; internal SRAM keeps DMA, RTOS and BLE only"],
        ["Compact candidate (half width)", "\u2013", f"{L1['params']:,} params / {L1['tflite_int8_kb']:.0f} kB / {L1['mmac']:.1f} MMAC", "0.59 s per window \u2192 38 % duty (pass); needs retraining and accuracy check"]]
d.table(rows, [4.6, 4.8, 5.8, 10.7], caption="Placeholder versus measured model figures (details in Task 14)", size=8.5)

d.h1("6  Editable sources and exports")
d.bullets(["**design_files/task11_system_architecture.drawio** \u2013 open at app.diagrams.net or in the draw.io desktop app (three pages: hardware, software, context).",
           "**assets/fig11_1_hardware_block.png / .pdf, fig11_2_software_block.png / .pdf, fig11_3_context.png / .pdf** \u2013 exported images and vector PDFs.",
           "**source/t11_diagrams.py** \u2013 Python source that generates both the exports and the .drawio file from one definition, so they cannot drift apart."])
d.save(EX + r"\Task11_System_Architecture_Block_Diagram.docx")
print("saved task 11")
