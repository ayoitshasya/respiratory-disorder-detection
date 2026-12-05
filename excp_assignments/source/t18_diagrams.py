"""Task 18 - interface diagram of the integrated system (PNG/PDF + editable .drawio)."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
from diagram_lib import Diagram, save_drawio

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"
D = EX + r"\design_files"

d = Diagram("18-1 Interface diagram", 1620, 1010, "Fig. 18-1  End-to-end interface diagram: from chest sound to the clinician's screen")
d.add("g_dev", 20, 40, 1580, 440, "DEVICE  (Rev A.1 ESP32-S3 - in the demo the hardware behind the HAL table is simulated, the logic is the real C code)", "group", "compute")
d.add("g_pc", 20, 520, 1580, 440, "PC / SERVER  (real code, executed in the integration run)", "group", "store")

# ---- device side
d.add("chest", 40, 110, 165, 85, "Chest bell + sealed\ncavity 1 cm\u00b3\n(acoustic)", "box", "dec", size=8.5)
d.add("mic", 235, 110, 165, 85, "ICS-43434 mic U8\n24-bit I\u00b2S MEMS\n(demo: synthetic audio)", "box", "dec", size=8.5)
d.add("mcu", 470, 90, 560, 360,
      "ESP32-S3 firmware  -  pulmo_core (C, tested on PC) + HAL\n\n"
      "audio_wait / audio_buf  (background I\u00b2S capture, 10.75 s buffer)\n"
      "\u2193\n"
      "quality gate: RMS -78..-6 dBFS, clipping \u2264 0.1 %, IMU motion\n"
      "\u2193\n"
      "zero-phase Butterworth 100-2000 Hz  \u2192  log-mel 128 \u00d7 192  \u2192  z-score  \u2192  int8\n"
      "(verified against scipy + librosa: int8 error \u2264 1 LSB)\n"
      "\u2193\n"
      "infer(): TFLite-Micro on the device / TFLite on the PC   (L1 model, UNTRAINED)\n"
      "\u2193\n"
      "3 valid windows (50 % overlap)  \u2192  mean softmax \u00d7 [0.8, 0.5, 2.0, 10.0]  \u2192  class\n"
      "\u2193\n"
      "session FSM (Fig. 12-3)  \u2192  store(): rec.wav + meta.json   \u00b7   ui_result()", "box", "ok", size=9, align="left")
d.add("vit", 1090, 110, 220, 85, "MAX30102 + LSM6DSO\n+ MAX17048  (I\u00b2C)\n(demo: synthetic PPG/IMU\nthrough the C maths)", "box", "dec", size=8.5)
d.add("ui", 1090, 235, 220, 80, "RGB LED + buzzer +\nbuttons CAP / MODE\n(demo: console lines)", "box", "dec", size=8.5)
d.add("model", 40, 250, 360, 85, "int8 .tflite in the\n'model' flash partition\n(random weights)", "box", "ml", size=8.5)
d.add("sd", 1340, 150, 235, 130, "microSD (FAT, SPI2)\nS0001/rec.wav\nS0001/meta.json\nsync.idx\n(demo: a folder)", "db", "store", size=8.5)

# ---- PC side
d.add("reader", 40, 590, 190, 90, "Card reader /\ncopy of the folder\n(manual step)", "box", "plain", size=8.5)
d.add("imp", 290, 590, 210, 90, "import_sd.py\nstdlib HTTP client\nretry list = sync.idx", "box", "ok", size=8.5)
d.add("api", 570, 560, 470, 250,
      "Flask backend  (app.py + session_api.py + session_store.py)\n\n"
      "POST /api/sessions   meta + WAV  \u2192  validate_meta, inspect_wav,\n"
      "                     SHA-256 duplicate check  \u2192  201 / 400 / 409\n"
      "GET  /api/sessions[/id][/audio]      PUT /api/sessions/id/label\n"
      "GET  /api/models/active\n"
      "POST /api/visualize   POST /api/predict   GET /api/health\n"
      "(predict: model_pending - server weights absent)", "box", "ok", size=9, align="left")
d.add("db", 1110, 580, 230, 120, "SQLite pulmoscan.db\n8 tables + view\n+ sessions/*.wav\n(constraints reject bad rows)", "db", "store", size=8.5)
d.add("ui2", 570, 850, 470, 90, "React dashboard (browser):  Analyse  |  Sessions\nlist \u00b7 detail \u00b7 label form \u00b7 'Analyse in dashboard'", "box", "ok", size=9)
d.add("doc", 1110, 760, 230, 80, "Clinician\n(labels sessions,\nreviews windows)", "round", "plain", size=8.5)
d.add("legend", 1370, 580, 215, 230, "LEGEND\n\ngreen  = real code, run and\n            checked in Task 18\nyellow = simulated stand-in for\n            hardware not yet built\nviolet  = model: random weights\n            (no trained checkpoint)\ngrey    = manual / not automated", "note", size=8.5, align="left")

# ---- links
d.link("chest", "mic", "sound", ("r", "l"), style="dash", color="#3a8a3a", loff=(0, -10))
d.link("mic", "mcu", "I\u00b2S 16 kHz", ("r", "l"), style="bus", color="#3a8a3a", loff=(0, -10))
d.link("vit", "mcu", "I\u00b2C", ("l", "r"), style="bus", color="#7b4aa0", loff=(0, -10), lpos=0.5)
d.link("mcu", "ui", "GPIO / LEDC", ("r", "l"), style="bus", color="#b09a1a", loff=(0, -10), dp=0.5)
d.link("model", "mcu", "weights (mmap)", ("r", "l"), style="dash", color="#7b4aa0", loff=(0, -10), dp=0.8, lpos=0.5)
d.link("mcu", "sd", "SPI2 / FAT", ("r", "l"), style="bus", color="#666666", loff=(0, 12), sp=0.92, lpos=0.5, via=[(1330, 420), (1330, 215)])
d.link("sd", "reader", "physical card", ("b", "t"), style="dash", color="#666666", via=[(1457, 500), (135, 500)], lpos=0.5, loff=(0, -9))
d.link("reader", "imp", "folder S0001/", ("r", "l"), loff=(0, -10))
d.link("imp", "api", "HTTP POST multipart", ("r", "l"), loff=(0, -10), lpos=0.5)
d.link("api", "db", "SQL + file write", ("r", "l"), both=True, loff=(0, -10))
d.link("ui2", "api", "GET / PUT  JSON, audio", ("t", "b"), both=True, loff=(60, 0))
d.link("doc", "ui2", "", ("l", "r"), style="dash", color="#666666", loff=(0, -10))
save_drawio(D + r"\task18_interface_diagram.drawio", [d])
d.render(A + r"\fig18_1_interface.png", A + r"\fig18_1_interface.pdf")
print("task 18 diagram done")
