"""Task 19 - deployment diagram (PNG/PDF + editable .drawio)."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
from diagram_lib import Diagram, save_drawio

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"
D = EX + r"\design_files"

d = Diagram("19-9 Deployment diagram", 1600, 940, "Fig. 19-9  Deployment diagram: where each artefact runs and how it is started")
d.add("g_dev", 20, 40, 480, 860, "DEVICE  (PulmoScan Rev A.1 in the 3D-printed casing)", "group", "compute")
d.add("g_srv", 540, 40, 640, 860, "SERVER HOST  (Windows / Linux PC, or a Docker container)", "group", "store")
d.add("g_cli", 1220, 40, 360, 860, "CLIENT", "group", "io")

d.add("fw", 50, 100, 420, 150, "Firmware image  (ESP-IDF, factory partition 3 MB)\npulmo_core (C) + HAL + TFLite-Micro\nbuild:  idf.py set-target esp32s3 && idf.py build\nflash:  idf.py -p COMx flash", "box", "ml", size=9)
d.add("mdl", 50, 290, 420, 110, "Model partition 'model' @ 0x310000 (1.5 MB)\nint8 .tflite, memory-mapped\nflash: esptool.py write_flash 0x310000 model.tflite", "box", "ml", size=9)
d.add("nvs", 50, 440, 420, 90, "NVS: session counter, subject code\nSD card (FAT): S0001/rec.wav + meta.json + sync.idx", "db", "store", size=9)
d.add("case", 50, 570, 420, 130, "Casing (Task 19, hardware):\nback shell + front cover, 4 x M2 x 13,\nbutton caps, light pipe, 502540-class LiPo", "box", "audio", size=9)
d.add("note_dev", 50, 740, 420, 120, "Not verified on hardware: the board is not built.\nThe firmware logic is tested on a PC; the ESP-IDF\nbuild and the flash steps are written from the\ndocumentation of the tools.", "note", size=9, align="left")

d.add("run", 570, 100, 580, 150, "run_server.py   (one process, waitress, port 5000)\nloads app.py (Flask) + session_api.py\nserves  /api/*  and the React build  (dist/)\nconfig: PULMOSCAN_PORT / _DATA_DIR / _HOST  (config.env)", "box", "ok", size=9)
d.add("py", 570, 290, 580, 110, "Runtime: Python 3.11-3.13, requirements-server.txt (9 pinned packages)\nstart: start_server.ps1 | start_server.sh | docker compose up -d\nsystemd unit: pulmoscan.service", "box", "ok", size=9)
d.add("data", 570, 440, 580, 120, "Data volume  PULMOSCAN_DATA_DIR  (/data in Docker)\npulmoscan.db  (SQLite, 8 tables)   sessions/*.wav\nbackup: sqlite3 .backup + copy of sessions/", "db", "store", size=9)
d.add("w", 570, 600, 580, 90, "optional: highres_best.keras in backend/ + requirements-model.txt\n-> /api/predict returns predictions instead of model_pending", "box", "plain", size=9)
d.add("sec", 570, 730, 580, 130, "Security posture (demo level): no authentication, CORS open,\nHTTP only -> keep on a private LAN or put a reverse proxy with\nTLS + login in front; subject codes are pseudonyms; the data\nfolder holds health-related audio: restrict file permissions.", "note", size=9, align="left")

d.add("br", 1250, 100, 300, 120, "Browser (Edge / Chrome)\nhttp://server:5000\nAnalyse | Sessions", "box", "ok", size=9)
d.add("imp", 1250, 290, 300, 130, "import_sd.py  (any PC with a card reader)\nreads sync.idx, POSTs each folder to\n/api/sessions, keeps failures for retry", "box", "ok", size=9)
d.add("rd", 1250, 480, 300, 90, "SD card reader / copy\n(manual step)", "box", "plain", size=9)
d.add("gui", 1250, 620, 300, 240, "Start-up checklist\n1  install Python or Docker\n2  python deploy/smoke_test.py\n3  start_server  (or docker compose)\n4  open http://localhost:5000\n5  insert card -> import_sd.py\n6  Sessions tab: review, label", "note", size=9, align="left")

d.link("br", "run", "HTTP  GET / PUT / POST", ("l", "r"), both=True, loff=(0, -10))
d.link("imp", "run", "HTTP POST multipart", ("l", "r"), loff=(0, -10), dp=0.8)
d.link("rd", "imp", "folders", ("t", "b"), style="dash", color="#666666")
d.link("run", "data", "SQL + files", ("b", "t"), both=True, via=[(1100, 340), (1100, 420)], loff=(0, 0))
d.link("fw", "mdl", "", ("b", "t"), style="dash", color="#7b4aa0")
d.link("mdl", "nvs", "", ("b", "t"), style="dash", color="#666666")
save_drawio(D + r"\task19_deployment.drawio", [d])
d.render(A + r"\fig19_9_deployment.png", A + r"\fig19_9_deployment.pdf")
print("task 19 diagram done")
