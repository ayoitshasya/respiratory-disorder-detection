"""Task 19 - Enclosure CAD or deployment package (Word document)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t15_19_common import *

fit = jload(SYS + r"\cad\out\fit_check.json")
sm = fit["summary"]
smoke = read(LOGS + r"\t19_deploy_smoke.txt").split("\n")
CAD = SYS + r"\cad"

d = Doc(19, "Enclosure CAD or deployment package")
d.cover(
    "Enclosure CAD and deployment package",
    ["**Hardware:** create a dimensioned 3D model of the casing or packaging with component fit, access to controls and connectors, and the intended manufacture or 3-D-printing method.",
     "**Software:** provide deployment or packaging design with runtime, dependencies, configuration, access and start-up steps.",
     "Submit editable design files and rendered views or a deployment diagram."],
    "Parametric 3D model of the PulmoScan casing (CadQuery source, STEP, STL, rendered views, dimensioned drawing, automated fit check) and a verified software deployment package (server, Docker files, configuration, smoke test, release archive).",
    ["Somin Shah (LY EXCP) \u2013 hardware-side member. I designed the casing around the Rev A.1 board of Task 16 (parametric model, fit check, drawings) and the deployment package for the server and the device. "
     "[Edit so it matches exactly what you did, and add any AI-assistance disclosure your course requires.]",
     "Not done: nothing has been printed or assembled; the Dockerfile has not been built (no Docker in my environment) \u2013 the same steps were verified without Docker by the smoke test. "
     "Component heights for the fit check are from library values and datasheets recalled from memory and must be confirmed against the chosen parts (\u00a71.4)."],
    files="system/cad/{enclosure.py, render_cad.py, drawing.py} \u00b7 system/cad/out/{pulmoscan_enclosure_assembly.step, back_shell.step/.stl, front_cover.step/.stl, btn_cap_cap.stl, light_pipe.stl, fit_check.json} \u00b7 "
          "assets/fig19_*.png \u00b7 system/deploy/ \u00b7 design_files/task19_deployment.drawio")

# ================================================================================================== HARDWARE
d.h1("1  Hardware: the casing")
d.h2("1.1  Requirements the casing has to meet")
rows = [["Requirement", "Source", "How the casing meets it"],
        ["Hold the 72 \u00d7 50 \u00d7 1.6 mm Rev A.1 board with its tallest part 4.3 mm (polymer capacitors) and the microSD socket 1.85 mm below it", "Task 16 layout, bom_revA1.csv", "stack in \u00a71.3, PCB carried on four bosses, 0.3 mm margin under the cover"],
        ["Press CAP / MODE, see the RGB LED, hear the buzzer, reach BOOT / RESET with a pin", "Task 12 \u00a71", "two button caps, a light pipe, a 19-hole grille, two 1.6 mm pin holes"],
        ["USB-C for charging and programming, microSD card changeable without opening", "Task 13", "9.6 \u00d7 3.8 mm notch in the left wall, 13 \u00d7 2.2 mm slot in the lower wall"],
        ["Contact stethoscope path: ~1 cm\u00b3 sealed cavity from the skin to the bottom-port microphone", "Task 13 \u00a72.8, Task 10 HM-6", "bell with a 1.005 cm\u00b3 cavity and a 1.8 mm channel to the PCB hole; foam gasket"],
        ["Finger rests on the MAX30102 at the board edge, light shielded from outside", "Task 13", "15 \u00d7 14 mm cradle (1.2 mm deep) with a 6.4 \u00d7 5 mm window over the sensor"],
        ["BLE antenna at the board\u2019s top edge: no metal near it", "ESP32-S3-WROOM-1 datasheet requirement", "plastic only; the battery is kept out of the antenna keep-out (y < 43 mm)"],
        ["Printable on a hobby FDM printer, no glue, openable for service", "course project", "two shells, four M2 screws with heat-set inserts, no supports except under the back-shell floor"]]
d.table(rows, [6.8, 3.6, 6.8], caption="Requirements", size=7.8)

d.h2("1.2  The design")
d.image(A + r"\fig19_1_assembled_front.png", width_cm=14.0, caption="Fig. 19-1  Assembled casing, front. Cover with button caps (orange CAP, green MODE), buzzer grille, light-pipe hole and the finger cradle with the PPG window at the right corner; microSD slot in the lower wall.")
d.image(A + r"\fig19_2_assembled_back.png", width_cm=14.0, caption="Fig. 19-2  Assembled casing, back: the stethoscope bell (R13, 6 mm proud) at the microphone position.")
d.image(A + r"\fig19_3_exploded.png", width_cm=14.5, caption="Fig. 19-3  Exploded view: front cover with caps, PCB with its components (dark boxes), battery, back shell. Editable: pulmoscan_enclosure_assembly.step and enclosure.py.")
rows = [["Part", "Qty", "Material / process", "Solid volume", "Features"],
        ["back_shell", "1", "PETG or PLA, FDM 0.2 mm", "%.1f cm\u00b3" % (sm["volumes_mm3"]["back_shell"] / 1000), "walls 2 mm, floor 2 mm, bell, sound channel tube, battery ribs, 4 screw bosses with insert holes, USB-C notch, microSD slot"],
        ["front_cover", "1", "PETG or PLA, FDM 0.2 mm", "%.1f cm\u00b3" % (sm["volumes_mm3"]["front_cover"] / 1000), "plate 2 mm, 4 posts to the PCB, counterbores, button / LED / buzzer / PPG openings"],
        ["btn_cap (CAP, MODE)", "2", "PETG, print head-down", "%.2f cm\u00b3 each" % (sm["volumes_mm3"]["btn_cap_cap"] / 1000), "stem rests 0.2 mm above the tact switch, flange retained under the plate"],
        ["light_pipe", "1", "\u00d8 2.8 mm acrylic rod or clear resin print", "%.2f cm\u00b3" % (sm["volumes_mm3"]["light_pipe"] / 1000), "carries the WS2812B light to the surface"],
        ["screws", "4", "M2 \u00d7 13 pan head, stainless", "\u2013", "into M2 \u00d7 4 brass heat-set inserts in the bosses"],
        ["gasket", "1", "closed-cell foam ring, \u00d8 4 / 1.6, 0.3 mm", "\u2013", "seals the channel to the PCB around the microphone hole"],
        ["battery", "1", "LiPo 1S 502540-class (5 \u00d7 25 \u00d7 40 mm)", "\u2013", "in the pocket under the PCB; leads through the gap in the left rib"]]
d.table(rows, [3.0, 0.9, 4.2, 2.2, 6.9], caption="Parts of the casing (volumes from the CAD model)", size=7.8)

d.h2("1.3  Dimensions")
d.image(A + r"\fig19_8_dimensions.png", width_cm=17.2, caption="Fig. 19-4  Dimensioned drawing: plan with hole and opening positions in board coordinates, vertical stack, key dimensions. All values are generated from the model parameters.")
d.image(A + r"\fig19_7_top_plan.png", width_cm=11.0, caption="Fig. 19-5  Plan view (orthographic) of the front cover.")
d.p("The model is **parametric**: every dimension is a named constant at the top of enclosure.py (wall, floor, clearance, battery size and position, hole and opening positions, bell radii, screw sizes). Change a value and run `python enclosure.py` and `python render_cad.py` to rebuild the STEP/STL files, the fit check and all views.")

d.h2("1.4  Component fit")
d.p("**Method.** enclosure.py takes the 83 parts of the Task 16 placement (placement.csv), turns each into a box (courtyard shrunk by 0.2 mm per side, height from a table) and tests it against the real solids of the back shell and the cover with boolean intersections in CadQuery. "
    "The result is written to fit_check.json and printed:")
rows = [["#", "Check", "Result", "Value"]]
for i, c in enumerate(fit["checks"], 1):
    v = c.get("value", "")
    if isinstance(v, list):
        v = ", ".join(str(x) for x in v)[:140]
    rows.append([str(i), c["item"], "PASS" if c["ok"] else "FAIL", str(v)[:150]])
d.table(rows, [0.8, 8.0, 1.3, 7.1], caption="Automated fit check (all %d pass)" % len(fit["checks"]), size=7.6, highlight={(i, 2): "D8F0D8" for i in range(1, len(fit["checks"]) + 1)})
d.image(A + r"\fig19_6_inside_fit.png", width_cm=14.0, caption="Fig. 19-6  Inside view without the cover: PCB with component boxes, battery below, microSD socket (beige), USB-C and battery connector.")
d.image(A + r"\fig19_4_section_bell.png", width_cm=15.0, caption="Fig. 19-7  Section at y = 38 mm through the microphone: bell cavity (R10 \u00d7 3.2 deep), 1.8 mm channel, PCB hole, components below the cover.")
d.image(A + r"\fig19_5_section_battery.png", width_cm=15.0, caption="Fig. 19-8  Section at x = 48 mm through the battery pocket, PCB and cover.")
d.p("**Limits of the check.** The component heights are library values (e.g. polymer capacitor 4.3 mm, ESP32 module 3.2 mm, USB-C 3.26 mm) and a few recalled from datasheets; the clearance of the tallest part is only 0.4 mm (JST battery connector, assumed 4.4 mm) \u2013 confirm it against the part actually ordered. "
    "The check says the boxes do not touch the casing; it does not model tolerances, the screws, wires or the foam.")

d.h2("1.5  Access to controls and connectors")
rows = [["Item", "Position (board mm)", "Opening", "Use"],
        ["CAP button SW1", "(32.0, 17.0)", "\u00d8 4.0 hole + printed cap", "start a measurement; hold 3 s in FAULT to reboot"],
        ["MODE button SW2", "(32.0, 12.2)", "\u00d8 4.0 hole + printed cap", "BLE / sync mode"],
        ["BOOT SW3, RESET SW4", "(39.7, 17.0) / (39.7, 12.2)", "\u00d8 1.6 pin holes", "firmware flashing, reset (paper clip)"],
        ["RGB LED DS1", "(38.5, 21.6)", "\u00d8 3.1 hole + \u00d8 2.8 light pipe", "state and result colour"],
        ["Buzzer MK1", "(35.5, 5.2)", "19 holes, \u00d8 1.2, inside \u00d8 11", "abnormal-result alert (2.7 kHz)"],
        ["USB-C J1", "(6.0, 13.2), left edge", "9.6 \u00d7 3.8 notch, centre z 10.75", "charge + programming"],
        ["microSD J2", "(52.0, 9.0), bottom side", "13 \u00d7 2.2 slot, lower wall", "card insert / eject without opening"],
        ["Finger sensor U7", "(68.0, 37.0)", "6.4 \u00d7 5.0 window in a 15 \u00d7 14 \u00d7 1.2 cradle", "SpO\u2082 / heart rate"],
        ["Stethoscope bell", "mic at (11.0, 38.0)", "\u00d8 26 bell, \u00d8 20 open face", "chest contact; the open face is covered by a thin diaphragm in a later revision"],
        ["Headers J3 / J4, test points", "(69.5 / 65.0, 11.8); TP1\u2013TP10", "none \u2013 not fitted in the casing", "bring-up with the cover off; leave unpopulated in the final unit"]]
d.table(rows, [3.3, 3.8, 4.4, 5.7], caption="Controls and connectors", size=7.8)

d.h2("1.6  Manufacture")
rows = [["Item", "Choice and reason"],
        ["Process", "FDM 3-D printing for prototypes: PETG (tougher, wipeable) or PLA (easier); production: MJF PA12 or injection moulding after the shape is frozen"],
        ["Settings", "0.2 mm layers, 0.4 mm nozzle, 3 perimeters, 4 top/bottom layers, 20 % gyroid, 245 \u00b0C / 80 \u00b0C for PETG; tolerance 0.4 mm board clearance already in the model"],
        ["Orientation", "front cover: **top face down** (smooth face, posts up, no supports); button caps: head down; back shell: opening up with tree supports under the floor around the 6 mm bell; light pipe: buy acrylic rod"],
        ["Material use", "model solid volume %.1f cm\u00b3 for both shells; printed mass about 20\u201330 g (estimate: volume \u00d7 1.27 g/cm\u00b3 \u00d7 0.6\u20130.9 effective fill)" % ((sm["volumes_mm3"]["back_shell"] + sm["volumes_mm3"]["front_cover"]) / 1000)],
        ["Post-processing", "remove supports, clear the 1.8 mm sound channel with a drill, press M2 brass inserts with a soldering iron at 220 \u00b0C, deburr the USB-C notch and the microSD slot"],
        ["Hygiene note", "bell and cover touch skin: a printed surface is porous and not validated for skin contact; use a medical-grade or sealed (food-safe resin / coated) bell and wipe with 70 % isopropanol before the device is used on people"]]
d.table(rows, [3.0, 14.2], caption="Manufacturing method", size=8)
d.h2("1.7  Assembly sequence")
d.numbered(["Press the four M2 heat-set inserts into the bosses of the back shell; fit the foam gasket on the sound-channel tube.",
            "Lay the battery in its pocket, route its leads through the gap in the left rib to the BT1 connector.",
            "Lower the PCB onto the four bosses (the microphone hole sits over the gasket; the microSD socket hangs below the board in the free slot).",
            "Place the two button caps in the cover and the light pipe in its hole, lower the cover so that the posts touch the PCB top, fit the four M2 \u00d7 13 screws (do not overtighten: the posts are plastic).",
            "Insert a card, connect USB-C, run the self-test."])

d.h2("1.8  Findings made while designing the casing")
d.bullets([
    "**The Task 13 battery does not fit.** A 2000 mAh cell (55 \u00d7 40 \u00d7 6 mm \u201cunder the board\u201d) collides with the microSD socket and the stethoscope bell on the bottom of a 72 \u00d7 50 mm board, and anything under the antenna end is forbidden. "
    "The largest cell that fits is about 40 \u00d7 25 \u00d7 5 mm (type 502540, ~500 mAh). With the Task 14 power model (53.5 mA average, 150 mA while capturing) the run-time scales to about **8.6 h duty-cycled** and **3.3 h with continuous capture**, instead of 34.5 h and 13 h \u2013 the \u201c\u2265 8 h of active use\u201d requirement in the traceability table is only just met. "
    "Options: a larger enclosure with a battery grip (not designed), or a thicker 1000 mAh cell by lowering the pocket (also not designed).",
    "**The microSD socket must face an edge** (Task 16): the slot in the lower wall assumes the mouth at y = 0.7 mm.",
    "**Height budget:** the casing is 15.9 mm thick (+ 6 mm bell). Polymer capacitors C1/C2 (4.3 mm) set the cover height; replacing them with taller-profile ceramics would save 2 mm.",
    "**Optical:** the PPG window is a plain through-opening; a clear window and a light-tight collar are needed against ambient light before SpO\u2082 values can be trusted.",
    "**Acoustic:** the bell needs a diaphragm (thin film, tuned 100\u20131000 Hz per Task 11) that is not modelled; cavity volume 1.005 cm\u00b3 + channel 0.026 cm\u00b3.",
])

# ================================================================================================== SOFTWARE
d.h1("2  Software: deployment package")
d.h2("2.1  What is deployed where")
d.image(A + r"\fig19_9_deployment.png", width_cm=17.2, caption="Fig. 19-9  Deployment diagram (editable: design_files/task19_deployment.drawio).")
d.p("Two things are deployed: the **server** (Flask API, SQLite store, React dashboard \u2013 one process, one data folder) and the **device** (firmware image + model partition). The client is a normal browser plus the import tool for the SD card.")
d.h2("2.2  Runtime and dependencies")
rows = [["Component", "Version used in testing", "Purpose"],
        ["Python", "3.13 (tested) \u00b7 3.11 in the Docker image", "server runtime"],
        ["Flask 3.1.1, Werkzeug 3.1.3, flask-cors 6.0.2", "pinned in requirements-server.txt", "REST API, CORS for the dashboard"],
        ["numpy 2.2.6, scipy 1.16.1, librosa 0.11.0, soundfile 0.13.1, matplotlib 3.10.5", "pinned", "audio analysis and the spectrogram images of /api/visualize"],
        ["waitress 3.0.2", "pinned", "production WSGI server (Windows + Linux); falls back to Flask\u2019s dev server if absent"],
        ["SQLite 3 (Python standard library)", "built in", "session store"],
        ["Node 20 + npm (build time only)", "Vite 5.4, React 18.3", "builds frontend/dist once; the server needs only the built files"],
        ["tensorflow 2.20.0 (optional)", "requirements-model.txt", "only when highres_best.keras is present; otherwise /api/predict answers model_pending"],
        ["ESP-IDF 5.2+, esp-tflite-micro, led_strip (device)", "main/idf_component.yml", "firmware build (not verified)"]]
d.table(rows, [6.4, 4.4, 6.4], caption="Runtime and dependencies", size=7.8)
d.h2("2.3  Configuration")
rows = [["Setting (environment variable or config.env)", "Default", "Meaning"],
        ["PULMOSCAN_HOST", "0.0.0.0", "interface to listen on (127.0.0.1 = this PC only)"],
        ["PULMOSCAN_PORT", "5000", "port of API and dashboard"],
        ["PULMOSCAN_DATA_DIR", "./data (/data in Docker)", "pulmoscan.db and sessions/*.wav; the only folder to back up"],
        ["PULMOSCAN_BACKEND_DIR / PULMOSCAN_FRONTEND_DIST", "repository paths (/app/... in Docker)", "where app.py and the built dashboard are"],
        ["highres_best.keras in the backend directory", "absent", "enables server-side prediction (+ requirements-model.txt)"],
        ["firmware: partitions.csv, sdkconfig.defaults", "in firmware/", "flash layout (3 MB app, 1.5 MB model), PSRAM, brown-out level 3.0 V"],
        ["device: subject code, time", "NVS, BLE control point", "set over BLE (SET_SUBJECT, TIME_SYNC)"]]
d.table(rows, [6.6, 4.0, 6.6], caption="Configuration", size=7.8)
d.h2("2.4  Access and security")
d.bullets(["The dashboard and the API are on the same address, e.g. http://localhost:5000 (single origin, no CORS needed by the dashboard).",
           "**There is no login and no TLS.** CORS is open (existing setting in app.py). Run on a private LAN or put a reverse proxy with TLS and authentication in front (nginx / Caddy); do not expose port 5000 to the internet.",
           "The data folder contains health-related recordings; subject codes are pseudonyms, but restrict file permissions (the systemd unit sets NoNewPrivileges and PrivateTmp; the Docker image runs as a non-root user).",
           "Uploads are limited to 16 MB per request (waitress) and 4 MB per WAV; the WAV and meta.json are validated before anything is stored (Task 17).",
           "Dev-mode caveat: running `python app.py` directly starts Flask with debug=True and host 0.0.0.0 (existing code); the deployment uses run_server.py instead, which does not."])
d.h2("2.5  Start-up steps")
rows = [["Variant", "Commands"],
        ["Windows", "cd excp_assignments\\system\\deploy  \u2192  powershell -File start_server.ps1   (creates .venv, installs requirements, builds the dashboard if dist/ is missing, starts the server)"],
        ["Linux / macOS", "cd excp_assignments/system/deploy  \u2192  ./start_server.sh"],
        ["Docker (not built here)", "docker compose -f excp_assignments/system/deploy/docker-compose.yml up -d --build    (volume pulmoscan-data = /data)"],
        ["Service (Linux)", "copy pulmoscan.service to /etc/systemd/system, adjust paths, systemctl enable --now pulmoscan"],
        ["Check", "python excp_assignments/system/deploy/smoke_test.py   (starts a throw-away server on port 5055 and runs 13 checks)"],
        ["Use", "open http://localhost:5000 \u2192 Analyse (single file) or Sessions (device uploads). Import a card: python device_sim/import_sd.py --sd-dir E:\\ --url http://server:5000"],
        ["Device", "idf.py build flash; esptool.py write_flash 0x310000 model.tflite; insert a card; press CAP"],
        ["Update / rollback", "stop the server, replace the program folder (data folder untouched), start; the schema is applied idempotently; roll back by restoring the previous folder. Back up the data folder first (sqlite3 .backup + sessions/)"],
        ["Release archive", "python package_release.py \u2192 out/pulmoscan_release_0.1.zip (0.34 MB, 76 files) with MANIFEST.sha256; weights, node_modules and data are excluded on purpose"]]
d.table(rows, [3.0, 14.2], caption="Start-up and operation", size=7.8)
d.h2("2.6  Verification (executed)")
i = next(k for k, l in enumerate(smoke) if l.strip().startswith("PASS") or l.strip().startswith("FAIL"))
rows = [["Result", "Check"]]
for l in smoke:
    s = l.strip()
    if s.startswith("PASS") or s.startswith("FAIL"):
        parts = s.split("  ", 1)
        rows.append([parts[0], parts[1].strip()[:110]])
d.table(rows, [1.5, 15.7], caption="deploy/smoke_test.py (logs/t19_deploy_smoke.txt): %s" % smoke[-2].strip(), size=7.8)
d.p("The smoke test starts run_server.py in a separate process with a fresh data directory, as an operator would, and uses only HTTP: dashboard and JS bundle served, SPA fallback, 404 for unknown API paths, database created, a device session stored and rejected when repeated, audio returned, /api/predict honest about the missing weights, clean stop, **data persists across a restart**.")
d.h2("2.7  Not verified")
d.bullets(["Docker image build and run (no Docker available); the Dockerfile follows the same steps as start_server and uses the pinned requirements.",
           "Linux and macOS start scripts (written for bash, not executed).",
           "Firmware build and flash (ESP-IDF not available); partitions.csv offsets are contiguous (app 0x10000 + 3 MB = model 0x310000; model 1.5 MB ends at storage 0x490000) but untested on a board.",
           "Load beyond one client; waitress with 6 threads is configured, not stress-tested."])
d.save(EX + r"\Task19_Enclosure_CAD_and_Deployment.docx")
print("saved task 19")
