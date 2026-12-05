"""Task 31 - Final end-to-end demonstration: document with shot list, corrections since the prototype review, evidence and project-file index (Word/PDF)."""
import difflib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa

R = jload(LOGS + r"\t22_results.json")
api, apf, inv, ui, sm6 = R["api"]["final"], R["api"]["prototype"], R["invalid"], R["ui"], R["sm6"]
B, L1 = R["budget"]["models"]["B 192f  (Rev A, adopted)"], R["budget"]["models"]["L1 192f width x0.5"]
scn = EX + r"\Task31_Final_Demonstration.mp4.scenes.json"
if os.path.exists(scn):
    os.makedirs(LOGS + r"\t31", exist_ok=True)
    shutil.move(scn, LOGS + r"\t31\t31_video_scenes.json")
durs = json.load(open(LOGS + r"\t31\t31_video_scenes.json"))

d = Doc(31, "Final end-to-end demonstration")
d.cover(
    "Final end-to-end demonstration",
    ["Record the finished version of the project after correcting the issues found in the prototype review. Show setup, a complete operation from input to output, the final casing or deployed application, and the measured performance evidence.",
     "Mandatory: the final MP4 and the complete final project files. This must show the final version, not reuse the Task 20 prototype recording."],
    f"Task31_Final_Demonstration.mp4 (4 min, recorded {TODAY}) + Task31_Final_Project_Files.zip (complete project files with SHA-256 manifest) + this document (shot list, corrections, evidence).",
    ["Somin Shah (LY EXCP) \u2013 hardware-side member. I corrected the defects found in the Task 20 review (backend input validation, upload handling, size limit), added the tests, repeated the measurements on the corrected build, recorded the final demonstration from a fresh run of the deployed application and packaged the project. "
     "The ML members\u2019 code and the original dashboard are unchanged except where Section 2 lists. [" + AI_NOTE + "]",
     "**What the demonstration is:** a simulated device (real firmware logic, synthetic audio, random-weight model) feeding the real deployed server and dashboard, plus CAD of the final casing and measured PC evidence. **It is not a demonstration of working hardware:** the board and casing are not built, and the video says so at the start and at the end."],
    files="Task31_Final_Demonstration.mp4 \u00b7 Task31_Final_Project_Files.zip \u00b7 logs/t31/ (transcripts, server log, smoke test, dashboard recording) \u00b7 source/t2031_footage.py, t_videos.py, package_files.py")

d.h1("1  What the video shows (shot list)")
names = [("Title and disclaimer", "simulated device, random weights, no diagnosis"),
         ("What changed since the prototype review", "four defects fixed, 20 backend tests, 15 deployment checks"),
         ("**Setup**: deployment smoke test", "python deploy\\smoke_test.py \u2013 15 checks, real transcript (logs/t31/t31_smoke.txt)"),
         ("**Setup**: server start", "start_server.ps1 \u2013 one address serves dashboard and API"),
         ("**Operation 1**: measurement on the simulated device", "CAP \u2192 6.144 s capture \u2192 quality gate \u2192 3 windows \u2192 result \u2192 rec.wav + meta.json"),
         ("**Operation 1b**: sensor not on the skin", "all windows fail the gate \u2192 INVALID, nothing classified"),
         ("**Operation 2**: SD card import", "import_sd.py \u2192 5 sessions validated, hashed, stored"),
         ("**Operation 3**: dashboard", "Analyse a WAV, Sessions list, valid and invalid session, clinician label saved, INVALID filter (real browser recording)"),
         ("**Correction shown**: invalid input", "corrupt / empty / missing files \u2192 400 JSON, no traceback (real responses of the final build)"),
         ("**Final casing** (CAD)", "front, exploded view; 12 fit checks pass; not printed"),
         ("**Measured performance**", "feature parity and API latency"),
         ("**Model budget**", "346.9 MMAC vs limit 100; compact variant 88.5 MMAC, untrained"),
         ("Evidence and limits", "measured vs not measured; not a medical device")]
t = 0.0
rows = [["#", "Time", "Scene", "Content"]]
for i, ((n_, c_), du) in enumerate(zip(names, durs), 1):
    rows.append([str(i), f"{int(t // 60)}:{int(t % 60):02d}", n_, c_])
    t += du
d.table(rows, [0.8, 1.4, 6.0, 9.0], caption="Shot list with start times (total %d:%02d)" % (int(t // 60), int(t % 60)), size=7.8)
d.p("Terminal scenes show the real transcripts of a fresh run of the final build (logs/t31/*.txt, produced by source/t2031_footage.py); the dashboard scene is a recording of that same server in Edge. Narration is synthetic speech reading the text in source/t_videos.py. "
    "**Different from the Task 20 recording:** corrected backend, new checks, label and filter workflow, final casing views, performance evidence and the model budget.")

d.h1("2  Corrections since the prototype review")
rows = [["ID", "Defect (Task 20)", "Correction in the final build", "Evidence after the correction"],
        ["D1", "/api/predict answered 200 to bad input", "upload validated first; model_pending only for a valid WAV", f"{inv['final']['as_documented']} of 30 invalid trials as documented (was {inv['prototype']['as_documented']}); unit tests test_bad_requests_are_400_on_both_endpoints"],
        ["D2", "/api/visualize 500 + traceback for corrupt WAV", "soundfile header check \u2192 400 invalid_audio (no internal path or library text); unexpected errors \u2192 generic 500, traceback only in the server log", "0 tracebacks in 30 trials; smoke test check 15"],
        ["D3", "upload stored under the client\u2019s file name", "unique internal name (uuid); the user\u2019s name is still shown in the metadata", "parallel test with 4 simultaneous uploads of \u2018rec.wav\u2019 passes; no file left in uploads/"],
        ["D4", "no request size limit", "MAX_CONTENT_LENGTH 16 MB (env PULMOSCAN_MAX_UPLOAD_MB), JSON 413", "test_oversize_upload_is_413_json"],
        ["T", "tests", "4 new unit tests; smoke test extended (valid WAV \u2192 model_pending; no file \u2192 400; corrupt WAV \u2192 400)", "backend 20 / 20; smoke 15 / 15"],
        ["P", "latency", "unchanged for valid requests; /api/predict now decodes the file first", f"/api/visualize median {apf['POST /api/visualize']['median'] * 1000:.0f} \u2192 {api['POST /api/visualize']['median'] * 1000:.0f} ms; /api/predict {apf['POST /api/predict']['median'] * 1000:.1f} \u2192 {api['POST /api/predict']['median'] * 1000:.1f} ms"]]
d.table(rows, [0.8, 4.0, 6.4, 6.0], caption="Defects fixed", size=7.6)
old = open(r"D:\pulmoscan_tools\tmp\app_prototype_state.py", encoding="utf-8").read().splitlines()
new = open(BACKEND + r"\app.py", encoding="utf-8").read().splitlines()
diff = [l for l in difflib.unified_diff(old, new, "app.py (prototype)", "app.py (final)", n=0, lineterm="") if not l.startswith("@@")]
added = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
removed = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))
d.p(f"The change to respiratory-dashboard/backend/app.py is {added} lines added and {removed} removed. Excerpt (the validation helpers and the new /api/visualize):")
sel = []
for l in diff:
    sel.append(l)
code(d, "\n".join(sel[:70]), size=6.6, caption="diff of app.py (excerpt)")
d.p("**Still open, not fixed:** D5 (126-frame SE model in app.py vs the 192-frame firmware model \u2013 needs trained weights), D6 (model B too large), D7 (score reconciliation), R1\u2013R4 (hardware, ESP-IDF build, Docker, test evaluation). The final version has **not** become more capable than the prototype on these points; it is more correct on the ones it could fix.")

d.h1("3  The deployed application")
d.p("The final application is the deployment package of Task 19: one Python process (waitress) serves the Flask API and the built React dashboard on one address, with the database and recordings in a data folder. Start it with start_server.ps1 (Windows) or start_server.sh; configure with environment variables (port, data folder, upload limit). "
    "Verified by smoke_test.py (15 checks, last run %s) and by the fresh run recorded in the video." % TODAY)
d.image(A + r"\fig19_9_deployment.png", width_cm=15.0, caption="Fig. 31-1  Deployment architecture (Task 19).")
d.h1("4  Final casing")
d.image(A + r"\fig19_1_assembled_front.png", width_cm=9.0, caption="Fig. 31-2  Final casing design, front (CAD).")
d.image(A + r"\fig19_3_exploded.png", width_cm=11.0, caption="Fig. 31-3  Exploded view: cover, caps, board, battery, back shell.")
d.p("12 automatic fit checks pass (Task 19). **Not printed; no board has been fitted.** The casing is designed for a \u2248 500 mAh 502540-class cell.")

d.h1("5  Measured performance evidence")
rows = [["Quantity", "Value", "Conditions"],
        ["Firmware feature parity (C core vs Python training pipeline)", f"max element error {sm6['worst_maxerr']:.3f} z (limit 0.25); int8 \u2264 {sm6['lsb_max']} LSB", "50 synthetic vectors, PC"],
        ["Analysis latency /api/visualize", f"median {api['POST /api/visualize']['median'] * 1000:.0f} ms, p95 {api['POST /api/visualize']['p95'] * 1000:.0f} ms (limit 3 s)", "n = 150, localhost, one client"],
        ["Session ingest POST /api/sessions", f"median {api['POST /api/sessions']['median'] * 1000:.0f} ms", "n = 30"],
        ["Invalid inputs answered as documented", f"{inv['final']['as_documented']} / 30", "5 cases \u00d7 3 \u00d7 2 endpoints"],
        ["Dashboard load / upload \u2192 spectrogram", f"{ui['load_dcl']['median']:.0f} ms / {ui['upload_to_spectrogram']['median'] / 1000:.2f} s median", "Edge headless, n = 10"],
        ["Model B / L1 compute", f"{B['mmac']:.1f} / {L1['mmac']:.1f} MMAC", "measured from the TFLite files (Task 14)"],
        ["Calculated duty B / L1", f"{B['duty_total'] * 100:.0f} % / {L1['duty_total'] * 100:.0f} %", "**assumed** 150 MMAC/s and 0.15 s DSP"],
        ["Classification (quoted)", "53.86 \u00b1 0.34 % official, validation, 3 seeds", "Brief Rev 2; not re-measured"],
        ["Hardware quantities", "**none measured**", "board not built"]]
d.table(rows, [6.0, 6.0, 5.2], caption="Evidence shown in the video (full data: Tasks 21\u201322)", size=7.8)

d.h1("6  Final project files")
rows = [["Item", "Where"],
        ["Complete project files", "Task31_Final_Project_Files.zip \u2013 unzip to a folder; README_PACKAGE.txt and MANIFEST.sha256 (SHA-256 of every file) at the top"],
        ["Contents", "ML code, dashboard (backend + frontend src + dist), firmware core and hardware layer, device simulator, PCB generator and KiCad file, casing CAD (STEP/STL), deployment package, design files, scripts and all raw logs"],
        ["Not in the zip", "Word/PDF/video deliverables (submitted separately), node_modules, caches, datasets"],
        ["Check on a PC", "python excp_assignments/system/deploy/smoke_test.py \u2192 ALL CHECKS PASSED; cd respiratory-dashboard/backend && python -m unittest discover -s tests \u2192 20 tests OK"],
        ["Rebuild the video footage", "python excp_assignments/source/t2031_footage.py final; python t_videos.py t31"]]
d.table(rows, [4.0, 13.2], caption="Final files", size=7.8)
d.h1("7  Limits of the final version")
d.bullets(["Simulated device; no hardware measurement; random-weight model (the class shown in the video is not a diagnosis).", "No held-out test score; validation 53.86 \u00b1 0.34 % is quoted, not re-measured.", "ESP-IDF layer not compiled; Docker image not built; usability not tested with users.",
           "The narration is synthetic speech; no person appears in the video."])
finish(d, "Task31_Final_Demonstration_Document.docx")
