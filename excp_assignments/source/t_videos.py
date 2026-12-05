"""Builds the three videos of Tasks 20, 27 and 31.

    python t_videos.py t20   -> Task20_Prototype_Demonstration_2026-10-24.mp4
    python t_videos.py t31   -> Task31_Final_Demonstration.mp4
    python t_videos.py t27   -> Task27_Product_Advertisement.mp4
Needs the footage from t2031_footage.py (logs/t20, logs/t31). Terminal scenes show the real transcripts of those runs."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from vid_lib import *   # noqa
import vid_lib

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"
LOGS = EX + r"\logs"
R = json.load(open(LOGS + r"\t22_results.json"))
NAMES = "Hasya Abburi \u00b7 Tanisha Lohiya \u00b7 Somin Shah \u00b7 Preksha Bhandari"
DISC = ["The Rev A.1 board is not built. Microphone, sensors, LED and SD card are SIMULATED;",
        "the firmware logic (C), the server, the database and the dashboard are the real code.",
        "The model has random weights: any class shown is NOT a diagnosis."]


def lines_of(path, skip_blank=True, strip4=True, first=None, last=None):
    out = []
    for ln in open(path, encoding="utf-8").read().splitlines():
        if skip_blank and not ln.strip():
            continue
        out.append(ln[4:] if strip4 and ln.startswith("    ") else ln)
    if first:
        out = out[:first]
    return out


def keep(lines, pats):
    return [l for l in lines if any(p in l for p in pats)]


def inv_colour(ln):
    if "TRACEBACK" in ln:
        return (255, 140, 140)
    if "HTTP 200" in ln and "valid 6 s" not in ln:
        return (255, 214, 120)
    if "HTTP 400" in ln or ("HTTP 200" in ln and "valid 6 s" in ln):
        return (130, 230, 150)
    if ln.startswith("POST") or ln.startswith("$"):
        return (255, 214, 120)
    return None


def video_t20():
    L = LOGS + r"\t20"
    dev = lines_of(L + r"\t20_device_2_crackle.txt")
    dev = [l for l in dev if "[state]" not in l or "RESULT" in l][:26]
    imp = lines_of(L + r"\t20_import.txt")[:24]
    inv = lines_of(L + r"\t20_invalid_requests.txt", strip4=False)
    scenes = [
        card("This is the dated prototype demonstration of PulmoScan, recorded on 24 October 2026. It shows the current runnable build, what works, what fails, and what remains before the final demonstration.",
             ["PulmoScan", "Operational prototype demonstration (Task 20)", "Recorded 24 October 2026"], DISC, small=NAMES + " \u00b7 K. J. Somaiya College of Engineering"),
        images("The prototype is a chain from a chest sound to the clinician's screen. Green blocks are real code that runs on a PC. Amber blocks are simulated stand-ins for hardware that does not exist yet.",
               [A + r"\fig18_1_interface.png"], "Prototype scope: green = real code run on a PC, amber = simulated hardware stand-in, red = model with random weights", "Prototype scope"),
        images("Hardware status, honestly: the circuit board layout was generated and checked by script, and the casing passes twelve automatic fit checks in CAD. Nothing has been fabricated, soldered, assembled or printed. There is therefore no assembled circuitry or casing fit to show yet.",
               [A + r"\fig16_10_pcb_top.png", A + r"\fig19_3_exploded.png"], "Hardware: PCB layout (generated, script-checked, not opened in KiCad) and casing CAD (12 fit checks pass). NOT built, NOT assembled, NOT printed.", "Circuitry and casing: design only"),
        term("First workflow step: one measurement on the simulated device. The real firmware logic runs the quality gate, the signal processing and the session state machine. The class it reports is meaningless, because the model has random weights.",
             "python device_sim.py --scenario crackle --subject SUBJ-017", dev, tail=2.5),
        term("The microSD folder is imported into the server. Every session is validated and stored. Sending the same folder again is answered with a duplicate message.", "python import_sd.py --sd-dir E:\\ --url http://localhost:5000", imp, tail=2.5),
        webm("Now the dashboard in a browser, served by the same process. Analyse a recording, see the waveform and spectrogram, then open the imported sessions. A session with no sensor contact is marked invalid.", LOGS + r"\t20\t20_dashboard.webm"),
        term("But the prototype review found defects. Sending invalid files to the server: the prediction endpoint answers 200 to corrupt, empty and missing files, and the analysis endpoint answers 500 with a Python traceback in the response.",
             "python send_invalid_requests.py   # real responses of the prototype build", inv, colour=inv_colour, tail=4.0),
        card("Defect list. One: the prediction endpoint accepts bad input with status 200. Two: the analysis endpoint leaks a traceback and returns 500 for corrupt audio. Three: uploads are stored under the client's file name, so two users can collide. Four: there is no upload size limit.",
             ["Defects found in this review", "1  /api/predict: 200 for bad input (12 of 30 trials)", "2  /api/visualize: 500 + traceback on corrupt WAV (6 of 30)", "3  upload stored under the client's file name (collision)", "4  no upload size limit"],
             ["Also open: app.py builds a 126-frame model, the firmware uses 192 frames; no trained weights"], size0=44, size1=30),
        card("What works: the firmware core with forty-six passing checks, the import and storage chain, and the dashboard. What fails: the input validation just shown, and the real-time budget, because the adopted model needs three hundred forty-seven million multiply-accumulates per window. "
             "Remaining before thirty October: fix the defects, re-run the tests, record the final demonstration. Not possible without hardware: any measurement on the board.",
             ["Status", "WORKS: C core (46 checks), import/storage chain, dashboard", "FAILS: input validation (4 defects); model B too large (346.9 MMAC)", "REMAINING by 30 Oct: fix + re-test + final demo (Task 31)", "NOT POSSIBLE: measurements on a board that is not built"],
             None, small="Details: Task 20 document, defect and remaining-work list", size0=44, size1=30),
    ]
    build(scenes, EX + r"\Task20_Prototype_Demonstration_2026-10-24.mp4")


def video_t31():
    L = LOGS + r"\t31"
    smoke = [l.rstrip() for l in open(L + r"\t31_smoke.txt", encoding="utf-8").read().splitlines() if l.strip()]
    srvlog = [l.rstrip() for l in open(L + r"\t31_server.log", encoding="utf-8", errors="replace").read().splitlines() if l.strip() and "arn" not in l][:6]
    dev = [l for l in lines_of(L + r"\t31_device_2_crackle.txt") if "[state]" not in l][:24]
    devi = lines_of(L + r"\t31_device_4_silence.txt")
    devi = [l for l in devi if "[state]" not in l][:22]
    imp = lines_of(L + r"\t31_import.txt")[:24]
    inv = lines_of(L + r"\t31_invalid_requests.txt", strip4=False)
    sm6, api, ui, inv_r = R["sm6"], R["api"]["final"], R["ui"], R["invalid"]
    scenes = [
        card("This is the final demonstration of PulmoScan, recorded on 24 October 2026 after the prototype review. It shows the setup, a complete operation from input to output, the final casing design, and the measured performance evidence.",
             ["PulmoScan", "Final demonstration (Task 31)", "Final build \u2013 recorded 24 October 2026"], DISC, small=NAMES + " \u00b7 K. J. Somaiya College of Engineering"),
        card("What changed since the prototype review: the four backend defects were fixed and covered by new tests, the backend now has twenty passing unit tests, and the deployment smoke test has fifteen checks. The measurements were repeated on the corrected build.",
             ["Corrected since the prototype review", "Input validation: 30 of 30 invalid uploads answered as documented (was 12 of 30)", "No traceback in any response; unique upload names; 16 MB limit (JSON 413)", "Tests: 20 backend unit tests, 46 C checks, 15 deployment checks"],
             ["Still open: no hardware, no trained weights, no held-out test score"], size0=44, size1=28),
        term("Setup. The deployment package starts the server and the dashboard as one process. Its smoke test starts a throw-away server exactly as an operator would and runs fifteen checks: dashboard served, device session stored, duplicates rejected, bad files rejected, data survives a restart.",
             "python deploy\\smoke_test.py", smoke[:30], tail=3.0),
        term("The server running on its own. One address serves the dashboard and the programming interface.", "powershell -File start_server.ps1", srvlog if srvlog else ["PulmoScan server on http://localhost:5000"], tail=2.0),
        term("Operation, step one: a measurement on the simulated device. Press the capture button, record six seconds, quality gate, signal processing, three windows, result. The class shown is meaningless, because the model has random weights.",
             "python device_sim.py --scenario crackle --subject SUBJ-017", dev, tail=2.5),
        term("Same device, sensor not touching the skin. Every window fails the quality gate, the session is marked invalid, and nothing is classified.", "python device_sim.py --scenario silence --subject SUBJ-021", devi, tail=2.5),
        term("Step two: the card is imported. Each session is validated, hashed and stored.", "python import_sd.py --sd-dir E:\\ --url http://localhost:5000", imp, tail=2.5),
        webm("Step three: the dashboard. Analyse a recording, open the imported sessions, see the invalid one, attach a clinician label and filter the list.", L + r"\t31_dashboard.webm"),
        term("Bad input now gets a clean answer. Corrupt and empty files are rejected with status 400 and no internal details; a valid recording is accepted.", "python send_invalid_requests.py   # real responses of the final build", inv, colour=inv_colour, tail=4.0),
        images("The final casing design: front with the two buttons, light pipe, buzzer grille, finger cradle and microSD slot, and the exploded view with the board and the battery. This is a CAD model that passes twelve automatic fit checks. It has not been printed.",
               [A + r"\fig19_1_assembled_front.png", A + r"\fig19_3_exploded.png"], "Final casing (CAD): 12 fit checks pass. Designed for a 502540-class cell. NOT printed, NOT assembled.", "Final casing design"),
        images(f"Measured performance evidence, on a PC. The firmware features match the training pipeline within one integer step on all fifty test vectors; the largest element error is {sm6['worst_maxerr']:.3f} against a limit of 0.25. The analysis endpoint answers in about {api['POST /api/visualize']['median'] * 1000:.0f} milliseconds median.",
               [A + r"\fig22_1_parity.png", A + r"\fig22_3_api_latency.png"], "Measured on a PC (i7-10750H): feature parity of the C firmware core, and API latency (amber = prototype, blue = corrected build).", "Measured performance"),
        images("The model budget. The adopted model needs three hundred forty-seven million multiply-accumulates; at an assumed throughput it cannot keep up with the cadence. The half-width variant fits but is untrained. The throughput is an assumption until the board exists.",
               [A + r"\fig22_6_budget.png"], "Compute budget: model B 346.9 MMAC (calculated duty 160 % at an ASSUMED 150 MMAC/s); L1 88.5 MMAC (48 %), untrained.", "Model budget"),
        card("What is measured and what is not. Measured: feature parity, timing on a PC, application programming interface behaviour, validation score of fifty-three point eight six percent over three seeds. "
             "Not measured: anything on the hardware, the held-out test score, usability with users. This is a research prototype and not a medical device.",
             ["Evidence and limits", f"MEASURED: parity \u2264 1 int8 LSB; API p95 {api['POST /api/visualize']['p95'] * 1000:.0f} ms; 30/30 invalid inputs handled; validation score 53.86 \u00b1 0.34 %",
              "NOT MEASURED: board, battery, microphone noise, ESP32-S3 timing, test-set score, usability", "NOT A MEDICAL DEVICE \u2013 no diagnosis"], None, small="Files: Task 31 document and project package \u00b7 " + NAMES, size0=44, size1=28),
    ]
    build(scenes, EX + r"\Task31_Final_Demonstration.mp4")


def video_t27():
    L = LOGS + r"\t31"
    sm6, api = R["sm6"], R["api"]["final"]
    scenes = [
        card("Listening to someone's lungs takes a trained ear, a quiet room, and a record you can compare over time.",
             ["Lung sounds are hard to capture", "and harder to keep"], ["A trained listener. A quiet room. A record you can compare."], bg=(24, 38, 63), size0=60, size1=36),
        card("PulmoScan is a research prototype for students and researchers: a pocket-sized contact stethoscope design that records chest sounds, checks the signal quality, runs a small neural network, and stores every session.",
             ["PulmoScan", "Record. Check. Classify. Store."], ["For students, researchers and, later, trained health workers", "Research prototype \u2013 not a medical device"], size0=64, size1=40),
        images("The design: a chest bell with a microphone, a finger sensor, a coloured light and buzzer, and a microSD card. The casing is a CAD design that has not been printed yet.",
               [A + r"\fig19_1_assembled_front.png", A + r"\fig19_2_assembled_back.png"], "Design only: the board and casing are not built yet.", "The device design"),
        webm("And this is the working part today: a simulated measurement is imported, and appears in the dashboard with its quality check, its vitals and its recording.", L + r"\t31_dashboard.webm", start=2.0, length=24),
        card(f"What we measured, on a laptop. The firmware's signal processing matches the training code to within one integer step. The analysis takes about {api['POST /api/visualize']['median'] * 1000:.0f} milliseconds. A compact model is designed to fit the compute limit; it is not trained yet. "
             "The validation score is fifty-three point nine percent, inside the range of networks of this size.",
             ["What we measured", f"Signal processing = training code, \u2264 1 int8 step (50 tests)", f"Analysis: {api['POST /api/visualize']['median'] * 1000:.0f} ms median", "Compact model: 88.5 MMAC, limit 100 (untrained; full model 346.9)", "Validation score 53.9 % \u2013 from-scratch range 47\u201357 %"],
             ["Not claimed: diagnosis, hardware performance, clinical accuracy"], size0=48, size1=30),
        card("PulmoScan. Built by four students at K. J. Somaiya College of Engineering. A research prototype. Not a medical device.",
             ["PulmoScan", "From chest sound to clinician's screen"], ["Hasya Abburi \u00b7 Tanisha Lohiya \u00b7 Somin Shah \u00b7 Preksha Bhandari", "K. J. Somaiya College of Engineering \u00b7 2026"], size0=70, size1=40),
    ]
    build(scenes, EX + r"\Task27_Product_Advertisement.mp4", rate=1)


if __name__ == "__main__":
    {"t20": video_t20, "t31": video_t31, "t27": video_t27}[sys.argv[1]]()
