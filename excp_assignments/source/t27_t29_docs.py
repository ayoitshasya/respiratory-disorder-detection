"""Task 27 companion (script, claim check, contribution) and Task 29 companion (paper summary, DOI proof sheet), Word/PDF."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa

R = jload(LOGS + r"\t22_results.json")
api = R["api"]["final"]

# ============================================================================================ Task 27
d = Doc(27, "Product advertisement video")
d.cover(
    "Product advertisement video – script, claim check, contribution",
    ["Create a short, accurate product advertisement video showing the problem, intended user, main benefit and the actual working result. Do not claim unmeasured performance.",
     "Submit the final video file; each student states their contribution."],
    f"Task27_Product_Advertisement.mp4 (84 s, 1280 × 720, narrated) + this sheet (script, claim-by-claim evidence, contribution statement).",
    ["Somin Shah (LY EXCP) – hardware-side member. I wrote the storyboard and narration, produced the video from the real recordings of the final build (dashboard recording, casing CAD) and checked every claim against the measured evidence (Section 2). "
     "[" + AI_NOTE + "]",
     "**Contribution of the other members:** each member must state their own contribution in their submission (course rule). Suggested wording for the group video: “Video produced by Somin Shah; project work as described in the group report.” Edit if you contributed to the video."],
    files="Task27_Product_Advertisement.mp4 · source/t_videos.py (video script, scene text) · logs/t31/t31_dashboard.webm (footage)")
d.h1("1  Storyboard and narration")
rows = [["#", "Content", "Narration (spoken text)", "Shows"],
        ["1", "Problem", "Listening to someone’s lungs takes a trained ear, a quiet room, and a record you can compare over time.", "title card"],
        ["2", "Intended user and main benefit", "PulmoScan is a research prototype for students and researchers: a pocket-sized contact stethoscope design that records chest sounds, checks the signal quality, runs a small neural network, and stores every session.", "title card: Record. Check. Classify. Store."],
        ["3", "The device (design)", "The design: a chest bell with a microphone, a finger sensor, a coloured light and buzzer, and a microSD card. The casing is a CAD design that has not been printed yet.", "CAD renders, caption “Design only: the board and casing are not built yet.”"],
        ["4", "Actual working result", "And this is the working part today: a simulated measurement is imported, and appears in the dashboard with its quality check, its vitals and its recording.", "real recording of the dashboard (Edge)"],
        ["5", "Evidence", f"What we measured, on a laptop. The firmware’s signal processing matches the training code to within one integer step. The analysis takes about {api['POST /api/visualize']['median'] * 1000:.0f} milliseconds. A compact model is designed to fit the compute limit; it is not trained yet. The validation score is fifty-three point nine percent, inside the range of networks of this size.", "list of measured values + “Not claimed: diagnosis, hardware performance, clinical accuracy”"],
        ["6", "End", "PulmoScan. Built by four students at K. J. Somaiya College of Engineering. A research prototype. Not a medical device.", "end card with names"]]
d.table(rows, [0.7, 3.0, 8.8, 4.7], caption="Storyboard", size=7.8)
d.h1("2  Claim check: every statement in the video and its evidence")
rows = [["Claim in the video", "Evidence", "Status"],
        ["Records chest sounds, checks signal quality, classifies, stores sessions", "firmware core: quality gate, DSP, session FSM, meta.json – 46 checks on a PC; integration run", "software verified on a PC; **hardware not built** (the video says “design”, “simulated”)"],
        ["Pocket-sized contact stethoscope design", "casing CAD 72 × 50 mm board; 12 fit checks", "design only; caption on screen"],
        ["Working: simulated measurement imported and shown in the dashboard", "logs/t31/ transcripts + recording of the real server", "real code; simulated device, said in the narration of the final video and on the title card of Tasks 20/31"],
        ["Signal processing matches the training code to within one integer step", "Task 21 §4.1: 50 vectors, int8 ≤ 1 LSB, max error 0.027 z", "measured (PC)"],
        [f"Analysis takes about {api['POST /api/visualize']['median'] * 1000:.0f} ms", "Task 21 §4.6: median of 150 requests, localhost", "measured (PC, median)"],
        ["Compact model designed to fit the compute limit; not trained", "88.5 MMAC vs limit 100 (Task 14); untrained", "measured MAC count; no accuracy claim"],
        ["Validation score 53.9 %, inside the range of networks of this size", "Brief Rev 2 (3 seeds, validation); literature range 47.0–56.8 % (Task 23)", "quoted validation value; test score not available"],
        ["“Research prototype – not a medical device”", "stated on two cards", "–"],
        ["**Not claimed**", "diagnosis, clinical accuracy, battery life, hardware performance, real-time operation on the device", "none of these appears in the video"]]
d.table(rows, [5.0, 6.8, 5.4], caption="Claims and evidence", size=7.6)
d.p("The narration is synthetic speech (Windows SAPI voice); no person appears. Music and third-party footage are not used; all images are the project’s own renders and screen recordings.")
finish(d, "Task27_Advertisement_Script_and_Contribution.docx")

# ============================================================================================ Task 29
d = Doc(29, "IEEE paper with DOI proof")
d.cover(
    "IEEE paper with DOI proof",
    ["Submit a separate final IEEE-format research paper focused on the problem, method, strongest measured results, comparison with existing work and conclusion.",
     "A DOI is mandatory and may be assigned by any preprint server; SSRN is not required. Submit the paper PDF and a DOI link or screenshot proving the assigned DOI."],
    "Task29_IEEE_Paper_Final.pdf (4 pages, IEEE two-column) + this sheet with the **DOI proof to be attached by the authors after upload** (the DOI cannot be created without publishing the paper).",
    ["Somin Shah (LY EXCP) – hardware-side member. I prepared the paper from the measured results of Tasks 14–23 (firmware, budget, service layer, literature comparison), built it in IEEE format and prepared the submission. The ML results quoted in it are the ML members’ work. [" + AI_NOTE + "]",
     "**Not done:** the upload and therefore the DOI. I cannot publish on a preprint server on your behalf, and the paper names three other authors who must agree first. Until the DOI exists, the paper’s footer says “DOI will be assigned by the preprint server”; the build script inserts the DOI in one command (Section 3)."],
    files="Task29_IEEE_Paper_Final.docx/.pdf · Task24_Preprint_Submission_Pack.pdf (steps, metadata) · source/t24_paper.py")
d.h1("1  The paper")
d.p("**Title:** PulmoScan: Window-Corrected Respiratory Sound Classification and a Compute Budget for an ESP32-S3 Auscultation Device.  **Structure:** I Introduction · II Background and Metric · III System and Method · IV Results (classification, firmware parity, compute budget, comparison with the literature) · V Discussion · VI Conclusion and Future Work · 17 references.")
d.bullets(["**Problem:** lung-sound classifiers that score well need large pre-trained networks; the project asks how far a from-scratch model small enough for an ESP32-S3 can go.",
           "**Method:** from-scratch CNN, official ICBHI score, patient-level split, three-seed pre-registered rule; C firmware core; compute budget.",
           "**Strongest measured results:** 192-frame window raises the official validation score from 46.65 ± 7.07 % to 53.86 ± 0.34 %; firmware features equal the training pipeline within 1 int8 LSB (50 vectors); model B needs 346.9 MMAC, L1 88.5 MMAC.",
           "**Comparison:** inside the from-scratch band (47.0–56.8 %), 1.4–9.7 points below pre-trained systems; specificity low, sensitivity high; model ≈ 166× smaller than AST.",
           "**Conclusion:** a small, stable, competitive from-scratch classifier; the adopted model does not meet the device budget; hardware and test-set results are future work."])
d.p("Differences from the Task 24 manuscript: the final paper omits the test-protocol subsection and the service-layer table (they are in the report, Task 28), keeps the four figures, and adds the DOI when given. Both are produced by the same script, so numbers cannot differ.")
d.h1("2  DOI proof (to be attached by the authors)")
d.callout("After you publish (steps in Task24_Preprint_Submission_Pack.pdf)", [
    "DOI: ______________________________      Link: https://doi.org/______________________________",
    "Server: ____________________   Record page date: ____________________",
    "Attach below: screenshot of the record page showing the title, the DOI and the date  ☐      DOI link works when opened  ☐"], fill="FFF4B8", border="C9A100")
d.p("What counts as proof: a screenshot of the preprint server’s record page that shows the paper title, the DOI (e.g. 10.5281/zenodo.… or 10.36227/techrxiv.…) and the publication date, or the DOI link itself. A DOI that does not resolve to your paper is not valid proof.")
d.h1("3  Put the DOI into the paper")
code(d, "cd excp_assignments\\source\npython t24_paper.py final --doi 10.5281/zenodo.1234567     # use your real DOI\n# -> Task29_IEEE_Paper_Final.docx / .pdf with the DOI in the footer and on the last page", size=8, caption="One command")
d.p("Then submit Task29_IEEE_Paper_Final.pdf together with the DOI proof. If the server lets you add a new version (Zenodo does), upload this final PDF as version 2 of the same record; the DOI does not change.")
finish(d, "Task29_Paper_and_DOI_Proof.docx")
