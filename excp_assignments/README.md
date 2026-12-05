# ExCP assignments – PulmoScan (Tasks 9–31)

One Word document per task (each also exported to PDF), plus the editable and supporting files.

| Task | Word document | Other deliverables |
|---|---|---|
| 9  Half-pyramid measurement comparison | `Task09_Half_Pyramid_Measurement_Comparison.docx` (A3 table section) | `Task09_Half_Pyramid_Comparison_Table.xlsx` (editable table, coverage, summary), PDF |
| 10 Experimental test protocol | `Task10_Experimental_Test_Protocol.docx` | `Task10_Data_Recording_Template.xlsx` (23 measure sheets with formulas), `source/protocol_tools/` (5 analysis scripts), dry-run data in `logs/protocol_dryrun/` |
| 11 System architecture block diagram | `Task11_System_Architecture_Block_Diagram.docx` | `design_files/task11_system_architecture.drawio` (editable), `assets/fig11_*` |
| 12 Workflow and state diagrams | `Task12_Workflow_and_State_Diagrams.docx` | `design_files/task12_workflow_state_dfd_er.drawio`, `fig12_6_sequence.puml`, `fig12_4a_timing_i2s.wavedrom.json`, `assets/fig12_*` |
| 13 Implementation-ready design files | `Task13_Implementation_Ready_Design_Files.docx` | `design_files/`: `pinmap_esp32s3.csv`, `bom_revA1.csv`, `netlist_revA1.csv`, `schema_sessions.sql`, `api_spec.yaml`, `sd_meta_example.json`, `task13_circuit_wiring_screens.drawio` |
| 14 Simulation validation record | `Task14_Simulation_Validation_Record.docx` | `logs/ltspice_rerun/` (netlists, logs, raw), `logs/t14_*.json/txt`, `source/t14_*.py`, `assets/t14_*` |

`source/` holds every script that produced a figure, table or number (diagrams are generated once and exported to both PNG/PDF and `.drawio`).
`assets/` holds the exported figures. `logs/` holds raw evidence.

## Tasks 15–19 (second batch)

| Task | Word document (+ PDF) | Other deliverables |
|---|---|---|
| 15 Core source code | `Task15_Core_Source_Code.docx` | `system/firmware/` (C, ESP-IDF + PC test bench), backend `session_*.py`, `system/device_sim/` |
| 16 Physical layout / user interface | `Task16_Physical_Layout_and_UI.docx` | `system/pcb/out/pulmoscan_revA1.kicad_pcb` (+ placement.csv, netlist, checks, PNGs), React `SessionsView.jsx` + screenshots `assets/fig16_*` |
| 17 Assembly workmanship / data storage | `Task17_Assembly_and_Data_Storage.docx` | `Task17_Assembly_Evidence_Log.xlsx` (**photo log you must fill in**), `system/storage_check.py`, `logs/t17_storage_check.txt` |
| 18 End-to-end integration | `Task18_End_to_End_Integration.docx` | `Task18_Integration_Demo.mp4` (92 s), `assets/fig18_1_interface.*`, `design_files/task18_interface_diagram.drawio`, `logs/t18_integration_*` |
| 19 Enclosure CAD / deployment | `Task19_Enclosure_CAD_and_Deployment.docx` | `system/cad/out/*.step *.stl`, `assets/fig19_*`, `system/deploy/` (server, Docker, scripts, smoke test, release zip), `design_files/task19_deployment.drawio` |

`system/README.md` explains how to run everything. Generators of the documents are in `source/` (`t15_doc.py` … `t19_doc.py`, `t15_19_common.py`).

### Things to do before submitting Tasks 15–19
1. Edit the yellow contribution box on page 1 of each document (and add any AI-assistance disclosure your course requires).
2. **Task 17:** the hardware part needs *your own* photos (you soldering, finished joints, power-up). The workbook has empty rows for them; no photo was or can be generated for you.
3. **Task 18:** the video has no hardware segment (board not built); the shot list is in the document. Record it when the board exists, or state clearly that the demo is simulated (the video already says so on the first frame).
4. Task 15/16: firmware hardware layer, PCB and casing are unverified on real tools (ESP-IDF, KiCad, a printer). The documents say so; do not claim otherwise.

### Key findings made in this batch
- The Task 13 battery (2000 mAh, 55 × 40 × 6 mm "under the board") cannot fit with the microSD socket and the bell on a 72 × 50 mm board; the casing uses a 502540-class cell (~500 mAh) → ~8.6 h duty-cycled, ~3.3 h continuous capture (Task 19 §1.8).
- microSD socket orientation fixed (mouth faces the board edge, J2 rotated 180°).
- Firmware ↔ backend contract bug found only by the integrated run (−180 dBFS silence level rejected by the backend); fixed and tested.
- An untrained model plus the tuned class weights [0.8, 0.5, 2.0, 10.0] always yields "Both"; the dashboard shows an "untrained" banner.
- `app.py` still builds the 126-frame SE-block model; the firmware uses 192 frames (unchanged from the Task 13 note).

## Things to do before submitting (Tasks 9–14)
1. Edit the yellow **“My own contribution”** box on page 1 of each document so it states exactly what *you* did (drafted from the repository evidence).
2. Task 9: open the xlsx/docx and confirm the `n.r.` cells you care about against the full papers; entries 3–5 are quoted second-hand.
3. Task 10/13 values flagged as estimates (150 MMAC/s, 0.15 s DSP, BQ24074 constants, BLE rate) must be replaced by bench measurements.

## Key findings made while doing the tasks (details in Task 14)
- The adopted 192-frame CNN costs **346.9 MMAC / window** (the Rev A model assumed 60) → 2.3 s per window vs a 1.536 s cadence at the assumed throughput; a half-width variant (88.5 MMAC) passes. It is untrained.
- Rev A parts to correct: TPS7A2033 is the 3.3 V LDO (use TPS7A2030 for 3.0 V); 2N7002 buzzer FET → logic-level FET (drop 1.44 V → 16 mV in simulation).
- Bench 04's “corrected” `MIN V(d)` measurement does not measure the on-state drop; fixed with `FIND V(d) AT=…`.
- The saved validation confusion matrix reproduces macro 62.26 % but gives official ICBHI 41.96 %, not the brief’s 50.53 % – needs reconciling.


## Tasks 20–31 (third batch, built 24 October 2026)

| Task | Deliverable (Word + PDF unless stated) | Other files |
|---|---|---|
| 20 Operational prototype | `Task20_Operational_Prototype` | `Task20_Prototype_Demonstration_2026-10-24.mp4`, `Task20_Prototype_Project_Files.zip` (prototype app.py), `logs/t20/` |
| 21 Raw performance data | `Task21_Raw_Performance_Data` | `Task21_Raw_Performance_Data.xlsx` (every raw row, live formulas), `logs/t21/` (CSV/JSON/transcripts), `source/t21_measure_*.py` |
| 22 Results, graphs, calculations | `Task22_Results_Graphs_and_Calculations` | `Task22_Calculation_Workbook.xlsx`, `logs/t22_results.json`, `source/t22_calc.py`, `assets/fig22_*` |
| 23 Literature-based performance analysis | `Task23_Literature_Performance_Analysis` | `source/t23_doc.py`, `refs.py`, `assets/fig23_*` |
| 24 Preprint-ready manuscript + receipt | `Task24_IEEE_Manuscript` (IEEE two-column), `Task24_Preprint_Submission_Pack` | `Task24_Preprint_Metadata.txt`, `logs/t24_manuscript_check.txt` — **the receipt must come from the upload (see below)** |
| 25 Evidence-based conclusion | `Task25_Evidence_Based_Conclusion` | |
| 26 User operating manual | `Task26_User_Operating_Manual` | |
| 27 Product advertisement video | `Task27_Product_Advertisement.mp4` (84 s) | `Task27_Advertisement_Script_and_Contribution` |
| 28 Signed final technical report | `Task28_Final_Technical_Report` (editable DOCX + PDF) | signature cells blank on purpose |
| 29 IEEE paper with DOI proof | `Task29_IEEE_Paper_Final`, `Task29_Paper_and_DOI_Proof` | DOI to be added: `python source/t24_paper.py final --doi <DOI>` |
| 30 Viva defense slides | `Task30_Viva_Defense_Slides.pptx` + `.pdf` | speaker notes with likely questions |
| 31 Final end-to-end demonstration | `Task31_Final_Demonstration.mp4` (4 min), `Task31_Final_Demonstration_Document` | `Task31_Final_Project_Files.zip` (complete files + SHA-256 manifest), `logs/t31/` |

Code change in the group's backend: `respiratory-dashboard/backend/app.py` (upload validation, found by the Task 21 run) + `backend/tests/test_upload_validation.py`; `system/deploy/smoke_test.py` extended to 15 checks.

### Things only you can do before submitting
1. Edit every yellow contribution box (and add any AI-assistance disclosure). Rows for the other three members in Task 28 and in the Task 30 slide 16 are placeholders.
2. **Task 24 / 29:** upload the manuscript PDF to a preprint server that issues a DOI (Zenodo is the fastest; steps in `Task24_Preprint_Submission_Pack.pdf`), get all co-authors' consent first, attach the receipt / screenshot, then rebuild the final paper with the DOI. Nothing was uploaded by the assistant.
3. **Task 28:** sign (print + scan, or insert a signature image into the DOCX and re-export).
4. **Hardware:** the board is not built. Task 20/21/31 say so; no hardware measurement exists. The 13 bench measures (HM-1…13) are waiting in `Task10_Data_Recording_Template.xlsx`.
5. Confirm the Arm A / Arm B numbers (46.65 ± 7.07 %, 53.86 ± 0.34 %) with the ML members; they come from Brief Rev 2.
6. Complete the four references marked CHECK (pages/DOI) in the paper and Task 23/28.
7. The videos use synthetic speech; re-record the narration yourself if the course wants a human voice.


## Final project report (built 20 November 2026)

`PulmoScan_Final_Project_Report.docx` / `.pdf` – 247 pages in the Somaiya Vidyavihar University report format (front pages, Chapters 1–5, bibliography of 73 verified references, Appendices A–L). Assembled from Tasks 9–31, the Sem 7 brief and the ESP32 proof-of-concept report; Chapter 1, the project plan and the resources were written from the project record (no Task 1/2/7/8 documents exist).
Rebuild: `python source/t_final_report.py`, then `powershell -File source/fr_word_export.ps1 -Docx <docx> -Pdf <pdf> -Update` (fills contents and lists, exports the PDF).
Fill in before submitting (yellow in the document): roll numbers, guide name, awards table, DOI proof (after the preprint upload), each member's contribution row and the signature sheet.
