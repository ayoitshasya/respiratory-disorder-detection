"""Chapter 4 - Results and discussion (Tasks 20-23, 31 + proof of concept); Chapter 5 - Conclusion and future scope (Task 25)."""
import fr_src as S
import fr_figs as F
from fr_lib import *

AS = 'D:/respiratory-disorder-detection-main/excp_assignments/assets/final/'
T23_CMAP = {1: 'ma19', 2: 'yang20', 3: 'ma20', 4: 'pham21', 5: 'li21', 6: 'bae23', 7: 'kim24bts', 8: 'kim24sg', 9: 'pham22',
            10: 'nguyen22', 11: 'moummad23', 12: 'gong21', 13: 'gairola21', 14: 'abadade24', 15: 'acharya20'}
POC_SUBS = [
    (r'\s*\((?:see |in )?[Ss]ections? [\d.]+(?:(?:,| and) [\d.]+)*\)', ''),
    (r'\(Figure (\d+)\)', ''),
    (r'\(Tables? [\d]+\)', ''),
    (r'\s*\(\d{1,2}\.\d(?:,\s?\d{1,2}\.\d)*\)', ''),
]


def build4(r):
    r.chapter('Results and Discussion')
    r.para('All results are reported with the evidence level under which they were obtained. Classification figures are validation results from the machine-learning members\u2019 experiments; firmware, backend and dashboard figures were '
           'measured on one PC on 24 October 2026; hardware design values are simulation or calculation; the proof-of-concept results were obtained on the bench in October and November 2026. Nothing was measured on the Rev A.1 board because it was not built.')

    # ---------------------------------------------------------------- 4.1
    r.h(2, 'Test conditions and coverage of the protocol', key='sec_cov')
    b = S.sec('T21', 'What this document is, and what it is not', 'Measurements and raw observations')
    r.render(b, base=3, tag='T21', rename={'What this document is, and what it is not': 'Scope of the measurements'})

    # ---------------------------------------------------------------- 4.2 classification
    r.h(2, 'Classification results', key='sec_cls')
    r.para('The central classification result is the effect of the analysis window ({ref:own|arms_fig}, {ref:own|arms_tab}). Extending the window from 63 to 192 frames (Arm B) raised the official validation score from 46.65 \u00b1 7.07 % to 53.86 \u00b1 0.34 %, '
           'a gain of 7.21 points, and the macro score from 59.24 \u00b1 1.42 % to 63.26 \u00b1 1.36 %. The two arms that varied pooling (C) and window length further (D) failed the pre-registered decision rule.')
    r.figure(F.arms_fig(), 'Scores of the four experimental arms (mean \u00b1 SD of three seeds). The three red points are the individual seeds of Arm A.', old='arms_fig', width=5.9)
    r.table([
        ['Arm', 'Macro (mean \u00b1 SD)', 'Official (mean \u00b1 SD)', 'Min macro', 'Normal\u2192Crackle errors'],
        ['A \u2013 63 frames, GAP', '59.24 % \u00b1 1.42', '46.65 % \u00b1 7.07', '58.09 %', '150'],
        ['B \u2013 192 frames, GAP', '63.26 % \u00b1 1.36', '53.86 % \u00b1 0.34', '61.44 %', '114'],
        ['C \u2013 192 frames, GAP + GMP', '62.27 % \u00b1 3.04', '49.67 % \u00b1 3.27', '59.09 %', '232'],
        ['D \u2013 256 frames, GAP', '61.72 % \u00b1 2.26', '46.54 % \u00b1 3.37', '58.73 %', '228'],
    ], caption='Results of the window experiment (validation split, three seeds per arm)', old='arms_tab', widths=[1.9, 1.3, 1.3, 0.9, 1.1])
    r.table([
        ['Decision (rule fixed in advance)', '\u0394 macro', 'Pooled SD', '\u0394 official', 'Verdict'],
        ['B vs A', '+4.02 pt', '1.39', '+7.21 pt', 'PASS \u2013 complete separation on macro'],
        ['C vs B', '\u22120.99 pt', '2.35', '\u22124.19 pt', 'FAIL'],
        ['D vs B', '\u22121.54 pt', '1.86', '\u22127.32 pt', 'FAIL'],
    ], caption='Pre-registered decisions on the experimental arms', old='dec_tab', widths=[2.0, 0.9, 0.9, 1.0, 1.7])
    r.h(3, 'The variance result')
    r.para('Arm A\u2019s official-metric standard deviation is 7.07 points, with individual runs at 54.12 %, 48.67 % and 37.16 %: one run in three produced a model below the 50 % floor from a change of seed alone. Arm B\u2019s spread is 0.34 points, '
           'a twentyfold reduction. The window extension therefore does more than raise the mean: it removes a failure mode, which is the behaviour expected when a meaningful fraction of the labels refers to evidence outside the input window. It also puts '
           'the historical figures in context: the Semester 6 result of 62.26 % (macro) and the Semester 7 retrain at 61.14 % both exceed the three-seed Arm A mean of 59.24 %, i.e. they sit at the favourable tail of the seed distribution.')
    r.h(3, 'Per-class behaviour')
    r.figure(AS + 'fig_brief_perclass.png', 'Per-class recall by arm (mean of three seeds). Arms C and D trade Normal recall away for Crackle recall.', old='perclass', width=5.9)
    r.para('Arm B improves Normal recall from 53.8 % to 64.0 % and Wheeze recall from 25.0 % to 36.7 % without collapsing any class. Arms C and D fail in the same direction: both over-predict Crackle at the expense of Normal and roughly double the Normal-to-Crackle confusion. '
           'For Arm C the mechanism is global max pooling, which propagates the single strongest activation anywhere in the spectrogram so that any transient reads as crackle evidence; the hypothesis that average pooling dilutes transients is therefore rejected. For Arm D the mechanism is padding: '
           'at 256 frames 88.8 % of cycles are fully covered and the rest of the window is zero-padding that the global average dilutes. With a sharply diminishing recovery curve beyond 192 frames (92.9 % \u2192 98.6 %), 192 frames is an optimum, not an arbitrary stopping point.')
    r.h(3, 'Parameter count and the size reconciliation')
    r.para('The Semester 6 report claimed 280,000 parameters and about 150 kB in int8; direct measurement gives **522,763 parameters and 510.5 kB** (534.5 kB in the later TFLite export that includes the quantisation parameters) \u2013 98.2 % of the 520 kB SRAM of a plain ESP32. The 280,000 figure was simply wrong. '
           'Because of global average pooling the count does not depend on the number of frames, so the window extension is free with respect to memory; the global-max-pooling variant (Arm C) has 588,299 parameters and exceeds the budget outright.')

    # ---------------------------------------------------------------- 4.3 measured
    r.h(2, 'Measured results, calculations and graphs', key='sec_meas')
    r.para('The following results come from the raw data of the test execution (Appendix F) through a single calculation script; every formula is implemented once and, for the quantities that matter most, also as a live formula in the Excel workbook. '
           'Conditions are those of the test conditions above: one PC, mains power, synthetic audio, one client.')
    b = S.sec('T22', 'Overview of the results', 'Underlying data and reproduction')
    r.render(b, base=3, tag='T22')

    # ---------------------------------------------------------------- 4.4 prototype and final demo
    r.h(2, 'Operational prototype and final demonstration', key='sec_proto_demo')
    r.para('Two demonstrations were recorded: the operational prototype on 24 October 2026 and the final demonstration after the defects found by the tests had been corrected. Both show the software chain running on a PC against a simulated device; neither contains a hardware segment, and this is stated in the videos.')
    r.h(3, 'Operational prototype')
    b = S.sec('T20', 'Prototype summary', 'Current project files')
    r.render(b, base=4, tag='T20')
    r.h(3, 'Final demonstration after corrections')
    b = S.sec('T31', 'What the video shows (shot list)', 'Final project files') + S.sec('T31', 'Limits of the final version')
    r.render(b, base=4, tag='T31')

    # ---------------------------------------------------------------- 4.5 proof of concept results
    r.h(2, 'Proof-of-concept results on real hardware', key='sec_pocres')
    r.para('The proof of concept (Section {ref:own|sec_poc}) was run on the bench by the hardware members. Statements below are labelled by evidence level: *hardware* (seen working on the board and in saved capture files), *PC or simulation*, or *not verified*.')
    b = S.sec('POC', 'Verification and test evidence', 'Future work')
    r.render(b, base=3, tag='POC', subs=POC_SUBS)

    # ---------------------------------------------------------------- 4.6 comparison with literature
    r.h(2, 'Comparison with published work', key='sec_lit_cmp')
    r.para('The comparison uses the 18 papers of the literature survey that report sensitivity, specificity and Score on the official split (Chapter 2). The project\u2019s values are 53.86 \u00b1 0.34 % (Arm B), 46.65 \u00b1 7.07 % (Arm A) and 41.96 % '
           '(official score computed from the saved validation matrix of the Semester 6 model). Sensitivity and specificity of Arms A and B are not recorded in the brief; they are derived from the quoted Normal recall and the Score and are marked (d).')
    b = S.sec('T23', 'Scope and the basis of the comparison', 'References')
    r.render(b, base=3, tag='T23', cmap=T23_CMAP)

    # ---------------------------------------------------------------- 4.7 discussion
    r.h(2, 'Discussion', key='sec_disc')
    r.h(3, 'Meaning of the results')
    r.paras(
        'The window correction is the one change in the project that passed a pre-registered decision rule. It also removed a failure mode (one of three 63-frame seeds below the floor) and cost no parameters. That a defect of this size \u2013 38 % of each cycle seen \u2013 '
        'survived a semester is itself a result: it was found only because the cached features were audited directly rather than trusted from documentation.',
        'Against the literature the model behaves like a from-scratch system of its size; the gap to pre-trained systems (1.4\u20139.7 points) is the price of the memory budget, since every system above 57 % uses ImageNet, AudioSet or LAION pre-training that the project deliberately excludes. '
        'Its operating point \u2013 high sensitivity, low specificity \u2013 is a consequence of class weighting and focal loss and should be set deliberately for the intended use: a screening device may prefer to flag more cycles than to miss one.',
        'The central engineering finding is negative: the adopted model costs 346.9 MMAC per window and does not fit real time on the ESP32-S3 at the assumed throughput; compression is a requirement and the compact candidates are untrained. '
        'This finding was possible only because the budget was measured from the converted model instead of assumed.',
        'The test protocol paid for itself. Executing only its software part found three real defects in a backend that had passed its original tests, and the proof of concept found, in a few days on the bench, problems that no amount of simulation had revealed: a corrupt flash, a floating microphone data line, '
        'a heart-rate algorithm biased by the dicrotic notch, and a frame lost between the USB driver and the program. Each was diagnosed from evidence before it was fixed.')
    r.h(3, 'Limitations and sources of error')
    r.bullets([
        '**No Rev A.1 hardware measurement exists.** Nothing was fabricated, soldered, powered or printed. The simulated values are not performance.',
        '**All classification numbers are validation numbers.** The held-out test score is missing; the brief expects it to be lower (48\u201354 %). There are three seeds; the Both class has 29 validation cycles, so one cycle is 3.4 points of recall.',
        '**Unresolved score discrepancy.** The saved Semester 6 matrix gives 41.96 %, the brief gives 50.53 % for the same model, and the README states a Normal recall of 97 % that the matrix (52.2 %) does not support.',
        '**Synthetic inputs.** Firmware, backend and dashboard were tested with synthetic audio, a random-weight model and a simulated device; the ESP-IDF hardware layer was never compiled and the Docker image was never built.',
        '**Model mismatch.** The backend (app.py) still builds the 126-frame model with squeeze-and-excitation blocks while the firmware design uses 192 frames without them; only about the first 2 s of a captured clip reach the CNN.',
        '**Literature values are second-hand** (abstracts and published comparison tables) and the comparison mixes validation and test results; it is indicative, not conclusive.',
        '**Proof of concept:** SpO\u2082 is uncalibrated, heart rate was checked against a smartwatch only as a spot check, the CNN has not been evaluated on audio from this microphone, and the work was done on one Windows machine.',
    ])
    r.h(3, 'Ethics and safety')
    r.para('No patient or volunteer data were collected; ICBHI is a public database. The device and software are not medical devices, make no diagnostic claim and must not be used for diagnosis. A LiPo cell requires a protection circuit and the user manual (Appendix H) lists the safety rules. '
           'The backend runs in Flask debug mode listening on all interfaces, as in the original application, which is acceptable only on a bench network.')


def build5(r):
    r.chapter('Conclusion and Future Scope')
    r.para('This chapter answers each objective of the project with the evidence of Chapter 4, states what was finally achieved and what was not, and separates proposed future work, none of which exists yet, from the functions already completed.')
    b = S.sec('T25', 'Objectives, the answer in one line each', 'Final achievement')
    r.render(b, base=2, tag='T25')
    r.h(3, 'O9  Proof of concept on real hardware \u2013 Achieved (bench)')
    r.para('With one development board and two sensor breakouts the project now has a working live path from real sensors to the PulmoScan CNN: PPG and microphone level stream to the dashboard over a single USB cable, a 16 kHz microphone clip can be recorded and '
           'analysed on the laptop, and clips can be saved and labelled in the Sessions store. Seven bring-up problems were diagnosed from evidence and fixed. The proof of concept demonstrates the architecture; it does not demonstrate clinical accuracy.')
    r.h(2, 'Final achievement', key='sec_ach')
    r.para('PulmoScan today is a verified software system with a bench-proven sensor path and an unbuilt product board. The firmware core in C reproduces the training signal chain to within one int8 step; the backend and dashboard store, show and label sessions and reject bad input; '
           'a model with a best validated score of 53.86 % is competitive for a from-scratch network of this size but not for pre-trained ones; real sensors feed the real software on the bench; and the hardware design passes its simulations and checks. '
           'The central negative result is that the adopted model is too large for the device (346.9 MMAC), which turns compression from an option into a requirement.')
    r.table([
        ['Quantity', 'Result', 'Evidence level'],
        ['Official ICBHI score, Arm B (192 frames, 3 seeds)', '53.86 ± 0.34 % (Arm A, 63 frames: 46.65 ± 7.07 %)', 'Validation; test not evaluated'],
        ['Position in the literature', 'Inside the from-scratch band (47.0–56.8 %); 1.4–9.7 points below pre-trained systems', 'Comparison with 18 official-split papers'],
        ['Firmware feature parity with the training pipeline', 'Largest element error 0.027 z; int8 within 1 LSB on 50 of 50 vectors', 'PC (C core vs scipy / librosa)'],
        ['Model budget (adopted model B)', '346.9 MMAC; 534.5 kB int8; ≈ 960 kB arena; calculated duty 160 %', 'Measured size / MMAC; duty from an assumed throughput'],
        ['Compact candidate L1', '88.5 MMAC; 144 kB; calculated duty 48 %; untrained', 'Measured size / MMAC; accuracy unknown'],
        ['Backend robustness', '30 of 30 invalid inputs as documented (prototype 12 of 30)', 'PC, after three defects were fixed'],
        ['Latency (localhost, one client)', '/api/visualize median 428 ms; session ingest median 67 ms; dashboard load 125 ms', 'PC'],
        ['Storage', '27 of 27 checks; 1,000 sessions at 66 ms per session', 'PC'],
        ['Hardware design (simulation)', '3V3 rail minimum 3.293 V; mic-rail noise 0.33 mVpp; I²C rise time 598 ns', 'LTspice and analytical model'],
        ['ESP32 proof of concept', 'Live PPG and microphone level; 16 kHz clips analysed on the laptop; 7 bring-up problems resolved', 'Hardware (bench)'],
    ], caption='Headline results at a glance', old='headline', widths=[2.1, 2.9, 1.5])
    r.h(2, 'Answers to the research questions', key='sec_rq')
    r.table([
        ['Research question', 'Answer', 'Evidence'],
        ['RQ1  How well can a from-scratch CNN classify respiratory cycles under a patient-independent protocol and the official metric?',
         'Validation score 53.86 \u00b1 0.34 % (official), inside the 47.0\u201356.8 % band of from-scratch systems and 1.4\u20139.7 points below pre-trained ones. The main limits were the input window (fixed), the small training set and the absence of pre-training. No test-set score yet.',
         'Window experiment, three seeds; comparison with 18 papers'],
        ['RQ2  Is the model small and fast enough for a microcontroller in real time?',
         'Not the adopted model: 346.9 MMAC, 534.5 kB, \u2248 960 kB arena, calculated duty 160 %. The half-width candidate (88.5 MMAC, 48 % duty) should fit but is untrained, and no ESP32-S3 timing exists.',
         'Model budget measured from the converted models; duty calculated from an assumed throughput'],
        ['RQ3  Does the firmware signal chain reproduce the training pipeline?',
         'Yes within one int8 step on all 50 test vectors (largest element error 0.027 z, limit 0.25), for the C core on a PC.',
         'Parity test against scipy and librosa'],
        ['RQ4  Can sessions be stored, transferred, shown and labelled reliably, including under bad input?',
         'Yes in software: 27 of 27 storage checks, 1,000 sessions at 66 ms each, 30 of 30 invalid inputs answered as documented after three defects were fixed.',
         'Storage check, integration run, API trials'],
        ['RQ5  Do real sensors work with the real software, and what must be done before the output can be trusted?',
         'Yes on the bench for PPG, microphone level, clip capture and the CNN path. Before the output can be trusted: use the whole clip, calibrate SpO\u2082, validate heart rate numerically and evaluate the CNN on audio from this microphone.',
         'Proof of concept; seven bring-up problems resolved'],
    ], caption='Answers to the research questions of Chapter 1', old='rq_tab', widths=[2.0, 3.0, 1.5])
    r.h(2, 'Contributions of the work')
    r.numbered([
        'A **corrected evaluation**: identification of the non-standard metric and of the window defect, with both scores reported and only the official one compared with literature.',
        'A **pre-registered, multi-seed experimental protocol** and the demonstration that it changes conclusions (the window extension passes; pooling and longer-window variants fail).',
        'A **literature comparison of 40 papers** with the measurement decisions derived from it, including the finding that no study reports on-device latency or energy.',
        'A **measured compute budget** of the CNN and of its compact variants, which converts compression into a requirement.',
        'A **portable firmware core** verified against the training pipeline, with a hardware-abstraction table that lets the same code run on a PC and on the ESP32-S3.',
        'A **tested backend, session store and dashboard** with a written test protocol that found and fixed three defects.',
        'A **hardware design** (power, microphone, PCB layout, casing) validated by simulation, with three corrections traced to the simulations.',
        'A **working proof of concept** of real sensors streaming to the real software, with an honest bring-up log.',
    ])
    b = S.sec('T25', 'Limitations (what the evidence cannot support)', 'Proposed future work (NOT done)')
    r.render(b, base=2, tag='T25')
    r.h(2, 'Future scope', key='sec_future')
    r.para('The first table below comes from the evaluation phase; the second lists the follow-up items arising from the proof of concept.')
    b = S.body('T25', 'Proposed future work (NOT done)', 'Already completed, for contrast')
    r.render(b, base=3, tag='T25')
    r.table([
        ['#', 'Proposed improvement from the proof of concept', 'Target / acceptance'],
        ['P11', 'Use the whole recording: slide the 126-frame window over a 6\u201310 s capture and average or vote, or export a 192-frame model that matches the firmware window', 'Clip-level prediction equals the mean of window predictions; all of the clip contributes'],
        ['P12', 'Record labelled data with this hardware (Save as session with a clinician label) and measure how the CNN behaves on it', 'Score on device-recorded cycles with Se, Sp and per-class recall; domain-shift gap in points'],
        ['P13', 'Validate heart rate numerically and calibrate SpO\u2082 against a reference oximeter', 'HR within 5 BPM; SpO\u2082 ARMS \u2264 3 points (HM-11)'],
        ['P14', 'Harden the microphone path: auto-select the I\u00b2S slot, add a spectral-spread health check, engineer the acoustic coupling', 'No faulty clip passes the health check; coupler response within 6 dB over 100\u20131000 Hz (HM-6)'],
        ['P15', 'Add sequence numbers and a cheap retransmit for audio frames', 'No full re-recording after a single lost frame'],
        ['P16', 'Move towards the product: port the sketch to the ESP32-S3 pins, add microSD and, once the model is shrunk, on-device inference', 'HM-12 targets met on the S3'],
        ['P17', 'Put firmware and dashboard under version control; add the heart-rate and protocol tests to an automated check', 'CI run of all PC-side tests'],
    ], caption='Additional proposed work arising from the proof of concept', old='future2', widths=[0.5, 3.6, 2.4])
    b = S.sec('T25', 'Already completed, for contrast')
    r.render(b, base=2, tag='T25')
    r.h(2, 'Roadmap from prototype to product')
    r.para('The proposed items depend on each other. They can be grouped into four stages, each of which produces a result that is useful on its own and unlocks the next.')
    r.table([
        ['Stage', 'Items', 'What it delivers', 'Needs'],
        ['1  Close the machine-learning evidence', 'P1, P3, P2, P4, P11', 'First held-out test score; one documented number per model; a compact trained model that matches the firmware; backend using the whole clip', 'Checkpoints and features of the ML members; a GPU'],
        ['2  Build and measure the hardware', 'P5, P6, P7, P14, P16', 'Rev A.1 board; measured rail, noise, current, latency and acoustic response; firmware compiled and timed on the ESP32-S3', 'Components, soldering, instruments, printer'],
        ['3  Collect device data', 'P9, P12, P13', 'Labelled recordings from the product microphone; device-specific tuning; validated heart rate and SpO₂', 'Ethics approval, clinician labels, reference oximeter'],
        ['4  Usability and clinical validation', 'P8, P10, P15, P17', 'Usability score; agreement with clinicians; robust transport and automated checks', 'Volunteers, clinical partner'],
    ], caption='Roadmap in four stages', old='roadmap', widths=[1.5, 1.0, 2.6, 1.4])
    r.h(2, 'Lessons learned')
    r.numbered([
        '**Audit the data path before tuning the model.** A one-line crop hid 62 % of every cycle for a semester; reading the code and measuring the cached features found it in an afternoon.',
        '**Report one metric, defined once, and compare only like with like.** Two scoring functions that agree at the floor differed by up to 16 points on real predictions.',
        '**Measure the budget; do not assume it.** The compute assumed in the first hardware analysis (60 MMAC) was off by a factor of six; the corrected figure changed the architecture.',
        '**Write the test before the result and let it fail.** The decision rule fixed in advance accepted one change and rejected two, and the software part of the protocol found three defects that the original tests had missed.',
        '**Make health flags test what can actually fail.** A microphone ‘line not constant’ flag stayed green while the line was floating; a spread-of-values check would have caught it.',
        '**Reproduce before fixing.** The synthetic heart-rate test and the simulated lost frame gave a pass/fail measure that did not depend on the board being on the desk.',
        '**Control the physical layer.** Cable, USB port, BOOT button and file versions caused more delay on the bench than any algorithm; put sketches under version control.',
    ])
    r.h(2, 'Recommendations for a successor team')
    r.bullets([
        'Start by running the single pre-registered test evaluation and recording Se, Sp and per-class recall; everything else is easier to judge once that number exists.',
        'Train the half-width candidate (L1) for three seeds with the 192-frame window before investing in the board; if it fails the 2-point criterion, change the model, not the hardware.',
        'Resolve the saved-matrix discrepancy (41.96 % against 50.53 %) from a recovered checkpoint, and fix the README before anyone else quotes it.',
        'Align the backend with the firmware model (192 frames, no squeeze-and-excitation blocks) so that a model trained for the device is the model the dashboard shows.',
        'Keep the proof-of-concept firmware and dashboard under version control from the first day; one overwritten sketch cost time on the bench.',
        'Collect labelled recordings with the final microphone and coupler as early as ethics approval allows; device shift is the largest unmeasured risk to the classification result.',
    ])
    r.h(2, 'Concluding remarks')
    r.para('PulmoScan set out to bring lung-sound classification from a trained network towards a battery-powered auscultation device. The project did not reach a finished device, and the report says so. What it did reach is, we believe, more useful than a headline accuracy: '
           'a method for knowing which numbers can be trusted. The metric was corrected, a defect that hid 62 % of every cycle was found and fixed with a decision rule written in advance, the compute budget of the model was measured instead of assumed, the software was tested with a written protocol that found real defects, and the first real sensors were '
           'connected to the real software. The next steps \u2013 a single pre-registered test evaluation, a compressed model trained for three seeds, and the first measured hardware \u2013 are specified, with targets, in the preceding sections.')
