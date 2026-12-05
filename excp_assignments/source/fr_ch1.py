"""Chapter 1 - Introduction (classroom Tasks 1 and 7; written from the project record)."""
from fr_lib import *

A = 'D:/respiratory-disorder-detection-main/excp_assignments/assets/'


def build(r):
    r.chapter('Introduction')

    r.h(2, 'Background')
    r.paras(
        'Chronic respiratory diseases such as chronic obstructive pulmonary disease (COPD), asthma, bronchiectasis and interstitial lung disease '
        'are among the leading causes of illness and death worldwide {c:gbd23}. Acute infections of the lungs and airways \u2013 pneumonia, '
        'bronchiolitis, upper respiratory tract infection \u2013 add to this burden, particularly in children and the elderly. In most health '
        'systems the first examination of a patient with a respiratory complaint is still the oldest one: the clinician places a stethoscope on '
        'the chest and listens to the breath sounds {c:sarkar15, bohadana14}.',
        'A healthy breath sound is soft and continuous. Disease changes it in characteristic ways. **Crackles** are short, discontinuous, explosive '
        'sounds, typically lasting a few to a few tens of milliseconds, associated with fluid, infection or the sudden opening of small airways. '
        '**Wheezes** are continuous, musical sounds produced by narrowed airways, as in asthma or COPD. A cycle can contain both. Distinguishing '
        'these sounds, and distinguishing them from normal breathing, is the core skill of lung auscultation {c:pasterkamp97, sarkar15}.',
        'Auscultation is cheap and non-invasive, but it has well-known weaknesses. The finding depends on the listener\u2019s training and hearing and on '
        'the ambient noise; two examiners may describe the same sound differently; and unless the sound is recorded, nothing remains for a second opinion, '
        'for follow-up comparison or for teaching {c:bohadana14, pasterkamp97}. These weaknesses motivated decades of work on '
        'computerised lung-sound analysis {c:gurung11, palaniappan13, rao19, pramono17}, which has accelerated since deep neural networks and a '
        'public benchmark database became available {c:rocha19}.')

    r.h(2, 'Lung sounds and what they indicate')
    r.para('The four sound classes of the ICBHI challenge, on which PulmoScan is built, are summarised in {ref:own|sound_tab}. The descriptions are qualitative; the associations are those commonly stated in clinical reviews '
           '{c:sarkar15, bohadana14} and are not diagnostic by themselves: the same sound may occur in different diseases, and the same disease may produce different sounds at different stages and chest locations.')
    r.table([
        ['Class', 'Acoustic character', 'Typical clinical associations (commonly stated)', 'Analysis implication'],
        ['Normal', 'Soft, continuous, broadband breath sound; energy mostly below about 1 kHz', 'Healthy lungs; also the majority class in every data set', 'The reference against which abnormal sounds are detected; specificity is measured here'],
        ['Crackle', 'Short, discontinuous, explosive transients superimposed on the breath sound', 'Pneumonia, pulmonary fibrosis, bronchiectasis, heart failure, small-airway disease', 'Needs fine time resolution (hop 256 = 16 ms); may occur anywhere in the cycle'],
        ['Wheeze', 'Continuous, musical, narrow-band tonal sound lasting a large part of the cycle', 'Asthma, COPD, airway obstruction', 'Needs enough window length to see the tone; spectral rather than temporal feature'],
        ['Both', 'Crackles and wheezes in the same cycle', 'Mixed disease, e.g. COPD with infection', 'Rarest class (7.0 % of training cycles); one validation cycle moves its recall by 3.4 points'],
    ], caption='The four sound classes of the ICBHI 2017 challenge', old='sound_tab', widths=[0.8, 2.0, 2.0, 1.7])
    r.para('Seven patient-level diagnosis labels (Healthy, COPD, URTI, Bronchiectasis, Pneumonia, Bronchiolitis, Other) accompany the recordings. They are not predicted from sound alone in a clinical sense; in PulmoScan they serve as an auxiliary target that regularises the shared network, and as the '
           'second output of the dashboard. COPD dominates the database (793 of 920 recordings), so any single-number accuracy for the diagnosis task mostly reflects class prevalence.')

    r.h(2, 'Motivation')
    r.paras(
        'Three observations motivated this project. First, the most accurate published classifiers rely on very large pre-trained networks '
        '(tens to hundreds of millions of parameters) that run on servers or GPUs {c:gong21, bae23, kim24bts}; they cannot run on a small '
        'battery-powered device that a health worker could carry to a village clinic. Second, among 40 papers reviewed for this project, none '
        'reports latency, energy or battery life of its model on a device, and only two even name an embedded or wearable target {c:acharya20, abadade24}. '
        'The engineering question \u2013 *can the model run on a microcontroller in real time?* \u2013 is therefore unanswered in the literature. '
        'Third, results on the public benchmark are easy to misreport: accuracies above 95 % are common in public repositories but come from '
        'disease-level tasks, augmentation before splitting, or splits that are not patient-independent. A project that wants to be trusted must '
        'adopt the official metric, a patient-level split and a statistically honest protocol.')
    r.para('The team therefore set out to build a complete, honest chain \u2013 from sensor to model to stored, labelled session \u2013 and to measure '
           'every claim that matters, including those that turn out to be negative.')

    r.h(2, 'Problem statement')
    r.para('Design, implement and evaluate a low-cost respiratory-screening system that (a) records chest sounds together with context signals '
           '(SpO\u2082, heart rate, motion), (b) classifies each respiratory cycle into Normal, Crackle, Wheeze or Both with a patient-independent '
           'evaluation, (c) predicts a patient diagnosis class from the same audio as an auxiliary output, and (d) can in principle run the classifier '
           'on a microcontroller within a real-time and memory budget, while storing every session so that clinicians can review and label it.')

    r.h(2, 'Aim and objectives')
    r.para('The overall aim is to move automatic lung-sound classification from a trained network towards a verified, battery-powered auscultation '
           'device and to say precisely how far each part of the way has been verified. The aim was broken into eight objectives; a ninth objective '
           'was added when sensor hardware became available for a proof of concept.')
    r.table([
        ['#', 'Objective'],
        ['O1', 'Classify lung-sound events (Normal / Crackle / Wheeze / Both) on ICBHI 2017 with patient-independent evaluation.'],
        ['O2', 'Predict a patient diagnosis class (seven classes) from the same audio through an auxiliary head.'],
        ['O3', 'Capture audio and context signals (SpO\u2082, heart rate, motion) with a quality gate on a portable device.'],
        ['O4', 'Run the classifier on the ESP32-S3 in real time (< 2 s per window, within the memory of the module).'],
        ['O5', 'Store sessions reliably and transfer them to a backend.'],
        ['O6', 'Provide a dashboard to upload, view, analyse and label sessions.'],
        ['O7', 'Design and verify the hardware: power, microphone, PCB layout and casing.'],
        ['O8', 'Evaluate rigorously (official metric, seeds, leakage checks, test protocol) and compare with the literature.'],
        ['O9', 'Demonstrate a proof of concept in which real sensors (ESP32, MAX30102, ICS-43434) feed the real software over one USB cable.'],
    ], caption='Objectives of the project', old='objectives', widths=[0.5, 6.0])
    r.para('The objective wording is reconstructed from the project title, the Semester 7 brief and the test protocol; the status of each objective '
           'against measured evidence is given in Chapter 5.', italic=True, size=11)

    r.h(2, 'Scope of the project')
    r.table([
        ['In scope', 'Out of scope (and why)'],
        ['Four-class sound classification and a seven-class diagnosis head on ICBHI 2017; the pre-processing, model, training and evaluation protocol.',
         'Clinical validation and any diagnostic claim: no patient or volunteer data were collected; the system is not a medical device.'],
        ['ESP32-S3 firmware core in portable C (quality gate, DSP, session logic), verified on a PC against the Python pipeline.',
         'Compilation and flashing of the ESP-IDF hardware layer: no ESP-IDF toolchain or PulmoScan board was available.'],
        ['Hardware design Rev A.1: schematic-level design, LTspice and analytical verification, generated PCB layout, parametric casing.',
         'Fabrication of the PCB, soldering and 3D printing of the casing; all bench measures HM-1 \u2026 HM-13 of the protocol.'],
        ['Flask backend, SQLite session store, React dashboard (Analyse, Sessions, Live device), deployment package.',
         'Cloud hosting, authentication, multi-user operation and load beyond one client.'],
        ['ESP32 + MAX30102 + ICS-43434 proof of concept on the bench; the CNN runs on the laptop.',
         'On-device inference in the proof of concept (the int8 model needs about 960 kB of tensor arena; the board has no PSRAM); SpO\u2082 calibration.'],
    ], caption='Scope of the project', old='scope', widths=[3.25, 3.25])

    r.h(2, 'Brief description of the project undertaken')
    r.para('PulmoScan consists of three cooperating parts, shown in {ref:own|ctx}. The **device** is a coupled stethoscope chestpiece, an I\u00b2S MEMS microphone '
           '(ICS-43434), a pulse-oximeter sensor (MAX30102), an optional motion sensor, an ESP32-S3 module and a status LED and buzzer. It records a '
           'chest sound of 6.144 s, checks its quality, extracts a log-mel spectrogram, and \u2013 by design \u2013 classifies three overlapping 3.072 s windows with an '
           'int8 neural network. The **companion dashboard** (React front end, Flask back end, SQLite store) receives the recording, shows its waveform '
           'and spectrogram, displays the prediction and lets a clinician label the session. The **training pipeline** produces the model from '
           'ICBHI 2017 and, in the future, from a corpus of labelled device recordings.')
    r.figure(A + 'fig11_3_context.png', 'System context: how the device, dashboard and training pipeline connect.', old='ctx', width=6.5)
    r.figure('D:/respiratory-disorder-detection-main/excp_assignments/assets/fig19_1_assembled_front.png', 'The designed device: assembled casing, front view (CAD model; the casing was not printed).', old='case_front', width=4.6)
    r.para('The hardware platform is built around the ESP32-S3-WROOM-1-N16R8 module (dual-core 240 MHz, 8 MB PSRAM, 16 MB flash). Power comes from a single-cell '
           'LiPo through a BQ24074 charger and a TPS63021 buck-boost converter, with a dedicated low-noise regulator for the microphone. The complete '
           'block diagram is developed in Chapter 3. Because the finished board was not built, a second, much smaller platform \u2013 a plain ESP32 '
           'development board with the same microphone and pulse-oximeter sensor \u2013 was used for the proof of concept in Chapters 3 and 4.')

    r.table([
        ['Quantity', 'Value', 'Where it comes from'],
        ['Data set', 'ICBHI 2017 subset: 5,319 cycles, 101 patients', 'Semester 7 brief'],
        ['Classes', '4 sound classes; 7 diagnosis classes', 'Training script'],
        ['Model', '522,763 parameters; 534.5 kB int8; 346.9 MMAC per 3.072 s window', 'Measured from the converted model'],
        ['Analysis window', '192 frames (3.072 s), hop 256, 128 mel bands, 16 kHz', 'Window experiment'],
        ['Device recording', '6.144 s, three overlapping 3.072 s windows; 10.75 s ring buffer', 'Firmware design'],
        ['Hardware (Rev A.1)', 'ESP32-S3-WROOM-1-N16R8; ICS-43434; MAX30102; 83 parts on 72 \u00d7 50 mm; 48 BOM lines', 'Design files'],
        ['Software', 'Firmware core 897 lines of C; backend 542 lines; dashboard 330 lines (Sessions view)', 'Counted by script'],
        ['Tests', '46 firmware checks; 20 backend tests; 15 smoke checks; 27 storage checks', 'Re-run on 24 Oct 2026'],
    ], caption='PulmoScan in numbers', old='numbers', widths=[1.3, 3.5, 1.7])

    r.h(2, 'Intended users and use scenarios')
    r.para('PulmoScan is intended for education and research first. The scenarios in {ref:own|use_tab} describe how each group of users would meet the system and what the system must provide for them; none of them is a clinical use.')
    r.table([
        ['User', 'Scenario', 'What the system provides', 'What it must not be used for'],
        ['Medical or engineering student', 'Records chest sounds of a volunteer or a training manikin and compares the display with what is heard', 'Waveform, spectrogram and class probabilities; saved sessions for later listening', 'Diagnosis of a real patient'],
        ['Researcher', 'Collects labelled recordings with a known device and exports them for fine-tuning', 'Session store with metadata, append-only labels, SHA-256 per recording, labelled CSV export', 'Reporting scores without the official metric and a patient-level split'],
        ['Trained health worker (later stage)', 'Uses the device for screening where specialists are scarce and sends the sessions for review', 'Quality gate that rejects bad recordings; LED and buzzer feedback; session transfer', 'Replacing clinical judgement; use before clinical validation'],
        ['Project team', 'Develops the next model or the next hardware revision', 'Test protocol, design files, simulator, regression suites', 'Claiming hardware performance that was not measured'],
    ], caption='Intended users and use scenarios', old='use_tab', widths=[1.2, 1.9, 2.0, 1.4])

    r.h(2, 'Ethical, safety and regulatory considerations')
    r.paras(
        'The project handled no patient data: the machine-learning work uses a public database and every other test used synthetic audio or the authors’ own bench signals. Any later collection of recordings from volunteers or patients '
        'would require informed consent, anonymised subject codes (the session format already stores a code, never a name) and approval of an ethics committee. The software and device are research prototypes. They are not medical devices, have not been '
        'assessed against any regulatory standard, and the dashboard shows an ‘untrained’ banner whenever no trained model is installed so that random output cannot be mistaken for a result.',
        'Safety of the hardware design was considered where it is concrete: a single-cell LiPo needs a protection circuit and a charger with a safety timer (both present in the design), and the user manual (Appendix H) lists the rules for charging and handling. These measures are designed and simulated but were not tested on a built device.')

    r.h(2, 'Research questions')
    r.para('The objectives were turned into five questions that the rest of the report answers with evidence:')
    r.numbered([
        '**RQ1.** How well can a from-scratch CNN classify respiratory cycles under a patient-independent protocol and the official metric, and what limits it?',
        '**RQ2.** Is the model that achieves this small and fast enough to run on a microcontroller in real time, and if not, by how much?',
        '**RQ3.** Does the firmware signal chain reproduce the training pipeline, so that what is trained is what is deployed?',
        '**RQ4.** Can the sessions be stored, transferred, shown and labelled reliably, including under bad input?',
        '**RQ5.** Do real sensors work with the real software, and what has to be done before the output can be trusted?',
    ])

    r.h(2, 'Deliverables and expected outcomes')
    r.table([
        ['Deliverable', 'Description', 'Chapter'],
        ['Literature comparison', 'Table of 40 papers with measurement decisions', '2'],
        ['Test protocol', '23 measures with limits and a recording workbook', '3, App. D'],
        ['Design files', 'Block, workflow, state, timing, data-flow and ER diagrams; pin map, BOM, netlist, schema, API', '3, App. E'],
        ['Simulation record', 'Five LTspice benches, DSP parity, model budget, metric validation', '3'],
        ['Software', 'Firmware core in C, device simulator, backend, session store, dashboard, deployment package', '3, App. G'],
        ['Hardware design', 'Rev A.1 PCB layout (KiCad file) and parametric casing (STEP / STL)', '3, App. K'],
        ['Proof of concept', 'ESP32 + MAX30102 + ICS-43434 streaming to the dashboard', '3, 4'],
        ['Results', 'Raw data, calculations, graphs, comparison with published work', '4, App. F'],
        ['Reporting', 'Conclusion, user manual, IEEE manuscript, advertisement, viva deck, demonstration videos', '5, App. A, C, H'],
    ], caption='Deliverables of the project', old='deliv', widths=[1.5, 3.9, 1.1])

    r.h(2, 'Constraints and assumptions')
    r.bullets([
        '**Time and hardware.** The project ran inside a semester schedule. The product board could not be fabricated in that time, so hardware performance is represented by simulation and by a small proof of concept.',
        '**Data.** Only the public ICBHI data were available; no clinical recordings could be collected, and the recording device of the product differs from the devices used in ICBHI.',
        '**Model size.** The microcontroller imposes a budget of roughly 100 MMAC and 600 kB for weights, which excludes pre-trained backbones.',
        '**Throughput.** The inference throughput of the ESP32-S3 (assumed 150 MMAC/s) and the DSP time (0.15 s) are estimates until measured on the device (measure HM-12).',
        '**Evaluation.** Only validation results exist; the test split is held out under a pre-registered protocol.',
    ])

    r.h(2, 'History of the project before this report')
    r.para('The project started in Semester 6 as a machine-learning group project on the ICBHI database. A baseline CNN (single task, 59.80 % macro score) was extended to a multitask CNN with a diagnosis head and focal loss (62.26 % macro), and a hop-length change from 512 to 256 samples raised '
           'Crackle recall from 21 % to 59 % in a high-resolution variant. Heavy augmentation (21,000 samples) and mathematical synthesis of crackles and wheezes made Normal recall collapse and were abandoned; a ResNet multitask variant with mixup collapsed to 0.50 and was abandoned too. '
           'Semester 7 explored eleven further directions (Section {ref:own|sec_exp}) and then found, in September 2026, that the scoring function was not the ICBHI score and that the training window discarded 62 % of every cycle. The hardware analysis of the Rev A concept (LTspice benches and an analytical model, 7 September 2026) ran in parallel; '
           'the classroom tasks of Semester 8 then turned the combined work into a documented, tested system.')

    r.h(2, 'Principal findings in brief')
    r.paras('Four findings shaped the project and recur throughout the report.')
    r.numbered([
        '**The metric.** The scoring function used in Semesters 6 and 7 was macro one-vs-rest balanced accuracy, not the ICBHI score. Recomputed '
        'with the official definition (specificity on Normal, sensitivity pooled over the abnormal classes), the Semester 6 reference model drops '
        'from 62.26 % to 50.53 %, essentially the floor of an all-Normal predictor. Only the official metric is compared with the literature.',
        '**The window.** The training script cropped every spectrogram to 63 frames (1.008 s), although the mean respiratory cycle lasts 2.71 s: '
        '100 % of cycles were cropped and only 38 % of the audio was seen, pathological classes losing the most. Widening the window to 192 frames '
        'raised the official validation score from 46.65 \u00b1 7.07 % to 53.86 \u00b1 0.34 % over three seeds, at zero extra parameters.',
        '**The budget.** The adopted model needs 346.9 MMAC per window, 534.5 kB of int8 weights and about 960 kB of activation memory \u2013 far more than '
        'the 60 MMAC and 300 kB assumed in the first hardware analysis. At the assumed throughput it overruns the 1.536 s window cadence (160 % duty). '
        'Compression is therefore a requirement, not an option.',
        '**The tests.** Executing only the software part of the written test protocol exposed three real defects in a backend that had passed its original tests; '
        'they were corrected and re-tested (30 of 30 invalid inputs now answered as documented, against 12 of 30 before).',
    ])

    r.h(2, 'Contributions of the group')
    r.para('The project was carried out by four students of the Departments of Information Technology and Electronics and Computer Engineering of '
           'K. J. Somaiya College of Engineering. The machine-learning pipeline and the Semester 7 experiments (data preparation, multitask CNN, evaluation, '
           'window experiment, seed protocol) were carried out mainly by the information-technology members; the hardware design, firmware core, '
           'device simulator, session store, deployment package, test protocol and its execution, measurement analysis and the proof of concept were carried out '
           'mainly by the electronics members. Individual contribution statements are given in Appendix I.')

    r.h(2, 'Organisation of the report')
    r.table([
        ['Chapter', 'Content', 'Classroom tasks used'],
        ['1  Introduction', 'Background, motivation, problem statement, objectives, scope, summary of findings.', 'Tasks 1, 7'],
        ['2  Literature survey', 'Clinical and technical background; review and comparison of 40 papers; research gap; choice of performance measures.', 'Task 9'],
        ['3  Methodology', 'Project plan and resources; ML methodology; architecture, workflow and design files; simulation; test protocol; implementation of firmware, PCB, storage, integration, casing, deployment and the ESP32 proof of concept.', 'Tasks 2, 8, 10\u201319'],
        ['4  Results and discussion', 'Prototype and final demonstration, raw data, calculations and graphs, classification results, proof-of-concept results, comparison with published work.', 'Tasks 20\u201323, 31'],
        ['5  Conclusion and future scope', 'Objective-by-objective answer with evidence, limitations, proposed work.', 'Task 25'],
        ['Bibliography and appendices', 'References; publications and DOI details; test-protocol cards; design files; raw data; user manual; contributions.', 'Tasks 24, 26, 27\u201330'],
    ], caption='Organisation of the report', old='org', widths=[1.5, 3.8, 1.2])
