"""Chapter 3 (part a) - Methodology: approach, plan, resources, machine-learning methodology."""
import fr_src as S
import fr_figs as F
from fr_lib import *

AS = 'D:/respiratory-disorder-detection-main/excp_assignments/assets/final/'


def build(r):
    r.chapter('Methodology')
    r.para('This chapter describes how the work was planned and carried out: the overall approach, the plan and resources, the machine-learning methodology, '
           'the system architecture and design, the simulation-based validation, the test protocol, and finally the implementation of the firmware, backend, '
           'dashboard, PCB layout, casing, deployment package and the ESP32 proof of concept. The results obtained with these methods are in Chapter 4.')

    # ------------------------------------------------------------------ approach
    r.h(2, 'Overall approach')
    r.paras(
        'The project follows a **simulation-first, evidence-first** approach. Every quantitative claim has a defined test: the test protocol (Section {ref:own|sec_proto}) specifies '
        '13 hardware and 10 software measures, each with its equipment, input, test condition, number of trials, calculation and acceptance limit, and results are recorded with their '
        'conditions, including failures. The hardware design was checked by an analytical model and five LTspice benches before any board was designed; the software was checked on a PC with the '
        'real code running behind a hardware-abstraction table, so that the part of the system that cannot yet be built is isolated from the part that can be verified.',
        'Three rules were adopted after errors in the early phase of the project (Section {ref:own|sec_metric}) and applied throughout. **(1)** Only the official ICBHI score is compared with the literature. **(2)** Comparisons between '
        'configurations use at least three seeds and a decision rule written down before the runs. **(3)** Every statement in the report carries an evidence label: *verified on hardware*, *verified on a PC or in simulation*, '
        '*computed from an assumption*, *quoted from another document*, or *not verified*.')
    r.table([
        ['Phase', 'Question answered', 'Method', 'Section'],
        ['Literature review', 'What has been done, how is it measured, what is missing?', 'Review and comparison of 40 papers; half-pyramid analysis', '2'],
        ['ML methodology', 'How is the classifier trained and evaluated without self-deception?', 'Patient-level split, official metric, multi-seed protocol, pre-registered test', '{ref:own|sec_ml}'],
        ['Architecture and design', 'What is built, how do the parts connect, what are the values?', 'Block, workflow, state, timing, data-flow and ER diagrams; design files', '{ref:own|sec_arch}\u2013{ref:own|sec_swdesign}'],
        ['Validation by simulation', 'Which uncertain function could break the design?', 'LTspice benches, analytical model, DSP parity test, model-budget measurement', '{ref:own|sec_sim}'],
        ['Test protocol', 'How will each claim be measured and judged?', '23 measures with limits; analysis tools dry-run on known data', '{ref:own|sec_proto}'],
        ['Implementation', 'Build what can be built', 'C firmware core, backend, dashboard, PCB generator, CAD, deployment package', '{ref:own|sec_impl}'],
        ['Proof of concept', 'Do real sensors work with the real software?', 'ESP32 + MAX30102 + ICS-43434, USB bridge, live dashboard', '{ref:own|sec_poc}'],
    ], caption='Phases of the methodology', old='phases', widths=[1.3, 2.1, 2.4, 0.7])

    # ------------------------------------------------------------------ plan
    r.h(2, 'Project plan', key='sec_plan')
    r.paras(
        'The project ran over Semesters 6 to 8. In Semester 6 the machine-learning pipeline and the first multitask CNN were developed; in Semester 7 eleven technical directions were explored '
        '(Section {ref:own|sec_exp}), the metric and window defects were found, and the Rev A hardware was analysed. The classroom tasks of the Semester 8 project course then structured the remaining work into '
        'a sequence of deliverables. {ref:own|plan_fig} shows the documented milestones of the final phase; the plan itself is summarised in {ref:own|plan_tab}.')
    r.figure(F.timeline(), 'Documented milestones of the final phase of the project (dates are those of the corresponding reports and deliverables).', old='plan_fig', width=6.5)
    r.table([
        ['Phase', 'Work packages', 'Deliverables', 'Owner (main)', 'Status'],
        ['A  Literature and planning', 'Review 40 papers; derive what to measure; write the test protocol', 'Comparison table; protocol with 23 measures; recording workbook', 'Hardware members', 'Done (9 Oct 2026)'],
        ['B  Design', 'Block, workflow, state, timing, data-flow, ER diagrams; implementation-ready design files; simulation validation', 'Design files (pin map, BOM, netlist, schema, API); LTspice and model-budget records', 'Hardware members', 'Done (9 Oct 2026)'],
        ['C  Build', 'Firmware core, PCB layout, UI, storage, integration, casing and deployment package', 'Source code, KiCad file, CAD model, deployment package, integration run', 'Hardware members with IT members for backend', 'Done as design / simulation (16 Oct 2026); board not built'],
        ['D  Prototype and test', 'Operational prototype, raw data, calculations and graphs, literature-based analysis', 'Prototype demonstration, raw-data workbook, results, comparison with published work', 'All', 'Done (24 Oct 2026)'],
        ['E  Reporting', 'Conclusion, manual, advertisement, paper, final report, demonstration', 'Documents, videos, manuscript, slides', 'All', 'Done (24 Oct 2026); DOI pending'],
        ['F  Proof of concept', 'Wire ESP32 + MAX30102 + ICS-43434; firmware, USB protocol, bridge, Live tab; bring-up', 'Working live path, technical report', 'Hardware members', 'Done (28\u201331 Oct 2026; report 17 Nov 2026)'],
        ['G  Final report', 'Assemble this report from all of the above', 'This report', 'All', 'This document'],
    ], caption='Project plan: work packages, deliverables and status', old='plan_tab', widths=[1.1, 1.9, 1.8, 0.9, 0.9])
    r.para('The principal risks identified in the design phase and the way each was handled are listed with the design in Table {ref:T13|Table 13.2}. The two that materialised were the size of the neural network '
           '(Section {ref:own|sec_sim}) and the availability of hardware: the Rev A.1 board could not be built within the course schedule, which is why the plan was extended with the proof of concept (phase F).')

    # ------------------------------------------------------------------ resources
    r.h(2, 'Resources', key='sec_res')
    r.h(3, 'People')
    r.table([
        ['Member', 'Programme', 'Main area'],
        ['Hasya Abburi', 'LY IT', 'Machine-learning pipeline and experiments (repository owner), Semester 7 brief'],
        ['Tanisha Lohiya', 'LY IT', 'Software side: ML models, dashboard, backend and front-end code'],
        ['Somin Shah', 'LY EXCP', 'Hardware design, firmware core, session store, deployment, test protocol and execution, proof of concept'],
        ['Preksha Bhandari', 'LY EXCP', 'Hardware-side work of the group'],
    ], caption='Project team and main areas of work (to be confirmed by each member, Appendix I)', old='team', widths=[1.5, 1.0, 4.0])
    r.h(3, 'Data')
    r.para('The ICBHI 2017 Respiratory Sound Database {c:rocha19}: 5,319 respiratory cycles from 101 patients in the project\u2019s subset, patient-level split (Section {ref:own|sec_data}). '
           'The data are not part of the repository (size); preprocessed features and manifests are kept on the group\u2019s shared drive. Synthetic audio (generated crackle-like bursts) was used for all firmware and backend tests; '
           'no patient or volunteer recordings were collected, so no ethics approval was required for the work reported here.')
    r.h(3, 'Software and tools')
    r.table([
        ['Area', 'Tool (version where recorded)', 'Used for'],
        ['Machine learning', 'TensorFlow / Keras 2.20 {c:abadi16}; librosa {c:mcfee15}; NumPy 2.2 {c:harris20}; SciPy 1.16 {c:virtanen20}; XGBoost {c:chen16}; Google Colab (GPU)', 'Training, feature extraction, evaluation, TFLite int8 export, comparison experiments'],
        ['Firmware', 'C (portable core), ESP-IDF design files, TensorFlow Lite Micro {c:david21}, zig cc as host compiler; Arduino IDE with ESP32 core 3.3.12 for the proof of concept', 'Firmware core and tests on the PC; proof-of-concept sketch'],
        ['Backend', 'Python 3.13, Flask 3.1, waitress, SQLite, pySerial', 'API, session store, serial bridge'],
        ['Front end', 'React with Vite; Playwright driving Microsoft Edge', 'Dashboard; screenshots and timing'],
        ['Hardware design', 'LTspice; analytical model in Python; PCB generator writing KiCad files; CadQuery; draw.io, PlantUML, WaveDrom', 'Circuit simulation, layout, casing, diagrams'],
        ['Documents and media', 'Python generators, Microsoft Word / Excel / PowerPoint automation, ffmpeg and Windows speech synthesis', 'Task documents, workbooks, slides, videos'],
    ], caption='Software and tools', old='tools', widths=[1.1, 3.4, 2.0])
    r.h(3, 'Hardware')
    r.table([
        ['Item', 'Role', 'Used in'],
        ['ESP32 NodeMCU-32S (ESP32-D0WD-V3, no PSRAM, CP2102 USB bridge)', 'Controller, I\u00b2S and I\u00b2C master, USB-serial bridge', 'Proof of concept (built)'],
        ['MAX30102 breakout', 'Red / infra-red PPG for heart rate and SpO\u2082', 'Proof of concept (built); Rev A.1 design'],
        ['ICS-43434 breakout', '24-bit I\u00b2S MEMS microphone', 'Proof of concept (built); Rev A.1 design'],
        ['USB micro-B data cable; smartwatch (reference for heart rate)', 'Power, programming, data; spot-check reference', 'Proof of concept'],
        ['ESP32-S3-WROOM-1-N16R8, BQ24074, MAX17048, TPS63021, TPS7A2030, LSM6DSO (optional), WS2812B, buzzer with logic-level FET, microSD, USB-C, \u2248 500 mAh LiPo', 'Rev A.1 product design (48 BOM lines, Table {ref:T13|Table 13.7})', 'Design, simulation, PCB layout, casing (not built)'],
        ['Laptop (Intel i7-10750H, 2.6 GHz, 12 threads, Windows 11)', 'All PC-side measurements and the CNN inference of the proof of concept', 'Measurements'],
    ], caption='Hardware resources', old='hw', widths=[2.9, 2.2, 1.4])
    r.para('The instruments foreseen for the hardware bench measures (oscilloscope, multimeter, logic analyser, calibrated microphone and coupler, power analyser, reference oximeter) are listed in Table {ref:T10|Table 10.2}. '
           'None of these measurements could be made because the board was not built. No cost estimate is included: the BOM records part numbers and quantities but no prices.')

    # ------------------------------------------------------------------ ML methodology
    r.h(2, 'Machine-learning methodology', key='sec_ml')
    r.para('The machine-learning methodology is described as it was actually executed, verified by reading the training script (scripts/train_multitask.py) and the pre-processing module, '
           'not from earlier documentation.')

    r.h(3, 'Dataset and patient-level split', key='sec_data')
    r.para('The ICBHI 2017 benchmark provides respiratory cycles with a sound label (Normal, Crackle, Wheeze, Both) and a patient-level diagnosis label that is used only as an auxiliary target. The split is made '
           'at patient level and stratified by primary diagnosis; no patient appears in more than one split, which was verified programmatically by asserting empty intersections between the three patient-ID sets. '
           'The 63 / 19 / 19 ratio describes the *patients*; by cycle count the split is 54 / 15 / 31 % ({ref:own|split_tab}).')
    r.table([
        ['Split', 'Patients', 'Samples', 'Normal', 'Crackle', 'Wheeze / Both'],
        ['Train', '63 (62.4 %)', '2,891 (54.4 %)', '1,643 (56.8 %)', '626 (21.7 %)', '419 / 203'],
        ['Validation', '19 (18.8 %)', '799 (15.0 %)', '506 (63.3 %)', '204 (25.5 %)', '60 / 29'],
        ['Test (held out)', '19 (18.8 %)', '1,629 (30.6 %)', '771 (47.3 %)', '572 (35.1 %)', '183 / 103'],
    ], caption='Patient-level split of the 5,319 cycles', old='split_tab', widths=[1.2, 1.0, 1.2, 1.2, 1.0, 0.9])
    r.para('The class balance differs between validation (63.3 % Normal) and test (47.3 % Normal). Because the official score computes specificity on Normal alone and sensitivity on the pooled remainder, this composition difference '
           'moves the test score independently of model quality, and every validation-to-test comparison must state it.')

    r.h(3, 'Pre-processing')
    r.numbered([
        'Resample to 16 kHz, mono.',
        'Fourth-order Butterworth band-pass 100\u20132000 Hz {c:butterworth30}, applied forward and backward (zero phase); it removes heart sounds below 100 Hz and equipment noise above 2 kHz without ripple distortion.',
        'Clamp the duration to [2.0 s, 8.0 s] (zero-pad below, truncate above), so every cycle is at least 126 frames wide.',
        'Log-mel spectrogram: n_fft 2048, hop 256, 128 mel bands, 50\u20132000 Hz, power 2.0, converted with power-to-dB {c:mcfee15}, then standardised per sample to zero mean and unit variance.',
        'Cache at the native width (126\u2013501 frames); the crop to a fixed width happens at load time.',
    ])
    r.para('A hop of 256 samples (16 ms) was chosen because a 50 ms crackle then spans three or more frames instead of one or two; since the network ends in global average pooling, the choice costs no parameters.')

    r.h(3, 'Evaluation metric', key='sec_metric')
    r.para('The scoring function used throughout Semesters 6 and 7 treated the task as four independent one-vs-rest problems, computed sensitivity and specificity for each class and averaged them (macro balanced accuracy). This is a '
           'legitimate, published metric, but it is not the ICBHI score defined in Section {ref:own|sec_lit_metric}. The two agree at the 50 % floor, which is why the discrepancy went unnoticed: a single-class predictor scores exactly 50 % under both formulas. '
           'They differ by 5 to 16 points on real predictions because the true-negative term inflates the specificity of rare classes (for Wheeze, 60 of 799 validation samples, the true-negative pool is 739). '
           'Both scores are reported from here on; only the official one is compared with published work ({ref:own|metric_fig}).')
    r.figure(F.metric_fig(), 'Recomputation of key results under both formulas. Under the official definition the Semester 6 model scores 50.53 %, essentially at the 50 % floor.', old='metric_fig', width=5.8)

    r.h(3, 'Model architecture and training')
    r.para('The model is a four-block multitask CNN with batch normalisation {c:ioffe15}. Each block is a 2-D convolution (32, 64, 128 and 256 filters), batch normalisation and max pooling; global average pooling '
           'follows the fourth block and feeds a shared dense layer of 256 units that branches into two heads: a **sound head** (Dense 128 \u2192 4, softmax) and a **diagnosis head** (Dense 128 \u2192 7, softmax). '
           'The shared backbone is regularised by the two objectives {c:caruana97}. With 2,891 training cycles, regularisation is critical. The total is 522,763 parameters, independent of the number of input frames because the network ends in global average pooling.')
    r.table([
        ['Item', 'Setting', 'Reason'],
        ['Loss, sound head', 'Focal loss {c:lin20}, \u03b3 = 4.0, with class weights', 'Down-weights the easy Normal cycles and focuses on rare classes'],
        ['Loss, diagnosis head', 'Focal loss, \u03b3 = 2.0; loss weight 0.1 (sound 1.0)', 'The diagnosis head is a regulariser, not a co-equal objective'],
        ['Learning-rate schedule', 'Cosine decay 1e-3 \u2192 1e-6', 'Standard for small data sets'],
        ['Early stopping', 'On the official validation score, patience 20', 'Accuracy is misleading on imbalanced data'],
        ['Class weights at inference', 'Normal 0.8, Crackle 0.5, Wheeze 2.0, Both 10.0, applied before arg-max', 'Re-balances predictions without retraining (post-hoc threshold tuning)'],
        ['Augmentation', 'Modest real-data augmentation (2\u20135\u00d7 of minority classes): time stretch, pitch shift, noise', 'Heavy (21k) augmentation and mathematical synthesis made Normal recall collapse'],
        ['Export', 'TFLite int8 post-training quantisation {c:jacob18}', 'Deployment on the ESP32-S3 with TensorFlow Lite Micro {c:david21}'],
    ], caption='Training configuration', old='train_cfg', widths=[1.5, 2.7, 2.3])

    r.h(3, 'The analysis-window defect')
    r.para('Auditing the cached features showed that the training script cropped every spectrogram to the first 63 frames at load time (TARGET_FRAMES = 63; feat = feat[..., :TARGET_FRAMES]). At hop 256 and 16 kHz this is 1.008 s, while '
           'the mean ICBHI cycle is 2.71 s (median 2.57 s). Because the 2 s minimum duration already forces every cycle to at least 126 frames, all of the 3,690 cached training and validation features were cropped, none was padded.')
    b = S.body('BRIEF', 'Measured extent', "Why this produces the project's dominant error")
    r.render([x for x in b if not (x[0] == 'cap')], base=5, tag='BRIEF')
    r.figure(F.retention_fig(), 'Left: median share of each cycle that the 63-frame model actually saw, by class. Right: information recovered as the window is extended.', old='ret_fig', width=6.0)
    r.para('The loss is not uniform. Pathological cycles are longer than Normal cycles (median 199\u2013201 frames against 151), so a fixed crop removes proportionally more of them: Both and Crackle retain about 31 % of themselves, Normal 42 %. '
           'Crackles are transients of 5\u2013100 ms that can occur anywhere in a cycle and cluster in mid-to-late inspiration; a cycle labelled Crackle whose crackle occurs after t = 1.008 s reaches the model as an acoustically normal one-second clip '
           'carrying a Crackle label. This is label noise manufactured by the pipeline, and it reframes the earlier conclusion that Normal and Crackle are \u2018not separable\u2019. The window was extended to 192 frames (3.072 s), which retains 92.9 % of the audio.')

    r.h(3, 'Multi-seed protocol and experimental arms')
    r.para('Reseeding the same configuration changed the validation score by more than a point, which made several earlier \u2018failed\u2019 experiments undecided rather than failed. From then on all comparisons use three seeds (0, 1, 2) and a decision rule '
           'fixed in writing before the runs: the difference in means must exceed the pooled standard deviation. Every run writes to a ledger on persistent storage. Architecture, loss, class weights, optimiser, schedule and early stopping are identical in all arms.')
    b = S.body('BRIEF', 'Experimental arms', 'Results')
    r.render(b, base=5, tag='BRIEF')

    r.h(3, 'Experimental directions explored in Semester 7', key='sec_exp')
    r.para('Eleven directions were explored before and after the window correction. Experiments 1\u201310 were conducted before the metric and window defects were identified; their internal comparisons remain valid because every one used the same '
           'scoring function and the same 63-frame pipeline, but their comparison with external literature does not. Scores in {ref:own|exp_log} are macro scores unless marked.')
    b = S.body('BRIEF', 'Semester 7 Experiment Log', 'Pattern across all eleven directions')
    b = [x for x in b if not (x[0] == 'note')]
    # table: first tbl is the experiment log
    for x in b:
        if x[0] == 'tbl':
            r.table(x[1], caption='The eleven directions explored in Semester 7', old='exp_log', widths=[0.3, 1.5, 1.0, 1.0, 2.7])
            break
    r.figure(F.exp_fig(), 'Macro scores of the Semester 7 directions against the Semester 6 reference (dotted). Grey: reference; green: above it; red: below it; blue: the adopted window extension. E4 is a test-set score.', old='exp_fig', width=5.9)
    r.para('A consistent pattern runs through the log. Every change to architecture, loss function or normalisation reduced performance: squeeze-and-excitation blocks {c:hu18} (\u22123.6 points), PCEN (\u22123.7), asymmetric focal loss (collapse), '
           'ResNet {c:he16} with mixup (collapse), a hierarchical decomposition (plateau), global max pooling (\u22121.0). Every change to the input representation helped: hop length 256 (+38 points of Crackle recall), a multi-resolution second view, '
           'and the window extension (+7.21 official points). With 2,891 training samples added capacity reliably over-fits; the productive lever has been what the model is shown, not how it is built. '
           'Knowledge distillation {c:hinton15} was abandoned because the teacher collapsed below the floor (the student reached 64.44 % on validation and 48.57 % on test); SpecAugment {c:park19} remains undecided because its gap to the baseline (1.23 points) is smaller than the measured seed noise (1.12 points); '
           'and a gradient-boosted classifier on handcrafted features {c:chen16} did not beat the two-way CNN ensemble.')

    r.h(3, 'Leakage checks and the pre-registered test protocol')
    r.para('Public repositories on this dataset frequently report accuracies above 95 %. Two widely forked repositories were examined: one reported validation support per class that exceeds the number of recordings that exist in the whole dataset (e.g. 44 Bronchiectasis samples against 16 recordings), which is only possible if augmented copies were generated before the split; '
           'the other documented a split using sklearn\u2019s *stratify* option, which balances class proportions but does nothing about patient identity. Both also solve a disease-level (patient) task, report plain accuracy on a majority-heavy set (793 of 920 recordings are COPD), and trim all cycles to a fixed length. '
           'Their figures are therefore not a target for this project.')
    r.para('The 19-patient test split has never been used: no features had been extracted for it before the pre-registration, which independently confirms it was untouched. The protocol below was written to results/test_protocol.json with a timestamp before any test evaluation was run.')
    b = S.body('BRIEF', 'The protocol, fixed in advance', 'Preparation completed')
    r.render([x for x in b if x[0] == 'tbl'], base=5, tag='BRIEF')
    r.para('The expected outcome is a test score below the validation figure of 53.86 %, for two independent reasons: the checkpoints were selected by early stopping on validation, and the test split is 47.3 % Normal against validation\u2019s 63.3 %. A result of 48\u201354 % would be consistent with the validation finding.')
