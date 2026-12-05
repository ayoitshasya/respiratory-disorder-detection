"""Chapter 2 - Literature survey (classroom Task 9 + narrative review)."""
import fr_src as S
import fr_bib
import fr_figs as F
from fr_lib import *
import t09_data as T9

KEY40 = list(fr_bib._J.keys())[:40]
assert len(KEY40) == 40 and KEY40[0] == 'pramono17' and KEY40[-1] == 'isik25'


def _result(row):
    se, sp, sc, ot = row['se'], row['sp'], row['score'], row['other']
    bits = []
    if T9.reported(se) and T9.reported(sp):
        bits.append(f'Se {se}; Sp {sp}')
    if T9.reported(sc):
        bits.append(f'Score {sc}')
    if T9.reported(ot) and not bits:
        bits.append(str(ot))
    elif T9.reported(ot) and bits:
        bits.append(str(ot))
    return '; '.join(bits) if bits else 'n.r.'


def build(r):
    r.chapter('Literature Survey')

    # ------------------------------------------------------------------ 2.1
    r.h(2, 'Scope and method of the review')
    r.paras(
        'This chapter reviews the work on which PulmoScan builds and against which it must be judged. The review is centred on respiratory and lung-sound '
        'classification on the ICBHI 2017 benchmark {c:rocha19}, because that is the task and dataset used by the project, and extends to three neighbouring '
        'areas that bear on its open problems: datasets and pre-trained audio backbones, domain shift and class imbalance, and machine learning on '
        'microcontrollers.',
        '**Selection.** Forty papers from 2017–2025 were selected: reviews, datasets and pre-trained backbones; challenge-era baselines; from-scratch CNN and '
        'recurrent studies; methods reporting sensitivity, specificity and Score on the official split; pre-trained transformer and foundation-model studies; and '
        'the two edge or wearable studies that could be found.',
        '**Verification.** Each row of the comparison table was checked against the paper’s abstract or landing page, or against the comparison tables '
        'published by Bae et al. {c:bae23} and Kim et al. {c:kim24bts}, which list specificity, sensitivity and Score of earlier methods on the same official split. '
        'Where a number could not be confirmed in a source that was read, the table says *n.r.* (not reported in the sources checked); it is never guessed. '
        'Bibliographic details of every entry were afterwards checked against Crossref or arXiv records (Bibliography).',
        '**Comparability rule.** Only Score values obtained on the official 60/40 patient-independent split are numerically comparable with each other. '
        'Accuracies from cross-validation, 80/20 splits or disease-level tasks are shown for context and marked as such.')

    # ------------------------------------------------------------------ 2.2
    r.h(2, 'Clinical and acoustic background')
    r.paras(
        'Normal breath sounds are produced by turbulent airflow in the large airways and transmitted, low-pass filtered, through lung tissue and the chest wall. '
        'Most of their energy lies below about 1 kHz, which is why electronic stethoscopes and the lung-sound literature concentrate on roughly 100–2000 Hz '
        '{c:sarkar15, pasterkamp97}. Adventitious sounds are superimposed on this background. Crackles are brief transients; wheezes are narrow-band tonal '
        'components that persist for a large part of the respiratory cycle {c:sarkar15, bohadana14}. The two sound types are therefore best captured by different '
        'analysis windows – short for crackles, long for wheezes – which is a recurring design question in the papers below and in this project.',
        'The clinical value of computerised analysis was assessed in a systematic review and meta-analysis by Gurung et al. {c:gurung11}, who '
        'reviewed the diagnostic accuracy of computerised lung-sound analysis. Palaniappan et al. {c:palaniappan13} '
        'surveyed machine-learning classifiers for lung sounds, and Rao et al. {c:rao19} reviewed acoustic methods for pulmonary diagnosis more broadly. '
        'The systematic review of Pramono et al. reached a similar conclusion for automatic adventitious-sound analysis: no standardised approach or '
        'comparison had been established {c:pramono17}.')

    # ------------------------------------------------------------------ 2.3
    r.h(2, 'Databases and benchmarks')
    r.paras(
        'The lack of a common benchmark ended with the open-access respiratory-sound database created for the ICBHI 2017 Scientific Challenge by Rocha et al. '
        '{c:rocha19}. It contains 920 annotated recordings from 126 participants of different ages, recorded with several stethoscopes and microphones in two '
        'clinical centres, with respiratory cycles annotated for the presence of crackles and wheezes and with a patient-level diagnosis. The challenge defines four '
        'sound classes per cycle (Normal, Crackle, Wheeze, Both), an official 60/40 patient-independent train/test split and a score computed from sensitivity and '
        'specificity. PulmoScan uses a subset of 5,319 cycles from 101 patients; the rule that selects this subset from the full database is not recorded in '
        'the repository, which is noted as a limitation in Chapter 5.',
        'Other resources are used in the literature and in this project’s experiments. The HF_Lung_V1 database of Hsu et al. {c:hsu21} contains 9,765 audio files of 15 s '
        'each and was released together with a benchmark of eight recurrent-network variants for breath-phase and adventitious-sound detection. AudioSet {c:gemmeke17}, a large '
        'ontology and collection of labelled audio events, is the pre-training corpus of most audio transformers and of the PANNs family {c:kong20}. The OPERA work {c:zhang24} '
        'assembled more than 400 hours of respiratory audio for pre-training and benchmarking foundation models on 19 tasks.')

    # ------------------------------------------------------------------ 2.4
    r.h(2, 'The evaluation metric', key='sec_lit_metric')
    r.para('The ICBHI score is asymmetric and clinically motivated. Specificity is measured on the Normal class alone; sensitivity pools Crackle, Wheeze and Both into '
           'one abnormal class:')
    r.equation('Sp = N_{correct,Normal} / N_{Normal},        Se = N_{correct,abnormal} / N_{abnormal},        Score = (Se + Sp) / 2', label='2.1')
    r.para('The question behind the asymmetry is whether a sick patient was missed and whether a healthy one was flagged; confusing a crackle with a wheeze matters '
           'less than confusing either with normal breathing. A predictor that always answers Normal scores exactly 50 %. Several of the papers below report the same '
           'Score but with very different balance – for example specificity 81 % with sensitivity 18 % {c:yang20} – which is why this project records Se and Sp '
           'together with the Score. A second, more lenient metric, macro-averaged one-vs-rest balanced accuracy, was used in the early phase of the project; it is reported '
           'separately and never compared with the literature (Section {ref:own|sec_metric}).')

    # ------------------------------------------------------------------ 2.5
    r.h(2, 'Methods for respiratory-sound classification')
    r.h(3, 'Early work and reviews (2017–2018)')
    r.paras(
        'Aykanat et al. {c:aykanat17} applied a convolutional network to spectrogram images of lung sounds recorded with an electronic stethoscope, an early example '
        'of the spectrogram-as-image approach that PulmoScan inherits. Bardou et al. {c:bardou18} compared a CNN with handcrafted features – statistics of mel-frequency '
        'cepstral coefficients {c:davis80} and local binary patterns of spectrograms – and found that the learned representation performed better. These studies, and the '
        'review of Pramono et al. {c:pramono17}, justify the choice of a learned front end over classical features.',
        'The ICBHI challenge itself produced several baselines that are quoted by later papers as accuracies rather than as Scores: a spectral-analysis pre-processing and '
        'classifier system {c:serbes18} (57.88 %), a hidden-Markov-model classifier {c:jakovljevic18} (39.56 %) and a patient-level detection system {c:chambres18} '
        '(49.62 %). Accuracy on a majority-heavy set is not comparable with the Score, and the three values are quoted second-hand from the comparison table of Demir et al. '
        '{c:demir20}; they establish the floor of the challenge-era methods.')

    r.h(3, 'Recurrent and event-detection models')
    r.paras(
        'Recurrent networks were applied both to cycle classification and to event detection. Kochetov et al. {c:kochetov18} proposed a noise-masking RNN in which an attention network '
        'marks noisy frames and a recurrent classifier labels four classes; the reported 65.7 % is taken from a secondary source with an 80/20 split and cannot be compared with '
        'official-split scores, and the noise labels it uses are not part of the ICBHI metadata, which limits reproducibility. Messner et al. {c:messner18} combined spectral features with a deep '
        'bidirectional GRU for crackle and breathing-phase detection on recordings of patients with idiopathic pulmonary fibrosis, reaching event-level F1 scores of about 72 % for crackles '
        'and 86 % for the breath phase – an event-level view well suited to transients of 5–100 ms. Perna and Tagarelli {c:perna19} used an LSTM-based network to predict anomalies '
        'and diseases; a benchmark aggregator lists about 99 % for the disease task, but the protocol was not verified and the figure is treated as not comparable.',
        'Hsu et al. {c:hsu21} benchmarked eight recurrent variants on HF_Lung_V1 and reported that GRU variants generally outperformed LSTM, that bidirectional models outperformed '
        'unidirectional ones, and that adding a CNN helped continuous-adventitious-sound detection. Their database is also the one that PulmoScan’s Semester 7 experiment 2 tried to merge with ICBHI, '
        'without success (Section {ref:own|sec_exp}).')

    r.h(3, 'Convolutional and attention models trained from scratch')
    r.paras(
        'On the official split, models trained from scratch occupy the 47–57 % band. LungBRN, a bi-ResNet network for a smart digital stethoscope {c:ma19}, reached Se 31.12 %, Sp 69.20 % '
        'and a Score of 50.16 %. Yang et al. {c:yang20} added squeeze-and-excitation and self-attention to a ResNet and obtained Sp 81.25 % but Se of only 17.84 % (Score 49.55 %). '
        'LungRN+NL {c:ma20} used non-local blocks and mixup (Score 52.26 %). Pham et al. {c:pham21} proposed a mixture of CNN experts (Score 47.00 %, with Se 21.5 %; 54.10 % on the two-class task). '
        'LungAttn {c:li21} combined a dual TQWT and triple STFT multi-channel spectrogram with an attention ResNet (53.90 %), and ARSC-Net {c:xu21} used parallel MFCC and mel paths with channel-spatial '
        'attention and reached 56.76 % with a comparatively high sensitivity of 46.38 %, the best from-scratch figure found.',
        'Several studies use other protocols or tasks. Demir et al. {c:demir20} fed STFT spectrogram images to VGG-16 and classified the fc6 features with an SVM, obtaining 65.5 % under ten-fold '
        'cross-validation whose fold unit is not stated, so patient leakage is possible. Shuvo et al. {c:shuvo20} classified EMD-CWT hybrid scalograms with a lightweight CNN and report 99.20 % and 99.05 % '
        'weighted accuracy on disease-level tasks, which are easier than sound-event classification. Ngo et al. {c:ngo20} and Pham et al. {c:pham20} used ensembles of CNNs and Inception-based networks on multiple spectrograms '
        'and reported the older challenge metrics (average/harmonic score 0.49/0.42 and 0.53/0.45 for the anomaly task). Acharya and Basu {c:acharya20} combined a CNN and an RNN on mel spectrograms '
        'for a wearable and reached 66.31 % with their own protocol; patient-specific tuning raised this to 71.81 %, and local log quantisation reduced the weight memory about four-fold with no loss. '
        'This is the study closest to the PulmoScan goal; it does not report latency, memory in kilobytes or energy.')

    r.h(3, 'Pre-trained backbones and transformers')
    r.paras(
        'The largest gains come from pre-training. PANNs {c:kong20} are large CNNs pre-trained on AudioSet (best mean average precision 0.439) and transfer to other audio tasks; the Audio Spectrogram '
        'Transformer (AST) {c:gong21} treats spectrogram patches as a sequence, is initialised from ImageNet and fine-tuned on AudioSet (mAP 0.485) and has about 87 million parameters. '
        'RespireNet {c:gairola21} fine-tuned an ImageNet ResNet34 with device-specific tuning, concatenation augmentation and smart padding to reach 56.20 %. Wang and Wang {c:wang22} used a domain-transfer '
        'augmentation with a ResNeSt backbone (55.30 %); Pham et al. {c:pham22} fused an Inception-based and a VGG14 transfer-learning framework (57.30 %, Sp 85.60 %, Se 30.00 %); Nguyen and Pernkopf '
        '{c:nguyen22} used co-tuning and stochastic normalisation on a ResNet50 (58.29 %), and Moummad and Farrugia {c:moummad23} used supervised contrastive pre-training with metadata on a CNN6 (57.55 % against 55.24 % without).',
        'AST-based methods raised the official score above 61 %: Patch-Mix contrastive learning {c:bae23} (62.37 ± 0.61 %, five runs), adversarial fine-tuning with generated sound {c:kim23aft} (61.79 %), '
        'stethoscope-guided contrastive learning {c:kim24sg} (61.71 %) and representation-level augmentation {c:kim24rep} (61.51 %). BTS {c:kim24bts}, which feeds metadata as text to a CLAP encoder '
        'pre-trained on LAION-Audio-630K, reached 63.54 ± 0.80 %, the best published result with a verified patient-independent protocol that we found. He et al. {c:he24} proposed a multi-view spectrogram transformer '
        '(numeric score not retrieved), and a 2025 preprint {c:isik25} reports 68.10 % with sharpness-aware optimisation of an AST, with unusually high sensitivity; its split is not stated in the abstract and '
        'must be verified before any comparison.')

    r.h(3, 'Explainability, augmentation and domain shift')
    r.para('Ren et al. {c:ren22} introduced a prototype layer with generated exemplars so that a prediction can be explained by example (Score 50.37 %), and Chang et al. {c:chang22} used dilated convolutions '
           'and example-based explanations with adversarial attacks (52.89 %). Dilation widens the receptive field, an alternative to the longer analysis window adopted in PulmoScan. Device-aware methods '
           '{c:gairola21, nguyen22, kim24sg} gain two to five points by correcting for the recording device, which matters here because PulmoScan changes the recording device. '
           'Data augmentation is mixed: SpecAugment {c:park19} is standard in speech, but with 2,891 training cycles the project’s own experiments found that changes to the input representation helped while '
           'changes to the architecture reliably over-fitted (Section {ref:own|sec_exp}).')

    r.h(3, 'Foundation models')
    r.para('Zhang et al. {c:zhang24} pre-trained three foundation models on more than 136,000 respiratory-audio samples (over 400 hours) and benchmarked them on 19 tasks; they beat general-audio models on 16 of 19 tasks '
           'and on 10 of 12 unseen tasks, showing that in-domain pre-training is more effective than generic audio pre-training. Such models are candidate teachers for knowledge distillation {c:hinton15} '
           'but are far too large for a microcontroller.')

    # ------------------------------------------------------------------ 2.6
    r.h(2, 'Machine learning on microcontrollers and wearable sensing')
    r.paras(
        'Running a neural network on a microcontroller is a well-developed field, but not in respiratory acoustics. Hello Edge {c:zhang17hello} showed how keyword-spotting networks can be fitted to the memory and compute '
        'budget of Cortex-M devices; CMSIS-NN {c:lai18} provides optimised integer kernels for such cores; MCUNet {c:lin20mcunet} co-designs the network and the inference engine to fit ImageNet-scale tasks '
        'in a few hundred kilobytes; and MLPerf Tiny {c:banbury21} defines a benchmark for ultra-low-power inference. TensorFlow Lite Micro {c:david21} is the interpreter-based runtime that the PulmoScan firmware design '
        'targets; its tensor arena determines the memory figures in this report. Post-training integer quantisation {c:jacob18}, pruning and compression {c:han16} and efficient architectures with depth-wise separable '
        'convolutions {c:howard17} are the standard tools for shrinking a model, and are the candidate routes for the compact PulmoScan variants.',
        'In respiratory acoustics only two of the forty papers reviewed address such a target. Acharya and Basu {c:acharya20} reduce weight memory by quantisation for a wearable; Abadade et al. {c:abadade24} compare a custom '
        'CNN, an Edge Impulse CNN and an LSTM on MFCC features for low-power devices and report 96 % accuracy with 97 % precision, recall and F1 on a public lung-sound dataset that they do not name. '
        'Neither gives latency, memory in kilobytes or energy, so there is no published figure against which an ESP32-S3 measurement could be compared.',
        'Wearable pulse oximetry rests on photoplethysmography (PPG): light of two wavelengths is transmitted through or reflected from tissue and the pulsatile component of each is related to arterial oxygen saturation '
        '{c:allen07, tamura14}. The MAX30102 used in PulmoScan is a reflective red/infra-red PPG sensor of this type. Its SpO₂ estimate is an empirical ratio-of-ratios relation that must be calibrated against a reference oximeter – '
        'a calibration this project has not performed.')

    # ------------------------------------------------------------------ 2.6b cross-cutting themes
    r.h(2, 'Cross-cutting themes in the literature')
    r.h(3, 'Signal representations')
    r.paras(
        'Almost all recent systems convert the audio to a time-frequency image. The mel spectrogram, which warps frequency to approximate auditory perception, is the most common; its relative, the mel-frequency cepstral coefficient (MFCC) representation of '
        'Davis and Mermelstein {c:davis80}, compresses the spectrum further and dominates the classical and the TinyML literature {c:abadade24, bardou18}. Other representations are used to capture transients and tones better: wavelet and scalogram '
        'images {c:shuvo20, pham20}, the tunable-Q wavelet transform combined with several STFT resolutions {c:li21}, and parallel MFCC and mel paths {c:xu21}. Hershey et al. {c:hershey17} evaluated image-classification architectures, including ResNet {c:he16}, on log-mel spectrograms for large-scale audio classification '
        'and found them effective, which is the basis of the pre-trained systems discussed above.',
        'The choice of window is a recurring but rarely discussed design decision. Crackles last 5\u2013100 ms and want fine time resolution; wheezes are tonal and want long windows and fine frequency resolution; and a respiratory cycle lasts about 2.7 s on average. '
        'The popular recipes crop or pad every cycle to a fixed length \u2013 RespireNet {c:gairola21} describes blank-region clipping and smart padding for exactly this reason. PulmoScan\u2019s own experience (Section {ref:own|sec_ml}) shows how costly a careless crop can be: '
        'a 1 s window discarded 62 % of the audio.')
    r.h(3, 'Learning from small, imbalanced data')
    r.paras(
        'ICBHI is small (a few thousand cycles) and imbalanced (Normal is more than half of the cycles, Both about 7 %). The literature answers with four families of methods. **Re-weighting and re-sampling**, including focal loss {c:lin20}, shift the operating point towards sensitivity '
        'at the cost of specificity, which is visible in the Se/Sp balance of the results above. **Augmentation** \u2013 time stretch, pitch shift, noise, mixup, SpecAugment {c:park19}, representation-level augmentation {c:kim24rep} and generated sound {c:kim23aft} \u2013 helps '
        'when it is applied carefully and fails when it creates near-duplicates or out-of-distribution artefacts. **Multitask learning** {c:caruana97} uses the diagnosis label as a regulariser, as PulmoScan does. **Pre-training** on large corpora is by far the most effective '
        'remedy {c:kong20, gong21, zhang24} but is incompatible with a microcontroller budget unless the large model is used only as a teacher {c:hinton15}.')
    r.h(3, 'Domain shift between recording devices')
    r.para('ICBHI was recorded with several stethoscopes and microphones, and the device is a nuisance variable that a network can learn instead of the pathology. Several methods address it explicitly: device-specific fine-tuning {c:gairola21}, spectrum correction and co-tuning {c:nguyen22}, '
           'metadata-aware contrastive pre-training {c:moummad23, kim24sg} and metadata as text {c:kim24bts}; typical gains are two to five points. PulmoScan faces a harder version of the problem because its own device will differ from every ICBHI device; the plan to collect labelled sessions on the SD card and the '
           'dashboard (Chapter 3) is the practical response, and the coupler-response measure HM-6 is the instrument for quantifying the difference.')
    r.h(3, 'Evaluation practice and its pitfalls')
    r.para('Three pitfalls recur. **Metric:** early studies report plain accuracy on a majority-heavy set, which cannot be compared with the Score and hides class collapse. **Split:** random or stratified splits put cycles of the same patient on both sides, so a network can learn the patient\u2019s chest, '
           'microphone and room; the official ICBHI split is patient-independent, but many repositories do not use it. **Variance:** only two of the 40 papers {c:bae23, kim24bts} report a spread over seeds, although differences of one or two points \u2013 the size of most claimed improvements \u2013 are within seed noise on a data set this small. '
           'The project\u2019s own baseline varied by 17 points between three seeds (Chapter 4). These pitfalls motivated the evaluation rules adopted in Section {ref:own|sec_ml}.')

    # ------------------------------------------------------------------ 2.7 table
    r.h(2, 'Comparison of the 40 reviewed papers')
    r.para('Table {ref:own|t40} lists the forty papers in chronological order with the method, the headline result and the pre-training used. Values are as recorded in the review; '
           '*n.r.* = not reported in the sources checked. Only entries with Se, Sp and Score on the official split are numerically comparable (Table {ref:T9|Table 9.2}). '
           'The editable table with all seventeen columns (dataset, split, features, backbone, size, platform and the consequence for PulmoScan’s measurements) is delivered as a separate spreadsheet (Task09_Half_Pyramid_Comparison_Table.xlsx).')
    rows = [['Ref.', 'Authors, venue', 'Year', 'Method', 'Reported result [%]', 'Pre-training']]
    for key, row in zip(KEY40, T9.R):
        rows.append([r.cite([key]), row['author'], str(row['year']), row['method'], _result(row), row['pre'] if row['pre'] not in ('n.r.', '') else 'n.r.'])
    r.table(rows, caption='The 40 reviewed papers in chronological order', old='t40', widths=[0.4, 1.35, 0.4, 2.0, 1.5, 0.85])

    r.para('The findings recorded for each paper and what each paper implies for PulmoScan\u2019s measurements are given in {ref:own|t40c}. The task identifiers (SM-n, HM-n) refer to the test protocol of Chapter 3.')
    rows2 = [['Ref.', 'Finding recorded in the review', 'What it tells PulmoScan to measure']]
    for key, row in zip(KEY40, T9.R):
        rows2.append([r.cite([key]), row['findings'], row['use'] or '\u2013'])
    r.table(rows2, caption='Findings of each reviewed paper and their implication for PulmoScan', old='t40c', widths=[0.4, 3.2, 2.9])

    r.figure(F.lit_year_fig(), 'Official-split Score of the 18 papers that report it, by year of publication and pre-training; the star is PulmoScan Arm B (validation).', old='lit_year', width=5.9)
    r.para('{ref:own|lit_year} shows the progress of the field and the position of PulmoScan: from-scratch systems have stayed between 47 and 57 % since 2019, while pre-trained systems moved from 55 to 63.5 % between 2021 and 2024. '
           'The papers can be grouped by what they contribute (Table {ref:own|themes}).')
    r.table([
        ['Theme', 'Papers', 'Main lesson for PulmoScan'],
        ['Reviews, datasets and benchmarks', '{c:pramono17, rocha19, hsu21, zhang24}', 'Use the public benchmark and its official split; domain shift between data sets is real'],
        ['Challenge-era baselines (accuracy metrics)', '{c:serbes18, jakovljevic18, chambres18}', 'Accuracy is not the Score; they set the floor of the field'],
        ['Early CNN and RNN studies', '{c:aykanat17, bardou18, kochetov18, messner18, perna19}', 'Learned features beat handcrafted ones; event-level metrics suit crackles; protocol quality varies'],
        ['From-scratch official-split systems', '{c:ma19, yang20, ma20, pham21, li21, xu21, ren22, chang22}', 'The 47\u201357 % band that PulmoScan competes in; Se/Sp balance differs widely'],
        ['Other protocols and disease-level tasks', '{c:demir20, shuvo20, ngo20, pham20}', 'Accuracies of 65\u201399 % are not comparable with the Score'],
        ['Pre-trained CNNs and device-aware tuning', '{c:gairola21, wang22, pham22, nguyen22, moummad23}', 'Device-specific tuning and augmentation give two to five points'],
        ['Audio transformers and contrastive methods', '{c:gong21, bae23, kim23aft, kim24sg, kim24rep, kim24bts, he24, isik25}', 'Best published scores (61\u201364 %), at \u2265 87 M parameters; reference and teacher, not a deployable model'],
        ['General audio and foundation models', '{c:kong20, zhang24}', 'In-domain pre-training beats generic pre-training; candidate teachers'],
        ['Wearable and edge studies', '{c:acharya20, abadade24}', 'The only studies with a low-power target; neither reports latency, memory in kB or energy'],
    ], caption='The 40 papers grouped by theme', old='themes', widths=[1.7, 2.2, 2.6])

    r.h(3, 'Critical appraisal of the studies closest to PulmoScan')
    r.bullets([
        '**Acharya and Basu {c:acharya20}** are the closest to the PulmoScan goal: a CNN\u2013RNN on mel spectrograms for a wearable, patient-specific tuning (66.31 % rising to 71.81 %), and local log quantisation with about four-fold memory saving. '
        'Strengths: deployment awareness and personalisation. Limits for comparison: an author-defined protocol (not the official split), no latency, no kilobyte figure, no energy figure, platform not named.',
        '**Abadade et al. {c:abadade24}** target low-power devices with a custom CNN on MFCC features (96 % accuracy, 97 % precision/recall/F1), but the data set is not named, the task appears to be disease-level and no hardware, latency or memory figure is given; the result is not comparable with sound-event Scores.',
        '**Gairola et al. {c:gairola21}** show how much a data-specific trick can give: blank-region clipping, smart padding and concatenation augmentation lifted an ImageNet ResNet34 by 2.2 points to 56.20 %. Their device-specific fine-tuning is the model for PulmoScan\u2019s planned device corpus; their padding logic echoes the window defect found here.',
        '**Bae et al. {c:bae23} and Kim et al. {c:kim24bts}** set the state of the art with verified protocols and seed spreads (62.37 \u00b1 0.61 % and 63.54 \u00b1 0.80 %, five runs). They are the right target for a future teacher model; they also show that metadata (device, site) is a useful input, which the PulmoScan session format records.',
        '**Ma et al. {c:ma19, ma20} and Yang et al. {c:yang20}** are from-scratch ResNet variants that look acceptable on specificity but have low sensitivity (17.8\u201341.3 %); PulmoScan\u2019s own squeeze-and-excitation and mixup experiments failed in the same way, which supports the observation that added capacity over-fits on a few thousand cycles.',
        '**Xu et al. {c:xu21}** (ARSC-Net, 56.76 %) is the best from-scratch system with high sensitivity; its parallel MFCC and mel paths with channel-spatial attention cost more compute than PulmoScan can afford, but suggest a second spectral view as a cheap alternative.',
        '**Hsu et al. {c:hsu21} and Zhang et al. {c:zhang24}** matter as data: a second large database and a respiratory foundation model. PulmoScan\u2019s own attempt to merge HF_Lung_V1 into ICBHI failed with three strategies, which is evidence of the domain shift that those works describe.',
    ])

    r.h(3, 'Gap analysis against the requirements of PulmoScan')
    r.table([
        ['Requirement of PulmoScan', 'Covered in the literature?', 'Consequence'],
        ['Four-class sound classification on ICBHI with official Score', 'Yes, 18 papers', 'Direct numerical comparison is possible'],
        ['Patient-independent evaluation and seed spread', 'Partly; 2 papers report a spread', 'Adopt three seeds and a pre-registered rule'],
        ['Model small enough for a microcontroller (\u2264 600 kB, \u2264 100 MMAC)', 'No; one paper reports a \u2248 4\u00d7 memory saving', 'Measure size, MACs and arena for every candidate'],
        ['Real-time inference on the device (< 2 s per window)', 'No paper reports latency', 'Measure on the ESP32-S3 (HM-12); calculate until then'],
        ['Energy and battery life', 'No paper reports it', 'Measure current in each state (HM-7)'],
        ['Firmware features equal training features', 'Not discussed', 'Parity test between firmware and training pipeline (SM-6)'],
        ['Quality gate for noisy or empty recordings', 'Noise masking in one paper {c:kochetov18}', 'Gate on RMS, clipping and motion; reject before inference'],
        ['Effect of changing the recording device', 'Yes, as domain shift (2\u20135 points)', 'Collect device corpus; measure coupler response (HM-6)'],
    ], caption='Gap analysis: what the literature covers and what PulmoScan must measure itself', old='gap', widths=[2.5, 1.9, 2.1])

    r.h(3, 'Limits of this review')
    r.para('The review is a structured selection, not a systematic search with a registered protocol: forty papers were chosen for relevance to the project, and relevant studies may be missing. Numbers were taken from abstracts and from comparison tables of later papers rather than recomputed, three entries '
           '({c:serbes18, jakovljevic18, chambres18}) are quoted second-hand, and a few bibliographic entries could be completed only from the publisher record. The comparison is therefore indicative; its use in Chapter 4 is accompanied by an explicit list of sources of error.')

    # ------------------------------------------------------------------ 2.8
    r.h(2, 'What the 40 papers report: the half-pyramid')
    r.para('Arranging the papers chronologically and adding columns in six tiers – basics, data, model, reported values, deployment, project use – shows how the amount of information reported has grown. Early '
           'papers fill only the left tiers; later papers fill more, so the filled area forms a staircase ({ref:T9|Fig. 9-1}).')
    b = S.body('T9', 'The half-pyramid: what the papers report', 'Comparable values and where PulmoScan stands')
    r.render(b, base=4, tag='T9')

    # ------------------------------------------------------------------ 2.9
    r.h(2, 'Comparable values and the position of PulmoScan')
    b = S.body('T9', 'Comparable values and where PulmoScan stands', 'What to measure in PulmoScan – decisions drawn from the table')
    r.render(b, base=4, tag='T9')
    r.para('Table {ref:T9|Table 9.2} is the numerical basis for the comparison in Chapter 4: of the 40 papers, 18 report Se, Sp and Score on the official split (6 from scratch, 10 pre-trained and 2 with pre-training not reported).')

    # ------------------------------------------------------------------ 2.10
    r.h(2, 'Research gap and choice of performance measures')
    r.paras(
        'Three gaps follow from the review. **(1) Edge feasibility is unmeasured.** No paper reports latency or energy on a device, and nine report any size or compute figure at all; none gives MACs. '
        'Whether a four-class ICBHI classifier can run in real time on a microcontroller is therefore an open engineering question that has to be answered by measurement. **(2) Statistical '
        'practice is thin.** Only two papers report spread over seeds; PulmoScan’s own baseline varied by 17 points between seeds. **(3) Protocol quality varies.** Accuracies above 95 % come from disease-level '
        'tasks or from splits that are not patient-independent, and cannot serve as a target.',
        'These gaps determine what this project measures. The decisions drawn from the table are collected in {ref:T9|Table 9.3}: the official Score together with Se, Sp and per-class recall; mean ± SD over at least three seeds; '
        'an explicit patient-leakage check; model size, parameters, MMAC and activation memory; latency per window and energy on the target; the quantisation loss; the domain-shift effect of changing the recording device; and '
        'the noise floor of the acquisition chain. Each is turned into a numbered measure with equipment, input, number of trials and acceptance limit in the test protocol of Chapter 3.')
    b = S.body('T9', 'What to measure in PulmoScan – decisions drawn from the table', 'Reference list (40 papers)')
    r.render(b, base=4, tag='T9')

    r.h(2, 'Summary of the survey')
    r.bullets([
        'On the official four-class task, from-scratch systems reach 47.0–56.8 % and pre-trained systems 55.3–63.5 %; the transformers that lead the table need tens of millions of parameters.',
        'The reported numbers are only comparable when the split, the metric and the unit of cross-validation are the same; the review therefore compares 18 official-split papers and treats the rest as context.',
        'No published study measures latency, memory or energy of a lung-sound classifier on a microcontroller – the gap that PulmoScan’s hardware-oriented measures address.',
        'Device shift, class imbalance and validation optimism are recurring themes; they motivate the patient-level split, the official metric and the pre-registered test protocol used in this project.',
    ])
