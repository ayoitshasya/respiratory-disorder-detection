"""Task 9 - 40-paper comparison data (respiratory / lung-sound classification, ICBHI-centred).
Values are copied only from sources I could read (arXiv/PMC/publisher abstracts and the published comparison tables in Bae 2023 and Kim 2024).
'n.r.' = not reported in the sources I checked (verify in the full paper before citing); 'n/a' = not applicable (review / dataset / generic audio).
Rows are in chronological order, so later rows fill more columns - the half-pyramid."""

NR, NA = "n.r.", "n/a"

# column keys in table order
COLS = [("no", "No.", "basics"), ("author", "Author(s), venue", "basics"), ("year", "Year", "basics"), ("method", "Method", "basics"), ("findings", "Findings", "basics"),
        ("data", "Dataset / task", "data"), ("split", "Split / protocol", "data"),
        ("feat", "Input features", "model"), ("model", "Model / backbone", "model"), ("pre", "Pre-training", "model"),
        ("se", "Se [%]", "values"), ("sp", "Sp [%]", "values"), ("score", "Score [%]", "values"), ("other", "Other reported value (unit)", "values"),
        ("size", "Size / compute", "deploy"), ("plat", "Platform", "deploy"), ("use", "What it tells me to measure in PulmoScan", "project")]

R = []


def row(author, year, method, findings, data=NR, split=NR, feat=NR, model=NR, pre=NR, se=NR, sp=NR, score=NR, other=NR, size=NR, plat=NR, use="", flags=None):
    R.append(dict(author=author, year=year, method=method, findings=findings, data=data, split=split, feat=feat, model=model, pre=pre, se=se, sp=sp, score=score,
                  other=other, size=size, plat=plat, use=use, flags=flags or {}))


ICBHI = "ICBHI 2017, 4-class cycles"
OFF = "official 60/40, patient-independent"
IN, AS = "ImageNet", "AudioSet"

row("Pramono, Bowyer, Rodriguez-Villegas – PLoS ONE", 2017, "Systematic review of automatic adventitious-sound detection/classification (Scopus + IEEE Xplore, 1938–2016).",
    "77 articles reviewed (secondary summary); no standardised approach or comparison had been established.", data="review", split=NA, feat=NA, model=NA, pre=NA, se=NA, sp=NA, score=NA, other=NA, size=NA, plat=NA,
    use="Report on a public dataset with a standard metric (SM-1); state split rules (SM-5).", flags=dict(review=True))
row("Aykanat, Kılıç, Kurt, Saryal – EURASIP J. Image Video Process.", 2017, "CNN on lung-sound spectrogram images (electronic-stethoscope recordings).",
    "Early CNN-on-spectrogram study; numeric results not retrieved.", use="Spectrogram-image CNN is the baseline idea PulmoScan inherits."
    )
row("Serbes, Ulukaya, Kahya – ICBHI-challenge chapter (IFMBE)", 2018, "Spectral-analysis pre-processing + classifier for the ICBHI challenge.",
    "Accuracy 57.88 % as quoted by Demir et al. (2020).", data=ICBHI, other="Accuracy 57.88 %", use="Early accuracy figures are not comparable with the Score; report Se/Sp (SM-1).", flags=dict(acc=True))
row("Jakovljević, Lončar-Turukalo – ICBHI-challenge chapter (IFMBE)", 2018, "Hidden-Markov-model based respiratory sound classification.",
    "Accuracy 39.56 % as quoted by Demir et al. (2020) – lowest of the challenge-era baselines.", data=ICBHI, other="Accuracy 39.56 %", use="Floor reference: report the all-Normal floor (SM-1).", flags=dict(acc=True))
row("Chambres, Hanna, Desainte-Catherine – CBMI", 2018, "Automatic detection of patients with respiratory disease from lung-sound analysis.",
    "Accuracy 49.62 % as quoted by Demir et al. (2020).", data=ICBHI, other="Accuracy 49.62 %", use="As above.", flags=dict(acc=True))
row("Bardou, Zhang, Ahmad – Artif. Intell. Med.", 2018, "CNN compared with handcrafted features (MFCC statistics; local binary patterns of spectrograms).",
    "CNN outperformed the handcrafted-feature approaches (numbers not retrieved).", feat="spectrogram vs MFCC / LBP", model="CNN", use="Justifies a learned front end; measure it against an MFCC baseline (SM-1/SM-2).")
row("Kochetov, Putin, Balashov, Filchenkov, Shalyto – ICANN", 2018, "Noise-masking RNN: attention network marks noisy frames, RNN classifies 4 classes.",
    "Reported Score 65.7 % (secondary source; 80/20 split, no official-split score). Noise labels are not in ICBHI metadata → reproducibility concerns.", data=ICBHI, split="80/20 (per secondary source)",
    model="attention + RNN", score="65.7 (unverified)", use="Treat non-official splits as non-comparable; keep split rule in every report (SM-1, SM-5).", flags=dict(score=True))
row("Messner et al. – EMBC", 2018, "Spectral features + deep bidirectional GRU for crackle and breathing-phase event detection.",
    "Event-based F1 ≈ 86 % (breath phase) and ≈ 72 % (crackles); robust to noise, bowel and heart sounds.", data="IPF-patient trial recordings (not ICBHI)", feat="spectral features", model="BiGRU",
    other="F1 ≈ 72 % crackle, ≈ 86 % phase", use="Event-level metrics suit crackles (5–100 ms); consider a short-window channel (Task 14 PoC A).", flags=dict(f1=True))
row("Rocha et al. – Physiol. Meas.", 2019, "Open-access respiratory sound database built for the ICBHI 2017 challenge.",
    "920 recordings from 126 participants (6,898 cycles per Demir); public, patient and device metadata.", data="ICBHI database", split=NA, feat=NA, model=NA, pre=NA, se=NA, sp=NA, score=NA, other="920 rec., 126 subjects", size=NA, plat=NA,
    use="PulmoScan uses a 5,319-cycle / 101-patient subset: document the selection rule.", flags=dict(dataset=True))
row("Ma et al. – BioCAS (LungBRN)", 2019, "Bi-ResNet deep network for a smart digital stethoscope.", "Score 50.16 %; low sensitivity (31 %).", data=ICBHI, split=OFF, model="bi-ResNet", pre="none",
    se="31.12", sp="69.20", score="50.16", use="Low-Se models look acceptable on Sp – always report Se and Sp.", flags=dict(official=True, score=True, patient=True))
row("Perna, Tagarelli – CBMS (Deep auscultation)", 2019, "LSTM-based RNN predicting respiratory anomalies and diseases.",
    "Authors report outperforming competitors; a benchmark aggregator lists ≈ 99 % disease accuracy – protocol not verified, treat as not comparable.", data="ICBHI (anomaly + pathology tasks)", model="RNN (LSTM)", other="≈ 99 % disease acc. (unverified)",
    use="Very high accuracies need leakage checks (SM-5); Sem 7 brief §10 shows how.", flags=dict(acc=True))
row("Demir, Sengur, Bajaj – Health Inf. Sci. Syst.", 2020, "STFT spectrogram (224×224) → VGG-16 fc6 features (4,096) → cubic SVM; and fine-tuned VGG-16.",
    "65.5 % (VGG-16 + SVM), 63.09 % (fine-tune); AlexNet 60.5/61.23; ResNet-50 59.10/60.05. Ten-fold CV – fold unit not stated (leakage possible).", data=ICBHI + ", 6,898 cycles", split="10-fold CV (patient grouping n.r.)",
    feat="STFT spectrogram image", model="VGG-16 / AlexNet / ResNet-50", pre=IN, other="Accuracy 65.5 %", use="Compare with accuracy only if the fold unit is patients; use Score otherwise (SM-1).", flags=dict(acc=True))
row("Acharya, Basu – IEEE TBioCAS", 2020, "CNN–RNN on mel spectrograms; patient-specific tuning; local log quantisation of weights.",
    "Score 66.31 % (4-class, authors’ protocol); 71.81 % after patient-specific retraining (leave-one-out); ≈ 4× memory saving with no loss.", data=ICBHI, split="authors’ protocol (not official)", feat="mel spectrogram", model="CNN + RNN",
    score="66.31", other="71.81 % with patient tuning", size="≈ 4× smaller (quantised)", plat="wearable target (not named)", use="Closest to PulmoScan: measure memory (SM-8) and test patient-specific tuning later.", flags=dict(score=True, size=True, embedded=True))
row("Yang et al. – Interspeech (SE+SA ResNet)", 2020, "Attentive residual network with squeeze-excitation and self-attention.", "Sp 81 % but Se only 18 % – the Score hides the imbalance.", data=ICBHI, split=OFF,
    model="ResNet18 + SE + SA", pre="none", se="17.84", sp="81.25", score="49.55", use="Se/Sp trade-off visible only when both reported; Sem 7 SE blocks also hurt (Exp 1).", flags=dict(official=True, score=True, patient=True))
row("Ma et al. – Interspeech (LungRN+NL)", 2020, "ResNet with non-local blocks and mixup augmentation.", "Score 52.26 %; more balanced Se/Sp than LungBRN.", data=ICBHI, split=OFF, model="ResNet-NL", pre="none",
    se="41.32", sp="63.20", score="52.26", use="Mixup failed in Sem 7 (ResNet+mixup collapsed): check on 192 frames.", flags=dict(official=True, score=True, patient=True))
row("Shuvo et al. – arXiv (lightweight CNN)", 2020, "EMD-CWT hybrid scalogram + lightweight CNN.", "99.20 % (ternary chronic) and 99.05 % (6-class pathological) weighted accuracy; +0.52/+1.77 over VGG16.",
    data="ICBHI, disease-level tasks", split="patient-independent train/val", feat="EMD + CWT scalogram", model="lightweight CNN", other="Weighted acc. 99.20 / 99.05 %", size="params n.r. (‘lightweight’)",
    use="Disease-level tasks are easier than sound-event Score; do not compare directly.", flags=dict(acc=True, patient=True))
row("Ngo et al. – arXiv", 2020, "Ensemble of C-DNN and autoencoder networks on spectrograms for 4-class anomaly cycles.", "Average score 0.49, harmonic score 0.42.", data=ICBHI, feat="spectrogram", model="C-DNN + AE ensemble",
    other="AS 0.49 / HS 0.42 (0–1)", use="Challenge-style AS/HS differ from Se/Sp averages – convert before comparing.", flags=dict(score=True))
row("Pham, Phan, King, Mertins, McLoughlin – EMBC/arXiv", 2020, "Inception-based network with multi-spectrogram ensemble (scalogram, gammatonegram).", "Anomaly task AS/HS 0.53/0.45; disease task 0.87/0.85 (abstract).",
    data=ICBHI + " + disease task", feat="scalogram, gammatonegram", model="Inception ensemble", other="AS/HS 0.53/0.45 (0–1)", use="Multi-view spectrograms helped here and in Sem 7 (Exp 5).", flags=dict(score=True))
row("Kong et al. – IEEE/ACM TASLP (PANNs)", 2020, "Large-scale pre-trained audio neural networks (CNN6/10/14, Wavegram-Logmel-CNN).", "Best PANN reaches mAP 0.439 on AudioSet tagging; transfers to other audio tasks.",
    data="AudioSet (generic audio)", split=NA, feat="log-mel / waveform", model="CNN14 etc.", pre=AS, other="mAP 0.439", size="tens of millions of parameters", use="Powerful but too large for an ESP32-S3; use as teacher only (distillation, Exp 4).", flags=dict(size=True))
row("Pham et al. – IEEE JBHI (CNN-MoE)", 2021, "Mixture-of-experts of CNNs for respiratory anomaly and lung-disease detection.", "4-class Score 47.00 % (Se 21.5); 2-class Score 54.10 %.", data=ICBHI, split=OFF,
    model="C-DNN mixture of experts", pre="none", se="21.50", sp="72.40", score="47.00", other="2-class Score 54.10 %", use="Low Se again; report per-class recall (SM-3).", flags=dict(official=True, score=True, patient=True))
row("Gairola et al. – EMBC (RespireNet)", 2021, "ImageNet ResNet34 with device-specific fine-tuning, concatenation augmentation, blank-region clipping, smart padding.",
    "Score 56.20 % (+2.2 points over previous best); ablation of each trick.", data=ICBHI, split=OFF, feat="mel spectrogram", model="ResNet34", pre=IN, se="40.10", sp="72.30", score="56.20",
    use="Device-specific tuning is the domain-shift remedy PulmoScan plans with its SD corpus.", flags=dict(official=True, score=True, patient=True))
row("Li et al. – Physiol. Meas. (LungAttn)", 2021, "ResNet with attention convolution; dual TQWT + triple STFT multi-channel spectrogram.", "Score 53.90 %.", data=ICBHI, split=OFF,
    feat="dual TQWT + triple STFT", model="ResNet + attention", pre="none", se="36.36", sp="71.44", score="53.90", use="Multi-channel inputs cost compute: measure MMAC (SM-8).", flags=dict(official=True, score=True, patient=True))
row("Xu et al. – IEEE BIBM (ARSC-Net)", 2021, "Parallel paths with channel-spatial attention on MFCC and mel inputs.", "Score 56.76 % with a comparatively high Se (46 %).", data=ICBHI, split=OFF,
    feat="MFCC + mel", model="bi-ResNet + attention", pre="none", se="46.38", sp="67.13", score="56.76", use="From-scratch CNNs reach 53–57 %: PulmoScan’s 53.9 % is inside this band.", flags=dict(official=True, score=True, patient=True))
row("Hsu et al. – PLoS ONE (HF_Lung_V1)", 2021, "Open database (9,765 × 15 s files) and benchmark of 8 RNN variants for breath phase and adventitious sounds.",
    "GRU > LSTM in most tasks; bidirectional > unidirectional; adding a CNN helps continuous-adventitious-sound detection.", data="HF_Lung_V1 (own database)", split="database split (n.r.)", feat="spectral", model="LSTM/GRU/BiRNN ± CNN",
    other="F1, AUC (values n.r.)", use="Cross-dataset merge with ICBHI failed in Sem 7 (Exp 2): measure domain shift explicitly.", flags=dict(f1=True, dataset=True))
row("Gong, Chung, Glass – Interspeech (AST)", 2021, "Audio Spectrogram Transformer: patch embedding of spectrograms, ImageNet-initialised, AudioSet fine-tuned.", "AudioSet mAP 0.485; ESC-50 95.6 %; Speech Commands v2 98.1 % (as reported by the authors).",
    data="AudioSet, ESC-50, Speech Commands", feat="log-mel patches", model="AST (ViT-style)", pre="ImageNet + AudioSet", other="mAP 0.485", size="≈ 87 M parameters", use="Backbone behind the 59–63 % ICBHI results; not deployable on-device.", flags=dict(size=True))
row("Ren, Nguyen, Nejdl – ICASSP (prototype learning)", 2022, "Prototype layer with generated exemplars for interpretable respiratory-sound analysis.", "Score 50.37 %; explanations by exemplar samples.",
    data=ICBHI, split=OFF, model="CNN8 + prototype layer", se="27.78", sp="72.96", score="50.37", use="Interpretability is useful for clinicians; not a Score gain.", flags=dict(official=True, score=True, patient=True))
row("Chang, Ren, Nguyen, Nejdl, Schuller – Interspeech", 2022, "Dilated convolutions in CNN8 / ResNet; example-based explanations with adversarial attacks.", "CNN8-dilated 52.89 %; ResNet-dilated 51.02 % (Se 51.8 %, Sp 50.2 %).",
    data=ICBHI, split=OFF, model="CNN8-dilated / ResNet-dilated", se="35.85", sp="69.92", score="52.89", other="ResNet-dil. 51.02 %", use="Dilation widens the receptive field – an alternative to longer windows (192 frames).", flags=dict(official=True, score=True, patient=True))
row("Wang, Wang – ICASSP (domain-transfer ‘Splice’ augmentation)", 2022, "Domain-transfer based data augmentation for respiratory classification; ResNeSt backbone.", "Score 55.30 %.",
    data=ICBHI, split=OFF, model="ResNeSt", pre=IN, se="40.20", sp="70.40", score="55.30", use="Augmentation across devices is one answer to device shift (PulmoScan: SD corpus instead).", flags=dict(official=True, score=True, patient=True))
row("Pham et al. – EMBC (late fusion)", 2022, "Late fusion of inception-based and transfer-learning (VGG14) frameworks.", "Score 57.30 % (Sp 85.6 %, Se 30.0 %).", data=ICBHI, split=OFF, model="Inception-03 + VGG14", pre=IN,
    se="30.00", sp="85.60", score="57.30", use="Ensembling helped here (+5 pts in Sem 7, Exp 6) – but costs compute on-device.", flags=dict(official=True, score=True, patient=True))
row("Nguyen, Pernkopf – IEEE TBME (co-tuning)", 2022, "ResNet50 fine-tuning with co-tuning and stochastic normalisation, time/time-frequency augmentation, spectrum correction for devices.",
    "Co-tuning 58.29 %; StochNorm 57.63 %.", data=ICBHI, split=OFF, model="ResNet50", pre=IN, se="37.24", sp="79.34", score="58.29", other="StochNorm 57.63 %", use="Device-aware spectrum correction → measure coupler response (HM-6).", flags=dict(official=True, score=True, patient=True))
row("Moummad, Farrugia – WASPAA", 2023, "Supervised contrastive pre-training using metadata (device, location) on a CNN6.", "SCL 57.55 % vs 55.24 % without; metadata as supervision signal.", data=ICBHI, split=OFF,
    model="CNN6", pre=AS, se="39.15", sp="75.95", score="57.55", other="baseline 55.24 %", size="CNN6 ≈ 4.8 M params (n.r. in table)", use="Small backbone near the L1 budget – candidate teacher/student for PulmoScan.", flags=dict(official=True, score=True, patient=True))
row("Bae et al. – Interspeech (Patch-Mix CL)", 2023, "AST fine-tuning with Patch-Mix contrastive learning.", "Score 62.37 ± 0.61 % (5 runs); fine-tuning only: 59.55 %; new SOTA at the time.", data=ICBHI, split=OFF + " (explicit)",
    feat="log-mel patches", model="AST", pre=IN + " + " + AS, se="43.07 ± 2.80", sp="81.66 ± 3.83", score="62.37 ± 0.61", other="2-class Score 68.71 %", size="≈ 87 M params (AST)", use="Reports mean ± SD of 5 seeds – same as the 3-seed rule (SM-4).", flags=dict(official=True, score=True, patient=True, seeds=True, size=True))
row("Kim et al. – NeurIPS workshop (AFT)", 2023, "Adversarial fine-tuning with generated respiratory sound to address class imbalance.", "Score 61.79 % (Mixed-500 generated set).", data=ICBHI, split=OFF,
    model="AST", pre=IN + " + " + AS, se="42.86", sp="80.72", score="61.79", use="Synthetic data helped here after careful generation; Sem 7 synthetic attempts collapsed Normal recall.", flags=dict(official=True, score=True, patient=True))
row("Kim et al. – ICASSP (SG-SCL)", 2024, "Stethoscope-guided supervised contrastive learning for cross-device adaptation.", "Score 61.71 %.", data=ICBHI, split=OFF, model="AST", pre=IN + " + " + AS,
    se="43.55", sp="79.87", score="61.71", use="Cross-device adaptation = PulmoScan’s domain-shift problem (HM-6, SD corpus).", flags=dict(official=True, score=True, patient=True))
row("Kim et al. – EMBC (RepAugment)", 2024, "Input-agnostic representation-level augmentation.", "Score 61.51 % (Sp 82.5 %, Se 40.6 %).", data=ICBHI, split=OFF, model="AST", pre=IN + " + " + AS,
    se="40.55", sp="82.47", score="61.51", use="Augmenting in feature space avoids waveform-synthesis artefacts.", flags=dict(official=True, score=True, patient=True))
row("Kim et al. – Interspeech (BTS)", 2024, "Audio + metadata-as-text with CLAP (LAION-Audio-630K) – bridging text and sound.", "Score 63.54 ± 0.80 % (5 seeds); +1.17 over Patch-Mix.", data=ICBHI, split=OFF + " (explicit)",
    feat="mel + metadata text", model="CLAP", pre="LAION-Audio-630K", se="45.67 ± 2.66", sp="81.40 ± 2.57", score="63.54 ± 0.80", size="CLAP-scale encoder (n.r.)", use="Metadata (site, device) helps; PulmoScan can log device/site per session.", flags=dict(official=True, score=True, patient=True, seeds=True))
row("He, Yan, Ren, Bai, Jiang – ICASSP (MVST)", 2024, "Multi-view spectrogram transformer: patches of several sizes with gated fusion.", "Claims to outperform prior methods on ICBHI; numeric Score not retrieved.", data=ICBHI,
    feat="mel patches, multi-size", model="transformer (multi-view)", use="Multi-view echoes Sem 7 multi-resolution (Exp 5); measure the cost.", flags=dict())
row("Zhang, Xia et al. – NeurIPS D&B (OPERA)", 2024, "Open respiratory-acoustic foundation models pre-trained on 136 k samples (> 400 h); 19-task benchmark.", "Beats general-audio models on 16 of 19 tasks and on 10 of 12 unseen tasks.",
    data="136 k respiratory-audio samples, 19 tasks", split="benchmark protocol", model="3 foundation models", pre="respiratory audio", other="16/19 tasks won", size="large (n.r.)", use="Candidate teacher; shows pre-training on in-domain audio beats generic audio.", flags=dict(size=True))
row("Abadade, Benamar, Bagaa, Chaoui – Future Internet (TinyML)", 2024, "TinyML lung-disease classification: custom CNN vs Edge Impulse CNN vs LSTM, MFCC after band-pass, quantisation.", "Custom CNN best: 96 % accuracy, 97 % precision/recall/F1.",
    data="public lung-sound dataset (not named)", feat="band-pass + MFCC", model="custom CNN / LSTM", pre="none", other="Acc 96 %, P/R/F1 97 %", size="quantised (size n.r.)", plat="low-power devices (hardware n.r.)",
    use="Only edge-oriented paper found: yet no latency, memory or energy given – PulmoScan must measure them (HM-7, HM-12).", flags=dict(acc=True, size=True, embedded=True, f1=True))
row("Işık, Işık, Işık, Taylan – arXiv (geometry-aware optimisation)", 2025, "AST with sharpness-aware minimisation and weighted sampling.", "Reports Score 68.10 % (Se 68.31 %, Sp ≈ 67.9 % derived) – claimed SOTA; split not stated in abstract.",
    data=ICBHI, split="n.r. (check before comparing)", model="AST + SAM", pre=IN + " + " + AS, se="68.31", sp="≈ 67.9 (derived)", score="68.10", use="Unusually high Se: verify patient-independence before any comparison (SM-5).", flags=dict(score=True))

assert len(R) == 40, len(R)
for i, r in enumerate(R, 1):
    r["no"] = i

# project rows (not part of the 40)
P = [
    dict(no="P1", author="This project – Sem 6 reference (multitask CNN, 63 frames)", year=2026, method="4-block CNN + 2 heads, focal loss, hop 256, 63-frame crop.", findings="Macro 62.26 %; official 50.53 % (Brief §3.3); saved matrix gives official 41.96 % – reconcile (Task 14).",
         data="ICBHI subset: 5,319 cycles, 101 patients", split="patient-level 63/19/19 patients (54/15/31 % of cycles)", feat="log-mel 128×63", model="plain CNN (522,763 params)", pre="none", se="31.7 (saved matrix)", sp="52.2 (saved matrix)",
         score="50.53 (Brief) / 41.96 (matrix)", other="macro 62.26 %", size="534.5 kB int8; 107 MMAC", plat="PC (Colab)", use="Baseline to beat; always report official Score (SM-1)."),
    dict(no="P2", author="This project – Arm B, 192 frames, 3 seeds (Sem 7)", year=2026, method="Same CNN, analysis window extended 63 → 192 frames.", findings="Official 53.86 ± 0.34 %, macro 63.26 ± 1.36 % (validation); seed SD down from 7.07 to 0.34.",
         data="ICBHI subset", split="patient-level; test split untouched", feat="log-mel 128×192", model="plain CNN (522,763 params)", pre="none", se=NR, sp=NR, score="53.86 ± 0.34", other="macro 63.26 ± 1.36 %", size="534.5 kB int8; 346.9 MMAC; arena ≈ 960 kB", plat="PC; ESP32-S3 target (not yet run)",
         use="Needs SM-1 on test; Se and Sp to be recorded; MMAC too high for real time (Task 14)."),
    dict(no="P3", author="This project – candidate L1 (half width)", year=2026, method="Half-width CNN for the ESP32-S3.", findings="131,851 params; 88.5 MMAC; 144 kB int8; untrained – accuracy unknown.", data="ICBHI subset", split="to be trained, 3 seeds",
         feat="log-mel 128×192", model="CNN width ×0.5", pre="none", se=NR, sp=NR, score="n.r. (not trained)", other="–", size="144 kB int8; 88.5 MMAC; arena 480 kB", plat="ESP32-S3-N16R8 (planned)", use="Train and evaluate with SM-1…SM-4; measure latency (HM-12)."),
]

# fields counted for the coverage analysis (key, label)
COV = [("method", "Method"), ("findings", "Findings"), ("data", "Dataset"), ("split", "Split"), ("feat", "Features"), ("model", "Backbone"), ("pre", "Pre-train"),
       ("se", "Se"), ("sp", "Sp"), ("score", "Score"), ("other", "Other value"), ("size", "Size / compute"), ("plat", "Platform")]


def reported(v):
    s = str(v).strip().lower()
    return s not in ("n.r.", "n/a", "", "review", "-", "–")
