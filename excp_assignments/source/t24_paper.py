"""Tasks 24 and 29 - IEEE-format paper.

    python t24_paper.py manuscript            -> Task24_IEEE_Manuscript.docx/.pdf      (preprint-ready manuscript)
    python t24_paper.py final [--doi 10.xxxx] -> Task29_IEEE_Paper_Final.docx/.pdf     (focused final paper; DOI line filled when given)

Numbers come from logs/t22_results.json (Task 21 raw data) and the Sem 7 brief (quoted values are marked as such in the text)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa
import numpy as np
import re
import statistics as st
from ieee_lib import IEEE
from refs import Cite
import t09_data as T
import tools_render

ap = argparse.ArgumentParser()
ap.add_argument("variant", choices=["manuscript", "final"])
ap.add_argument("--doi", default="")
args = ap.parse_args()
FULL = args.variant == "manuscript"

R = jload(LOGS + r"\t22_results.json")
clf, bud, api, inv, sm6, dsp, tfp, ui = R["clf"], R["budget"], R["api"], R["invalid"], R["sm6"], R["dsp"], R["tflite_pc"], R["ui"]
B, L1, L2 = (bud["models"][k] for k in ("B 192f  (Rev A, adopted)", "L1 192f width x0.5", "L2 192f width x0.5, separable conv"))
cite = Cite()
plt = mpl()
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5})


def fnum(x):
    m = re.match(r"\s*([\d.]+)", str(x))
    return float(m.group(1)) if m else None


rows_lit = [r for r in T.R if r["flags"].get("official") and fnum(r["score"])]
scratch = [r for r in rows_lit if r["pre"] == "none"]
pre = [r for r in rows_lit if r["pre"] not in ("none", "n.r.")]
ARM_A, ARM_B = 46.65, 53.86
SP_B = 64.0
SE_B = 2 * ARM_B - SP_B

# ================================================================== figures (3.4 in wide)
W = 3.4
fig, ax = plt.subplots(figsize=(W, 2.35))
ax.axis("off")
ax.set_xlim(0, 10)
ax.set_ylim(0, 7.2)
boxes = [(0.1, 5.4, 4.5, 1.5, "Chest sound\nMEMS mic (I²S, 16 kHz)\n[simulated in this work]", "#fff0b3"),
         (5.3, 5.4, 4.6, 1.5, "C firmware core (PC-tested)\nquality gate → filtfilt 100–2000 Hz\n→ log-mel 128×192 → int8", "#d4edda"),
         (5.3, 3.3, 4.6, 1.5, "CNN (int8 TFLite)\n3 windows, 50 % overlap\nmean softmax → class", "#f8d7da"),
         (0.1, 3.3, 4.5, 1.5, "microSD session\nrec.wav + meta.json\n(+ SpO₂, HR, motion)", "#fff0b3"),
         (0.1, 1.2, 4.5, 1.5, "Flask backend\nvalidate · SHA-256 · SQLite", "#d4edda"),
         (5.3, 1.2, 4.6, 1.5, "React dashboard\nAnalyse · Sessions · labels", "#d4edda")]
for x, y, w, h, t, c in boxes:
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="#555", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=5.8)
for (x0, y0, x1, y1) in ((4.6, 6.15, 5.3, 6.15), (7.6, 5.4, 7.6, 4.8), (5.3, 4.05, 4.6, 4.05), (2.35, 3.3, 2.35, 2.7), (4.6, 1.95, 5.3, 1.95)):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.9, color="#333"))
ax.text(5, 0.4, "green: real code run on a PC · amber: simulated stand-in · red: model with random weights", ha="center", fontsize=5.5, color="#444")
fig.savefig(A + r"\fig24_1_pipeline.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

fig, ax = plt.subplots(figsize=(W, 2.0))
ax.bar([0, 1], [ARM_A, ARM_B], yerr=[7.07, 0.34], color=[C4, C1], width=0.5, capsize=3, edgecolor="white")
ax.scatter([-0.08, 0, 0.08], [54.12, 48.67, 37.16], s=10, color="white", edgecolor="#1a1a19", zorder=4, linewidth=0.7)
ax.axhline(50, color="#52514e", ls="--", lw=0.8)
ax.text(1.42, 50.8, "50 % floor", ha="right", fontsize=6, color="#52514e")
ax.set_xticks([0, 1])
ax.set_xticklabels(["63 frames (1.0 s)\nArm A", "192 frames (3.1 s)\nArm B"])
ax.set_ylabel("official score [%]")
ax.set_ylim(0, 65)
ax.set_xlim(-0.5, 1.5)
ax.grid(axis="x", visible=False)
for x, v in ((0, ARM_A), (1, ARM_B)):
    ax.text(x + 0.3, 3, f"{v:.1f}", fontsize=7, color="white" if False else "#1a1a19", fontweight="bold")
fig.savefig(A + r"\fig24_2_window.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

fig, ax = plt.subplots(figsize=(W, 2.6))
xs = np.linspace(14, 50, 20)
ax.plot(xs, 100 - xs, color="#9a998f", lw=0.8, ls="--")
for grp, col, lab in ((scratch, C1, "from scratch"), (pre, C2, "pre-trained")):
    ax.scatter([fnum(r["se"]) for r in grp], [fnum(r["sp"]) for r in grp], s=14, color=col, label=lab, zorder=3, edgecolor="white", linewidth=0.4)
ax.scatter([SE_B], [SP_B], s=34, marker="D", color=C3, edgecolor="#1a1a19", zorder=4, linewidth=0.6, label="PulmoScan Arm B (val.)")
ax.scatter([clf["Se_strict"] * 100], [clf["Sp"] * 100], s=30, marker="s", color=C4, edgecolor="#1a1a19", zorder=4, linewidth=0.6, label="PulmoScan Sem 6 (saved matrix)")
ax.set_xlabel("sensitivity [%]")
ax.set_ylabel("specificity [%]")
ax.set_xlim(14, 50)
ax.set_ylim(48, 90)
ax.legend(frameon=False, fontsize=5.8, loc="lower left")
fig.savefig(A + r"\fig24_3_sesp.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

fig, ax = plt.subplots(figsize=(W, 1.9))
names = ["A 63f", "B 192f", "L1 (×0.5)", "L2 (sep.)"]
keys = ["A  63f  (Sem6 reference)", "B 192f  (Rev A, adopted)", "L1 192f width x0.5", "L2 192f width x0.5, separable conv"]
mm = [bud["models"][k]["mmac"] for k in keys]
duty = [bud["models"][k]["duty_total"] * 100 for k in keys]
ax.barh(range(4), mm, color=[C4, C2, C3, C3], edgecolor="white")
for i, (v, du) in enumerate(zip(mm, duty)):
    ax.text(v + 6, i, f"{v:.1f} MMAC, duty {du:.0f} %", va="center", fontsize=6)
ax.axvline(100, color="#52514e", ls="--", lw=0.8)
ax.set_yticks(range(4))
ax.set_yticklabels(names, fontsize=6.5)
ax.invert_yaxis()
ax.set_xlim(0, 560)
ax.set_xlabel("MMAC per window (dashed: 100 MMAC limit)")
ax.grid(axis="y", visible=False)
fig.savefig(A + r"\fig24_4_budget.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ================================================================== document
foot = ("Preprint — not peer reviewed. " + (f"DOI: {args.doi}" if args.doi else "DOI will be assigned by the preprint server on submission.")) if True else ""
p = IEEE(footer_text=foot)
p.title("PulmoScan: Window-Corrected Respiratory Sound Classification and a Compute Budget for an ESP32-S3 Auscultation Device")
p.authors([("Hasya Abburi", "Dept. of Information Technology"), ("Tanisha Lohiya", "Dept. of Information Technology"), ("Somin Shah", "Dept. of Electronics and Computer Engineering"), ("Preksha Bhandari", "Dept. of Electronics and Computer Engineering")],
          "K. J. Somaiya College of Engineering")
p.abstract(
    "Automatic lung-sound classification could support low-cost screening, but the best published systems rely on large pre-trained networks that cannot run on a battery-powered device. "
    "We describe PulmoScan, a from-scratch CNN for four-class classification on ICBHI 2017, a C firmware core that reproduces its pre-processing for an ESP32-S3, and a backend and dashboard for session storage. "
    f"Measured results: extending the analysis window from 63 to 192 frames, which recovers 92.9 % of each respiratory cycle, raised the official validation score from {ARM_A:.2f} ± 7.07 % to {ARM_B:.2f} ± 0.34 % (three seeds each) at no extra parameters; "
    f"the firmware features match the training pipeline within one int8 step on 50 test vectors (largest element error {sm6['worst_maxerr']:.3f} z-score units); "
    f"and the adopted 0.52 M-parameter model needs {B['mmac']:.1f} MMAC per window, which at an assumed 150 MMAC/s overruns the 1.536 s cadence ({B['duty_total'] * 100:.0f} % duty), whereas a half-width variant ({L1['mmac']:.1f} MMAC, {L1['duty_total'] * 100:.0f} %) fits but is untrained. "
    "The score lies inside the range of from-scratch systems (47.0–56.8 %) and 1.4–9.7 points below pre-trained ones. The device has not been built: no hardware measurement is reported, and all classification results are validation results.",
    "respiratory sound classification, ICBHI, edge AI, ESP32-S3, TinyML, patient-independent evaluation")
p.start_columns()

# ---------------------------------------------------------------- I
p.h1("I", "Introduction")
p.body("Auscultation is the first step in assessing respiratory disease, but it depends on a trained listener and on a quiet room. Machine classification of crackles and wheezes could extend screening to settings without specialists "
       f"if it ran on an inexpensive, battery-powered device. The ICBHI 2017 database {cite('rocha')} made results comparable: since then from-scratch convolutional networks have reached about 47–57 % of the official score "
       f"{cite('ma19', 'yang20', 'ma20', 'pham21', 'li21')} and pre-trained audio transformers 58–64 % {cite('nguyen', 'bae', 'kim24sg', 'kim24bts')}. The latter need tens of millions of parameters {cite('ast')}; "
       f"the two papers that target low-power hardware {cite('acharya', 'abadade')} report neither latency nor memory in kilobytes.")
p.body("This paper reports what a small student project could measure on the way from such a classifier to a device, and is explicit about what it could not. Contributions:")
p.bullet("a measured diagnosis of an input-window defect (62 % of every cycle discarded) and its correction, with a three-seed decision rule fixed in advance;")
p.bullet("a C firmware core whose int8 features are shown to match the training pipeline on 50 vectors;")
p.bullet("a quantified compute budget showing that the adopted model does not fit the device while a half-width variant should;")
p.bullet("a position of the results against the literature, with all caveats.")

# ---------------------------------------------------------------- II
p.h1("II", "Background and Metric")
p.body(f"ICBHI contains 5,319 annotated respiratory cycles from 101 patients, labelled Normal, Crackle, Wheeze or Both {cite('rocha')}. The challenge score is Score = (Se + Sp)/2 with Sp the recall of Normal and Se the recall of the pooled abnormal classes; an all-Normal predictor scores exactly 50 %. "
       f"Earlier project reports used a macro one-vs-rest variant that is inflated by the true-negative term: for the saved Sem 6 model it gives {clf['macro'] * 100:.2f} % while the official score of the same confusion matrix is {clf['official_strict'] * 100:.2f} %. Only the official score is compared with the literature below. "
       f"Pre-processing follows common practice {cite('librosa')}: 4th-order Butterworth band-pass 100–2000 Hz, 128-bin log-mel (hop 256 at 16 kHz), per-sample z-score.")

# ---------------------------------------------------------------- III
p.h1("III", "System and Method")
p.figure(A + r"\fig24_1_pipeline.png", "PulmoScan chain from chest sound to dashboard. Only the green blocks were executed (on a PC); the microphone, sensors and storage are simulated and the board is not built.")
p.h2("A", "Data and model")
p.body("Fig. 1 shows the chain. The patient-level split is 63/19/19 patients (2,891 / 799 / 1,629 cycles); no patient appears in two splits (asserted programmatically). The model is a four-block CNN (32→64→128→256 filters, global average pooling) with a sound head (4 classes) "
       "and an auxiliary diagnosis head (7 classes): 522,763 parameters, trained with focal loss and class weights. Parameter count does not depend on the number of input frames.")
p.h2("B", "Window correction and seed protocol")
p.body("The original training script cropped every mel-spectrogram to 63 frames (1.0 s); the mean cycle lasts 2.7 s, so all cycles were truncated and 62 % of the audio was never seen. Arms with 63 and 192 frames (3.1 s) were trained with seeds 0, 1, 2 under a decision rule fixed before the runs (difference of means larger than the pooled standard deviation).")
p.h2("C", "Firmware core and service layer")
p.body("The firmware core (portable C, 46 automated checks) implements the quality gate, zero-phase filtering, log-mel extraction, int8 quantisation, the session state machine and the meta.json writer; the hardware layer is a table of function pointers, so the same code ran on a PC "
       f"with synthetic inputs. A Flask backend with a SQLite store validates and stores sessions, and a React dashboard lists, analyses and labels them. Model inference on the device would use TensorFlow Lite Micro {cite('tflm')}; it was not run.")
if FULL:
    p.h2("D", "Test protocol")
    p.body("A protocol of 13 hardware and 10 software measures with fixed trial numbers and acceptance limits was written before testing. Section IV reports the software measures that could be executed without the board "
           "(feature parity, timing on the PC, model size and compute, API behaviour on valid and invalid input, dashboard timing). All measurements ran on an Intel i7-10750H laptop (Windows 11, Python 3.13, TensorFlow 2.20).")

# ---------------------------------------------------------------- IV
p.h1("IV", "Results")
p.h2("A", "Classification (validation split)")
p.table([["Configuration", "Official score [%]", "Source"],
         ["Sem 6 model, saved matrix", f"{clf['official_strict'] * 100:.2f}", "measured*"],
         ["Arm A, 63 frames, 3 seeds", f"{ARM_A:.2f} ± 7.07", "brief"],
         ["Arm B, 192 frames, 3 seeds", f"{ARM_B:.2f} ± 0.34", "brief"]],
        "Official ICBHI score (validation)", [1.75, 1.0, 0.65])
p.body(f"*Computed from the saved 799-cycle confusion matrix (Sp {clf['Sp'] * 100:.1f} %, Se {clf['Se_strict'] * 100:.1f} %); the rows marked “brief” are the three-seed means ± SD recorded in the Sem 7 brief, whose raw ledger was not available to the author of this section. "
       f"Extending the window gave +{ARM_B - ARM_A:.1f} points, passed the pre-registered rule and reduced the seed spread twenty-fold: one of three 63-frame seeds (37.2 %) fell far below the 50 % floor (Fig. 2). Normal recall rose from 53.8 % to 64.0 %, Wheeze from 25.0 % to 36.7 %.")
p.figure(A + r"\fig24_2_window.png", "Official validation score by analysis window. Bars: mean ± SD of three seeds; dots: the three seeds of Arm A.")
p.body(f"No held-out test result exists: the single pre-registered test evaluation (1,629 cycles) has not been run, and the brief expects 48–54 % because validation was used for early stopping and the test set contains fewer Normal cycles (47 % vs 63 %).")
p.h2("B", "Firmware feature parity")
p.table([["Quantity (50 vectors, 3.072 s)", "Result", "Limit"],
         ["Mean of per-vector MAE [z-score units]", f"{sm6['mae']['mean']:.1e}", "0.05"],
         ["Largest element error [z-score units]", f"{sm6['worst_maxerr']:.3f}", "0.25"],
         ["Largest int8 difference [LSB]", f"{sm6['lsb_max']}", "–"],
         ["Identical int8 elements, worst vector [%]", f"{sm6['int8_identical_min']:.1f}", "–"]],
        "C firmware vs python training pipeline", [1.9, 0.75, 0.75])
p.body("The vectors are synthetic (breath-like noise, crackle bursts, tones, clipping, DC offset, silence, two recorded synthetic files) because ICBHI audio is not in the repository. The test shows that the firmware arithmetic equals the training pipeline; it does not show correct classification, as the model used had random weights.")
p.h2("C", "Compute budget")
p.table([["Model", "Params", "int8 [kB]", "MMAC", "Duty* [%]"],
         ["B (192 frames)", "522,763", f"{B['size_kb']:.0f}", f"{B['mmac']:.1f}", f"{B['duty_total'] * 100:.0f}"],
         ["L1 (width ×0.5)", "131,851", f"{L1['size_kb']:.0f}", f"{L1['mmac']:.1f}", f"{L1['duty_total'] * 100:.0f}"],
         ["L2 (+ separable)", "46,843", f"{L2['size_kb']:.0f}", f"{L2['mmac']:.1f}", f"{L2['duty_total'] * 100:.0f}"]],
        "Size and compute of the candidate models", [1.2, 0.7, 0.55, 0.5, 0.5])
p.body(f"*Duty = (0.15 s DSP + MMAC/150 MMAC s⁻¹) / 1.536 s; both the DSP time and the throughput are **assumptions**, not ESP32-S3 measurements. Model B (arena about 960 kB) exceeds the real-time budget at any throughput below about 250 MMAC/s; L1 needs at least 64 MMAC/s; L1 and L2 are untrained. "
       f"On the PC the int8 models run in {tfp['L1']['median']:.1f} ms (L1) and {tfp['B']['median']:.1f} ms (B), and the C feature chain in {dsp['feat']['median']:.1f} ms (median of 100 runs), which says nothing about the 240 MHz device (Fig. 3).")
p.figure(A + r"\fig24_4_budget.png", "Compute per window of the candidate models and calculated real-time duty at an assumed 150 MMAC/s.")
if FULL:
    p.h2("D", "Backend and dashboard")
    p.table([["Item (localhost, one client)", "Prototype", "Corrected"],
             ["Invalid uploads answered as documented (of 30)", f"{inv['prototype']['as_documented']}", f"{inv['final']['as_documented']}"],
             ["HTTP 500 with traceback (of 30)", f"{inv['prototype']['http_500_traceback']}", f"{inv['final']['http_500_traceback']}"],
             ["Analysis latency, median / p95 [ms]", f"{api['prototype']['POST /api/visualize']['median'] * 1000:.0f} / {api['prototype']['POST /api/visualize']['p95'] * 1000:.0f}", f"{api['final']['POST /api/visualize']['median'] * 1000:.0f} / {api['final']['POST /api/visualize']['p95'] * 1000:.0f}"],
             ["Dashboard load, DOMContentLoaded [ms]", "–", f"{ui['load_dcl']['median']:.0f}"]],
            "Service-layer measurements", [1.95, 0.75, 0.7])
    p.body("The protocol run exposed three defects in the prototype backend: the prediction endpoint answered HTTP 200 to missing or corrupt files, the analysis endpoint returned HTTP 500 with a Python traceback for corrupt WAV files, and uploads were stored under the client’s file name. All three were corrected and covered by tests; "
           "valid requests succeeded throughout (n = 150 analyses, p95 below 0.6 s against a 3 s limit). Usability with users was not evaluated.")
p.h2("D" if not FULL else "E", "Comparison with the literature")
p.figure(A + r"\fig24_3_sesp.png", f"Sensitivity and specificity of {len(rows_lit)} official-split systems and of PulmoScan (validation; Se of Arm B derived from Normal recall and the score). Dashed line: score 50 %.")
sc_s = [fnum(r["score"]) for r in scratch]
sc_p = [fnum(r["score"]) for r in pre]
p.body(f"Of the papers in the author’s 40-paper table, {len(rows_lit)} report the official score with Se and Sp on the official split. From-scratch systems span {min(sc_s):.1f}–{max(sc_s):.1f} % (median {st.median(sc_s):.1f} %) {cite('ma19', 'yang20', 'ma20', 'pham21', 'li21')}; "
       f"pre-trained systems {min(sc_p):.1f}–{max(sc_p):.1f} % {cite('gairola', 'nguyen', 'moummad', 'bae', 'kim24sg', 'kim24bts')}. Arm B ({ARM_B:.2f} %) is above four of six from-scratch systems and below all pre-trained ones. "
       f"Its specificity ({SP_B:.1f} %) is lower than that of 17 of 18 papers while its derived sensitivity ({SE_B:.1f} %) is higher than that of five of six from-scratch systems (Fig. 4): the project’s class weighting buys sensitivity at the cost of specificity. "
       f"Model B is about 166 times smaller than the AST backbone {cite('ast')}. No paper in the table reports on-device latency or energy, so those quantities cannot be compared.")

# ---------------------------------------------------------------- V
p.h1("V", "Discussion")
p.body("**Why the score is where it is.** The from-scratch model sees 2,891 training cycles and no pre-training; all systems above 57 % in the table use ImageNet, AudioSet or LAION pre-training. The window correction explains most of the gain over the earlier project baseline; "
       "the class weights explain the unusual Se/Sp balance. These are consistent explanations, not proven causes (no ablation separates them).")
p.body("**Threats to validity.** (i) All classification numbers are validation numbers with an optimistic bias; a student model in the same project fell from 64.4 % (validation) to 48.6 % (test). (ii) Three seeds; the Both class has 29 validation cycles, so one cycle is 3.4 points of recall. "
       f"(iii) The saved confusion matrix gives {clf['official_strict'] * 100:.2f} % where the brief states 50.53 % for the same model; this is unresolved. (iv) Literature values are taken from abstracts and later comparison tables and were not recomputed. (v) Firmware, backend and dashboard were exercised with synthetic audio and a simulated device.")
p.body("**Not measured.** Rail voltage, microphone noise, current and battery life, ESP32-S3 inference time, memory, sensor accuracy and the enclosure, because the board has not been built; usability with real users; the held-out test score.")

# ---------------------------------------------------------------- VI
p.h1("VI", "Conclusion and Future Work")
p.body(f"A single measured change to the input window lifted a from-scratch lung-sound classifier from {ARM_A:.1f} % to {ARM_B:.1f} % official validation score and made training stable across seeds; the firmware reproduces its features within one int8 step; "
       f"and the compute budget shows that the model adopted for the first hardware revision ({B['mmac']:.0f} MMAC) does not meet the real-time requirement of the device, which makes compression a requirement. The result is competitive with from-scratch systems and behind pre-trained ones.")
p.body("Proposed (not yet done): the single held-out test evaluation; training the L1/L2 candidates for three seeds; building the board and measuring ESP32-S3 latency, memory and power; a user study; and patient-specific tuning with a labelled device corpus.")
p.para("**Data and code.** ICBHI 2017 is public [1]. Machine-learning code: github.com/ayoitshasya/respiratory-disorder-detection; firmware, backend extensions and measurement scripts are available from the authors.", size=9, align="j", before=4, after=2)
p.para("**Acknowledgment.** The authors thank K. J. Somaiya College of Engineering for laboratory access. No clinical data were collected.", size=9, align="j", after=2)
if args.doi:
    p.para(f"**DOI:** {args.doi}", size=9, align="j", after=2)
p.references(cite.listing())

out = os.path.join(EX, "Task24_IEEE_Manuscript.docx" if FULL else "Task29_IEEE_Paper_Final.docx")
p.save(out)
pdf, n = tools_render.to_pdf(out)
print("saved", os.path.basename(out), "->", n, "pages")
sc = os.path.join(SCRATCH, "render_paper_" + args.variant)
tools_render.render(pdf, sc, None, 1.0)
print("png:", sc)
