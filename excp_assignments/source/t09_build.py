import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter as L
from docx.shared import Cm, Pt, RGBColor
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx_lib import Doc, set_cell_bg
import t09_data as D9

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"
R, P, COLS, COV = D9.R, D9.P, D9.COLS, D9.COV
TIER = {"basics": "1F3A5F", "data": "2E6DA4", "model": "2F7D5B", "values": "B0572B", "deploy": "7B4AA0", "project": "555555"}
TIER_NAME = {"basics": "1  BASICS (all papers)", "data": "2  DATA", "model": "3  MODEL", "values": "4  REPORTED VALUES", "deploy": "5  DEPLOYMENT", "project": "6  PROJECT USE"}

# ----------------------------------------------------------------------- statistics
n = len(R)
def cnt(f):
    return sum(1 for r in R if f(r))
stats = [
    ("Papers in the table", n, ""),
    ("... that report Se **and** Sp (4-class ICBHI)", cnt(lambda r: D9.reported(r["se"]) and D9.reported(r["sp"])), "Se/Sp pair"),
    ("... that report a single Score value (any protocol)", cnt(lambda r: D9.reported(r["score"])), "Score %"),
    ("... that use the official 60/40 patient-independent split (stated)", cnt(lambda r: r["flags"].get("official")), "protocol"),
    ("... that report mean \u00b1 SD over several seeds", cnt(lambda r: r["flags"].get("seeds")), "seeds"),
    ("... whose only headline number is accuracy", cnt(lambda r: r["flags"].get("acc") and not D9.reported(r["score"])), "accuracy"),
    ("... that report any model size / parameter / compute figure", cnt(lambda r: D9.reported(r["size"]) and r["size"] != "n/a"), "kB, M params, MMAC"),
    ("... that report an embedded / wearable platform", cnt(lambda r: r["flags"].get("embedded")), "platform"),
    ("... that report latency on a device", 0, "ms"),
    ("... that report energy or battery current", 0, "mJ, mA"),
]
tot = cnt(lambda r: True)

# ----------------------------------------------------------------------- coverage matrix + figure
mat = np.array([[1 if D9.reported(r[k]) else 0 for k, _ in COV] for r in R])
counts = mat.sum(axis=1)
fig, ax = plt.subplots(1, 2, figsize=(11, 9.4), gridspec_kw={"width_ratios": [3.3, 1.5]}, constrained_layout=True)
cols_rgb = {"method": "#1F3A5F", "findings": "#1F3A5F", "data": "#2E6DA4", "split": "#2E6DA4", "feat": "#2F7D5B", "model": "#2F7D5B", "pre": "#2F7D5B",
            "se": "#B0572B", "sp": "#B0572B", "score": "#B0572B", "other": "#B0572B", "size": "#7B4AA0", "plat": "#7B4AA0"}
for i in range(n):
    for j, (k, _) in enumerate(COV):
        ax[0].add_patch(plt.Rectangle((j, n - 1 - i), 0.9, 0.9, fc=cols_rgb[k] if mat[i, j] else "#f0f0f0", ec="white", lw=0.5))
ax[0].set_xlim(0, len(COV))
ax[0].set_ylim(0, n)
ax[0].set_xticks([j + 0.45 for j in range(len(COV))])
ax[0].set_xticklabels([lab for _, lab in COV], rotation=60, ha="left", fontsize=8)
ax[0].xaxis.tick_top()
ax[0].set_yticks([n - 1 - i + 0.45 for i in range(n)])
ax[0].set_yticklabels([f'{r["no"]:>2}  {r["author"].split("\u2013")[0].split(",")[0].split(" et al")[0][:22]} {r["year"]}' for r in R], fontsize=6.6)
for s in ax[0].spines.values():
    s.set_visible(False)
ax[0].tick_params(length=0)
ax[0].set_title("Fields reported per paper (chronological order)", fontsize=10, pad=48)
ax[1].barh([n - 1 - i + 0.45 for i in range(n)], counts, color="#555", height=0.8)
yrs = [r["year"] for r in R]
roll = np.convolve(counts, np.ones(5) / 5, mode="same")
ax[1].plot(roll, [n - 1 - i + 0.45 for i in range(n)], color="#d62728", lw=1.6, label="5-paper moving average")
ax[1].set_ylim(0, n)
ax[1].set_xlim(0, len(COV))
ax[1].set_yticks([])
ax[1].set_xlabel("fields reported (of 13)")
ax[1].legend(fontsize=7, loc="lower right")
ax[1].set_title("The table widens as the review progresses", fontsize=10, pad=10)
for s in ("top", "right", "left"):
    ax[1].spines[s].set_visible(False)
fig.savefig(A + r"\fig9_half_pyramid_coverage.png", dpi=170)
plt.close(fig)
early, late = counts[:10].mean(), counts[-10:].mean()
print("avg fields reported: first 10 papers %.1f, last 10 papers %.1f" % (early, late))

# ----------------------------------------------------------------------- Excel (editable)
wb = Workbook()
ws = wb.active
ws.title = "Comparison"
thin = Side(style="thin", color="BBBBBB")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
keys = [c[0] for c in COLS]
# band row
col = 1
groups = []
for k, lab, tier in COLS:
    if not groups or groups[-1][0] != tier:
        groups.append([tier, col, col])
    else:
        groups[-1][2] = col
    col += 1
for tier, a, b in groups:
    ws.merge_cells(start_row=1, start_column=a, end_row=1, end_column=b)
    c = ws.cell(1, a, TIER_NAME[tier])
    c.fill = PatternFill("solid", fgColor=TIER[tier])
    c.font = Font(color="FFFFFF", bold=True)
    c.alignment = Alignment(horizontal="center")
widths = {"no": 5, "author": 30, "year": 6, "method": 38, "findings": 46, "data": 24, "split": 22, "feat": 20, "model": 22, "pre": 16, "se": 11, "sp": 11, "score": 13, "other": 24, "size": 22, "plat": 18, "use": 44}
for j, (k, lab, tier) in enumerate(COLS, 1):
    c = ws.cell(2, j, lab)
    c.fill = PatternFill("solid", fgColor=TIER[tier])
    c.font = Font(color="FFFFFF", bold=True)
    c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    c.border = BOX
    ws.column_dimensions[L(j)].width = widths[k]
for i, r in enumerate(R, 3):
    for j, k in enumerate(keys, 1):
        c = ws.cell(i, j, r[k])
        c.alignment = Alignment(wrap_text=True, vertical="top")
        c.border = BOX
        if not D9.reported(r[k]) and k not in ("no", "author", "year", "use", "method", "findings"):
            c.font = Font(color="999999", italic=True)
ws.cell(3 + n, 1, "Project rows (not part of the 40):").font = Font(bold=True)
for i, r in enumerate(P, 4 + n):
    for j, k in enumerate(keys, 1):
        c = ws.cell(i, j, r[k])
        c.alignment = Alignment(wrap_text=True, vertical="top")
        c.border = BOX
        c.fill = PatternFill("solid", fgColor="FFF4CC")
ws.freeze_panes = "C3"
ws.auto_filter.ref = f"A2:{L(len(COLS))}{2 + n}"
ws.cell(7 + n + len(P), 1, "n.r. = not reported in the sources checked (verify in the full paper before citing); n/a = not applicable. Se, Sp, Score in %. Score = (Se + Sp)/2 on the ICBHI official 60/40 split unless stated.").font = Font(italic=True)
cv = wb.create_sheet("Coverage")
cv.cell(1, 1, "No.")
cv.cell(1, 2, "Paper")
for j, (_, lab) in enumerate(COV, 3):
    cv.cell(1, j, lab)
cv.cell(1, 3 + len(COV), "Fields reported")
for i, r in enumerate(R, 2):
    cv.cell(i, 1, r["no"])
    cv.cell(i, 2, f'{r["author"].split("\u2013")[0].strip()} ({r["year"]})')
    for j, v in enumerate(mat[i - 2], 3):
        cv.cell(i, j, int(v))
    cv.cell(i, 3 + len(COV), f"=SUM({L(3)}{i}:{L(2 + len(COV))}{i})")
cv.cell(n + 2, 2, "Papers reporting the field").font = Font(bold=True)
for j in range(3, 3 + len(COV)):
    cv.cell(n + 2, j, f"=SUM({L(j)}2:{L(j)}{n + 1})")
cv.column_dimensions["B"].width = 44
sm = wb.create_sheet("Summary")
sm.cell(1, 1, "Statistic").font = Font(bold=True)
sm.cell(1, 2, "Count (of 40)").font = Font(bold=True)
sm.cell(1, 3, "Unit / note").font = Font(bold=True)
for i, (lab, v, u) in enumerate(stats, 2):
    sm.cell(i, 1, lab.replace("**", ""))
    sm.cell(i, 2, v)
    sm.cell(i, 3, u)
sm.column_dimensions["A"].width = 70
sm.column_dimensions["C"].width = 24
wb.save(EX + r"\Task09_Half_Pyramid_Comparison_Table.xlsx")

# ----------------------------------------------------------------------- Word + PDF
d = Doc(9, "Half-pyramid measurement comparison", base_pt=9.2)
d.cover(
    "Half-pyramid measurement comparison",
    ["Create the comparison table for the 40 papers. Begin with author, year, method and findings; add columns as new project-relevant features and reported values appear, making the table wider as the review progresses.",
     "Include comparable values and units that help decide what to measure in your project.  Submit the editable table and PDF.",
     "Mandatory: submit the stated artifact for my actual project."],
    "Comparison table of 40 papers (+ 3 rows for PulmoScan itself) in Word (A3, editable), Excel (editable) and PDF, with the measurement decisions derived from it.",
    ["Somin Shah (LY EXCP) \u2013 I selected the 40 papers around the project\u2019s task (ICBHI sound-event classification, lightweight/edge deployment, domain shift), checked each entry against its abstract or a published comparison table, "
     "built the staircase column design and the coverage analysis, and derived the list of quantities PulmoScan has to measure. I also added the project\u2019s own rows from my Task 14 measurements.",
     "Shared reading with the IT members (who know the ML papers best) is acknowledged; the verification of values and the table layout are mine. [Edit so it matches exactly what you did.]"],
    files="Task09_Half_Pyramid_Comparison_Table.xlsx (editable, sheets: Comparison, Coverage, Summary) \u00b7 Task09_*.pdf \u00b7 source/t09_data.py, t09_build.py")

d.h1("1  How the review was done")
d.bullets(["**Scope:** respiratory / lung-sound classification, centred on the ICBHI 2017 benchmark that PulmoScan uses, plus the datasets, pre-trained audio backbones and the edge-deployment work that bear on the project\u2019s open problems (domain shift, class imbalance, on-device inference).",
           "**Selection:** 40 papers from 2017–2025 – reviews, datasets and pre-trained backbones; challenge-era baselines; from-scratch CNN/RNN studies; ICBHI methods with Se/Sp/Score on the official split; pre-trained transformer and foundation-model studies; and the two edge/lightweight studies I could find.",
           "**Verification:** each row was checked against the paper\u2019s abstract/landing page or against the comparison tables published in Bae et al. (Interspeech 2023, arXiv 2305.14032) and Kim et al. (Interspeech 2024, arXiv 2406.06786), which list Sp, Se and Score of 17 earlier methods on the same official split. "
           "Where a number could not be confirmed in a source I could read, the cell says **n.r.** (not reported in the sources checked) \u2013 it is not guessed.",
           "**Comparability rule:** only Score values from the official 60/40 patient-independent split are comparable with each other; accuracies from cross-validation, 80/20 or disease-level tasks are shown for context and marked.",
           "**Half-pyramid design:** rows are chronological. Columns are added in six tiers \u2013 basics, data, model, reported values, deployment, project use. Early papers fill only the left tiers; later papers fill more, so the filled area forms a staircase (Fig. 9-1)."])
d.callout("Reading guide for the table",
          ["Se = sensitivity on the pooled abnormal classes; Sp = specificity on Normal; Score = (Se + Sp) / 2 \u2013 all in %. \u2018\u00b1\u2019 values are SD over 5 seeds as reported by the authors. "
           "AS/HS = average / harmonic score on a 0\u20131 scale (older challenge metric). mAP = mean average precision (0\u20131). Sizes: kB or millions of parameters; compute in MMAC (millions of multiply-accumulates). "
           "The last column states what each paper tells me to measure in PulmoScan, with the Task 10 measure ID."], fill="EEF3FA", border="1F3A5F")

# --- A3 section with the table
sec = d.d.add_section(WD_SECTION.NEW_PAGE)
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = Cm(42.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.2)
sec.top_margin, sec.bottom_margin = Cm(1.6), Cm(1.4)
d.h1("2  Comparison table (40 papers + PulmoScan)")
width_cm = [0.8, 3.0, 0.9, 3.9, 4.7, 2.7, 2.5, 2.1, 2.3, 1.6, 1.3, 1.3, 1.5, 2.5, 2.3, 1.8, 4.2]
band = [""] * len(COLS)
header = [c[1] for c in COLS]
body = [[str(r[k]) for k in keys] for r in R]
proj = [[str(r[k]) for k in keys] for r in P]
rows = [band, header] + body + proj
t = d.table(rows, width_cm, size=6.2, caption=None, zebra=True)
tbl = t
# group band
i0 = 0
for tier, a, b in groups:
    cell = tbl.cell(0, a - 1)
    if b > a:
        cell = cell.merge(tbl.cell(0, b - 1))
    for extra in cell.paragraphs[1:]:
        extra._element.getparent().remove(extra._element)
    cell.paragraphs[0].text = ""
    r_ = cell.paragraphs[0].add_run(TIER_NAME[tier])
    r_.bold = True
    r_.font.size = Pt(7.5)
    r_.font.color.rgb = RGBColor(255, 255, 255)
    cell.paragraphs[0].alignment = 1
    set_cell_bg(cell, TIER[tier])
for j, (k, lab, tier) in enumerate(COLS):
    c = tbl.cell(1, j)
    set_cell_bg(c, TIER[tier])
    for p_ in c.paragraphs:
        for r_ in p_.runs:
            r_.bold = True
            r_.font.color.rgb = RGBColor(255, 255, 255)
            r_.font.size = Pt(6.8)
from docx_lib import set_repeat_header
set_repeat_header(tbl.rows[1])
# shade project rows
for ri in range(2 + n, 2 + n + len(P)):
    for c in tbl.rows[ri].cells:
        set_cell_bg(c, "FFF4CC")
# not-reported cells in grey italic
for ri in range(2, 2 + n):
    for ci, k in enumerate(keys):
        if k in ("se", "sp", "score", "other", "size", "plat", "pre", "feat", "model", "split", "data") and not D9.reported(R[ri - 2][k]):
            for p_ in tbl.cell(ri, ci).paragraphs:
                for r_ in p_.runs:
                    r_.font.color.rgb = RGBColor(0x99, 0x99, 0x99)
                    r_.italic = True
d.p("n.r. = not reported in the sources checked; n/a = not applicable. Yellow rows are this project (measured in Tasks 10 and 14); they are not part of the 40.", size=7.5, italic=True)

# --- portrait analysis
sec = d.d.add_section(WD_SECTION.NEW_PAGE)
sec.orientation = WD_ORIENT.PORTRAIT
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.9)
sec.top_margin, sec.bottom_margin = Cm(1.9), Cm(1.8)
d.h1("3  The half-pyramid: what the papers report")
d.image(A + r"\fig9_half_pyramid_coverage.png", caption="Fig. 9-1  Fields reported per paper, chronological order. Dark cell = value reported; light = not reported. "
        f"Papers 1\u201310 report on average {early:.1f} of 13 fields, papers 31\u201340 report {late:.1f}.", max_h_cm=17.5)
rows = [["Statistic", "Papers (of 40)", "Unit"]] + [[lab.replace("**", ""), str(v), u] for lab, v, u in stats]
d.table(rows, [11.0, 2.5, 3.7], caption="What the 40 papers report", size=8.5)
d.p("Two gaps stand out. **No paper reports latency or energy on a device**, and only two even name an embedded or wearable target (Acharya & Basu: \u2248 4\u00d7 weight compression; Abadade et al.: quantised CNN, hardware not named). "
    "The compute and memory numbers that decide whether a model fits an ESP32-S3 are therefore not available from the literature and have to be measured on PulmoScan (Task 14 and Task 10, HM-12, SM-8).")

d.h1("4  Comparable values and where PulmoScan stands")
rows = [["Group (official 60/40 split, Score %)", "Papers", "Range", "Note"],
        ["From-scratch CNN/ResNet, no pre-training", "LungBRN, SE+SA, LungRN+NL, CNN-MoE, LungAttn, ARSC-Net, Ren, Chang", "47.00 \u2013 56.76", "Se mostly 18\u201346 %; Sp 63\u201381 %"],
        ["ImageNet / AudioSet pre-trained CNNs", "RespireNet, Wang, Pham (fusion), Nguyen, Moummad", "55.30 \u2013 58.29", "Device-aware tuning and augmentation give the gains"],
        ["Pre-trained transformers (AST, CLAP)", "Bae, Kim \u00d7 4", "61.51 \u2013 63.54", "Se 40\u201346 %, Sp 80\u201382 %; \u2265 87 M parameters"],
        ["Claimed higher (protocol unverified)", "I\u015f\u0131k et al. 2025", "68.10", "Check for patient leakage before comparing"],
        ["**PulmoScan** model B (3 seeds, validation)", "this project", "**53.86 \u00b1 0.34**", "Inside the from-scratch band; 522,763 params; 346.9 MMAC"],
        ["**PulmoScan** Sem 6 reference", "this project", "50.53 (Brief) / 41.96 (saved matrix)", "To be reconciled (Task 14, PoC C)"]]
d.table(rows, [5.2, 6.2, 3.0, 3.0], caption="Score ranges on the same protocol", size=8.5)
d.p("PulmoScan\u2019s validation Score of 53.86 % lies inside the from-scratch band (47\u201357 %), as the Semester 7 brief states. Pre-trained transformers are 8\u201310 points higher but need tens of millions of parameters and cannot run on the ESP32-S3; "
    "they remain useful as teachers (distillation) and as a reference for what a larger model could reach.")

d.h1("5  What to measure in PulmoScan \u2013 decisions drawn from the table")
rows = [["Quantity", "Unit", "Why (evidence in the table)", "Task 10 ID"],
        ["Sensitivity, specificity, Score on the official split; per-class recall", "%", "Papers with low Se (LungBRN 31, SE+SA 18, CNN-MoE 22) look acceptable on Sp; only Se + Sp + Score expose this. Accuracy-only papers are not comparable.", "SM-1, SM-3"],
        ["Mean \u00b1 SD over seeds (\u2265 3)", "points", "Only 2 of the 40 rows show an SD over seeds in the sources checked; PulmoScan\u2019s own spread was 7 points at 63 frames.", "SM-4"],
        ["Patient-independence of the split", "count of shared patients", "Cross-validated or very high accuracies (Demir, Perna, Shuvo, Isik) cannot be judged without it.", "SM-5"],
        ["Model size (kB), parameters, MMAC, activation arena", "kB, MMAC", f"Only {stats[6][1]} papers give any size or parameter figure and none gives MACs. PulmoScan\u2019s model B: 534.5 kB, 346.9 MMAC, 960 kB arena.", "SM-8"],
        ["Latency per window on the target", "ms", "No paper reports it; real-time needs \u2264 1.536 s per window.", "HM-12"],
        ["Energy and battery run-time", "mJ per classification, mA, h", "No paper reports it; the device is battery powered.", "HM-7, HM-8"],
        ["Quantisation loss (float vs int8)", "points, %", "Acharya & Basu (4\u00d7 compression) and TinyML work claim \u2018no loss\u2019 without a protocol.", "SM-7"],
        ["Domain shift: device / site effect", "points of Score between devices", "Device-aware methods (RespireNet, Nguyen, Moummad, SG-SCL) gain 2\u20135 points; PulmoScan changes the recording device.", "HM-6, SM-1 per device"],
        ["Noise robustness / acquisition quality", "dBFS(A), SNR", "Kochetov and Messner show that noise handling matters; PulmoScan\u2019s own noise floor is unmeasured.", "HM-3, HM-4"]]
d.table(rows, [5.4, 2.6, 7.6, 1.8], caption="Measurement decisions", size=8)

d.h1("6  Reference list (40 papers)")
refs = {
    1: "Pramono R.X.A., Bowyer S., Rodriguez-Villegas E. Automatic adventitious respiratory sound analysis: a systematic review. PLoS ONE 12(5):e0177926, 2017. doi:10.1371/journal.pone.0177926",
    2: "Aykanat M., K\u0131l\u0131\u00e7 \u00d6., Kurt B., Saryal S. Classification of lung sounds using convolutional neural networks. EURASIP J. Image Video Process. 2017:65. doi:10.1186/s13640-017-0213-2",
    3: "Serbes G., Ulukaya S., Kahya Y.P. An automated lung sound preprocessing and classification system based on spectral analysis methods. In: Precision Medicine Powered by pHealth and Connected Health, IFMBE Proc. 66, 2018 (as cited by Demir et al.).",
    4: "Jakovljevi\u0107 N., Lon\u010dar-Turukalo T. Hidden Markov model based respiratory sound classification. In: Precision Medicine Powered by pHealth and Connected Health, IFMBE Proc. 66, 2018 (as cited by Demir et al.).",
    5: "Chambres G., Hanna P., Desainte-Catherine M. Automatic detection of patient with respiratory diseases using lung sound analysis. CBMI 2018 (as cited by Demir et al.).",
    6: "Bardou D., Zhang K., Ahmad S.M. Lung sounds classification using convolutional neural networks. Artif. Intell. Med. 88:58\u201369, 2018. doi:10.1016/j.artmed.2018.04.008",
    7: "Kochetov K., Putin E., Balashov M., Filchenkov A., Shalyto A. Noise masking recurrent neural network for respiratory sound classification. ICANN 2018, LNCS 11141:208\u2013217. doi:10.1007/978-3-030-01424-7_21",
    8: "Messner E. et al. Crackle and breathing phase detection in lung sounds with deep bidirectional gated recurrent neural networks. EMBC 2018, pp. 356\u2013359.",
    9: "Rocha B.M. et al. An open access database for the evaluation of respiratory sound classification algorithms. Physiol. Meas. 40(3):035001, 2019. doi:10.1088/1361-6579/ab03ea",
    10: "Ma Y. et al. LungBRN: a smart digital stethoscope for detecting respiratory disease using bi-ResNet deep learning algorithm. IEEE BioCAS 2019.",
    11: "Perna D., Tagarelli A. Deep auscultation: predicting respiratory anomalies and diseases via recurrent neural networks. CBMS 2019, pp. 50\u201355. arXiv:1907.05708",
    12: "Demir F., Sengur A., Bajaj V. Convolutional neural networks based efficient approach for classification of lung diseases. Health Inf. Sci. Syst. 8:4, 2020 (online Dec 2019). PMC6928168",
    13: "Acharya J., Basu A. Deep neural network for respiratory sound classification in wearable devices enabled by patient specific model tuning. IEEE TBioCAS, 2020. doi:10.1109/TBCAS.2020.2981172; arXiv:2004.08287",
    14: "Yang Z. et al. Adventitious respiratory classification using attentive residual neural networks. Interspeech 2020.",
    15: "Ma Y. et al. LungRN+NL: an improved adventitious lung sound classification using non-local block ResNet neural network with mixup data augmentation. Interspeech 2020.",
    16: "Shuvo S.B., Ali S.N., Swapnil S.I., Hasan T., Bhuiyan M.I.H. A lightweight CNN model for detecting respiratory diseases from lung auscultation sounds using EMD-CWT-based hybrid scalogram. arXiv:2009.04402, 2020.",
    17: "Ngo D., Pham L., Nguyen A., Phan B., Tran K., Nguyen T. Deep learning framework applied for predicting anomaly of respiratory sounds. arXiv:2012.13668, 2020.",
    18: "Pham L., Phan H., King R., Mertins A., McLoughlin I. Inception-based network and multi-spectrogram ensemble applied for predicting respiratory anomalies and lung diseases. arXiv:2012.13699, 2020.",
    19: "Kong Q. et al. PANNs: large-scale pretrained audio neural networks for audio pattern recognition. IEEE/ACM TASLP 28:2880\u20132894, 2020.",
    20: "Pham L. et al. CNN-MoE based framework for classification of respiratory anomalies and lung disease detection. IEEE JBHI, 2021. arXiv:2004.04072",
    21: "Gairola S., Tom F., Kwatra N., Jain M. RespireNet: a deep neural network for accurately detecting abnormal lung sounds in limited data setting. EMBC 2021. arXiv:2011.00196",
    22: "Li J. et al. LungAttn: advanced lung sound classification using attention mechanism with dual TQWT and triple STFT spectrogram. Physiol. Meas. 42(10):105006, 2021.",
    23: "Xu L., Cheng J., Liu J., Kuang H., Wu F., Wang J. ARSC-Net: adventitious respiratory sound classification network using parallel paths with channel-spatial attention. IEEE BIBM 2021, pp. 1125\u20131130.",
    24: "Hsu F.-S. et al. Benchmarking of eight recurrent neural network variants for breath phase and adventitious sound detection on a self-developed open-access lung sound database \u2013 HF_Lung_V1. PLoS ONE 16(7):e0254134, 2021. doi:10.1371/journal.pone.0254134",
    25: "Gong Y., Chung Y.-A., Glass J. AST: audio spectrogram transformer. Interspeech 2021.",
    26: "Ren Z., Nguyen T.T., Nejdl W. Prototype learning for interpretable respiratory sound analysis. ICASSP 2022, pp. 9087\u20139091. arXiv:2110.03536",
    27: "Chang Y., Ren Z., Nguyen T.T., Nejdl W., Schuller B.W. Example-based explanations with adversarial attacks for respiratory sound analysis. Interspeech 2022. arXiv:2203.16141",
    28: "Wang Z., Wang Z. A domain transfer based data augmentation method for automated respiratory classification. ICASSP 2022.",
    29: "Pham L. et al. An ensemble of deep learning frameworks for predicting respiratory anomalies. EMBC 2022. arXiv:2201.03054",
    30: "Nguyen T., Pernkopf F. Lung sound classification using co-tuning and stochastic normalization. IEEE TBME 69(9):2872\u20132882, 2022. arXiv:2108.01991",
    31: "Moummad I., Farrugia N. Pretraining respiratory sound representations using metadata and contrastive learning. WASPAA 2023.",
    32: "Bae S. et al. Patch-Mix contrastive learning with audio spectrogram transformer on respiratory sound classification. Interspeech 2023. arXiv:2305.14032",
    33: "Kim J.-W. et al. Adversarial fine-tuning using generated respiratory sound to address class imbalance. NeurIPS 2023 workshop.",
    34: "Kim J.-W. et al. Stethoscope-guided supervised contrastive learning for cross-domain adaptation on respiratory sound classification. ICASSP 2024.",
    35: "Kim J.-W. et al. RepAugment: input-agnostic representation-level augmentation for respiratory sound classification. EMBC 2024.",
    36: "Kim J.-W. et al. BTS: bridging text and sound modalities for metadata-aided respiratory sound classification. Interspeech 2024. arXiv:2406.06786",
    37: "He W., Yan Y., Ren J., Bai R., Jiang X. Multi-view spectrogram transformer for respiratory sound classification. ICASSP 2024. arXiv:2311.09655",
    38: "Zhang Y., Xia T. et al. Towards open respiratory acoustic foundation models: pretraining and benchmarking. NeurIPS 2024 Datasets and Benchmarks. arXiv:2406.16148",
    39: "Abadade Y., Benamar N., Bagaa M., Chaoui H. Empowering healthcare: TinyML for precise lung disease classification. Future Internet 16(11):391, 2024.",
    40: "I\u015f\u0131k A., I\u015f\u0131k S.V., I\u015f\u0131k A.F., Taylan M. Geometry-aware optimization for respiratory sound classification. arXiv:2512.22564, 2025."}
for i in range(1, 41):
    p = d.p(f"[{i}] {refs[i]}", size=8, after=1)
d.p("Entries 3–5 are quoted second-hand from Demir et al. (their accuracy values appear in that paper’s Table 3). Bibliographic details for entries 10, 14, 15, 19, 22, 23, 25, 28, 31 and 33–35 follow the published comparison tables and my recollection of the papers; verify them before formal citation.", size=8, italic=True)
d.save(EX + r"\Task09_Half_Pyramid_Measurement_Comparison.docx")
print("saved task 9;", stats)
