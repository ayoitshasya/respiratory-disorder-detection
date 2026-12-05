"""Task 23 - Literature-based performance analysis (discussion section, Word/PDF).
Literature values come from t09_data.py (the 40-paper table of Task 9; values as recorded there), project values from logs/t22_results.json."""
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa
import numpy as np
import t09_data as T
from refs import Cite, REFS

R = jload(LOGS + r"\t22_results.json")
clf, bud = R["clf"], R["budget"]["models"]
plt = mpl()
cite = Cite()


def f(x):
    m = re.match(r"\s*([\d.]+)", str(x))
    return float(m.group(1)) if m else None


rows = [r for r in T.R if r["flags"].get("official") and f(r["score"])]
by_no = {r["no"]: r for r in T.R}
KEY = {10: "ma19", 15: "ma20", 14: "yang20", 20: "pham21", 21: "gairola", 22: "li21", 29: "pham22", 30: "nguyen", 31: "moummad", 32: "bae", 34: "kim24sg", 36: "kim24bts"}
scratch = [r for r in rows if r["pre"] == "none"]
pre = [r for r in rows if r["pre"] not in ("none", "n.r.")]
sc_s = [f(r["score"]) for r in scratch]
sc_p = [f(r["score"]) for r in pre]
all_sc = [f(r["score"]) for r in rows]
ARM_B, ARM_A = 53.86, 46.65
SP_B, SP_A = 64.0, 53.8                      # Normal recall, Brief Rev 2 section 6.5
SE_B, SE_A = 2 * ARM_B - SP_B, 2 * ARM_A - SP_A      # implied by Score = (Se + Sp)/2
SE6, SP6, SC6 = clf["Se_strict"] * 100, clf["Sp"] * 100, clf["official_strict"] * 100
n_below_B = sum(1 for v in sc_s if v < ARM_B - 0.05)
n_scr = len(sc_s)
n_sp_above = sum(1 for r in rows if f(r["sp"]) > SP_B)

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(6.4, 4.2))
xs = np.linspace(10, 50, 50)
ax.plot(xs, 100 - xs, color="#9a998f", lw=1, ls="--")
ax.text(46.5, 52.2, "Score = 50 %", fontsize=7.5, color=INK2, rotation=-27)
for grp, col, lab in ((scratch, C1, "from scratch / no pre-training"), (pre, C2, "pre-trained (ImageNet / AudioSet / LAION)")):
    ax.scatter([f(r["se"]) for r in grp], [f(r["sp"]) for r in grp], s=34, color=col, label=lab, zorder=3, edgecolor="white", linewidth=0.6)
ax.scatter([SE_B], [SP_B], s=70, marker="D", color=C3, zorder=4, edgecolor=INK, linewidth=0.8, label="PulmoScan Arm B (validation; Se derived)")
ax.scatter([SE_A], [SP_A], s=60, marker="D", color="white", zorder=4, edgecolor=C3, linewidth=1.5, label="PulmoScan Arm A, 63 frames (derived)")
ax.scatter([SE6], [SP6], s=70, marker="s", color=C4, zorder=4, edgecolor=INK, linewidth=0.8, label="PulmoScan Sem 6 model (saved matrix)")
for no, dx, dy, nm in ((10, 1, -3.5, "LungBRN"), (14, -1, 1.6, "Yang"), (32, 0.8, 1.2, "Patch-Mix"), (36, 0.6, 1.6, "BTS"), (23, 0.8, -3.2, "ARSC-Net"), (29, -3, 1.6, "late fusion")):
    r = by_no[no]
    ax.annotate(nm, (f(r["se"]), f(r["sp"])), xytext=(f(r["se"]) + dx, f(r["sp"]) + dy), fontsize=7, color=INK2)
ax.set_xlabel("Sensitivity Se [%]")
ax.set_ylabel("Specificity Sp [%]")
ax.set_xlim(14, 50)
ax.set_ylim(48, 90)
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
fig.tight_layout()
fig.savefig(A + r"\fig23_1_se_sp.png", dpi=200, facecolor="white")
plt.close(fig)

order = sorted(rows, key=lambda r: f(r["score"]))
labels = [f"{r['author'].split(' – ')[0].split(',')[0].replace(' et al.', '')} {r['year']}" for r in order]
vals = [f(r["score"]) for r in order]
labels.append("PulmoScan Arm B (val.)")
vals.append(ARM_B)
labels.append("PulmoScan Sem 6 matrix (val.)")
vals.append(SC6)
idx = np.argsort(vals)
fig, ax = plt.subplots(figsize=(6.4, 5.0))
for k, i in enumerate(idx):
    c = C3 if labels[i].startswith("PulmoScan Arm") else (C4 if labels[i].startswith("PulmoScan Sem") else (C1 if any(rr is order[i] for rr in scratch) else C2)) if i < len(order) or True else C1
    if labels[i].startswith("PulmoScan"):
        c = C3 if "Arm B" in labels[i] else C4
    else:
        c = C1 if order[i] in scratch else ("#9a998f" if order[i]["pre"] == "n.r." else C2)
    ax.barh(k, vals[i], color=c, height=0.7, edgecolor="white")
    ax.text(vals[i] + 0.4, k, f"{vals[i]:.1f}", va="center", fontsize=7)
ax.set_yticks(range(len(idx)))
ax.set_yticklabels([labels[i] for i in idx], fontsize=7)
ax.axvline(50, color=INK2, ls="--", lw=1)
ax.set_xlim(35, 68)
ax.set_xlabel("official ICBHI Score [%]")
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(A + r"\fig23_2_ranked.png", dpi=200, facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- document
d = Doc(23, "Literature-based performance analysis")
d.cover(
    "Literature-based performance analysis",
    ["Compare measured results with the most relevant reported values from the 40-paper table. Explain where performance is better or worse, likely reasons, limitations and sources of error. Cite the papers used for comparison.",
     "Submit a discussion-section PDF."],
    "Discussion section (this PDF): comparison of PulmoScan’s measured results with a subset of the 40 papers of the Task 9 table (those with comparable official-split numbers), reasons, limitations and sources of error, with a numbered reference list.",
    ["Somin Shah (LY EXCP) – hardware-side member. I selected the comparison papers from my Task 9 table, extracted Se / Sp / Score from them, computed the position of the project’s measured values, and wrote the interpretation. "
     "The project’s classification results were produced by the ML members (Sem 6/7) and are used here as recorded in the saved matrix and in Brief Rev 2. [" + AI_NOTE + "]",
     "Literature numbers are those recorded in Task 9, taken from abstracts and from the comparison tables of later papers; I did not re-run any published method. Titles/venues of the cited works were checked on the web on %s; entries marked CHECK in the list still need page numbers or DOI checked at the publisher." % TODAY],
    files="source/t23_doc.py, t09_data.py (the 40-paper table), refs.py · assets/fig23_*.png")

d.h1("1  Scope and the basis of the comparison")
d.p(f"The 40-paper table of Task 9 contains {len(rows)} papers that report the official ICBHI 2017 four-class Score on the official patient-independent 60/40 split together with sensitivity (Se) and specificity (Sp). "
    f"These are the papers on which a numerical comparison is meaningful; they are used here. The others (reviews, datasets, other tasks, accuracy-only or non-official-split results) are used only qualitatively. "
    f"The project values being compared are: **{ARM_B:.2f} ± 0.34 %** (Sem 7 Arm B, 192-frame window, 3 seeds, official score, validation split), **{ARM_A:.2f} ± 7.07 %** (Arm A, 63-frame window), and **{SC6:.2f} %** (official score computed from the saved validation matrix of the Sem 6 model). "
    "Sensitivity and specificity of Arm A/B are not stated in the brief; they are **derived** here from the Normal recall quoted in the brief (Sp = 64.0 % / 53.8 %) and Score = (Se + Sp)/2, which gives "
    f"Se ≈ {SE_B:.1f} % / {SE_A:.1f} %. Derived values are marked “(d)”.")
d.callout("Four reasons the comparison cannot be exact", [
    "**Split and set:** the literature reports the official 60/40 split on the test set; the project reports its own patient-level split (63/19/19 patients; by cycles 54/15/31 %) and **validation** numbers. The test split has not been evaluated; the brief expects a lower number (48–54 %) because validation was used for early stopping and its Normal share (63 %) differs from the test set (47 %).",
    "**Seeds:** only 2 of the 40 papers report a spread over seeds (± 0.61 and ± 0.80 points); the project’s Arm A alone spans 17 points between seeds.",
    "**Values are second-hand:** my table copies numbers from abstracts and from published comparison tables; they were not recomputed.",
    "**Metric:** only the official Score is compared; the macro score used so far in the project (62.26 %) is not comparable with any of these papers."], fill="FFF4B8", border="C9A100")

d.h1("2  Classification performance")
d.h2("2.1  Where the project stands")
rows_t = [["Group (official split, test set)", "n", "Score range [%]", "median [%]", "Se range [%]", "Sp range [%]"],
          ["From scratch, no pre-training", str(len(scratch)), f"{min(sc_s):.1f}–{max(sc_s):.1f}", f"{st.median(sc_s):.1f}", f"{min(f(r['se']) for r in scratch):.1f}–{max(f(r['se']) for r in scratch):.1f}", f"{min(f(r['sp']) for r in scratch):.1f}–{max(f(r['sp']) for r in scratch):.1f}"],
          ["Pre-trained (ImageNet, AudioSet, LAION)", str(len(pre)), f"{min(sc_p):.1f}–{max(sc_p):.1f}", f"{st.median(sc_p):.1f}", f"{min(f(r['se']) for r in pre):.1f}–{max(f(r['se']) for r in pre):.1f}", f"{min(f(r['sp']) for r in pre):.1f}–{max(f(r['sp']) for r in pre):.1f}"],
          ["**PulmoScan Arm B** (validation, 3 seeds)", "3", f"{ARM_B:.2f} ± 0.34", "–", f"{SE_B:.1f} (d)", f"{SP_B:.1f}"],
          ["PulmoScan Arm A (63 frames)", "3", f"{ARM_A:.2f} ± 7.07", "–", f"{SE_A:.1f} (d)", f"{SP_A:.1f}"],
          ["PulmoScan Sem 6 model, saved matrix", "1", f"{SC6:.2f}", "–", f"{SE6:.1f}", f"{SP6:.1f}"]]
d.table(rows_t, [5.6, 0.9, 3.0, 2.0, 2.8, 2.8], caption="Official-split results in the literature (Task 9 table) against the project’s measured values. (d) = derived from Normal recall and the Score", size=7.8, align=["l", "r", "r", "r", "r", "r"],
        highlight={(3, c): "D8F0D8" for c in range(6)})
d.image(A + r"\fig23_2_ranked.png", width_cm=13.5, caption="Fig. 23-1  Official Score of the 18 papers with Se/Sp on the official split and of the project (validation). Blue: from scratch; orange: pre-trained; grey: pre-training not reported; green/amber: PulmoScan. Dashed line: 50 % floor (an all-Normal predictor).")
d.p(f"**Better.** Arm B ({ARM_B:.2f} %) is above {n_below_B} of the {n_scr} from-scratch systems {cite('ma19', 'yang20', 'ma20', 'pham21')} (47.00–52.26 %), level with LungAttn {cite('li21')} (53.90 %) and below only ARSC-Net (56.76 %). "
    f"Its seed spread (± 0.34) is smaller than the two papers that report one ({cite('bae')} ± 0.61, {cite('kim24bts')} ± 0.80), although three seeds are too few to call that a real advantage. "
    f"Against Arm A, the window extension from 63 to 192 frames gained {ARM_B - ARM_A:.1f} points and removed a seed in 3 that fell below the 50 % floor.")
d.p(f"**Worse.** Every pre-trained system scores higher: the weakest ({min(sc_p):.1f} %, Wang and Wang, Task 9 no. 28) is {min(sc_p) - ARM_B:.1f} points above Arm B and the best, BTS {cite('kim24bts')} ({max(sc_p):.2f} %), {max(sc_p) - ARM_B:.1f} points. "
    f"The Sem 6 model’s {SC6:.2f} % computed from its saved matrix is below **every** one of the 18 papers (lowest: {min(all_sc):.2f} %), and the brief’s 50.53 % for the same model could not be reproduced from the matrix.")
d.h2("2.2  Sensitivity versus specificity")
d.image(A + r"\fig23_1_se_sp.png", width_cm=12.5, caption="Fig. 23-2  Specificity against sensitivity. Points on the dashed line score exactly 50 %. PulmoScan Arm B sits at the bottom of the literature cloud (second-lowest Sp) and to the right of five of the six from-scratch systems in Se (derived value).")
d.p(f"The shape of the result differs from the literature more than its height does. Arm B’s Sp ({SP_B:.1f} %) is **lower than {n_sp_above} of the {len(rows)} papers** (only {min(f(r['sp']) for r in rows):.1f} % {cite('ma20')} is lower; the others lie at 67–86 %), "
    f"while its derived Se (≈ {SE_B:.1f} %) is above every from-scratch system except ARSC-Net (46.4 %) and comparable to the AST family (40.6–45.7 % {cite('bae', 'kim24sg', 'kim24bts')}). Several papers show the opposite trade-off: "
    f"Yang et al. {cite('yang20')} reach Sp 81.3 % with Se 17.8 %, Pham et al. {cite('pham22')} Sp 85.6 % with Se 30.0 %. The same score can therefore hide very different clinical behaviour: PulmoScan flags more abnormal cycles and more healthy ones.")
d.p("**Likely reasons (consistent with the evidence, not proven):**")
d.bullets([
    "**Class weighting and focal loss.** The training uses class weights and focal loss that favour the abnormal classes (Brief Rev 2 §6); this moves operating point towards high Se / low Sp. The literature mostly trains without such weights and lands at high Sp.",
    f"**No pre-training and a small training set.** 2,891 training cycles and 522,763 parameters; all systems above 57 % use ImageNet, AudioSet or LAION pre-training {cite('pham22', 'nguyen','moummad', 'bae', 'kim24sg', 'kim24bts', 'ast')}, which the project deliberately excludes (it must fit an ESP32-S3).",
    f"**Input window.** The 63-frame crop discarded 62 % of every cycle; widening to 192 frames recovers 92.9 % of the audio. Longer inputs help in the literature too (RespireNet’s blank-region clipping and padding {cite('gairola')}), and the fix explains most of the +{ARM_B - ARM_A:.1f}-point gain.",
    "**Validation optimism.** Early stopping on the same split used for reporting inflates the number; the knowledge-distillation experiment in the brief fell from 64.4 % (validation) to 48.6 % (test), a 16-point drop. The Arm B figure should be expected to move down on the test split.",
    f"**Patient-level split.** The project’s split is patient-independent and was re-verified; this avoids the leakage that inflates the 95 %+ accuracies of some public repositories (Brief §10) and of accuracy-only papers such as {cite('abadade')} (96 %), which are therefore **not** comparable and not used."])

d.h1("3  Model size and deployment")
rows_t = [["System", "Parameters / memory", "Pre-training", "Score [%]", "Platform and latency reported"],
          ["PulmoScan B (adopted in Rev A)", f"522,763 params, {bud['B 192f  (Rev A, adopted)']['size_kb']:.1f} kB int8, arena ≈ 960 kB", "none", f"{ARM_B:.2f} (val.)", "PC only; ESP32-S3 not measured; 346.9 MMAC"],
          ["PulmoScan L1 (half width)", f"131,851 params, {bud['L1 192f width x0.5']['size_kb']:.1f} kB int8, arena 480 kB", "none", "not trained", "PC 3.6 ms; calculated 0.74 s per window at an assumed 150 MMAC/s"],
          [f"AST family {cite('ast', 'bae', 'kim24bts')}", "≈ 87 M params (AST) → about 166× model B", "ImageNet + AudioSet", "61.5–63.5", "GPU; no latency"],
          [f"CNN6 contrastive {cite('moummad')}", "≈ 4.8 M params (Task 9 note) → about 9× model B", "AudioSet", "57.55", "n.r."],
          [f"CNN–RNN, log-quantised {cite('acharya')}", "≈ 4× memory saving from quantisation", "none", "66.31 (own protocol, not official)", "wearable target, platform not named"],
          [f"TinyML CNN {cite('abadade')}", "quantised, size n.r.", "none", "accuracy 96 % (not comparable)", "low-power devices; no latency, memory or energy given"]]
d.table(rows_t, [4.2, 4.8, 2.6, 2.6, 3.8], caption="Size and deployment evidence", size=7.6)
d.p(f"**Better:** at 0.52 M parameters model B is about 166 times smaller than AST and 9 times smaller than a CNN6 backbone, and it scores {ARM_B:.1f} % against 57.6 % for CNN6 {cite('moummad')}: the gap to the pre-trained models is the price of that size. "
    "**Worse / not shown:** model B needs 346.9 MMAC per window, which at the assumed ESP32-S3 throughput is 2.3 s for a 1.536 s cadence; only the untrained variants L1–L3 fit. Among the 40 papers only Acharya and Basu "
    f"{cite('acharya')} and Abadade et al. {cite('abadade')} target a low-power device, and **neither reports latency, memory in kB or energy**, so there is no published figure to compare PulmoScan’s ESP32-S3 timing against; the same holds for dashboard latency or data-handling performance. "
    "These comparisons will be possible only once HM-12 and HM-7 are measured.")

d.h1("4  Sources of error and limitations of this comparison")
rows_t = [["#", "Source of error", "Direction / size", "What would reduce it"],
          ["1", "Validation instead of test set; early stopping on the same set", "optimistic; brief expects 48–54 % on test, the distilled student lost 16 points", "run the single pre-registered test evaluation"],
          ["2", "Test-set composition: Normal 47 % vs 63 % in validation; the official Score weights Sp on Normal alone", "moves the Score independently of model quality", "report Se and Sp with the Score; bootstrap over patients"],
          ["3", "Three seeds; Arm A seeds span 37–54 %", "SD of 0.34 for Arm B is itself uncertain", f"≥ 5 seeds as in {cite('bae')}"],
          ["4", "Both-class has 29 validation cycles: one cycle = 3.4 points of recall", "per-class recall ± several points", "more data; pooled Se is more stable"],
          ["5", "Derived Se of Arm B from a mean Normal recall and a mean Score", "an approximation; true per-seed Se/Sp not available", "obtain the run ledger (results/sem7_window_runs.json)"],
          ["6", "Literature numbers copied from abstracts / comparison tables, some second-hand (flagged in Task 9, e.g. entries 3–5)", "unknown, probably ≤ 0.1 point for official-split rows", "check each value in the full paper"],
          ["7", "Different pre-processing, devices, sampling rates and class-weight conventions between papers", "not quantifiable", "re-train a published method on the project split"],
          ["8", "Saved-matrix Score (41.96 %) contradicts the brief (50.53 %) and the README (Normal recall 97 %)", "up to 9 points for one model", "recover the original checkpoint and recompute"],
          ["9", "PC instead of device for all timing", "orders of magnitude", "HM-12 on the ESP32-S3"]]
d.table(rows_t, [0.7, 6.8, 4.9, 4.8], caption="Sources of error", size=7.6)

d.h1("5  Summary of the comparison")
rows_t = [["Aspect", "PulmoScan (measured)", "Literature (Task 9 table)", "Verdict"],
          ["Official Score, from-scratch class", f"{ARM_B:.2f} % (val.)", f"{min(sc_s):.1f}–{max(sc_s):.1f} % (median {st.median(sc_s):.1f})", f"**inside the band, above the median** (above {n_below_B} of {n_scr})"],
          ["Official Score, pre-trained class", f"{ARM_B:.2f} %", f"{min(sc_p):.1f}–{max(sc_p):.1f} %", "**worse** by 1.4–9.7 points"],
          ["Sensitivity", f"≈ {SE_B:.1f} % (d)", "17.8–46.4 % from scratch; 30–45.7 % pre-trained", "**better than 5 of 6 from-scratch, equal to AST family**"],
          ["Specificity", f"{SP_B:.1f} %", f"{min(f(r['sp']) for r in rows):.1f}–{max(f(r['sp']) for r in rows):.1f} %", f"**worse than {n_sp_above} of {len(rows)}**"],
          ["Spread over seeds", "± 0.34 (Arm B), ± 7.07 (Arm A)", "± 0.61, ± 0.80 (2 papers report it)", "comparable; shows why seeds must be reported"],
          ["Model size", "0.52 M params / 534 kB", "AST 87 M; CNN6 4.8 M", "**much smaller**"],
          ["On-device latency, energy", "not measured", "not reported by any of the 40", "no comparison possible"]]
d.table(rows_t, [3.6, 4.0, 5.0, 4.6], caption="Better / worse at a glance", size=7.8)

d.h1("References")
for line in cite.listing():
    d.p(line, size=8, after=2)
d.p("Task 9 table numbers of the compared papers: " + ", ".join(f"#{n}" for n in sorted(KEY)) + ". " + "Entries marked CHECK: title, authors, venue and year were confirmed by web search; pages or DOI were not.", size=8, italic=True)
d.p("Project sources: Sem 7 Brief Rev 2 (6 Sept 2026), §§3, 5, 6, 10, 11; tests/TC-01…TC-04; Task 14 and Task 21/22 of this series.", size=8, italic=True)

finish(d, "Task23_Literature_Performance_Analysis.docx")
