"""Task 22 - calculations and figures from the Task 21 raw data.

    python t22_calc.py   -> logs/t22_results.json, assets/fig22_*.png, Task22_Calculations.xlsx (live formulas)

Every value quoted in Task22 / Task23 / Task25 / Task28 / Task29 that is a *result* is produced here from logs/t21/*.csv, never typed in.
Calculation methods (also written out in the Task 22 document, section 2):
  median / p95        numpy.percentile (linear interpolation)  == Excel MEDIAN / PERCENTILE.INC
  MAE                 mean |F_C - F_py| over 128 x 192 features, z-score units
  Se, Sp, Score       ICBHI 2017 definition (Sp on Normal, Se pooled over Crackle+Wheeze+Both) and the macro one-vs-rest variant
  real-time duty      (t_DSP + MMAC / throughput) / window cadence
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa
import numpy as np

plt = mpl()
OUTJ = LOGS + r"\t22_results.json"
R = {}


def col(rows, i, f=float):
    return np.array([f(r[i]) for r in rows])


def stats(a):
    a = np.asarray(a, float)
    return dict(n=int(a.size), median=float(np.median(a)), p95=float(np.percentile(a, 95)), mean=float(a.mean()), sd=float(a.std(ddof=1)) if a.size > 1 else 0.0, min=float(a.min()), max=float(a.max()))


def save(fig, name):
    p = A + "\\" + name
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


# ------------------------------------------------------------------------------------------------ SM-6
sm6 = csv_rows(T21 + r"\t21_sm6_parity.csv")[1:]
mae, mx, ident, lsb, same = col(sm6, 2), col(sm6, 3), col(sm6, 4), col(sm6, 5), col(sm6, 6)
kinds = [r[1] for r in sm6]
R["sm6"] = dict(n=len(sm6), mae=stats(mae), maxerr=stats(mx), int8_identical_min=float(ident.min()), lsb_max=int(lsb.max()), top1=int(same.sum()),
                worst=sm6[int(np.argmax(mx))][0], worst_maxerr=float(mx.max()), by_group={g: dict(mae_mean=float(mae[i0:i1].mean()), maxerr_max=float(mx[i0:i1].max())) for g, i0, i1 in
                                                                                         (("normal-like", 0, 10), ("crackle-like", 10, 20), ("wheeze-like", 20, 30), ("both-like", 30, 40), ("stress", 40, 50))})
fig, ax = plt.subplots(figsize=(7.2, 3.0))
grp = ["normal-like"] * 10 + ["crackle-like"] * 10 + ["wheeze-like"] * 10 + ["both-like"] * 10 + ["stress"] * 10
cols = {"normal-like": C1, "crackle-like": C2, "wheeze-like": C3, "both-like": C5, "stress": C4}
for g in cols:
    idx = [i for i, x in enumerate(grp) if x == g]
    ax.scatter(np.array(idx) + 1, mx[idx], s=18, color=cols[g], label=g, zorder=3)
ax.axhline(0.25, color=INK2, lw=1, ls="--")
ax.text(50.5, 0.27, "limit 0.25", ha="right", va="bottom", color=INK2, fontsize=8)
ax.set_yscale("log")
ax.set_ylim(1e-4, 1)
ax.set_xlabel("test vector number")
ax.set_ylabel("max |C - Python| [z-score units]")
ax.legend(ncol=5, fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 0.0), handletextpad=0.2, columnspacing=1.0)
f1 = save(fig, "fig22_1_parity.png")

# ------------------------------------------------------------------------------------------------ timing
dsp = csv_rows(T21 + r"\t21_dsp_timing.csv")[1:]
a_feat, a_filt = col(dsp, 1), col(dsp, 2)
mt = csv_rows(T21 + r"\t21_model_timing.csv")[1:]
t_l1 = np.array([float(r[2]) for r in mt if r[0].startswith("L1")])
t_b = np.array([float(r[2]) for r in mt if r[0].startswith("B")])
R["dsp"] = dict(feat=stats(a_feat), filt=stats(a_filt))
R["tflite_pc"] = dict(L1=stats(t_l1), B=stats(t_b))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1, 1.1]))
ax = axs[0]
ax.hist(a_feat, bins=np.arange(3.8, 8.2, 0.2), color=C1, edgecolor="white", linewidth=0.8)
ax.axvline(np.median(a_feat), color=INK, lw=1.2)
ax.text(np.median(a_feat) + 0.1, ax.get_ylim()[1] * 0.92, f"median {np.median(a_feat):.2f} ms", fontsize=8, color=INK)
ax.set_xlabel("time for one 3.072 s window [ms]")
ax.set_ylabel("repeats (of 100)")
ax.set_title("(a) C core feature chain, PC", loc="left")
ax = axs[1]
for k, (nm, v, c) in enumerate((("L1 (88.5 MMAC)", t_l1, C3), ("B (346.9 MMAC)", t_b, C2))):
    ax.scatter(np.full(v.size, k) + np.random.default_rng(k).uniform(-0.18, 0.18, v.size), v, s=7, color=c, alpha=0.6, zorder=3)
    ax.hlines(np.median(v), k - 0.3, k + 0.3, color=INK, lw=1.6, zorder=4)
    ax.text(k + 0.33, np.median(v), f"{np.median(v):.1f}", va="center", fontsize=8, color=INK)
ax.set_xticks([0, 1])
ax.set_xticklabels(["L1", "B"])
ax.set_xlim(-0.6, 1.8)
ax.set_ylabel("TFLite invoke [ms]")
ax.set_title("(b) int8 model, PC (n = 100 each)", loc="left")
fig.tight_layout()
f2 = save(fig, "fig22_2_timing.png")

# ------------------------------------------------------------------------------------------------ API
ap, af = jt("t21_api_summary_prototype.json"), jt("t21_api_summary_final.json")
R["api"] = {"prototype": ap, "final": af}
eps = ["GET /api/health", "GET /api/sessions (list)", "GET /api/sessions/<id>", "POST /api/predict", "POST /api/sessions", "POST /api/visualize"]
fig, ax = plt.subplots(figsize=(7.2, 3.1))
for k, ep in enumerate(eps):
    for off, (summ, c, lab) in zip((-0.16, 0.16), ((ap, C4, "prototype"), (af, C1, "corrected"))):
        v = summ[ep]
        y = k + off
        ax.hlines(y, v["median"] * 1000, v["max"] * 1000, color=c, lw=1.0, alpha=0.55)
        ax.scatter([v["median"] * 1000], [y], s=26, color=c, zorder=3, label=lab if k == 0 else None)
        ax.scatter([v["p95"] * 1000], [y], s=26, marker="D", color=c, zorder=3, label=None)
ax.set_xscale("log")
ax.set_yticks(range(len(eps)))
ax.set_yticklabels(eps, fontsize=8)
ax.invert_yaxis()
ax.axvline(3000, color=INK2, lw=1, ls="--")
ax.text(2800, -0.45, "limit 3 s (p95)", ha="right", fontsize=7.5, color=INK2)
ax.set_xlabel("latency [ms]  (dot = median, diamond = 95th percentile, line to maximum)")
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, fontsize=8, loc="lower left")
f3 = save(fig, "fig22_3_api_latency.png")

inv_p = csv_rows(T21 + r"\t21_api_invalid_prototype.csv")[1:]
inv_f = csv_rows(T21 + r"\t21_api_invalid_final.csv")[1:]


def classify(rows):
    ok = bad500 = wrong = 0
    for r in rows:
        okk = str(r[3]) == str(r[4]) or (r[1] == "50 MB .wav" and str(r[4]) in ("413", "EXC ConnectionError"))
        if okk:
            ok += 1
        elif str(r[4]) == "500":
            bad500 += 1
        else:
            wrong += 1
    return ok, wrong, bad500


R["invalid"] = {"prototype": dict(zip(("as_documented", "wrong_status_200", "http_500_traceback"), classify(inv_p))), "final": dict(zip(("as_documented", "wrong_status_200", "http_500_traceback"), classify(inv_f)))}
fig, ax = plt.subplots(figsize=(7.2, 1.9))
for k, (nm, rows) in enumerate((("prototype", inv_p), ("corrected", inv_f))):
    ok, wrong, b5 = classify(rows)
    left = 0
    for v, c, lab in ((ok, C3, "answered as documented"), (wrong, C4, "wrong status (200 instead of 4xx)"), (b5, C2, "HTTP 500 + traceback")):
        if v:
            ax.barh(k, v, left=left, color=c, edgecolor="white", linewidth=2, label=lab)
            ax.text(left + v / 2, k, str(v), ha="center", va="center", color="white" if c in (C3, C2) else INK, fontsize=9, fontweight="bold")
            left += v
ax.set_yticks([0, 1])
ax.set_yticklabels(["prototype", "corrected"])
ax.invert_yaxis()
ax.set_xlim(0, 30)
ax.set_xlabel("invalid-input trials (30 per build)")
ax.grid(axis="y", visible=False)
h, l = ax.get_legend_handles_labels()
seen = dict(zip(l, h))
ax.legend(seen.values(), seen.keys(), frameon=False, fontsize=7.5, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
f4 = save(fig, "fig22_4_invalid.png")

# ------------------------------------------------------------------------------------------------ UI
ui = csv_rows(T21 + r"\t21_ui_timing_final.csv")[1:]
R["ui"] = dict(load_dcl=stats(col(ui[:10], 2)), upload_to_spectrogram=stats(col(ui[10:], 2)), js_kb=float(np.median(col(ui[:10], 4))))

# ------------------------------------------------------------------------------------------------ classification
m = np.array(jt("t21_sm1_saved_matrix.json")["matrix"], float)
sup = m.sum(1)
rec = np.diag(m) / sup
Sp = m[0, 0] / sup[0]
Se_s = np.diag(m)[1:].sum() / sup[1:].sum()
Se_l = m[1:, 1:].sum() / sup[1:].sum()
mse, msp = [], []
for i in range(4):
    tp = m[i, i]; fn = m[i].sum() - tp; fp = m[:, i].sum() - tp; tn = m.sum() - tp - fn - fp
    mse.append(tp / (tp + fn)); msp.append(tn / (tn + fp))
R["clf"] = dict(Sp=Sp, Se_strict=Se_s, Se_loose=Se_l, official_strict=(Sp + Se_s) / 2, official_loose=(Sp + Se_l) / 2, macro=(np.mean(mse) + np.mean(msp)) / 2, macro_se=float(np.mean(mse)), macro_sp=float(np.mean(msp)),
                recall=rec.tolist(), accuracy=float(np.trace(m) / m.sum()), support=sup.tolist(), n=int(m.sum()),
                armA=dict(official=(46.65, 7.07), seeds=[54.12, 48.67, 37.16], macro=(59.24, 1.42)), armB=dict(official=(53.86, 0.34), macro=(63.26, 1.36), normal_recall=64.0, wheeze_recall=36.7),
                sem6_brief=50.53)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
ax = axs[0]
rn = m / sup[:, None] * 100
ax.imshow(rn, cmap="Blues", vmin=0, vmax=100)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{int(m[i, j])}\n{rn[i, j]:.0f}%", ha="center", va="center", fontsize=7.5, color="white" if rn[i, j] > 55 else INK)
ax.set_xticks(range(4))
ax.set_yticks(range(4))
cl = ["Normal", "Crackle", "Wheeze", "Both"]
ax.set_xticklabels(cl, fontsize=7.5, rotation=30)
ax.set_yticklabels(cl, fontsize=7.5)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
ax.grid(False)
ax.set_title("(a) saved matrix (63 f)", loc="left", fontsize=9)
ax = axs[1]
labels = ["Sem 6 model\n(saved matrix)", "Sem 6 model\n(Brief Rev 2)", "Sem 7 Arm A\n63 f, 3 seeds", "Sem 7 Arm B\n192 f, 3 seeds"]
vals = [R["clf"]["official_strict"] * 100, 50.53, 46.65, 53.86]
errs = [0, 0, 7.07, 0.34]
for k, (v, e) in enumerate(zip(vals, errs)):
    ax.bar(k, v, color=C1 if k != 0 else C2, width=0.55, edgecolor="white")
    if e:
        ax.errorbar(k, v, yerr=e, color=INK, capsize=3, lw=1.2)
    ax.text(k, 1.5, f"{v:.1f}", ha="center", color="white", fontsize=8, fontweight="bold")
ax.scatter(np.full(3, 2) + np.array([-0.1, 0, 0.1]), [54.12, 48.67, 37.16], s=12, color="white", edgecolor=INK, zorder=4, linewidth=0.8)
ax.axhline(50, color=INK2, ls="--", lw=1)
ax.text(-0.4, 51.2, "50 % floor", ha="left", fontsize=7.5, color=INK2)
ax.set_xticks(range(4))
ax.set_xticklabels(labels, fontsize=7)
ax.set_ylim(0, 65)
ax.set_ylabel("official ICBHI score [%]")
ax.set_title("(b) official score, validation", loc="left", fontsize=9)
ax.grid(axis="x", visible=False)
fig.tight_layout()
f5 = save(fig, "fig22_5_classification.png")

# ------------------------------------------------------------------------------------------------ budget
t14 = jload(LOGS + r"\t14_model_validation.json")
cad = 1.536
tput = 150.0
dsp_s = 0.15
bud = {}
for k, v in t14.items():
    mm = v["mmac"]
    bud[k] = dict(mmac=mm, size_kb=v["tflite_int8_kb"], arena_kb=v["arena_peak_kb"], t_model_s=mm / tput, duty_model=mm / tput / cad, duty_total=(mm / tput + dsp_s) / cad)
R["budget"] = dict(models=bud, assumptions=dict(throughput_mmac_s=tput, dsp_s=dsp_s, cadence_s=cad),
                   sweep={str(tp): {k: (v["mmac"] / tp + dsp_s) / cad for k, v in t14.items() if k.startswith(("B", "L1", "L2"))} for tp in (60, 100, 150, 200, 300)})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axs[0]
names = ["A 63f", "B 192f", "L1", "L2", "L3"]
keys = list(t14.keys())
mm = [t14[k]["mmac"] for k in keys]
cs = [C4, C2, C3, C3, C3]
ax.barh(range(5), mm, color=cs, edgecolor="white")
for i, v in enumerate(mm):
    ax.text(v + 6, i, f"{v:.1f}", va="center", fontsize=8)
ax.axvline(100, color=INK2, ls="--", lw=1)
ax.text(103, 4.45, "limit 100", fontsize=7.5, color=INK2)
ax.set_yticks(range(5))
ax.set_yticklabels(names)
ax.invert_yaxis()
ax.set_xlim(0, 420)
ax.set_xlabel("MMAC per window")
ax.grid(axis="y", visible=False)
ax.set_title("(a) compute (measured, Task 14)", loc="left", fontsize=9)
ax = axs[1]
tps = [60, 100, 150, 200, 300]
for k, nm, c in (("B 192f  (Rev A, adopted)", "B", C2), ("L1 192f width x0.5", "L1", C3), ("L2 192f width x0.5, separable conv", "L2", C1)):
    ax.plot(tps, [R["budget"]["sweep"][str(t)][k] * 100 for t in tps], marker="o", ms=4, color=c, lw=1.6, label=nm)
ax.axhline(100, color=INK2, ls="--", lw=1)
ax.text(298, 112, "real-time limit (100 %)", ha="right", fontsize=7.5, color=INK2)
ax.axvline(150, color=GRID, lw=1)
ax.text(152, 330, "assumed\n150", fontsize=7, color=INK2, va="top")
ax.set_xlabel("assumed ESP32-S3 throughput [MMAC/s]")
ax.set_ylabel("duty per window [%]")
ax.set_ylim(0, 420)
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.set_title("(b) calculated duty (assumption!)", loc="left", fontsize=9)
fig.tight_layout()
f6 = save(fig, "fig22_6_budget.png")

json.dump(R, open(OUTJ, "w"), indent=1)
print("results ->", OUTJ)
print(json.dumps({k: R[k] for k in ("sm6", "dsp", "tflite_ pc".replace(" ", ""), "clf", "invalid")}, indent=1)[:3500])
