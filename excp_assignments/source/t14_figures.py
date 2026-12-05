"""Task 14 figures: LTspice buzzer comparison (parsed from the .raw files produced by today's batch runs),
model feasibility charts, console captures rendered as images, and a machine-readable results summary."""
import json, re, os
import numpy as np
import ltspice
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"
LT = EX + r"\logs\ltspice_rerun"
val = json.load(open(EX + r"\logs\t14_model_validation.json"))

# ---------------------------------------------------------------- buzzer comparison from .raw
def load(name):
    l = ltspice.Ltspice(LT + "\\" + name)
    l.parse()
    return l


fig, ax = plt.subplots(2, 2, figsize=(12, 6.6), constrained_layout=True)
for col, (nm, ttl, color) in enumerate([("04_buzzer_driver.raw", "Rev A: 2N7002 (Rds(on) \u2248 6.7 \u03a9)", "#d62728"),
                                         ("04b_buzzer_driver_RevA1_logiclevel.raw", "Rev A.1: logic-level FET (Rds(on) \u2248 40 m\u03a9)", "#2ca02c")]):
    l = load(nm)
    n_steps = l.case_count
    # coil 8 ohm = step 0, 100 ohm = step 3
    for step, lab, lw in ((0, "R_coil = 8 \u03a9", 1.2), (3, "R_coil = 100 \u03a9", 1.0)):
        t = l.get_time(step) * 1e3
        vd = l.get_data("V(d)", step)
        i = l.get_data("I(Lc)", step) * 1e3
        m = (t > 2.0) & (t < 2.9)
        ax[0, col].plot(t[m], vd[m], lw=lw, label=lab)
        ax[1, col].plot(t[m], i[m], lw=lw, label=lab)
    ax[0, col].set_title(ttl, fontsize=10)
    ax[0, col].set_ylabel("V(drain) [V]")
    ax[0, col].set_ylim(-0.3, 4.8)
    ax[1, col].set_ylabel("coil current [mA]")
    ax[1, col].set_xlabel("time [ms]")
    ax[1, col].set_ylim(-20, 340)
    ax[0, col].legend(fontsize=8, loc="upper right")
    for a in (ax[0, col], ax[1, col]):
        a.grid(alpha=.3)
ax[0, 0].annotate("on-state drop 1.44 V\n(44 % of the 3.3 V supply)", xy=(2.40, 1.44), xytext=(2.45, 2.6), arrowprops=dict(arrowstyle="->"), fontsize=8)
ax[0, 1].annotate("on-state drop 16 mV", xy=(2.40, 0.016), xytext=(2.45, 1.5), arrowprops=dict(arrowstyle="->"), fontsize=8)
fig.suptitle("LTspice test 04 re-run: buzzer low-side driver, 2.7 kHz drive, flyback spike clamped to 4.2\u20134.3 V in both cases", fontsize=10.5, weight="bold")
fig.savefig(A + r"\t14_ltspice_buzzer_compare.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- model feasibility charts
names = ["A  63f\n(Sem6)", "B  192f\n(Rev A)", "L1  x0.5", "L2  x0.5\n+sep.conv", "L3  x0.25"]
keys = list(val.keys())
mm = [val[k]["mmac"] for k in keys]
sz = [val[k]["tflite_int8_kb"] for k in keys]
ar = [val[k]["arena_peak_kb"] for k in keys]
cols = ["#999999", "#d62728", "#2ca02c", "#2ca02c", "#2ca02c"]
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
ax[0].bar(names, mm, color=cols)
ax[0].axhline(60, color="k", ls="--", lw=1)
ax[0].text(4.45, 66, "60 MMAC assumed\nin Rev A model", ha="right", fontsize=8)
for i, v in enumerate(mm):
    ax[0].text(i, v + 6, f"{v:.0f}", ha="center", fontsize=8)
ax[0].set_ylabel("MMAC per window")
ax[0].set_title("A. Compute per classification (measured)", fontsize=10)
w = 0.38
x = np.arange(len(names))
ax[1].bar(x - w / 2, sz, w, color="#4c78a8", label="int8 model [kB]")
ax[1].bar(x + w / 2, ar, w, color="#f58518", label="activation arena [kB]")
ax[1].axhline(300, color="k", ls="--", lw=1)
ax[1].text(4.45, 315, "300 kB arena assumed", ha="right", fontsize=8)
ax[1].set_xticks(x)
ax[1].set_xticklabels(names, fontsize=8)
ax[1].legend(fontsize=8)
ax[1].set_title("B. Memory (all in PSRAM; SRAM = 512 kB)", fontsize=10)
thr = np.linspace(40, 300, 100)
for nm, m_, c in (("B  (Rev A)", mm[1], "#d62728"), ("L1  x0.5", mm[2], "#2ca02c"), ("L2  x0.5 + sep.conv", mm[3], "#17becf")):
    ax[2].plot(thr, (m_ / thr + 0.15) / 1.536 * 100, label=nm, color=c)
ax[2].axhline(100, color="k", ls="--")
ax[2].axvline(150, color="#888", ls=":")
ax[2].text(152, 330, "assumed 150 MMAC/s", fontsize=8, rotation=90, va="top")
ax[2].set_ylim(0, 350)
ax[2].set_xlabel("effective ESP-NN throughput [MMAC/s]")
ax[2].set_ylabel("real-time duty [%]  (50 % overlap)")
ax[2].legend(fontsize=8)
ax[2].set_title("C. Duty vs throughput (incl. 0.15 s DSP)", fontsize=10)
ax[2].grid(alpha=.3)
fig.savefig(A + r"\t14_model_feasibility.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- console captures as images
def console_png(text_path, out_png, title, max_lines=60):
    txt = open(text_path, encoding="utf-8", errors="replace").read().splitlines()[:max_lines]
    h = 0.19 * (len(txt) + 3)
    fig = plt.figure(figsize=(10.5, h))
    fig.patch.set_facecolor("#0c0c0c")
    fig.text(0.01, 1 - 0.18 / h, f"$ {title}", color="#7ee787", family="monospace", fontsize=8.5, va="top")
    for i, ln in enumerate(txt):
        fig.text(0.01, 1 - (0.18 * (i + 2)) / h, ln[:150], color="#d0d0d0", family="monospace", fontsize=8, va="top")
    fig.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


console_png(EX + r"\logs\t14_dsp_validation_console.txt", A + r"\t14_console_dsp.png", "python source/t14_dsp_validation.py")

# model summary text
lines = []
for k, r in val.items():
    lines.append(f"{k:38s} params={r['params']:>8,}  MMAC={r['mmac']:6.1f}  int8={r['tflite_int8_kb']:6.1f} kB  arena~{r['arena_peak_kb']:5.0f} kB  host={r['host_ms']:5.1f} ms")
open(EX + r"\logs\t14_model_console.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
console_png(EX + r"\logs\t14_model_console.txt", A + r"\t14_console_model.png", "python source/t14_model_validation.py   (summary)")

# ---------------------------------------------------------------- results summary json
def lastlog(name):
    return open(LT + "\\" + name, encoding="latin-1").read()


res = {"ltspice_files_rerun": sorted(f for f in os.listdir(LT) if f.endswith(".cir")),
       "model": {k: {kk: v for kk, v in r.items() if kk != "layers"} for k, r in val.items()}}
json.dump(res, open(EX + r"\logs\t14_results_summary.json", "w"), indent=1)
print("figures done")
