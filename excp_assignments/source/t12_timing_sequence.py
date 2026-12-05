"""Task 12 - timing diagrams (I2S bit level, system level) and UML sequence diagram, drawn with matplotlib.
Editable sources are written next to them: .puml (PlantUML) and WaveDrom .json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"
D = EX + r"\design_files"

# ============================================================= (a) I2S bit-level timing ====================
fig, ax = plt.subplots(3, 1, figsize=(12, 4.6), sharex=True, constrained_layout=True)
N = 36
t = np.arange(0, N + 1)
# BCLK: rising edge at integer + 0.5? draw with period 1: low first half, high second half
xs, ys = [], []
for k in range(N):
    xs += [k, k + 0.5, k + 0.5, k + 1]
    ys += [0, 0, 1, 1]
    # falling edge at k+1 handled by next iteration (starts low at k+1)
ax[0].step(np.array(xs), np.array(ys), where="post", color="#1f77b4")
xs2, ys2 = [], []
for k in range(N):
    xs2 += [k, k + 0.5]
    ys2 += [0, 1]
# redraw as clean square wave
bx, by = [0], [0]
for k in range(N):
    bx += [k + 0.5, k + 0.5, k + 1, k + 1]
    by += [0, 1, 1, 0]
ax[0].cla()
ax[0].plot(bx, by, color="#1f77b4", lw=1.4)
ax[0].set_ylim(-0.3, 1.5)
ax[0].set_yticks([])
ax[0].set_ylabel("BCLK\n(IO4)", rotation=0, labelpad=34, va="center")
# WS: low for cycles 0..31 (left slot), high 32..35 (right slot starts)
wx, wy = [-1, 0, 0, 32, 32, N], [1, 1, 0, 0, 1, 1]
ax[1].plot(wx, wy, color="#d62728", lw=1.6)
ax[1].set_ylim(-0.3, 1.5)
ax[1].set_yticks([])
ax[1].set_ylabel("WS\n(IO5)", rotation=0, labelpad=34, va="center")
ax[1].text(15, 0.35, "LEFT slot  (WS = 0)  -  ICS-43434 drives SD, L/R pin = GND", ha="center", fontsize=9)
ax[1].text(34, 1.15, "right slot: SD Hi-Z", ha="center", fontsize=8)
# SD: MSB one BCLK after WS edge: cycles 1..24 carry D23..D0 ; 25..31 zero padding
ax[2].set_ylim(-0.3, 1.5)
ax[2].set_yticks([])
ax[2].set_ylabel("SD\n(IO6)", rotation=0, labelpad=34, va="center")
rng = np.random.default_rng(3)
bits = rng.integers(0, 2, 24)
for i in range(24):
    k = 1 + i
    lab = f"D{23 - i}"
    ax[2].add_patch(Rectangle((k, 0.1), 1, 0.8, fc="#fff3c4" if bits[i] else "#e3ecf7", ec="#555", lw=0.8))
    ax[2].text(k + 0.5, 0.5, lab, ha="center", va="center", fontsize=6.3)
for k in range(25, 32):
    ax[2].add_patch(Rectangle((k, 0.1), 1, 0.8, fc="#eeeeee", ec="#aaa", lw=0.6))
    ax[2].text(k + 0.5, 0.5, "0", ha="center", va="center", fontsize=6.3, color="#777")
ax[2].plot([32, N], [0.5, 0.5], color="#999", ls=":")
ax[2].set_xlim(-1, N)
for a_ in ax:
    for k in (0, 32):
        a_.axvline(k, color="#d62728", lw=0.6, ls=":")
ax[2].annotate("", xy=(1, 1.25), xytext=(0, 1.25), arrowprops=dict(arrowstyle="<->", lw=0.9))
ax[2].text(0.5, 1.33, "1 BCLK delay", ha="center", fontsize=7)
ax[2].set_xlabel("BCLK cycles from the WS falling edge   (tBCLK = 1 / (64 x 16 kHz) = 976.6 ns;  frame = 64 BCLK = 62.5 us;  24-bit data, MSB first, in a 32-bit slot)")
fig.suptitle("Fig. 12-4a  I\u00b2S receive timing, ICS-43434 -> ESP32-S3 (16 kHz, 24-bit, left slot)", fontsize=11, weight="bold")
fig.savefig(A + r"\fig12_4a_timing_i2s.png", dpi=170)
plt.close(fig)

# ============================================================= (b) system-level timing ======================
T_DEB = 0.03
T_WIN = 3.072
STEP = 1.536                  # 50 % overlap
ready = [T_DEB + T_WIN + k * STEP for k in range(3)]       # 3.102, 4.638, 6.174
T_DSP = 0.15                 # estimate
T_INF_L1 = 88.5 / 150.0      # 0.59 s : candidate L1 model at assumed 150 MMAC/s
T_INF_B = 346.9 / 150.0      # 2.31 s : Rev A model B at assumed 150 MMAC/s


def schedule(t_inf):
    segs, t_free = [], 0.0
    for r in ready:
        s0 = max(r, t_free)
        segs.append((s0, s0 + T_DSP, s0 + T_DSP + t_inf))
        t_free = s0 + T_DSP + t_inf
    return segs


L1 = schedule(T_INF_L1)
B = schedule(T_INF_B)
t_res = L1[-1][2] + 0.005
t_res_B = B[-1][2] + 0.005
BUZ = [(t_res + i * 0.3, t_res + i * 0.3 + 0.2) for i in range(3)]
SDW = (t_res, t_res + 0.25)
BLE_N = (t_res + 0.25, t_res + 0.30)
BLE_OFF = (t_res + 0.30, t_res + 0.30 + 4.0)
XMAX = 12.5

rows = ["BTN_CAP (IO1)", "Firmware state", "I\u00b2S DMA capture", "Window ready", "DSP + log-mel", "Inference  L1 (0.59 s)",
        "Inference  model B (2.31 s)", "SD write", "BLE", "RGB (DS1)", "Buzzer (IO14)", "Supply current (est.)"]
fig, axs = plt.subplots(len(rows), 1, figsize=(13, 10.2), sharex=True, constrained_layout=True)
for a_, nm in zip(axs, rows):
    a_.set_yticks([])
    a_.set_ylim(0, 1)
    a_.set_ylabel(nm, rotation=0, ha="right", va="center", fontsize=8)
    for sp in ("top", "right", "left"):
        a_.spines[sp].set_visible(False)
    a_.grid(axis="x", color="#ddd", lw=0.5)
axs[0].plot([0, 0.001, 0.001 + 0.15, 0.151, XMAX], [0, 0, 1, 0, 0], color="k")
axs[0].plot([-0.5, 0], [0, 0], color="k")
axs[0].text(0.2, 0.55, "press", fontsize=7)
# state
states = [(-0.5, 0, "IDLE", "#d5efd5"), (0, T_DEB, "", "#eee"), (T_DEB, L1[-1][0] + 0.0, "CAPTURE (3 windows, 50 % overlap)", "#dcf1dc"),
          (L1[-1][0], t_res, "ANALYSE", "#fbdcdc"), (t_res, t_res + 5.0, "RESULT (hold 5 s)", "#fff2b8"), (t_res + 5.0, XMAX, "IDLE", "#d5efd5")]
for a0, a1, lab, col in states:
    axs[1].add_patch(Rectangle((a0, 0.15), a1 - a0, 0.7, fc=col, ec="#555", lw=0.7))
    axs[1].text((a0 + a1) / 2, 0.5, lab, ha="center", va="center", fontsize=7)
axs[2].add_patch(Rectangle((T_DEB, 0.2), ready[-1] - T_DEB, 0.6, fc="#cfe8cf", ec="#3a8a3a"))
axs[2].text((T_DEB + ready[-1]) / 2, 0.5, "16 kHz PCM -> 4 s ring buffer (continuous)", ha="center", va="center", fontsize=7)
for i, r in enumerate(ready):
    axs[3].plot([r, r], [0, 1], color="#2a6db0", lw=2)
    axs[3].text(r + 0.05, 0.55, f"W{i+1} @ {r:.2f} s", fontsize=7)
for i, (s0, s1, s2) in enumerate(L1):
    axs[4].add_patch(Rectangle((s0, 0.2), s1 - s0, 0.6, fc="#cfe0f5", ec="#2a6db0"))
    axs[5].add_patch(Rectangle((s1, 0.2), s2 - s1, 0.6, fc="#f6c9c9", ec="#b03a3a"))
    axs[5].text((s1 + s2) / 2, 0.5, f"W{i+1}", ha="center", va="center", fontsize=7)
for i, (s0, s1, s2) in enumerate(B):
    axs[4].add_patch(Rectangle((s0, 0.2), s1 - s0, 0.6, fc="none", ec="#999", ls="--", lw=0.8)) if False else None
    axs[6].add_patch(Rectangle((s1, 0.2), s2 - s1, 0.6, fc="#f3d9d9", ec="#b03a3a", ls="--"))
    axs[6].text((s1 + s2) / 2, 0.5, f"W{i+1}", ha="center", va="center", fontsize=7)
axs[6].plot([t_res_B, t_res_B], [0, 1], color="#b03a3a", lw=2)
axs[6].text(t_res_B + 0.1, 0.55, f"result only at {t_res_B:.1f} s (queue backs up)", fontsize=7, color="#b03a3a")
axs[5].plot([t_res, t_res], [0, 1], color="#2f7d2f", lw=2)
axs[5].text(t_res + 0.1, 0.55, f"result at {t_res:.2f} s", fontsize=7, color="#2f7d2f")
axs[7].add_patch(Rectangle((SDW[0], 0.2), SDW[1] - SDW[0], 0.6, fc="#e6e6e6", ec="#666"))
axs[7].text(SDW[1] + 0.1, 0.5, "WAV + JSON (~200 kB, est. 1 MB/s)", va="center", fontsize=7)
axs[8].add_patch(Rectangle((BLE_N[0], 0.2), BLE_N[1] - BLE_N[0], 0.6, fc="#bcd7f0", ec="#2a6db0"))
axs[8].add_patch(Rectangle((BLE_OFF[0], 0.2), BLE_OFF[1] - BLE_OFF[0], 0.6, fc="#e1eefa", ec="#2a6db0", hatch="///"))
axs[8].text(BLE_OFF[0] + 2.0, 0.5, "WAV offload (est. 50 kB/s -> ~4 s) - background", ha="center", va="center", fontsize=7)
for a0, a1, lab, col in [(-0.5, T_DEB, "green breathing", "#d5efd5"), (T_DEB, ready[-1], "green solid", "#9fd89f"),
                         (ready[-1], t_res, "cyan (analysing)", "#a8e4ea"), (t_res, t_res + 5.0, "RESULT colour (class)", "#ffd27f"),
                         (t_res + 5.0, XMAX, "green breathing", "#d5efd5")]:
    axs[9].add_patch(Rectangle((a0, 0.15), a1 - a0, 0.7, fc=col, ec="#555", lw=0.6))
    axs[9].text((a0 + a1) / 2, 0.5, lab, ha="center", va="center", fontsize=6.5)
for b0, b1 in BUZ:
    axs[10].add_patch(Rectangle((b0, 0.2), b1 - b0, 0.6, fc="#fff2b8", ec="#b09a1a"))
axs[10].text(BUZ[-1][1] + 0.1, 0.5, "3 x 0.2 s beeps, only for abnormal classes", va="center", fontsize=7)
cx = [-0.5, 0, T_DEB]
cy = [55, 55, 105]
for (s0, s1, s2) in L1:
    cx += [s0, s0 + 0.0001, s2, s2 + 0.0001]
    cy += [105, 150, 150, 105]
cx += [t_res, t_res + 0.3, t_res + 0.3001, t_res + 4.3, t_res + 4.3001, XMAX]
cy += [130, 130, 90, 90, 55, 55]
axs[11].cla()
axs[11].set_ylabel("Supply current (est.)", rotation=0, ha="right", va="center", fontsize=8)
axs[11].step(cx, cy, where="post", color="#c9772b", lw=1.5)
axs[11].set_ylim(0, 190)
axs[11].set_yticks([55, 105, 150])
axs[11].tick_params(labelsize=7)
axs[11].grid(axis="x", color="#ddd", lw=0.5)
axs[11].set_xlabel("time since CAP press [s]     (processing times are ESTIMATES: DSP 0.15 s; inference = MMAC / 150 MMAC/s; currents from datasheets - to be measured, Task 10)")
axs[11].set_xlim(-0.5, XMAX)
fig.suptitle("Fig. 12-4b  System timing: one capture -> analyse -> result cycle", fontsize=12, weight="bold")
fig.savefig(A + r"\fig12_4b_timing_system.png", dpi=150)
plt.close(fig)
print(f"L1 result at {t_res:.2f} s ; model B result at {t_res_B:.2f} s ; per-window latency L1 {T_DSP+T_INF_L1:.2f} s, B {T_DSP+T_INF_B:.2f} s")

# ============================================================= (c) UML sequence ============================
parts = ["Clinician", "Firmware\n(ESP32-S3)", "Mic + sensors", "SD card", "Dashboard\n(browser)", "Flask API", "CNN model"]
X = np.linspace(1.0, 17.0, len(parts))
msgs = [
    (0, 1, "press CAP", "sync"),
    (1, 2, "start I\u00b2S DMA, read SpO\u2082/HR/IMU", "sync"),
    (2, 1, "PCM 16 kHz + vitals", "ret"),
    ("loop", "for each of 3 windows (3.072 s, 50 % overlap)"),
    (1, 1, "Butterworth \u2192 log-mel 128\u00d7192 \u2192 int8", "self"),
    (1, 1, "TFLM inference \u2192 softmax", "self"),
    ("end",),
    (1, 1, "average \u00d7 class weights \u2192 class", "self"),
    (1, 0, "RGB colour + buzzer (if abnormal)", "ret"),
    (1, 3, "write session WAV + JSON", "sync"),
    (3, 1, "ok / E-SD", "ret"),
    ("alt", "BLE connected or card inserted"),
    (1, 4, "result + WAV (BLE / SD, planned)", "sync"),
    (4, 5, "POST /api/predict (multipart .wav)", "sync"),
    (5, 5, "validate, load, 5 TTA variants, preprocess", "self"),
    (5, 6, "predict(batch)", "sync"),
    (6, 5, "softmax[4], softmax[7]", "ret"),
    (5, 4, "200 JSON (top_prediction, diagnosis)", "ret"),
    (4, 0, "display class, probabilities, spectrogram", "ret"),
    ("end",),
]
fig, ax = plt.subplots(figsize=(14, 10))
ax.set_xlim(0, 18.2)
y0, dy = 9.0, 0.0
n_rows = len([m for m in msgs if not (m[0] in ("loop", "alt", "end"))])
H = 0.52
ytop = 0.9
total = len(msgs) * H + 1.6
ax.set_ylim(total, 0)
ax.axis("off")
for x, p in zip(X, parts):
    ax.add_patch(FancyBboxPatch((x - 0.95, 0.1), 1.9, 0.7, boxstyle="round,pad=0.02", fc="#e3ecf7", ec="#2a6db0"))
    ax.text(x, 0.45, p, ha="center", va="center", fontsize=8.5, weight="bold")
    ax.plot([x, x], [0.8, total - 0.2], color="#888", lw=0.8, ls=(0, (4, 3)))
y = 1.35
frames = []
open_f = []
for m in msgs:
    if m[0] == "loop" or m[0] == "alt":
        open_f.append((m[0], m[1], y - 0.2))
        ax.text(0.2, y - 0.02, f"{m[0]}  [{m[1]}]", fontsize=7.5, color="#444", weight="bold", va="center")
        y += H * 0.9
        continue
    if m[0] == "end":
        k, lab, ys = open_f.pop()
        ax.add_patch(Rectangle((0.15, ys), 17.9, y - ys - 0.05, fc="none", ec="#999", lw=1.0, ls="-" if k == "loop" else "--"))
        y += H * 0.3
        continue
    a, b, lab, kind = m
    xa, xb = X[a], X[b]
    if kind == "self":
        ax.plot([xa, xa + 0.5, xa + 0.5, xa], [y - 0.12, y - 0.12, y + 0.14, y + 0.14], color="#222", lw=1.1)
        ax.annotate("", xy=(xa + 0.01, y + 0.14), xytext=(xa + 0.2, y + 0.14), arrowprops=dict(arrowstyle="-|>", color="#222", lw=1.1))
        ax.text(xa + 0.62, y, lab, fontsize=7.6, va="center")
    else:
        ls = (0, (4, 3)) if kind == "ret" else "-"
        ax.annotate("", xy=(xb, y), xytext=(xa, y), arrowprops=dict(arrowstyle="-|>" if kind == "sync" else "->", color="#222", lw=1.1, ls=ls))
        ax.text((xa + xb) / 2, y - 0.1, lab, ha="center", va="bottom", fontsize=7.6, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
    y += H
ax.set_title("Fig. 12-6  UML sequence diagram: one measurement from button press to dashboard display", fontsize=12, weight="bold", pad=10)
fig.savefig(A + r"\fig12_6_sequence.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------- editable text sources ----------------
puml = """@startuml
title PulmoScan - one measurement (editable PlantUML source for Fig. 12-6)
actor Clinician
participant "Firmware\\n(ESP32-S3)" as FW
participant "Mic + sensors" as HW
participant "SD card" as SD
participant "Dashboard\\n(browser)" as UI
participant "Flask API" as API
participant "CNN model" as M
Clinician -> FW : press CAP
FW -> HW : start I2S DMA, read SpO2/HR/IMU
HW --> FW : PCM 16 kHz + vitals
loop for each of 3 windows (3.072 s, 50 % overlap)
  FW -> FW : Butterworth -> log-mel 128x192 -> int8
  FW -> FW : TFLM inference -> softmax
end
FW -> FW : average x class weights -> class
FW --> Clinician : RGB colour + buzzer (if abnormal)
FW -> SD : write session WAV + JSON
SD --> FW : ok / E-SD
alt BLE connected or card inserted
  FW -> UI : result + WAV (BLE / SD, planned)
  UI -> API : POST /api/predict (multipart .wav)
  API -> API : validate, load, 5 TTA variants, preprocess
  API -> M : predict(batch)
  M --> API : softmax[4], softmax[7]
  API --> UI : 200 JSON (top_prediction, diagnosis)
  UI --> Clinician : display class, probabilities, spectrogram
end
@enduml
"""
open(D + r"\fig12_6_sequence.puml", "w", encoding="utf-8").write(puml)
wave = {"signal": [
    {"name": "BCLK", "wave": "p...................................", "period": 1},
    {"name": "WS", "wave": "1.0..............................1...", "period": 1},
    {"name": "SD", "wave": "x.=======================0000000x...", "data": ["D%d" % i for i in range(23, -1, -1)]}],
    "head": {"text": "I2S receive timing (ICS-43434, 16 kHz, 24-bit, left slot, 64 BCLK/frame)"}}
json.dump(wave, open(D + r"\fig12_4a_timing_i2s.wavedrom.json", "w"), indent=1)
print("timing + sequence done")
