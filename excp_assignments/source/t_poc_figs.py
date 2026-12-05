"""Figures for the ESP32 proof-of-concept report. Diagrams are drawn with matplotlib; data figures read the real files
(backend/captures/*.wav, logs/poc/hr_comparison.csv). usage: python t_poc_figs.py"""
import csv
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import mpl, C1, C2, C3, C4, C5, INK, INK2, GRID, EX, BACKEND   # noqa

plt = mpl()
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = os.path.join(EX, "assets", "poc")
os.makedirs(OUT, exist_ok=True)
LIGHT = {C1: "#e6f0fb", C2: "#fdece4", C3: "#e2f5ee", C4: "#fdf3d6", C5: "#ebe8fb", INK2: "#eeeeea"}


def canvas(w, h, xl, yl):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xl)
    ax.set_ylim(0, yl)
    ax.axis("off")
    ax.grid(False)
    return fig, ax


def box(ax, x, y, w, h, text, col=C1, size=8, bold_first=True, fill=None, top=False):
    """rounded box with centred text. All canvases here are 0.5 in per data unit, so one unit = 36 pt and a text line is size*1.3/36 units."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill or LIGHT.get(col, "#eeeeea"), ec=col, lw=1.3))
    lines = text.split("\n")
    n = len(lines)
    lh = size * 1.3 / 36.0
    cy = (y + h - 0.2 - (n - 1) * lh / 2 - lh / 2) if top else (y + h / 2)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, cy + (n - 1) * lh / 2 - i * lh, ln, ha="center", va="center", fontsize=size,
                fontweight="bold" if (i == 0 and bold_first) else "normal", color=INK)


def arrow(ax, p, q, text=None, col=INK2, style="-|>", rad=0.0, size=7, off=(0, 0.12), both=False, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else style, mutation_scale=10, lw=1.3, color=col, connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", va="bottom", fontsize=size, color=INK2, bbox=dict(fc="white", ec="none", pad=0.6))


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)
    return path


# ---------------------------------------------------------------------------------------------- 1. architecture
def fig_architecture():
    fig, ax = canvas(7.0, 3.9, 14, 7.8)
    ax.add_patch(Rectangle((0.1, 0.2), 3.6, 7.3, fc="#f7f7f4", ec=GRID, lw=1))
    ax.add_patch(Rectangle((4.0, 0.2), 9.9, 7.3, fc="#f7f7f4", ec=GRID, lw=1))
    ax.text(1.9, 7.2, "Sensing hardware", ha="center", fontsize=8.5, fontweight="bold", color=INK2)
    ax.text(8.95, 7.2, "Laptop (all processing)", ha="center", fontsize=8.5, fontweight="bold", color=INK2)
    box(ax, 0.4, 5.3, 3.0, 1.4, "MAX30102\nRED + IR PPG, 100 sps\nI2C address 0x57", C2, 7.2)
    box(ax, 0.4, 3.0, 3.0, 1.4, "ESP32 NodeMCU-32S\npulmoscan_usb.ino\nlevel, HR, SpO2, clips", C1, 6.2)
    box(ax, 0.4, 0.5, 3.0, 1.4, "ICS-43434\nI2S MEMS mic\n16 kHz sampling", C3, 7.2)
    arrow(ax, (1.9, 5.3), (1.9, 4.4), None, C2); arrow(ax, (1.9, 1.9), (1.9, 3.0), None, C3)
    ax.text(2.05, 4.85, "I2C", fontsize=7, color=C2, ha="left"); ax.text(2.05, 2.45, "I2S", fontsize=7, color=C3, ha="left")
    box(ax, 5.0, 4.5, 3.4, 2.2, "Serial bridge\n(device_api.py)\nCRC check, live buffers,\nclip capture", C5, 7.2)
    box(ax, 5.0, 0.6, 3.4, 2.5, "Flask backend (app.py)\n/api/visualize, /api/predict\nCNN: highres_best.keras\nSessions: SQLite + WAV", C1, 6.6)
    box(ax, 9.1, 2.4, 4.5, 3.2, "React dashboard (browser)", C4, 7.8, top=True)
    ax.text(11.35, 3.75, "Live device: PPG + mic level,\nHR / SpO2, Capture & analyse,\nSave as session\nAnalyse: upload or record a file\nSessions: browse, label, export", ha="center", va="center", fontsize=7, color=INK2, linespacing=1.5)
    arrow(ax, (3.4, 3.7), (5.0, 5.2), None, INK)
    ax.text(4.3, 3.45, "USB cable\n921600 baud", fontsize=7, ha="center", va="center", color=INK, bbox=dict(fc="white", ec="none", pad=1.5))
    arrow(ax, (8.4, 5.6), (9.1, 4.9), None, INK2)
    ax.text(8.5, 6.2, "JSON poll, 250 ms", fontsize=6.8, ha="left", va="center", color=INK2)
    arrow(ax, (6.7, 4.5), (6.7, 3.1), "WAV", INK2, size=6.8, off=(0.35, -0.15), both=True)
    arrow(ax, (8.4, 1.8), (9.1, 3.1), None, INK2, both=True)
    ax.text(8.6, 1.9, "REST", fontsize=6.8, ha="left", va="center", color=INK2)
    return save(fig, "f1_architecture.png")


# ---------------------------------------------------------------------------------------------- 2. wiring
def fig_wiring():
    fig, ax = canvas(7.0, 3.7, 14, 7.4)
    box(ax, 5.3, 0.8, 3.4, 6.0, "ESP32 NodeMCU-32S\nclassic ESP32-D0WD-V3", C1, 8.5, fill="#f2f6fc", top=True)
    left = [("GPIO26", "SCK / BCLK", 5.0), ("GPIO25", "WS / LRCLK", 4.3), ("GPIO33", "SD / data in", 3.6), ("3V3", "VDD", 2.9), ("GND", "GND", 2.2), ("GND or 3V3", "L/R (slot select)", 1.5)]
    right = [("GPIO21", "SDA", 5.0), ("GPIO22", "SCL", 4.3), ("3V3", "VIN", 3.6), ("GND", "GND", 2.9)]
    box(ax, 0.2, 1.0, 3.0, 5.6, "ICS-43434\nI2S MEMS mic", C3, 8, fill="#f1faf6", top=True)
    box(ax, 10.8, 2.3, 3.0, 4.3, "MAX30102\nI2C breakout", C2, 8, fill="#fef6f1", top=True)
    for pin, sig, y in left:
        ax.plot([3.2, 5.3], [y, y], color=C3, lw=1.4)
        ax.text(5.45, y, pin, fontsize=7, va="center", color=INK, fontweight="bold")
        ax.text(3.3, y + 0.14, sig, fontsize=6.8, va="bottom", color=INK2)
    for pin, sig, y in right:
        ax.plot([8.7, 10.8], [y, y], color=C2, lw=1.4)
        ax.text(8.55, y, pin, fontsize=7, va="center", ha="right", color=INK, fontweight="bold")
        ax.text(10.7, y + 0.14, sig, fontsize=6.8, va="bottom", ha="right", color=INK2)
    ax.text(7.0, 0.35, "USB micro-B: power, programming and the data stream to the laptop (CP2102 bridge, appears as a COM port)", ha="center", fontsize=7, color=INK2)
    return save(fig, "f2_wiring.png")


# ---------------------------------------------------------------------------------------------- 3. firmware structure
def fig_firmware():
    fig, ax = canvas(7.0, 4.1, 14, 8.2)
    box(ax, 0.2, 5.9, 3.0, 1.6, "I2S RX (DMA)\n32-bit Philips, mono\n256 frames per read", C3, 7.2)
    box(ax, 4.0, 5.6, 4.1, 2.2, "audioTask (FreeRTOS task)\nskips first 100 ms\n>>8: 24-bit level, 20 ms blocks\n>>16: int16 clip samples", C3, 7.0)
    box(ax, 9.0, 6.4, 4.8, 1.3, "level ring (AUD_RING = 500)\n10 s of RMS + peak, dBFS", C4, 7.2)
    box(ax, 9.0, 4.8, 4.8, 1.3, "clip ring (CAP_RING = 16384)\n1 s, filled only while recording", C4, 7.2)
    box(ax, 0.2, 2.5, 3.0, 1.9, "MAX30102 driver\nFIFO poll over I2C\n6 s window, 600 samples\n1 Hz analysis", C2, 7.2)
    box(ax, 4.0, 2.5, 4.1, 1.9, "loop(), every ~2 ms\npollHost, ppgPoll,\nhrAutocorr + median,\nstreamPpg/Level, clipPump", C1, 7.0)
    box(ax, 9.0, 2.5, 4.8, 1.9, "Serial TX, 921600 baud\nA5 5A | type | len | payload | crc8\nTX buffer 2048 bytes", C5, 7.0)
    box(ax, 4.0, 0.2, 4.1, 1.4, "Host commands (text lines)\nH   CLIP n   STOP", C1, 7.2)
    arrow(ax, (3.2, 6.65), (4.0, 6.65)); arrow(ax, (8.1, 7.0), (9.0, 7.0)); arrow(ax, (8.1, 6.2), (9.0, 5.45))
    arrow(ax, (3.2, 3.45), (4.0, 3.45)); arrow(ax, (8.1, 3.45), (9.0, 3.45), "frames", INK2, off=(0, 0.1))
    arrow(ax, (9.0, 5.1), (8.1, 4.4), None, INK2); ax.text(8.0, 5.1, "levels,\nsamples", fontsize=6.8, ha="right", va="center", color=INK2)
    arrow(ax, (6.05, 1.6), (6.05, 2.5), "from laptop", INK2, off=(0.9, -0.1))
    return save(fig, "f3_firmware.png")


# ---------------------------------------------------------------------------------------------- 4. frame format
def fig_frame():
    fig, ax = canvas(7.0, 1.7, 14, 3.4)
    cells = [("A5", 1.0, C2), ("5A", 1.0, C2), ("type", 1.2, C1), ("len lo", 1.2, C1), ("len hi", 1.2, C1), ("payload  (len bytes, little-endian fields)", 5.6, C3), ("crc8", 1.2, C5)]
    x = 0.35
    for t, w, c in cells:
        ax.add_patch(Rectangle((x, 1.3), w, 1.1, fc=LIGHT[c], ec=c, lw=1.3))
        ax.text(x + w / 2, 1.85, t, ha="center", va="center", fontsize=8, color=INK, fontweight="bold" if t in ("A5", "5A", "crc8") else "normal")
        x += w
    ax.text(0.35 + 1.0, 0.95, "sync", ha="center", fontsize=7, color=INK2)
    ax.annotate("", xy=(0.35, 0.55), xytext=(2.35, 0.55), arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.text(5.9, 0.55, "CRC-8 (poly 0x07, init 0) covers type, len and payload", ha="center", fontsize=7, color=INK2)
    ax.annotate("", xy=(2.35, 0.35), xytext=(12.15, 0.35), arrowprops=dict(arrowstyle="-", color=C5, lw=1.0))
    ax.text(7.2, 2.75, "6 bytes of overhead per frame; an audio frame carries 5 + 512 payload bytes = 523 bytes on the wire", ha="center", fontsize=6.5, color=INK2)
    return save(fig, "f4_frame.png")


# ---------------------------------------------------------------------------------------------- 5. mic fault vs fixed (real data)
def load_wav(name):
    w = wave.open(os.path.join(BACKEND, "captures", name))
    x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float)
    return x, w.getframerate()


def fig_mic():
    bad, fs = load_wav("esp32_20261030_215126.wav")
    good, _ = load_wav("esp32_20261031_094056.wav")
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6))
    t = np.arange(len(bad)) / fs
    for ax, x, col, ttl in ((axs[0, 0], bad, C2, "(a) before: data line floating - 6 s clip"), (axs[0, 1], good, C3, "(b) after: reading the correct I2S slot - 6 s clip")):
        ax.plot(t, x, color=col, lw=0.5)
        ax.set_title(ttl, fontsize=8.2, loc="left")
        ax.set_xlabel("time (s)"); ax.set_ylabel("int16 sample")
        ax.set_ylim(-34000, 34000)
    vals, counts = np.unique(bad, return_counts=True)
    top = np.argsort(counts)[::-1][:5]
    ax = axs[1, 0]
    labels = [f"{int(vals[i])}" for i in top]
    ax.bar(range(len(top)), counts[top] / len(bad) * 100, color=C2)
    ax.set_xticks(range(len(top))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_yscale("log"); ax.set_ylabel("share of samples (%)"); ax.set_xlabel("sample value (5 most frequent)")
    ax.set_title("(c) before: %d distinct values in 96 000 samples" % len(vals), fontsize=8.2, loc="left")
    ax = axs[1, 1]
    for x, col, lab in ((bad, C2, "before"), (good, C3, "after")):
        n = 2048
        seg = (x - x.mean())[: len(x) // n * n].reshape(-1, n) * np.hanning(n)
        P = (np.abs(np.fft.rfft(seg)) ** 2).mean(0)
        f = np.fft.rfftfreq(n, 1 / fs)
        ax.plot(f, 10 * np.log10(P + 1e-9), color=col, lw=1.0, label=lab)
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("power (dB, relative)"); ax.legend(frameon=False, fontsize=7)
    ax.set_title("(d) average spectrum", fontsize=8.2, loc="left")
    fig.tight_layout()
    return save(fig, "f5_mic.png")


# ---------------------------------------------------------------------------------------------- 6. heart rate
def fig_hr():
    rows = [r for r in csv.DictReader(open(os.path.join(EX, "logs", "poc", "hr_comparison.csv"))) if r["kind"] == "TRIAL"]
    t = np.array([float(r["true_bpm"]) for r in rows]); nz = np.array([float(r["noise"]) for r in rows])
    o = np.array([float(r["old"]) for r in rows]); n = np.array([float(r["new"]) for r in rows])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={"width_ratios": [1.15, 1]})
    m = nz == 0.15
    rng = np.random.default_rng(3)
    jit = rng.uniform(-1.5, 1.5, m.sum())
    a.scatter(t[m] + jit, np.where(o[m] > 0, o[m], np.nan), s=7, color=C2, alpha=0.6, label="original peak counter")
    a.scatter(t[m] + jit, np.where(n[m] > 0, n[m], np.nan), s=7, color=C3, alpha=0.6, label="autocorrelation (final)")
    a.plot([50, 135], [50, 135], color=INK2, lw=1, ls="--", label="ideal")
    a.set_xlabel("true heart rate (BPM)"); a.set_ylabel("measured (BPM)"); a.set_title("(a) moderate noise, 40 trials per rate", fontsize=8.2, loc="left")
    a.legend(frameon=False, fontsize=6.8, loc="lower right"); a.set_ylim(40, 185)
    levels = [0.05, 0.15, 0.30]
    ok_o = [100 * np.mean(np.abs(o[nz == L] - t[nz == L]) <= 5) for L in levels]
    ok_n = [100 * np.mean(np.abs(n[nz == L] - t[nz == L]) <= 5) for L in levels]
    xs = np.arange(3)
    b.bar(xs - 0.2, ok_o, 0.38, color=C2, label="original"); b.bar(xs + 0.2, ok_n, 0.38, color=C3, label="autocorrelation")
    for x, v in zip(xs - 0.2, ok_o): b.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=7)
    for x, v in zip(xs + 0.2, ok_n): b.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=7)
    b.set_xticks(xs); b.set_xticklabels(["low", "moderate", "high"]); b.set_xlabel("noise level"); b.set_ylabel("readings within 5 BPM (%)")
    b.set_ylim(0, 125); b.legend(frameon=False, fontsize=6.8, loc="upper left"); b.set_title("(b) accuracy by noise level", fontsize=8.2, loc="left")
    fig.tight_layout()
    return save(fig, "f6_hr.png")


# ---------------------------------------------------------------------------------------------- 7. UI schematic
def fig_ui():
    fig, ax = canvas(7.0, 4.9, 14, 9.8)
    ax.add_patch(Rectangle((0.1, 0.1), 13.8, 9.6, fc="white", ec=INK2, lw=1.2))
    ax.add_patch(Rectangle((0.1, 8.9), 13.8, 0.8, fc="#1f3a5f", ec="#1f3a5f"))
    ax.text(0.5, 9.3, "PulmoScan", color="white", fontsize=8, fontweight="bold", va="center")
    for i, t in enumerate(["Analyse", "Live device", "Sessions"]):
        ax.add_patch(Rectangle((5.2 + i * 2.6, 9.0), 2.4, 0.6, fc="#2a78d6" if i == 1 else "#2b4a73", ec="none"))
        ax.text(6.4 + i * 2.6, 9.3, t, color="white", fontsize=7.2, ha="center", va="center")
    box(ax, 0.4, 7.7, 13.2, 0.9, "Live device  [connected]    USB port: COM4 (CP210x)   [Refresh] [Connect]", C1, 7.2, bold_first=False)
    tiles = ["Heart rate\n72 bpm", "SpO2 (uncal.)\n97 %", "Finger\ndetected", "Mic level\n-62 dBFS", "Mic status\nOK"]
    for i, t in enumerate(tiles):
        box(ax, 0.4 + i * 2.67, 6.2, 2.45, 1.3, t, C3 if i < 3 else C5, 7, bold_first=False)
    for y, ttl, col, f in ((4.0, "PPG waveform - last 6 s  (IR, RED)", C2, 1.0), (2.0, "Microphone level - last 10 s  (RMS, peak)", C3, 0.5)):
        ax.add_patch(Rectangle((0.4, y), 13.2, 1.9, fc="#fafaf7", ec=GRID))
        ax.text(0.6, y + 1.65, ttl, fontsize=6.8, color=INK2)
        xs = np.linspace(0.8, 13.2, 300)
        yy = y + 0.85 + 0.35 * np.sin(xs * (3.0 if f == 1.0 else 1.1)) * (1 if f == 1.0 else 0.6) + (0.1 * np.sin(xs * 17) if f == 0.5 else 0.2 * np.sin(xs * 6))
        ax.plot(xs, yy, color=col, lw=1.0)
    box(ax, 0.4, 0.3, 13.2, 1.5, "Analyse with the model       [3 s | 6 s | 10 s]   [Capture & analyse]\nSubject code [S001]  [Save as session]   audio player for the captured clip", C4, 7, bold_first=True)
    return save(fig, "f7_ui.png")


# ---------------------------------------------------------------------------------------------- 8. capture sequence
def fig_sequence():
    fig, ax = canvas(7.0, 5.4, 14, 10.8)
    lanes = [(1.6, "Browser\n(LiveDevice.jsx)", C4), (5.2, "Backend\n(device_api.py)", C5), (8.8, "ESP32\n(firmware)", C1), (12.3, "Model\n(app.py)", C3)]
    for x, t, c in lanes:
        box(ax, x - 1.3, 9.7, 2.6, 0.95, t, c, 7.2)
        ax.plot([x, x], [0.2, 9.7], color=c, lw=1.0, ls=":")
    steps = [
        (0, 1, 9.2, "GET /api/device/clip?sec=6", None),
        (1, 2, 8.6, 'writes "CLIP 96000"', None),
        (2, 1, 8.0, "CLIP_START (id, samples, rate)", None),
        (2, 1, 7.4, "AUDIO frames: offset + 256 samples  x 375", None),
        (2, 1, 6.8, "CLIP_END (status, sent, dropped)", None),
    ]
    for a, b, y, t, _ in steps:
        xa, xb = lanes[a][0], lanes[b][0]
        arrow(ax, (xa, y), (xb, y), t, INK2, size=6.8, off=(0, 0.08))
    ax.add_patch(Rectangle((3.4, 5.35), 6.9, 1.0, fc="#fff8dc", ec="#c9a100", lw=1))
    ax.text(6.85, 5.85, "all 96 000 samples present and 0 dropped?  no -> record again (max 3 tries)", ha="center", va="center", fontsize=6.8, color=INK)
    arrow(ax, (lanes[1][0], 4.9), (lanes[0][0], 4.9), "WAV (16 kHz, 16-bit mono), copy kept in captures/", INK2, size=6.8, off=(0, 0.08))
    arrow(ax, (lanes[0][0], 4.2), (lanes[1][0], 4.2), "POST /api/visualize  (waveform, spectrogram)", INK2, size=6.8, off=(0, 0.08))
    arrow(ax, (lanes[0][0], 3.5), (lanes[3][0], 3.5), "POST /api/predict  (CNN, class probabilities)", INK2, size=6.8, off=(1.2, 0.08))
    arrow(ax, (lanes[3][0], 2.8), (lanes[0][0], 2.8), "probabilities", INK2, size=6.8, off=(1.5, 0.08), ls="--")
    arrow(ax, (lanes[0][0], 1.9), (lanes[1][0], 1.9), "POST /api/sessions  (Save as session: WAV + meta)", INK2, size=6.8, off=(0, 0.08))
    arrow(ax, (lanes[1][0], 1.1), (lanes[0][0], 1.1), "session_id", INK2, size=6.8, off=(0, 0.08), ls="--")
    return save(fig, "f8_sequence.png")


if __name__ == "__main__":
    for f in (fig_architecture, fig_wiring, fig_firmware, fig_frame, fig_mic, fig_hr, fig_ui, fig_sequence):
        f()
