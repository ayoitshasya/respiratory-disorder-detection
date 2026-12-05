"""
Task 14 - software proof of concept #1: core signal processing + metric.
Runs the PROJECT'S OWN functions (src/preprocessing.py) on a known synthetic respiratory cycle and checks
 (a) the Butterworth band-pass gain at 6 test tones,
 (b) mel-feature shape / normalisation,
 (c) the Brief s.5 analysis-window defect: crackles after t = 1.008 s are invisible to a 63-frame crop,
 (d) the official ICBHI score vs the macro formula on the saved 799-sample validation confusion matrix.
"""
import sys, json, time
import numpy as np
sys.path.insert(0, r"D:\respiratory-disorder-detection-main\src")
import preprocessing as P
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, butter, sosfilt

FS = P.SR
rng = np.random.default_rng(7)
OUT = r"D:\respiratory-disorder-detection-main\excp_assignments\assets"
log = {}

# ---------- (a) filter gain at test tones -------------------------------------------------
tones = [50, 100, 300, 1000, 2000, 5000]
t = np.arange(0, 2.0, 1 / FS)
gain = {}
for f in tones:
    x = np.sin(2 * np.pi * f * t)
    y = P.butterworth_filter(x)
    mid = slice(int(0.4 * FS), int(1.6 * FS))          # ignore edge transients
    g = 20 * np.log10(np.sqrt(np.mean(y[mid] ** 2)) / np.sqrt(np.mean(x[mid] ** 2)))
    gain[f] = g
log["filter_gain_db"] = gain
print("Butterworth gain (filtfilt, 4th order, 100-2000 Hz):")
for f, g in gain.items():
    print(f"  {f:5d} Hz : {g:7.2f} dB")

# ---------- (b) synthetic 2.71 s cycle ---------------------------------------------------
DUR = 2.71
n = int(DUR * FS)
tt = np.arange(n) / FS
noise = rng.standard_normal(n)
noise = sosfilt(butter(2, [150, 900], btype="band", fs=FS, output="sos"), noise)
env = 0.5 * (1 - np.cos(2 * np.pi * tt / DUR)) ** 1.2
breath = 0.05 * noise * env
w_on, w_off = 0.5, 2.3
wm = ((tt > w_on) & (tt < w_off)).astype(float) * np.hanning(n)
wheeze = 0.06 * wm * (np.sin(2 * np.pi * 420 * tt + 3 * np.sin(2 * np.pi * 4 * tt)) + 0.4 * np.sin(2 * np.pi * 840 * tt))
crack_t = np.linspace(1.50, 2.50, 8)      # all AFTER the 63-frame window (1.008 s)
crackle = np.zeros(n)
for tc in crack_t:
    k = int(tc * FS)
    m = int(0.008 * FS)
    crackle[k:k + m] += 0.35 * np.exp(-np.arange(m) / (0.0025 * FS)) * np.sin(2 * np.pi * 700 * np.arange(m) / FS)
interf = 0.15 * np.sin(2 * np.pi * 45 * tt) + 0.08 * np.sin(2 * np.pi * 50 * tt) + 0.02 * np.sin(2 * np.pi * 5000 * tt)
raw = (breath + wheeze + crackle + interf).astype(np.float32)


def band_rms(x, lo, hi):
    X = np.abs(np.fft.rfft(x))
    f = np.fft.rfftfreq(len(x), 1 / FS)
    return np.sqrt(np.sum(X[(f >= lo) & (f < hi)] ** 2)) / len(x)


filt = P.butterworth_filter(raw)
print("Band energy change on the synthetic cycle:")
for nm, (lo, hi) in {"<100 Hz (heart/hum)": (20, 100), "100-2000 Hz (lung)": (100, 2000), ">2 kHz (equipment)": (2000, 7900)}.items():
    a, b = band_rms(raw, lo, hi), band_rms(filt, lo, hi)
    log.setdefault("band_energy_db", {})[nm] = 20 * np.log10(b / a)
    print(f"  band {nm:22s}: {20*np.log10(b/a):7.2f} dB")

x = P.normalise_duration(filt)
P.extract_mel_spectrogram(x)          # warm-up (numba JIT) - first call is not representative
t0 = time.perf_counter()
mel = P.extract_mel_spectrogram(x)
t_mel = (time.perf_counter() - t0) * 1000
log["mel_shape"] = list(mel.shape)
log["mel_mean"] = float(mel.mean())
log["mel_std"] = float(mel.std())
log["mel_ms_pc"] = t_mel
print(f"mel shape {mel.shape}  mean {mel.mean():.3f}  std {mel.std():.3f}  (PC time {t_mel:.0f} ms)")
frame_s = P.HOP_LENGTH / FS
print(f"frame period {frame_s*1000:.1f} ms; 63 frames = {63*frame_s:.3f} s; 192 frames = {192*frame_s:.3f} s")

# ---------- (c) window defect --------------------------------------------------------------
m63, m192 = P.pad_or_truncate(mel, 63), P.pad_or_truncate(mel, 192)
log["shape_63"], log["shape_192"] = list(m63.shape), list(m192.shape)
mel_freqs = librosa.mel_frequencies(n_mels=P.N_MELS, fmin=P.FMIN, fmax=P.FMAX)
rows = (mel_freqs > 500) & (mel_freqs < 1500)


def crackle_peaks(m, thr_ref=None):
    e = m[rows].mean(axis=0)
    d = e - np.convolve(e, np.ones(9) / 9, mode="same")
    thr = (thr_ref if thr_ref is not None else d.std()) * 1.8
    pk, _ = find_peaks(d, height=thr, distance=3)
    return pk, d


pk_full, d_full = crackle_peaks(mel)
ref = d_full.std()
pk63, _ = crackle_peaks(m63, ref)
pk192, _ = crackle_peaks(m192[:, :mel.shape[1]], ref)
truth63 = int(np.sum(crack_t < 63 * frame_s))
truth192 = int(np.sum(crack_t < 192 * frame_s))
retained63 = min(1, 63 * frame_s / DUR)
retained192 = min(1, 192 * frame_s / DUR)
log["window"] = dict(truth_in_63=truth63, truth_in_192=truth192, peaks_63=int(len(pk63)), peaks_192=int(len(pk192)),
                     peaks_full=int(len(pk_full)), retained63=retained63, retained192=retained192, n_true=len(crack_t))
print(f"true crackles: {len(crack_t)} (t = {crack_t[0]:.2f}..{crack_t[-1]:.2f} s)")
print(f"  inside 63-frame window : truth {truth63}, detected {len(pk63)}   (cycle coverage {retained63*100:.0f}%)")
print(f"  inside 192-frame window: truth {truth192}, detected {len(pk192)}   (cycle coverage {retained192*100:.0f}%)")

# short-window view (backlog item: n_fft 512 / hop 128 -> 32 ms window, 8 ms frame)
mel_s = librosa.feature.melspectrogram(y=x, sr=FS, n_fft=512, hop_length=128, n_mels=64, fmin=P.FMIN, fmax=P.FMAX, power=2.0)
mel_s = librosa.power_to_db(mel_s, ref=np.max)
fs_ = librosa.mel_frequencies(n_mels=64, fmin=P.FMIN, fmax=P.FMAX)
es = mel_s[(fs_ > 500) & (fs_ < 1500)].mean(axis=0)
ds = es - np.convolve(es, np.ones(15) / 15, mode="same")
pk_s, _ = find_peaks(ds, height=ds.std() * 1.8, distance=6)
pk_s_t = pk_s * 128 / FS
n_match = int(sum(np.any(np.abs(pk_s_t - tc) < 0.03) for tc in crack_t))
n_match_long = int(sum(np.any(np.abs(pk192 * frame_s - tc) < 0.05) for tc in crack_t))
log["short_window"] = dict(peaks=int(len(pk_s)), matched=n_match, matched_long=n_match_long)
print(f"short-window STFT (n_fft 512 = 32 ms): {n_match}/8 true crackles matched (long 2048-pt window: {n_match_long}/8)")

# ---------- figure ---------------------------------------------------------------------------
fig, ax = plt.subplots(3, 2, figsize=(12, 9.2), constrained_layout=True)
ax[0, 0].plot(tt, raw, lw=.5, color="#555")
ax[0, 0].set_title("A. Test input: synthetic 2.71 s cycle (raw)")
for tc in crack_t:
    ax[0, 0].axvline(tc, color="#d62728", lw=.6, alpha=.6)
ax[0, 0].set_xlabel("time [s]")
ax[0, 0].set_ylabel("amplitude")
ax[0, 1].plot(tt, filt, lw=.5, color="#1f77b4")
ax[0, 1].set_title("B. After 4th-order Butterworth 100-2000 Hz")
ax[0, 1].set_xlabel("time [s]")
ff = np.logspace(np.log10(20), np.log10(7900), 120)
gcurve = []
for f in ff:
    xx = np.sin(2 * np.pi * f * t)
    yy = P.butterworth_filter(xx)
    mid = slice(int(0.4 * FS), int(1.6 * FS))
    gcurve.append(20 * np.log10(max(np.sqrt(np.mean(yy[mid] ** 2)), 1e-9) / np.sqrt(np.mean(xx[mid] ** 2))))
ax[1, 0].semilogx(ff, gcurve, color="#1f77b4")
ax[1, 0].axvspan(100, 2000, color="#2ca02c", alpha=.12, label="pass band 100-2000 Hz")
ax[1, 0].plot(list(gain.keys()), list(gain.values()), "o", color="#d62728", label="6 test tones")
for f_, g_ in gain.items():
    ax[1, 0].annotate(f"{g_:.1f}", (f_, g_), textcoords="offset points", xytext=(4, 5 if g_ > -30 else -12), fontsize=7)
ax[1, 0].set_ylim(-100, 5)
ax[1, 0].set_title("C. Measured gain vs frequency (filtfilt, so 2 x 3 dB = 6 dB at the edges)")
ax[1, 0].set_xlabel("frequency [Hz]")
ax[1, 0].set_ylabel("gain [dB]")
ax[1, 0].legend(fontsize=7, loc="lower center")
ax[1, 1].imshow(mel, origin="lower", aspect="auto", extent=[0, mel.shape[1] * frame_s, 0, P.N_MELS], cmap="magma")
ax[1, 1].axvline(63 * frame_s, color="cyan", lw=1.5, label="63-frame crop (1.008 s)")
ax[1, 1].axvline(192 * frame_s, color="lime", lw=1.5, ls="--", label="192-frame window (3.072 s)")
ax[1, 1].set_title(f"D. Mel features {mel.shape[0]}x{mel.shape[1]} (project code)")
ax[1, 1].set_xlabel("time [s]")
ax[1, 1].set_ylabel("mel bin")
ax[1, 1].legend(fontsize=7, loc="upper right")
tf_ = np.arange(len(d_full)) * frame_s
ax[2, 0].plot(tf_, d_full, color="#444", lw=.8)
ax[2, 0].plot(tf_[pk_full], d_full[pk_full], "v", color="#d62728", label="detected burst")
ax[2, 0].axvspan(0, 63 * frame_s, color="cyan", alpha=.18, label="63-frame view")
for tc in crack_t:
    ax[2, 0].axvline(tc, color="#d62728", lw=.5, alpha=.4)
ax[2, 0].set_title("E. Crackle-band energy (500-1500 Hz); true bursts in red")
ax[2, 0].set_xlabel("time [s]")
ax[2, 0].legend(fontsize=7)
labels = ["63 frames (1.01 s)", "192 fr., n_fft 2048", "192 fr., n_fft 512"]
vals = [len(pk63), n_match_long, n_match]
ax[2, 1].bar(labels, vals, color=["#d62728", "#ff7f0e", "#2ca02c"])
ax[2, 1].axhline(len(crack_t), ls="--", color="k")
ax[2, 1].text(2.4, len(crack_t) + .15, f"{len(crack_t)} true crackles", ha="right", fontsize=8)
for i, v in enumerate(vals):
    ax[2, 1].text(i, v + .1, str(v), ha="center", fontsize=9)
ax[2, 1].set_ylim(0, 9.5)
ax[2, 1].set_title("F. True crackles resolved by the feature set")
ax[2, 1].set_ylabel("count")
fig.savefig(OUT + r"\t14_dsp_validation.png", dpi=150)
plt.close(fig)

# ---------- (d) metric ---------------------------------------------------------------------
cm = np.array([[264, 54, 156, 32], [75, 42, 78, 9], [13, 3, 39, 5], [7, 1, 9, 12]])   # tests/TC-01_to_TC-04_confusion_matrix.png


def macro(cm):
    se, sp = [], []
    for i in range(4):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        se.append(tp / (tp + fn))
        sp.append(tn / (tn + fp))
    return (np.mean(se) + np.mean(sp)) / 2, np.array(se), np.array(sp)


def official(cm):
    sp = cm[0, 0] / cm[0].sum()
    se = cm[1:, 1:].trace() / cm[1:].sum()           # strict: right abnormal class
    se_loose = cm[1:, 1:].sum() / cm[1:].sum()       # any abnormal class
    return sp, se, (sp + se) / 2, se_loose, (sp + se_loose) / 2


mac, se_i, sp_i = macro(cm)
sp, se, off, se_l, off_l = official(cm)
allnormal = np.array([[506, 0, 0, 0], [204, 0, 0, 0], [60, 0, 0, 0], [29, 0, 0, 0]])
mac0, _, _ = macro(allnormal)
_, _, off0, _, _ = official(allnormal)
log["metric"] = dict(macro=mac, official_strict=off, official_loose=off_l, sp=sp, se_strict=se, se_loose=se_l,
                     per_class_recall=list(se_i), allnormal_macro=mac0, allnormal_official=off0, support=cm.sum(1).tolist())
print(f"\nSaved val confusion matrix (n={cm.sum()}):\n{cm}")
print(f"macro one-vs-rest balanced accuracy : {mac*100:.2f}%")
print(f"official ICBHI  Sp={sp*100:.2f}%  Se(class-correct)={se*100:.2f}%  score={off*100:.2f}%   |  Se(any-abnormal)={se_l*100:.2f}% score={off_l*100:.2f}%")
print(f"all-Normal predictor: macro {mac0*100:.1f}% official {off0*100:.1f}%")
json.dump(log, open(r"D:\respiratory-disorder-detection-main\excp_assignments\logs\t14_dsp_validation.json", "w"), indent=1, default=float)
