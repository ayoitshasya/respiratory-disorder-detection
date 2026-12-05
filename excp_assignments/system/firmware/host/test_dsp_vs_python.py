"""Parity test: C feature extractor (pulmo_core.dll) vs the Python training pipeline (src/preprocessing.py).

    python host/build_host.py          # once
    python host/test_dsp_vs_python.py  # prints a table, writes host/build/dsp_parity.json, exit 1 if a limit is exceeded

Reference = exactly what scripts/train_multitask.py / src/preprocessing.py do:
    scipy.signal.filtfilt(butter(4, [100, 2000], 'band')) -> librosa melspectrogram (n_fft 2048, hop 256, 128 mels,
    50-2000 Hz, power 2) -> power_to_db(ref = max) -> z-score -> first 192 frames.
"""
import ctypes as C, json, os, sys, time
import numpy as np
import scipy.signal as ss
import librosa
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
DLL = os.path.join(BUILD, "pulmo_core.dll" if os.name == "nt" else "libpulmo_core.so")
FS, N = 16000, 49152
FRAMES, NMELS = 192, 128
DRY = os.path.join(HERE, "..", "..", "..", "logs", "protocol_dryrun")

lib = C.CDLL(DLL)
lib.pulmo_dsp_init.restype = None
f_p, i16_p, i8_p = C.POINTER(C.c_float), C.POINTER(C.c_int16), C.POINTER(C.c_int8)


class WS(C.Structure):
    _fields_ = [("sig", f_p), ("mel", f_p), ("scratch", f_p)]


lib.pulmo_filtfilt.argtypes = [f_p, C.c_size_t, f_p, f_p]
lib.pulmo_features.argtypes = [i16_p, C.c_size_t, C.POINTER(WS), f_p, i8_p, C.c_float, C.c_int]
lib.pulmo_features.restype = C.c_int
lib.pulmo_dsp_init()

ws_arrays = [np.zeros(n, np.float32) for n in (N + 54, 128 * 193, 4096)]
ws = WS(*[a.ctypes.data_as(f_p) for a in ws_arrays])


def c_filtfilt(x):
    x = np.ascontiguousarray(x, np.float32)
    y = np.zeros_like(x)
    ext = np.zeros(len(x) + 54, np.float32)
    lib.pulmo_filtfilt(x.ctypes.data_as(f_p), len(x), y.ctypes.data_as(f_p), ext.ctypes.data_as(f_p))
    return y


def c_features(pcm16, scale=1 / 16, zp=0):
    pcm16 = np.ascontiguousarray(pcm16, np.int16)
    ff = np.zeros((NMELS, FRAMES), np.float32)
    fq = np.zeros((NMELS, FRAMES), np.int8)
    rc = lib.pulmo_features(pcm16.ctypes.data_as(i16_p), len(pcm16), C.byref(ws), ff.ctypes.data_as(f_p),
                            fq.ctypes.data_as(i8_p), scale, zp)
    assert rc == 0
    return ff, fq


b_ba, a_ba = ss.butter(4, [100, 2000], btype="band", fs=FS)
sos = ss.butter(4, [100, 2000], btype="band", fs=FS, output="sos")


def ref_features(pcm16):
    y = (pcm16.astype(np.float32) / 32768.0)
    y = ss.filtfilt(b_ba, a_ba, y)                                   # src/preprocessing.butterworth_filter
    mel = librosa.feature.melspectrogram(y=y, sr=FS, n_fft=2048, hop_length=256, n_mels=128, fmin=50, fmax=2000, power=2.0)
    db = librosa.power_to_db(mel, ref=np.max)
    db = (db - db.mean()) / (db.std() + 1e-8)
    return db[:, :FRAMES].astype(np.float32)


def signals():
    rng = np.random.default_rng(7)
    t = np.arange(N) / FS
    out = {}
    # 1: breath-like noise, 80 Hz hum + 150-700 Hz band, bursts of "crackles"
    x = 0.01 * rng.standard_normal(N)
    x = ss.lfilter(*ss.butter(2, [150, 700], btype="band", fs=FS), x) * 4
    x += 0.004 * np.sin(2 * np.pi * 80 * t)
    for c in rng.integers(2000, N - 2000, 12):
        x[c:c + 60] += 0.05 * rng.standard_normal(60) * np.hanning(60)
    out["breath-like noise + crackle bursts"] = x
    # 2: wheeze-like tone sweep 400-800 Hz with noise
    x = 0.03 * np.sin(2 * np.pi * (400 * t + 100 * t ** 2)) + 0.003 * rng.standard_normal(N)
    out["wheeze-like tone sweep"] = x
    # 3: large DC offset + low-level noise (edge handling of the filter)
    out["DC offset 0.2 + low noise"] = 0.2 + 0.002 * rng.standard_normal(N)
    # 4,5: the measured dry-run recordings of Task 10 (synthetic, not patient audio)
    for name in ("dev", "ref"):
        p = os.path.join(DRY, name + ".wav")
        if os.path.exists(p):
            d, fs = sf.read(p, dtype="float32")
            out[f"Task 10 dry-run {name}.wav (first 3.072 s)"] = d[FS:FS + N] if len(d) > FS + N else d[:N]
    return out


def main():
    rows, ok = [], True
    for name, x in signals().items():
        pcm = np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)
        xf = (pcm.astype(np.float32) / 32768.0)
        # filter parity
        yc = c_filtfilt(xf)
        y_sos = ss.sosfiltfilt(sos, xf.astype(np.float64))
        y_ba = ss.filtfilt(b_ba, a_ba, xf.astype(np.float64))
        rel = lambda a, b: float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-12))
        # features
        t0 = time.perf_counter(); fc, fq = c_features(pcm); t_c = (time.perf_counter() - t0) * 1000
        fr = ref_features(pcm)
        d = np.abs(fc - fr)
        qref = np.clip(np.round(fr * 16.0), -128, 127).astype(np.int8)
        dq = np.abs(fq.astype(int) - qref.astype(int))
        r = dict(signal=name,
                 filt_vs_sosfiltfilt=rel(yc, y_sos), filt_vs_filtfilt=rel(yc, y_ba),
                 feat_max_abs=float(d.max()), feat_mean_abs=float(d.mean()),
                 int8_exact_pct=float(100 * np.mean(dq == 0)), int8_max_lsb=int(dq.max()), host_ms=t_c)
        rows.append(r)
        # filter limit 2e-4 of peak; the DC-offset stress case (DC 100x the signal) is float32-round-off limited -> 1e-3.
        # The decisive criteria are the feature error and the int8 error (what the network actually sees).
        flim = 1e-3 if name.startswith("DC offset") else 2e-4
        good = r["filt_vs_sosfiltfilt"] < flim and r["feat_max_abs"] < 0.05 and r["int8_max_lsb"] <= 1
        ok &= good
        print(f"{name[:46]:46s} filt/sos {r['filt_vs_sosfiltfilt']:.1e}  filt/ba {r['filt_vs_filtfilt']:.1e}  "
              f"feat max {r['feat_max_abs']:.4f} mean {r['feat_mean_abs']:.5f}  int8 exact {r['int8_exact_pct']:.2f}% max {r['int8_max_lsb']} LSB  "
              f"{'PASS' if good else 'FAIL'}")
    json.dump(rows, open(os.path.join(BUILD, "dsp_parity.json"), "w"), indent=1)
    print("ALL PASS" if ok else "LIMIT EXCEEDED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
