"""HM-3: A-weighted noise floor of a recording.  usage: python t10_noise_floor.py rec.wav [--skip 5]
Prints level in dBFS(A), strongest spectral line (dBFS) and its frequency. Input: PCM WAV, mono (first channel used)."""
import sys
import numpy as np
import soundfile as sf
from scipy.signal import bilinear, lfilter


def a_weight_filter(fs):
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    a1000 = 1.9997
    nums = [(2 * np.pi * f4) ** 2 * (10 ** (a1000 / 20)), 0, 0, 0, 0]
    dens = np.polymul([1, 4 * np.pi * f4, (2 * np.pi * f4) ** 2], [1, 4 * np.pi * f1, (2 * np.pi * f1) ** 2])
    dens = np.polymul(np.polymul(dens, [1, 2 * np.pi * f3]), [1, 2 * np.pi * f2])
    return bilinear(nums, dens, fs)


def analyse(x, fs, skip_s=5.0):
    x = x[int(skip_s * fs):len(x) - int(skip_s * fs)]
    b, a = a_weight_filter(fs)
    xa = lfilter(b, a, x)
    level = 20 * np.log10(np.sqrt(np.mean(xa ** 2)) + 1e-12)
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w)) / (np.sum(w) / 2)
    spec_db = 20 * np.log10(spec + 1e-12)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    k0 = int(np.searchsorted(f, 20))
    k = int(np.argmax(spec_db[k0:])) + k0
    return level, spec_db[k], f[k]


if __name__ == "__main__":
    x, fs = sf.read(sys.argv[1])
    if x.ndim > 1:
        x = x[:, 0]
    skip = float(sys.argv[sys.argv.index("--skip") + 1]) if "--skip" in sys.argv else 5.0
    lv, line, fl = analyse(x, fs, skip)
    print(f"fs={fs} Hz  duration={len(x)/fs:.1f} s  level={lv:.2f} dBFS(A)  strongest line={line:.1f} dBFS at {fl:.1f} Hz")
