"""HM-5: sample-rate error and discontinuities of a recorded tone.  usage: python t10_tone_check.py rec.wav [--f0 1000]"""
import sys
import numpy as np
import soundfile as sf


def freq_estimate(x, fs):
    n = len(x)
    w = np.hanning(n)
    nfft = 1 << int(np.ceil(np.log2(n * 4)))
    spec = np.abs(np.fft.rfft(x * w, nfft))
    k = int(np.argmax(spec))
    a, b, c = np.log(spec[k - 1] + 1e-12), np.log(spec[k] + 1e-12), np.log(spec[k + 1] + 1e-12)
    d = 0.5 * (a - c) / (a - 2 * b + c)          # parabolic interpolation on the log spectrum
    return (k + d) * fs / nfft


def discontinuities(x, fs, f0, win=0.02, thr=6.0):
    """count 20 ms blocks whose residual after a per-block sine fit exceeds thr x the median residual."""
    n = int(win * fs)
    t = np.arange(n) / fs
    basis = np.c_[np.sin(2 * np.pi * f0 * t), np.cos(2 * np.pi * f0 * t), np.ones(n)]
    res = []
    for i in range(0, len(x) - n, n):
        seg = x[i:i + n]
        c, *_ = np.linalg.lstsq(basis, seg, rcond=None)
        res.append(np.sqrt(np.mean((seg - basis @ c) ** 2)))
    res = np.array(res)
    return int(np.sum(res > thr * (np.median(res) + 1e-12))), res


if __name__ == "__main__":
    x, fs = sf.read(sys.argv[1])
    if x.ndim > 1:
        x = x[:, 0]
    f0 = float(sys.argv[sys.argv.index("--f0") + 1]) if "--f0" in sys.argv else 1000.0
    fm = freq_estimate(x, fs)
    nd, _ = discontinuities(x, fs, fm)
    print(f"f_meas={fm:.4f} Hz  error={(fm / f0 - 1) * 1e6:.1f} ppm  discontinuities={nd}")
