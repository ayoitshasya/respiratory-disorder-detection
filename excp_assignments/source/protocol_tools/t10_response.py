"""HM-6: frequency response of device vs reference for the same log sweep.  usage: python t10_response.py device.wav reference.wav
Prints the 1/3-octave deviation over 100-1000 Hz and the -3 dB corners relative to the 200-800 Hz mean."""
import sys
import numpy as np
import soundfile as sf


def third_octave_levels(x, fs, centres):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / fs)
    out = []
    for fc in centres:
        m = (f >= fc / 2 ** (1 / 6)) & (f < fc * 2 ** (1 / 6))
        out.append(10 * np.log10(np.sum(spec[m]) + 1e-20))
    return np.array(out)


if __name__ == "__main__":
    xd, fs = sf.read(sys.argv[1])
    xr, fr = sf.read(sys.argv[2])
    xd = xd if xd.ndim == 1 else xd[:, 0]
    xr = xr if xr.ndim == 1 else xr[:, 0]
    n = min(len(xd), len(xr))
    xd, xr = xd[:n], xr[:n]
    centres = 1000 * 2.0 ** (np.arange(-10, 4) / 3)          # ~100 Hz ... 2.5 kHz
    h = third_octave_levels(xd, fs, centres) - third_octave_levels(xr, fr, centres)
    band = (centres >= 100) & (centres <= 1000)
    ref = np.mean(h[(centres >= 200) & (centres <= 800)])
    dev = np.max(np.abs(h[band] - ref))
    rel = h - ref
    low = next((fc for fc, v in zip(centres, rel) if v > -3), float("nan"))
    high = next((fc for fc, v in zip(centres[::-1], rel[::-1]) if v > -3), float("nan"))
    print(f"max deviation 100-1000 Hz = {dev:.2f} dB; -3 dB corners: low = {low:.0f} Hz, high = {high:.0f} Hz")
