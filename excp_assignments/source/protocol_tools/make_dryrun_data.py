"""Generates synthetic recordings with KNOWN properties to dry-run the protocol tools (proves the scripts work)."""
import os
import numpy as np
import soundfile as sf
from scipy.signal import chirp, butter, sosfilt

D = r"D:\respiratory-disorder-detection-main\excp_assignments\logs\protocol_dryrun"
os.makedirs(D, exist_ok=True)
rng = np.random.default_rng(1)
fs = 16000
# HM-3: white noise at -80 dBFS rms + a 217 Hz line at -100 dBFS
t = np.arange(60 * fs) / fs
x = 10 ** (-80 / 20) * rng.standard_normal(len(t)) + 10 ** (-100 / 20) * np.sqrt(2) * np.sin(2 * np.pi * 217 * t)
sf.write(D + r"\noise.wav", x, fs, subtype="PCM_24")
# HM-5: 1 kHz tone with +120 ppm error and one 5 ms dropout at 10 s
f = 1000 * (1 + 120e-6)
t = np.arange(30 * fs) / fs
x = 0.5 * np.sin(2 * np.pi * f * t)
x[int(10 * fs):int(10.005 * fs)] = 0
sf.write(D + r"\tone.wav", x, fs, subtype="PCM_24")
# HM-6: reference sweep; the 'device' has a 1st-order low-pass at 1200 Hz
t = np.arange(20 * fs) / fs
ref = chirp(t, 80, t[-1], 2000, method="logarithmic") * 0.3
dev = sosfilt(butter(1, 1200, fs=fs, output="sos"), ref)
sf.write(D + r"\ref.wav", ref, fs)
sf.write(D + r"\dev.wav", dev, fs)
print("dry-run files written to", D)
