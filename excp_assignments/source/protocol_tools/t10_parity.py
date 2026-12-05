"""SM-6: compare firmware feature dumps with the Python reference.  usage: python t10_parity.py <vectors_dir> <fw_dump_dir>
Each vector NAME.wav has a firmware dump NAME.npy (float32 128 x frames). Prints MAE and max error per vector and a verdict."""
import sys
import os
import glob
import numpy as np

sys.path.insert(0, r"D:\respiratory-disorder-detection-main\src")
import librosa
import preprocessing as P


def reference(path, frames=192):
    y, _ = librosa.load(path, sr=P.SR, mono=True)
    y = P.normalise_duration(P.butterworth_filter(y))
    return P.pad_or_truncate(P.extract_mel_spectrogram(y), frames)


if __name__ == "__main__":
    vec, dump = sys.argv[1], sys.argv[2]
    maes, maxs = [], []
    for w in sorted(glob.glob(os.path.join(vec, "*.wav"))):
        name = os.path.splitext(os.path.basename(w))[0]
        fw = np.load(os.path.join(dump, name + ".npy"))
        ref = reference(w, fw.shape[1])
        e = np.abs(fw - ref)
        maes.append(e.mean())
        maxs.append(e.max())
        print(f"{name:30s} MAE={e.mean():.4f} max={e.max():.4f}")
    print(f"SUMMARY n={len(maes)} MAE_mean={np.mean(maes):.4f} max_of_max={np.max(maxs):.4f}  pass={bool(np.mean(maes) <= 0.05 and np.max(maxs) <= 0.25)}")
