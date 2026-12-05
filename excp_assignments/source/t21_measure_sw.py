"""Task 21 - software measurements that can be made today without the board (part 1: DSP, model, saved matrix).

    python t21_measure_sw.py            -> logs/t21/*.csv, *.json

What is measured here (all on the PC described in logs/t21/t21_environment.json - NOT on the ESP32-S3):
  SM-6  pre-processing parity, C firmware core vs the Python training pipeline, 50 synthetic vectors (ICBHI audio is not in the repository)
  --    DSP chain time of the C core on the PC (100 repeats)            [indicative only: x86 desktop, not the 240 MHz LX7]
  SM-8  TFLite host latency of model B (346.9 MMAC) and the untrained L1 (88.5 MMAC), 100 repeats each, size and MMAC from Task 14
  SM-1/2/3  official / macro score and per-class recall from the saved 799-cycle validation confusion matrix (tests/TC-01..04)
Every number is written with its raw per-trial rows so Task 22 can recompute it.
"""
import csv
import json
import os
import platform
import subprocess
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import numpy as np
import scipy.signal as ss
import soundfile as sf

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
OUT = EX + r"\logs\t21"
HOST = EX + r"\system\firmware\host"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HOST)
import test_dsp_vs_python as P  # noqa: E402  (loads pulmo_core.dll, provides c_features / ref_features)

FS, N = P.FS, P.N


def write_csv(name, rows, header):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def environment():
    def ps(cmd):
        try:
            return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            return "n/a"
    import tensorflow as tf
    env = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), os=platform.platform(), python=sys.version.split()[0],
               cpu=ps("(Get-CimInstance Win32_Processor).Name"), logical_cores=os.cpu_count(),
               ram_gb=round(float(ps("(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory") or 0) / 2**30, 1),
               numpy=np.__version__, scipy=ss.__name__ and __import__("scipy").__version__, tensorflow=tf.__version__,
               c_compiler="zig cc 0.16 (-O2 -std=c99), pulmo_core.dll", mains="mains-powered laptop/desktop, power plan not fixed",
               note="All timings are PC timings. ESP32-S3 timing (HM-12) is NOT measured.")
    json.dump(env, open(os.path.join(OUT, "t21_environment.json"), "w"), indent=1)
    return env


# ------------------------------------------------------------------------------------------------ test vectors (SM-6)
def vectors():
    rng = np.random.default_rng(2026)
    t = np.arange(N) / FS
    out = []

    def breath(level):
        x = rng.standard_normal(N)
        x = ss.lfilter(*ss.butter(2, [150, 700], btype="band", fs=FS), x)
        env = 0.5 + 0.5 * np.sin(2 * np.pi * 0.35 * t + rng.uniform(0, 6))     # breathing envelope
        return level * x * env * 4

    def crackles(x, n):
        for c in rng.integers(2000, N - 2000, n):
            x[c:c + 60] += 0.05 * rng.standard_normal(60) * np.hanning(60)
        return x

    def wheeze(x, f0, a):
        return x + a * np.sin(2 * np.pi * (f0 * t + rng.uniform(20, 80) * t ** 2))

    for k in range(10):
        out.append((f"normal-like #{k + 1}", "breath noise", breath(0.004 + 0.002 * k)))
    for k in range(10):
        out.append((f"crackle-like #{k + 1}", "breath noise + 6-19 bursts", crackles(breath(0.006), 6 + int(k * 1.5))))
    for k in range(10):
        out.append((f"wheeze-like #{k + 1}", "breath noise + 300-900 Hz tone", wheeze(breath(0.006), 300 + 60 * k, 0.02 + 0.004 * k)))
    for k in range(10):
        out.append((f"both-like #{k + 1}", "tone + bursts", crackles(wheeze(breath(0.006), 350 + 50 * k, 0.02), 10)))
    # 10 stress vectors
    out.append(("1 kHz tone", "stress", 0.1 * np.sin(2 * np.pi * 1000 * t)))
    out.append(("near silence", "stress", 0.0004 * rng.standard_normal(N)))
    out.append(("DC offset 0.2", "stress", 0.2 + 0.002 * rng.standard_normal(N)))
    out.append(("hard clipping", "stress", np.clip(3 * breath(0.02), -1, 1)))
    out.append(("50 Hz hum + noise", "stress", 0.05 * np.sin(2 * np.pi * 50 * t) + 0.01 * rng.standard_normal(N)))
    out.append(("white noise", "stress", 0.05 * rng.standard_normal(N)))
    out.append(("impulse train", "stress", np.where(np.arange(N) % 4000 == 0, 0.5, 0.0) + 0.001 * rng.standard_normal(N)))
    out.append(("2 kHz+ tone (stop band)", "stress", 0.1 * np.sin(2 * np.pi * 3000 * t)))
    for name in ("dev", "ref"):
        p = os.path.join(EX, "logs", "protocol_dryrun", name + ".wav")
        d, fs = sf.read(p, dtype="float32")
        out.append((f"Task 10 dry-run {name}.wav", "stress (recorded synthetic)", d[FS:FS + N] if len(d) > FS + N else d[:N]))
    assert len(out) == 50, len(out)
    return out


def interp(path):
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=path)
    it.allocate_tensors()
    return it


def run_int8(it, q):
    """q: int8 (128,192) features in the model's input quantisation -> logits (sound head, first output)."""
    d = it.get_input_details()[0]
    it.set_tensor(d["index"], q.reshape(d["shape"]).astype(np.int8))
    it.invoke()
    outs = [it.get_tensor(o["index"]) for o in it.get_output_details()]
    snd = [o for o in outs if o.shape[-1] == 4]
    return (snd[0] if snd else outs[0]).astype(np.float32).ravel()


def sm6(it):
    d = it.get_input_details()[0]
    sc, zp = d["quantization"]
    rows, n_same = [], 0
    for name, kind, x in vectors():
        pcm = np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)
        fc, fq = P.c_features(pcm)
        fr = P.ref_features(pcm)
        diff = np.abs(fc - fr)
        qref = np.clip(np.round(fr * 16.0), -128, 127).astype(np.int8)
        dq = np.abs(fq.astype(int) - qref.astype(int))
        # model input: requantise the float features into the model's own scale/zero point (same rule for both paths)
        qa = np.clip(np.round(fc / sc + zp), -128, 127).astype(np.int8)
        qb = np.clip(np.round(fr / sc + zp), -128, 127).astype(np.int8)
        la, lb = run_int8(it, qa), run_int8(it, qb)
        same = int(np.argmax(la) == np.argmax(lb))
        n_same += same
        top2 = np.sort(la)[-2:]
        rows.append([name, kind, f"{diff.mean():.6f}", f"{diff.max():.5f}", f"{100 * np.mean(dq == 0):.3f}", int(dq.max()), same, f"{abs(top2[1] - top2[0]):.4f}"])
    write_csv("t21_sm6_parity.csv", rows, ["vector", "kind", "MAE [z-score units]", "max error [z-score units]", "int8 identical [%]", "max int8 error [LSB]",
                                          "same top-1 (1/0)", "logit gap top1-top2 (C path)"])
    mae = np.array([float(r[2]) for r in rows])
    mx = np.array([float(r[3]) for r in rows])
    return dict(n=len(rows), mae_mean=float(mae.mean()), mae_max=float(mae.max()), max_err_max=float(mx.max()), top1_agree=n_same,
                lsb_max=int(max(r[5] for r in rows)), worst_vector=rows[int(np.argmax(mx))][0],
                flips=[r[0] for r in rows if r[6] == 0], int8_identical_min=float(min(float(r[4]) for r in rows)))


# ------------------------------------------------------------------------------------------------ timing
def dsp_timing():
    rng = np.random.default_rng(1)
    x = (0.02 * rng.standard_normal(N) * 32768).astype(np.int16)
    xf = x.astype(np.float32) / 32768
    for _ in range(5):
        P.c_features(x)
    rows = []
    for i in range(100):
        t0 = time.perf_counter_ns()
        P.c_features(x)
        t1 = time.perf_counter_ns()
        P.c_filtfilt(xf)
        t2 = time.perf_counter_ns()
        rows.append([i + 1, f"{(t1 - t0) / 1e6:.3f}", f"{(t2 - t1) / 1e6:.3f}"])
    write_csv("t21_dsp_timing.csv", rows, ["repeat", "filtfilt+mel+z-score+int8, 3.072 s window [ms]", "filtfilt only [ms]"])
    a = np.array([float(r[1]) for r in rows])
    b = np.array([float(r[2]) for r in rows])
    return dict(feat_median=float(np.median(a)), feat_p95=float(np.percentile(a, 95)), feat_min=float(a.min()), feat_max=float(a.max()),
                filt_median=float(np.median(b)), filt_p95=float(np.percentile(b, 95)))


def model_timing():
    models = {"L1 192f x0.5 (untrained)": EX + r"\system\device_sim\models\L1_192f_int8_untrained.tflite",
              "B 192f full (random weights)": EX + r"\logs\model_B_192f_int8.tflite"}
    rows, res = [], {}
    rng = np.random.default_rng(3)
    for tag, path in models.items():
        it = interp(path)
        d = it.get_input_details()[0]
        q = rng.integers(-60, 60, size=d["shape"]).astype(np.int8)
        for _ in range(5):
            it.set_tensor(d["index"], q)
            it.invoke()
        ts = []
        for i in range(100):
            it.set_tensor(d["index"], q)
            t0 = time.perf_counter_ns()
            it.invoke()
            ts.append((time.perf_counter_ns() - t0) / 1e6)
            rows.append([tag, i + 1, f"{ts[-1]:.3f}"])
        a = np.array(ts)
        res[tag] = dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)), min=float(a.min()), max=float(a.max()), size_kb=round(os.path.getsize(path) / 1024, 1))
    write_csv("t21_model_timing.csv", rows, ["model", "repeat", "invoke latency [ms]"])
    return res


# ------------------------------------------------------------------------------------------------ SM-1/2/3 on the saved matrix
def saved_matrix():
    cm = np.array([[264, 54, 156, 32], [75, 42, 78, 9], [13, 3, 39, 5], [7, 1, 9, 12]])
    sup = cm.sum(1)
    rec = np.diag(cm) / sup
    sp = cm[0, 0] / sup[0]
    se_strict = np.diag(cm)[1:].sum() / sup[1:].sum()          # abnormal AND right class
    se_loose = cm[1:, 1:].sum() / sup[1:].sum()                # abnormal, any abnormal class
    macro_se, macro_sp = [], []
    for i in range(4):
        tp = cm[i, i]; fn = cm[i].sum() - tp; fp = cm[:, i].sum() - tp; tn = cm.sum() - tp - fn - fp
        macro_se.append(tp / (tp + fn)); macro_sp.append(tn / (tn + fp))
    allnormal = np.array([[506, 0, 0, 0], [204, 0, 0, 0], [60, 0, 0, 0], [29, 0, 0, 0]])
    an_sp = allnormal[0, 0] / 506
    res = dict(matrix=cm.tolist(), n=int(cm.sum()), support=sup.tolist(), recall=[float(r) for r in rec], Sp=float(sp), Se_strict=float(se_strict), Se_loose=float(se_loose),
               official_strict=float((sp + se_strict) / 2), official_loose=float((sp + se_loose) / 2),
               macro=float((np.mean(macro_se) + np.mean(macro_sp)) / 2), macro_se=float(np.mean(macro_se)), macro_sp=float(np.mean(macro_sp)),
               allnormal_official=float((an_sp + 0) / 2), accuracy=float(np.trace(cm) / cm.sum()),
               brief_rev2=dict(sem6_official=0.5053, sem6_macro=0.6226, armA_official=(0.4665, 0.0707), armB_official=(0.5386, 0.0034), armA_macro=(0.5924, 0.0142), armB_macro=(0.6326, 0.0136),
                               armA_official_seeds=[0.5412, 0.4867, 0.3716], armB_normal_recall=0.640, armB_wheeze_recall=0.367, armA_normal_recall=0.538, armA_wheeze_recall=0.250),
               source="tests/TC-01_to_TC-04_confusion_matrix.png (Sem 6 model, 63 frames, validation, 799 cycles); Brief Rev 2 for the Sem 7 arms (validation, 3 seeds)")
    json.dump(res, open(os.path.join(OUT, "t21_sm1_saved_matrix.json"), "w"), indent=1)
    write_csv("t21_sm1_confusion_matrix.csv", [[n] + cm[i].tolist() + [int(sup[i]), f"{100 * rec[i]:.2f}"] for i, n in enumerate(["Normal", "Crackle", "Wheeze", "Both"])],
              ["true class \\ predicted", "Normal", "Crackle", "Wheeze", "Both", "support", "recall [%]"])
    return res


def main():
    env = environment()
    print("environment:", env["cpu"], env["logical_cores"], "threads", env["ram_gb"], "GB")
    res = {}
    print("SM-1/2/3 ...", flush=True)
    res["saved_matrix"] = saved_matrix()
    print("DSP timing ...", flush=True)
    res["dsp_timing"] = dsp_timing()
    print("model timing ...", flush=True)
    res["model_timing"] = model_timing()
    print("SM-6 parity (50 vectors) ...", flush=True)
    res["sm6"] = sm6(interp(EX + r"\system\device_sim\models\L1_192f_int8_untrained.tflite"))
    json.dump(res, open(os.path.join(OUT, "t21_sw_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "saved_matrix"}, indent=1))
    m = res["saved_matrix"]
    print(f"saved matrix: Sp {m['Sp']:.4f} Se(strict) {m['Se_strict']:.4f} official {m['official_strict']:.4f} (loose {m['official_loose']:.4f}) macro {m['macro']:.4f}")


if __name__ == "__main__":
    main()
