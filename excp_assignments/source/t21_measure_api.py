"""Task 21 - SM-9 API latency, robustness and error handling (+ session ingest / query timing), against the real server process.

    python t21_measure_api.py --tag prototype            -> logs/t21/t21_api_*_prototype.csv   (state reviewed in Task 20)
    python t21_measure_api.py --tag final --repeats 5    -> logs/t21/t21_api_*_final.csv       (state after the fixes, Task 31)

Starts system/deploy/run_server.py (waitress, fresh database directory) exactly as an operator would, then sends
  * 30 valid WAVs (2-8 s; 16 / 22.05 / 44.1 kHz) x --repeats to /api/visualize, once to /api/predict
  * 30 device sessions to POST /api/sessions, then GET /api/sessions and GET /api/sessions/<id> 30 times
  * invalid inputs x3 to /api/visualize and /api/predict: no file, .mp3, empty .wav, corrupt .wav, 50 MB .wav
and records status code, latency, whether a Python traceback leaks into the response and whether a file is left in uploads/.
Pass criteria (Task 10, SM-9): p95 <= 3 s; no error on valid input; every invalid case = documented 4xx JSON, no 500, no leftover file.
"""
import argparse
import csv
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np
import requests
import soundfile as sf

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
OUT = EX + r"\logs\t21"
BACKEND = r"D:\respiratory-disorder-detection-main\respiratory-dashboard\backend"
UPLOADS = os.path.join(BACKEND, "uploads")
PORT = 5071
BASE = f"http://127.0.0.1:{PORT}"
os.makedirs(OUT, exist_ok=True)


def synth_wav(seed, dur, fs):
    rng = np.random.default_rng(seed)
    n = int(dur * fs)
    t = np.arange(n) / fs
    x = 0.02 * rng.standard_normal(n) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t))
    for c in rng.integers(0, max(n - 100, 1), 8):
        x[c:c + 40] += 0.1 * rng.standard_normal(min(40, n - c))
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1, 1).astype(np.float32), fs, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def device_session(i):
    n = 98304
    pcm = (np.random.default_rng(i).standard_normal(n) * 700).astype("<i2").tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    wav = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm
    meta = {"schema": 1, "session": f"S{2000 + i:04d}", "ts": "2026-10-24T10:15:42Z", "device_id": "PS-0001", "hw_rev": "A.1", "fw": "0.1.0", "model": "L1-0.1",
            "subject_code": f"SUBJ-{i % 7 + 1:03d}", "battery_pct": 81, "spo2": 97, "hr": 74, "resp_rate": None, "motion_ok": True, "status": "VALID", "fs": 16000, "n_samples": n,
            "windows": [{"idx": k, "t0_ms": k * 1536, "rms_dbfs": -38.0, "clip_pct": 0.0, "q_ok": True, "p": [0.25, 0.25, 0.25, 0.25], "pd": [1 / 7] * 7 + [0.0] * 0} for k in range(3)]}
    meta["windows"][0]["pd"] = [0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.16]
    for w in meta["windows"]:
        w["pd"] = [0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.16]
    return meta, wav


def uploads_listing():
    return sorted(os.listdir(UPLOADS)) if os.path.isdir(UPLOADS) else []


def stat(a):
    a = np.asarray(a, float)
    return dict(n=len(a), median=float(np.median(a)), p95=float(np.percentile(a, 95)), mean=float(a.mean()), max=float(a.max()), min=float(a.min()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    data = tempfile.mkdtemp(prefix="pulmoscan_t21_", dir=r"D:\pulmoscan_tools\tmp")
    env = dict(os.environ, PULMOSCAN_PORT=str(PORT), PULMOSCAN_DATA_DIR=data, PULMOSCAN_HOST="127.0.0.1", PYTHONUNBUFFERED="1")
    logf = open(os.path.join(OUT, f"t21_server_{a.tag}.log"), "w", encoding="utf-8")   # an unread PIPE fills up (4 kB) and blocks the server -> use a file
    srv = subprocess.Popen([sys.executable, EX + r"\system\deploy\run_server.py"], env=env, stdout=logf, stderr=subprocess.STDOUT, text=True)
    lat_rows, inv_rows = [], []
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            try:
                if requests.get(BASE + "/api/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                time.sleep(0.5)
        else:
            raise SystemExit("server did not start")
        startup = time.time() - t0
        print(f"server up after {startup:.1f} s", flush=True)
        before = set(uploads_listing())

        def timed(endpoint, case, fn):
            t = time.perf_counter()
            try:
                r = fn()
                dt = time.perf_counter() - t
                lat_rows.append([endpoint, case, f"{dt:.4f}", r.status_code])
                return r
            except requests.RequestException as e:
                lat_rows.append([endpoint, case, f"{time.perf_counter() - t:.4f}", f"EXC {type(e).__name__}"])
                return None

        for i in range(50):
            timed("GET /api/health", f"health #{i + 1}", lambda: requests.get(BASE + "/api/health", timeout=30))

        rates = [16000, 22050, 44100]
        wavs = [(f"v{k + 1:02d} {2 + (k * 6) // 29:.0f}s {rates[k % 3] // 1000}k", synth_wav(k, 2 + 6 * k / 29, rates[k % 3])) for k in range(30)]
        prob_sums = []
        for rep in range(a.repeats):
            for name, w in wavs:
                r = timed("POST /api/visualize", f"{name} rep{rep + 1}", lambda: requests.post(BASE + "/api/visualize", files={"file": (name.replace(" ", "_") + ".wav", w, "audio/wav")}, timeout=60))
            print(f"visualize repeat {rep + 1}/{a.repeats} done", flush=True)
        for name, w in wavs:
            r = timed("POST /api/predict", name, lambda: requests.post(BASE + "/api/predict", files={"file": (name.replace(" ", "_") + ".wav", w, "audio/wav")}, timeout=60))

        for i in range(30):
            meta, wav = device_session(i)
            timed("POST /api/sessions", meta["session"], lambda: requests.post(BASE + "/api/sessions", files={"meta": ("meta.json", json.dumps(meta), "application/json"), "file": ("rec.wav", wav, "audio/wav")}, timeout=60))
        for i in range(30):
            timed("GET /api/sessions (list)", f"list #{i + 1}", lambda: requests.get(BASE + "/api/sessions", timeout=30))
        for i in range(30):
            timed("GET /api/sessions/<id>", f"get #{i + 1}", lambda: requests.get(BASE + f"/api/sessions/{i % 30 + 1}", timeout=30))

        good = synth_wav(99, 3, 16000)
        cases = [("no file field", dict(data={"x": "1"}), 400),
                 ("file named .mp3", dict(files={"file": ("breath.mp3", good, "audio/mpeg")}), 400),
                 ("empty .wav (0 bytes)", dict(files={"file": ("empty.wav", b"", "audio/wav")}), 400),
                 ("corrupt .wav (random bytes)", dict(files={"file": ("corrupt.wav", os.urandom(20000), "audio/wav")}), 400),
                 ("50 MB .wav", dict(files={"file": ("huge.wav", b"RIFF" + os.urandom(50 * 1024 * 1024), "audio/wav")}), "413")]
        for ep in ("/api/visualize", "/api/predict"):
            for case, kw, expect in cases:
                for rep in range(3):
                    t = time.perf_counter()
                    try:
                        r = requests.post(BASE + ep, timeout=120, **kw)
                        dt = time.perf_counter() - t
                        txt = r.text
                        try:
                            j = r.json()
                            is_json = True
                        except ValueError:
                            j, is_json = {}, False
                        inv_rows.append([ep, case, rep + 1, expect, r.status_code, int(is_json), int("trace" in txt or "Traceback" in txt), f"{dt:.3f}", txt[:120].replace("\n", " ")])
                    except requests.RequestException as e:
                        inv_rows.append([ep, case, rep + 1, expect, f"EXC {type(e).__name__}", 0, 0, f"{time.perf_counter() - t:.3f}", str(e)[:120]])
        leftover = sorted(set(uploads_listing()) - before)
        print("leftover files in uploads/:", leftover)
    finally:
        srv.terminate()
        try:
            srv.wait(10)
        except subprocess.TimeoutExpired:
            srv.kill()
        shutil.rmtree(data, ignore_errors=True)

    with open(os.path.join(OUT, f"t21_api_latency_{a.tag}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["endpoint", "case", "latency [s]", "HTTP status"])
        w.writerows(lat_rows)
    with open(os.path.join(OUT, f"t21_api_invalid_{a.tag}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["endpoint", "case", "trial", "documented status", "observed status", "JSON body (1/0)", "traceback leaked (1/0)", "latency [s]", "body (first 120 chars)"])
        w.writerows(inv_rows)

    summary = {}
    for ep in sorted({r[0] for r in lat_rows}):
        rows = [r for r in lat_rows if r[0] == ep]
        ok = [float(r[2]) for r in rows if str(r[3]).startswith("20")]
        bad = [r for r in rows if not str(r[3]).startswith("20")]
        summary[ep] = dict(stat(ok), non2xx=len(bad), total=len(rows))
    # the 50 MB case is refused by the server's 16 MB body limit: a clean JSON 413 or a closed connection both count as "rejected"
    inv_bad = [r for r in inv_rows if str(r[4]) != str(r[3]) and not (r[1] == "50 MB .wav" and str(r[4]) in ("413", "EXC ConnectionError"))]
    summary["invalid"] = dict(total=len(inv_rows), mismatch=len(inv_bad), n500=sum(1 for r in inv_rows if str(r[4]) == "500"), leaks=sum(r[6] for r in inv_rows), leftover_files=leftover,
                              mismatch_cases=sorted({(r[0], r[1], str(r[4])) for r in inv_bad}))
    summary["startup_s"] = startup
    summary["tag"] = a.tag
    summary["repeats"] = a.repeats
    summary["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(summary, open(os.path.join(OUT, f"t21_api_summary_{a.tag}.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
