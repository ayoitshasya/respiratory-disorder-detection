"""SM-9: API latency / robustness test.
usage: python t10_api_test.py [--url http://localhost:5000 | --inprocess] [--repeats 5]
--inprocess loads respiratory-dashboard/backend/app.py and uses Flask's test client (no server needed)."""
import sys
import os
import io
import time
import json
import glob
import importlib.util
import numpy as np

APP = r"D:\respiratory-disorder-detection-main\respiratory-dashboard\backend\app.py"


def get_client(args):
    if "--inprocess" in args:
        os.chdir(os.path.dirname(APP))
        spec = importlib.util.spec_from_file_location("pulmo_app", APP)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        c = mod.app.test_client()
        return (lambda p: c.get(p)), (lambda p, files: c.post(p, data=files, content_type="multipart/form-data"))
    import requests
    base = args[args.index("--url") + 1] if "--url" in args else "http://localhost:5000"
    return (lambda p: requests.get(base + p)), (lambda p, files: requests.post(base + p, files=files))


def body(r):
    return r.get_json() if hasattr(r, "get_json") else r.json()


def wav_bytes(seconds=3.0, fs=16000):
    import soundfile as sf
    t = np.arange(int(seconds * fs)) / fs
    x = 0.1 * np.sin(2 * np.pi * 300 * t) + 0.01 * np.random.default_rng(0).standard_normal(len(t))
    b = io.BytesIO()
    sf.write(b, x, fs, format="WAV", subtype="PCM_16")
    b.seek(0)
    return b


if __name__ == "__main__":
    a = sys.argv[1:]
    get, post = get_client(a)
    reps = int(a[a.index("--repeats") + 1]) if "--repeats" in a else 5
    r = get("/api/health")
    print("health:", r.status_code, json.dumps(body(r))[:170])
    lat, status = [], []
    for i in range(reps):
        t0 = time.perf_counter()
        r = post("/api/predict", {"file": (wav_bytes(), f"t{i}.wav")})
        lat.append(time.perf_counter() - t0)
        status.append(r.status_code)
    b = body(r)
    print("valid wav: status", status, " p50=%.3f s  p95=%.3f s" % (np.percentile(lat, 50), np.percentile(lat, 95)), " keys:", sorted(b))
    r = post("/api/predict", {})
    print("no file        ->", r.status_code, body(r))
    r = post("/api/predict", {"file": (io.BytesIO(b"abc"), "x.mp3")})
    print("mp3 file       ->", r.status_code, body(r))
    r = post("/api/visualize", {"file": (io.BytesIO(b"abc"), "x.txt")})
    print("visualize .txt ->", r.status_code, body(r))
    up = os.path.join(os.path.dirname(APP), "uploads")
    print("leftover files in uploads/:", len(glob.glob(os.path.join(up, "*"))) if os.path.isdir(up) else 0)
