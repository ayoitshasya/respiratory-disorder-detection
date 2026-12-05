"""
smoke_test.py - verify a deployment: starts run_server.py exactly as an operator would (separate process, fresh data
directory, chosen port), waits for it, then checks the dashboard and the API end to end.

    python smoke_test.py [--port 5055] [--log ../../logs/t19_deploy_smoke.txt]

Exit code 0 = every check passed.  Uses only the standard library on the client side.
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []


def say(s=""):
    OUT.append(s)
    print(s, flush=True)


def req(base, method, path, body=None, headers=None):
    r = urllib.request.Request(base + path, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, resp.read(), resp.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def wav(n=98304, fs=16000):
    import random
    random.seed(4)
    pcm = struct.pack("<%dh" % n, *[int(random.gauss(0, 700)) for _ in range(n)])
    fmt = struct.pack("<HHIIHH", 1, 1, fs, fs * 2, 2, 16)
    return b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5055)
    ap.add_argument("--log", default=os.path.join(HERE, "..", "..", "logs", "t19_deploy_smoke.txt"))
    a = ap.parse_args()
    data = tempfile.mkdtemp(prefix="pulmoscan_smoke_")
    env = dict(os.environ, PULMOSCAN_PORT=str(a.port), PULMOSCAN_DATA_DIR=data, PULMOSCAN_HOST="127.0.0.1", PYTHONUNBUFFERED="1")
    base = f"http://127.0.0.1:{a.port}"
    say(f"smoke test {time.strftime('%Y-%m-%d %H:%M:%S')}   python {sys.version.split()[0]}   data dir {data}")
    srv = subprocess.Popen([sys.executable, os.path.join(HERE, "run_server.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ok_all = True

    def check(name, cond, detail=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        say(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))

    try:
        t0 = time.time()
        up = False
        while time.time() - t0 < 120:
            try:
                if req(base, "GET", "/api/health")[0] == 200:
                    up = True
                    break
            except OSError:
                pass
            if srv.poll() is not None:
                break
            time.sleep(0.5)
        check("server starts and answers /api/health", up, f"{time.time() - t0:.1f} s")
        if not up:
            raise SystemExit(1)
        st, body, h = req(base, "GET", "/")
        check("GET /  serves the dashboard (index.html)", st == 200 and b"<div id=\"root\">" in body, f"{st}, {len(body)} bytes")
        js = [p for p in body.decode().split('"') if p.startswith("/assets/") and p.endswith(".js")]
        st2, b2, _ = req(base, "GET", js[0]) if js else (0, b"", None)
        check("JS bundle is served", st2 == 200 and len(b2) > 50000, f"{js[0] if js else '-'} {len(b2)} bytes")
        st, body, _ = req(base, "GET", "/sessions/42")
        check("unknown front-end path falls back to index.html", st == 200 and b"<div id=\"root\">" in body)
        st, body, _ = req(base, "GET", "/api/nothing")
        check("unknown /api path is a 404, not the dashboard", st == 404)
        st, body, _ = req(base, "GET", "/api/health")
        hj = json.loads(body)
        check("/api/health reports status ok and model_ready false (no weights shipped)", hj["status"] == "ok" and hj["model_ready"] is False)
        st, body, _ = req(base, "GET", "/api/sessions")
        check("database was created in PULMOSCAN_DATA_DIR", st == 200 and os.path.exists(os.path.join(data, "pulmoscan.db")), f"{json.loads(body)['count']} sessions")
        meta = {"schema": 1, "session": "S0001", "ts": "2026-10-16T10:15:42Z", "device_id": "PS-0001", "hw_rev": "A.1", "fw": "0.1.0", "model": "L1-0.1",
                "subject_code": "SUBJ-017", "battery_pct": 81, "spo2": 97, "hr": 74, "resp_rate": None, "motion_ok": True, "status": "VALID", "fs": 16000, "n_samples": 98304,
                "windows": [{"idx": i, "t0_ms": i * 1536, "rms_dbfs": -38.0, "clip_pct": 0.0, "q_ok": True, "p": [0.25, 0.25, 0.25, 0.25], "pd": [0.14] * 7} for i in range(3)]}
        b = uuid.uuid4().hex
        parts = [(("meta", "meta.json", "application/json"), json.dumps(meta).encode()), (("file", "rec.wav", "audio/wav"), wav())]
        body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{n}"; filename="{fn}"\r\nContent-Type: {ct}\r\n\r\n'.encode() + d + b"\r\n" for (n, fn, ct), d in parts) + f"--{b}--\r\n".encode()
        hdr = {"Content-Type": f"multipart/form-data; boundary={b}"}
        st, rb, _ = req(base, "POST", "/api/sessions", body, hdr)
        check("POST /api/sessions stores a device session", st == 201, rb.decode()[:90])
        st, rb, _ = req(base, "POST", "/api/sessions", body, hdr)
        check("the same upload again is rejected (409)", st == 409)
        st, rb, h = req(base, "GET", "/api/sessions/1/audio")
        check("stored WAV is served back", st == 200 and rb[:4] == b"RIFF", f"{len(rb)} bytes")
        def upload(name, data):
            bd = uuid.uuid4().hex
            head = f'--{bd}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
            return head + data + f"\r\n--{bd}--\r\n".encode(), {"Content-Type": f"multipart/form-data; boundary={bd}"}

        body2, hdr2 = upload("breath.wav", wav())
        st, rb, _ = req(base, "POST", "/api/predict", body2, hdr2)
        check("/api/predict answers model_pending for a valid WAV when no weights are shipped", st == 200 and json.loads(rb).get("model_pending") is True)
        st, rb, _ = req(base, "POST", "/api/predict", body=b"--x--", headers={"Content-Type": "multipart/form-data; boundary=x"})
        check("/api/predict rejects a request without a file (400, JSON, no traceback)", st == 400 and b"Traceback" not in rb)
        body3, hdr3 = upload("bad.wav", os.urandom(5000))
        st, rb, _ = req(base, "POST", "/api/visualize", body3, hdr3)
        check("/api/visualize rejects a corrupt WAV with 400 invalid_audio (was 500 + traceback)", st == 400 and b"invalid_audio" in rb and b"Traceback" not in rb)
        srv.terminate()
        srv.wait(10)
        check("server stops cleanly", True)
        # restart on the same data dir: data must survive
        srv = subprocess.Popen([sys.executable, os.path.join(HERE, "run_server.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        t0 = time.time()
        up = False
        while time.time() - t0 < 120 and not up:
            try:
                up = req(base, "GET", "/api/health")[0] == 200
            except OSError:
                time.sleep(0.5)
        st, rb, _ = req(base, "GET", "/api/sessions")
        check("data persists across a restart", st == 200 and json.loads(rb)["count"] == 1)
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(10)
            except subprocess.TimeoutExpired:
                srv.kill()
        shutil.rmtree(data, ignore_errors=True)
    say("RESULT: " + ("ALL CHECKS PASSED" if ok_all else "CHECKS FAILED"))
    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    with open(a.log, "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
