"""
run_integration_demo.py - Task 18: one complete operation from input to output, with evidence.

    python run_integration_demo.py            # runs everything, writes ../logs/t18_*.{txt,json}
    python run_integration_demo.py --keep     # leave the backend running afterwards (for the dashboard / screenshots)

Chain exercised (every box is the real project code unless marked "simulated"):

  synthetic chest sound (simulated mic) -> pulmo_core C firmware logic (quality gate, DSP, session FSM, meta.json)
  -> int8 TFLite model (host stand-in for TFLite-Micro) -> SD-card folder (simulated card, real file layout)
  -> import_sd.py -> POST /api/sessions (Flask) -> validation -> SQLite -> GET /api/sessions -> dashboard (React)

It also runs the negative cases: duplicate upload, truncated WAV, tampered meta.json, wrong sample rate, backend offline.
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))                 # respiratory-disorder-detection-main
BACKEND = os.path.join(ROOT, "respiratory-dashboard", "backend")
LOGS = os.path.join(HERE, "..", "logs")
RUN = os.path.join(HERE, "demo_run")
PORT = int(os.environ.get("PULMOSCAN_PORT", "5000"))
URL = f"http://127.0.0.1:{PORT}"
sys.path.insert(0, os.path.join(HERE, "device_sim"))

LINES = []


def out(msg=""):
    LINES.append(msg)
    print(msg, flush=True)


def http(method, path, body=None, headers=None):
    req = urllib.request.Request(URL + path, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def counts(db):
    c = sqlite3.connect(db)
    try:
        return {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("device", "model", "session", "recording", "window", "prediction", "diagnosis_pred", "label")}
    finally:
        c.close()


def start_backend():
    env = dict(os.environ, PULMOSCAN_DATA_DIR=os.path.join(RUN, "data"), PYTHONUNBUFFERED="1", TF_CPP_MIN_LOG_LEVEL="3")
    log = open(os.path.join(RUN, "backend_server.log"), "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, "app.py"], cwd=BACKEND, env=env, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            st, b = http("GET", "/api/health")
            if st == 200:
                return p, log
        except OSError:
            pass
        if p.poll() is not None:
            sys.exit("backend exited early, see " + log.name)
        time.sleep(0.5)
    sys.exit("backend did not start")


def main():
    keep = "--keep" in sys.argv
    shutil.rmtree(RUN, ignore_errors=True)
    os.makedirs(RUN)
    sd = os.path.join(RUN, "sd_card")
    summary = {}

    out("=" * 100)
    out("TASK 18 - END-TO-END INTEGRATION RUN  " + time.strftime("%Y-%m-%d %H:%M:%S"))
    out("=" * 100)

    out("\n[0] start backend (respiratory-dashboard/backend/app.py, Flask) with a fresh database")
    proc, logf = start_backend()
    try:
        st, health = http("GET", "/api/health")
        out(f"    GET /api/health -> {st} {json.dumps(health)[:200]}")
        db = os.path.join(RUN, "data", "pulmoscan.db")
        before = counts(db)
        out(f"    rows before: {before}")
        st, lst = http("GET", "/api/sessions")
        out(f"    GET /api/sessions -> {st}, count {lst['count']}")

        # ------------------------------------------------------------------ device side
        out("\n[1] device: five measurements on the simulated PulmoScan (C firmware logic through the HAL table)")
        from device_sim import Device
        scenarios = [("normal", "SUBJ-017", {}), ("crackle", "SUBJ-017", {}), ("wheeze", "SUBJ-021", {}),
                     ("silence", "SUBJ-021", {"finger": False}), ("noisy", "SUBJ-022", {})]
        results = []
        for i, (sc, subj, kw) in enumerate(scenarios, 1):
            out(f"\n--- measurement {i}: scenario '{sc}', subject {subj} ---")
            dev = Device(sc, None, sd, subj, 81 - i * 2, quiet=True, seed=i, **kw)
            rc, s = dev.measure()
            for ln in dev.log_lines:
                out("    " + ln)
            results.append(dict(scenario=sc, subject=subj, rc=rc, session=s.session.decode(), status=["VALID", "INVALID", "FAULT"][s.status],
                                valid=s.n_valid, failed=s.n_failed, windows=s.n_windows))
        summary["device_runs"] = results
        out("\n    SD card now contains: " + ", ".join(sorted(d for d in os.listdir(sd) if d.startswith("S"))) + "; sync.idx lists "
            + str(len(open(os.path.join(sd, "sync.idx")).read().split())) + " sessions")

        # ------------------------------------------------------------------ import
        out("\n[2] import the SD card into the backend (import_sd.py -> POST /api/sessions)")
        import import_sd
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            n = import_sd.sync(sd, URL)
        for ln in buf.getvalue().splitlines():
            out("    " + ln)
        after = counts(db)
        out(f"    rows after : {after}")
        summary["rows_before"], summary["rows_after"] = before, after
        summary["imported"] = n

        # ------------------------------------------------------------------ negative tests
        out("\n[3] validation and error handling")
        neg = []

        def post_folder(folder, label, mutate=None):
            meta = open(os.path.join(folder, "meta.json"), "rb").read()
            wav = open(os.path.join(folder, "rec.wav"), "rb").read()
            if mutate:
                meta, wav = mutate(meta, wav)
            body, ct = import_sd.multipart([("meta", "meta.json", "application/json", meta), ("file", "rec.wav", "audio/wav", wav)])
            st, b = http("POST", "/api/sessions", body, {"Content-Type": ct})
            out(f"    {label:48s} -> HTTP {st}  code={b.get('code')}  field={b.get('field')}  {str(b.get('error'))[:70]}")
            neg.append(dict(case=label, http=st, code=b.get("code"), field=b.get("field")))
            return st, b

        f1 = os.path.join(sd, "S0001")
        rows_now = counts(db)
        post_folder(f1, "re-upload of S0001 (same recording)")
        post_folder(f1, "truncated WAV (half of the samples)", lambda m, w: (m, w[:44 + (len(w) - 44) // 2]))

        def tamper(m, w):
            d = json.loads(m)
            d["status"] = "ALMOST"
            return json.dumps(d).encode(), w + b"\x00\x00"
        post_folder(f1, "tampered meta.json (status = ALMOST)", tamper)

        def bad_rate(m, w):
            return m, w[:24] + (44100).to_bytes(4, "little") + w[28:]
        post_folder(f1, "WAV header says 44.1 kHz", bad_rate)

        def probs(m, w):
            d = json.loads(m)
            d["windows"][0]["p"] = [0.9, 0.9, 0.1, 0.1]
            return json.dumps(d).encode(), w + b"\x01\x00"
        post_folder(f1, "probabilities that do not sum to 1", probs)
        st, b = http("POST", "/api/sessions", b"not multipart", {"Content-Type": "application/json"})
        out(f"    {'POST without multipart fields':48s} -> HTTP {st}  code={b.get('code')}  field={b.get('field')}")
        neg.append(dict(case="no multipart fields", http=st, code=b.get("code"), field=b.get("field")))
        st, b = http("GET", "/api/sessions/9999")
        out(f"    {'GET /api/sessions/9999':48s} -> HTTP {st}  code={b.get('code')}")
        neg.append(dict(case="unknown session id", http=st, code=b.get("code")))
        rows_after_neg = counts(db)
        out(f"    database unchanged by all rejected requests: {rows_now == rows_after_neg}")
        summary["negative_tests"], summary["db_unchanged_by_rejections"] = neg, rows_now == rows_after_neg

        # backend offline: the sync list must survive
        out("\n    device-side behaviour when the backend is unreachable (import_sd.py keeps the session in sync.idx):")
        sd2 = os.path.join(RUN, "sd_offline")
        shutil.copytree(f1, os.path.join(sd2, "S0001"))
        open(os.path.join(sd2, "sync.idx"), "w").write("S0001\n")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            import_sd.sync(sd2, "http://127.0.0.1:9")
        for ln in buf.getvalue().splitlines():
            out("      " + ln)
        summary["offline_keeps_sync_idx"] = open(os.path.join(sd2, "sync.idx")).read().split() == ["S0001"]

        # ------------------------------------------------------------------ queries and label
        out("\n[4] backend responses the dashboard uses")
        st, lst = http("GET", "/api/sessions")
        out(f"    GET /api/sessions -> {st}, {lst['count']} sessions (newest first):")
        for r in lst["sessions"]:
            out(f"      #{r['session_id']} {r['subject_code']} {r['started_at']} {r['status']:8s} class={str(r['class']):8s} conf={r['confidence']} windows {r['n_valid']}/{r['n_windows']} SpO2={r['spo2_pct']}")
        sid = lst["sessions"][-1]["session_id"]
        st, d = http("GET", f"/api/sessions/{sid}")
        out(f"    GET /api/sessions/{sid} -> {st}: result {json.dumps(d['result'])[:230]}...")
        st, lab = http("PUT", f"/api/sessions/{sid}/label", json.dumps({"sound_label": 1, "diagnosis_label": 1, "clinician_code": "DR-01"}).encode(),
                       {"Content-Type": "application/json"})
        out(f"    PUT /api/sessions/{sid}/label {{Crackle, COPD, DR-01}} -> {st} {lab}")
        st, lab = http("PUT", f"/api/sessions/{sid}/label", json.dumps({"sound_label": 7, "clinician_code": "DR-01"}).encode(), {"Content-Type": "application/json"})
        out(f"    PUT ... sound_label 7 -> {st} {lab.get('field')}: {lab.get('error')}")
        st, d2 = http("GET", f"/api/sessions?subject_code=SUBJ-017")
        out(f"    GET /api/sessions?subject_code=SUBJ-017 -> {st}, {d2['count']} sessions")
        st, m = http("GET", "/api/models/active")
        out(f"    GET /api/models/active -> {st} {m['name']}-{m['version']}, {m['params']} params, {m['size_kb']} kB, {m['mmac']} MMAC, trained_on: {m['trained_on']}")

        out("\n[5] the dashboard's own analysis path on a stored recording (existing endpoints, unchanged)")
        wav = open(os.path.join(RUN, "data", d["recording"]["wav_path"]), "rb").read()
        body, ct = import_sd.multipart([("file", "session.wav", "audio/wav", wav)])
        st, viz = http("POST", "/api/visualize", body, {"Content-Type": ct})
        out(f"    POST /api/visualize -> {st} success={viz.get('success')} metadata={json.dumps(viz.get('metadata'))}")
        st, pr = http("POST", "/api/predict", body, {"Content-Type": ct})
        out(f"    POST /api/predict   -> {st} model_pending={pr.get('model_pending')} message={str(pr.get('message'))[:110]}")
        summary["visualize_ok"], summary["predict_model_pending"] = bool(viz.get("success")), bool(pr.get("model_pending"))

        summary["final_rows"] = counts(db)
        out(f"\n[6] final row counts: {summary['final_rows']}")
        ok = (summary["imported"] == 5 and all(n["http"] in (400, 404, 409) for n in neg) and summary["db_unchanged_by_rejections"]
              and summary["offline_keeps_sync_idx"] and summary["visualize_ok"])
        out("\nRESULT: " + ("ALL CHECKS PASSED" if ok else "CHECKS FAILED"))
        summary["passed"] = ok
    finally:
        if not keep:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
            logf.close()
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "t18_integration_transcript.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    with open(os.path.join(LOGS, "t18_integration_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    if keep:
        out(f"\nbackend still running (pid {proc.pid}) on {URL}; stop it with: taskkill /PID {proc.pid} /F")
    return 0 if summary.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
