"""Footage for the Task 20 (prototype build) and Task 31 (final build) demonstrations.

    python t2031_footage.py proto   -> logs/t20/*  (server started from the PROTOTYPE copy of app.py, saved before the fixes)
    python t2031_footage.py final   -> logs/t31/*  (server started from the corrected backend)

Both runs do the same thing, for real: start the deployed server (run_server.py), run five simulated device measurements (C firmware core + TFLite),
import the SD card, send a few invalid requests, run the smoke test (final only), and record the dashboard in Edge with captions.
Every transcript is written to the log folder; the videos show these transcripts, not re-typed text.
"""
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, r"D:\pulmoscan_tools\libs_misc")
import requests
from playwright.sync_api import sync_playwright

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
ROOT = r"D:\respiratory-disorder-detection-main"
which = sys.argv[1]
TAG = {"proto": "t20", "final": "t31"}[which]
LOG = EX + rf"\logs\{TAG}"
RUN = rf"D:\pulmoscan_tools\tmp\{TAG}_run"
PORT = {"proto": 5081, "final": 5080}[which]
BASE = f"http://127.0.0.1:{PORT}"
os.makedirs(LOG, exist_ok=True)
if os.path.isdir(RUN):
    shutil.rmtree(RUN)
os.makedirs(RUN + r"\data")
os.makedirs(RUN + r"\sd_card")
BACKEND = ROOT + r"\respiratory-dashboard\backend"
if which == "proto":
    bd = rf"D:\pulmoscan_tools\tmp\backend_proto"
    if os.path.isdir(bd):
        shutil.rmtree(bd)
    os.makedirs(bd)
    for f in os.listdir(BACKEND):
        if f.endswith((".py", ".sql", ".txt")) and f != "app.py":
            shutil.copy(os.path.join(BACKEND, f), bd)
    shutil.copy(r"D:\pulmoscan_tools\tmp\app_prototype_state.py", os.path.join(bd, "app.py"))
    BACKEND = bd
env = dict(os.environ, PULMOSCAN_PORT=str(PORT), PULMOSCAN_DATA_DIR=RUN + r"\data", PULMOSCAN_HOST="127.0.0.1", PYTHONUNBUFFERED="1", TF_CPP_MIN_LOG_LEVEL="3",
           PULMOSCAN_BACKEND_DIR=BACKEND, PYTHONPATH=r"D:\pulmoscan_tools\libs_misc", TEMP=r"D:\pulmoscan_tools\tmp", TMP=r"D:\pulmoscan_tools\tmp")
srvlog = open(LOG + rf"\{TAG}_server.log", "w", encoding="utf-8")
srv = subprocess.Popen([sys.executable, EX + r"\system\deploy\run_server.py"], env=env, stdout=srvlog, stderr=subprocess.STDOUT, text=True, cwd=BACKEND)
try:
    t0 = time.time()
    while time.time() - t0 < 120:
        try:
            if requests.get(BASE + "/api/health", timeout=2).status_code == 200:
                break
        except requests.RequestException:
            time.sleep(0.5)
    print("server up", round(time.time() - t0, 1), "s", flush=True)

    # ----------------------------------------------------------------------------------------- device measurements
    scen = [("normal", "SUBJ-017"), ("crackle", "SUBJ-017"), ("wheeze", "SUBJ-021"), ("silence", "SUBJ-021"), ("noisy", "SUBJ-022")]
    for i, (sc, subj) in enumerate(scen, 1):
        r = subprocess.run([sys.executable, EX + r"\system\device_sim\device_sim.py", "--scenario", sc, "--subject", subj, "--sd-dir", RUN + r"\sd_card", "--battery", str(82 - 2 * i)],
                           cwd=EX + r"\system\device_sim", env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        open(LOG + rf"\{TAG}_device_{i}_{sc}.txt", "w", encoding="utf-8").write(f"$ python device_sim.py --scenario {sc} --subject {subj}\n" + r.stdout)
        print("device", sc, r.returncode, flush=True)
    r = subprocess.run([sys.executable, EX + r"\system\device_sim\import_sd.py", "--sd-dir", RUN + r"\sd_card", "--url", BASE], cwd=EX + r"\system\device_sim", env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    open(LOG + rf"\{TAG}_import.txt", "w", encoding="utf-8").write("$ python import_sd.py --sd-dir E:\\ --url http://localhost:5000\n" + r.stdout + r.stderr)
    print("import", r.returncode, flush=True)

    # ----------------------------------------------------------------------------------------- invalid requests (real)
    lines = ["$ send invalid uploads to the server (same 4 cases on both endpoints)"]
    wav_ok = open(RUN + r"\sd_card\S0002\rec.wav", "rb").read()
    cases = [("corrupt .wav (random bytes)", ("c.wav", os.urandom(20000))), ("empty .wav", ("e.wav", b"")), ("no file field", None), ("valid 6 s WAV", ("breath.wav", wav_ok))]
    for ep in ("/api/predict", "/api/visualize"):
        lines.append("")
        lines.append(f"POST {ep}")
        for nm, f in cases:
            try:
                resp = requests.post(BASE + ep, files={"file": (f[0], f[1], "audio/wav")} if f else None, data={"x": "1"} if not f else None, timeout=60)
                body = resp.text.replace("\n", " ")
                if len(body) > 78:
                    body = body[:75] + "..."
                tr = " [TRACEBACK IN RESPONSE]" if "Traceback" in resp.text else ""
                lines.append(f"  {nm:30s} -> HTTP {resp.status_code}  {body}{tr}")
            except requests.RequestException as e:
                lines.append(f"  {nm:30s} -> {type(e).__name__}")
    open(LOG + rf"\{TAG}_invalid_requests.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    # ----------------------------------------------------------------------------------------- smoke test (final only)
    if which == "final":
        r = subprocess.run([sys.executable, EX + r"\system\deploy\smoke_test.py", "--port", "5057", "--log", LOG + r"\t31_smoke.txt"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("smoke", r.returncode, flush=True)

    # ----------------------------------------------------------------------------------------- browser recording
    CAP = """(text) => { let el = document.getElementById('demo-cap'); if (!el) { el = document.createElement('div'); el.id = 'demo-cap';
      el.style.cssText = 'position:fixed;left:0;right:0;bottom:0;z-index:99999;background:rgba(8,12,20,.92);color:#e2e8f0;font:600 20px "Segoe UI",system-ui,sans-serif;padding:14px 28px;border-top:3px solid #3b82f6';
      document.body.appendChild(el);} el.textContent = text; }"""
    vd = RUN + r"\video_raw"
    os.makedirs(vd)
    wavp = RUN + r"\sd_card\S0002\rec.wav"
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        c = b.new_context(viewport={"width": 1280, "height": 720}, record_video_dir=vd, record_video_size={"width": 1280, "height": 720})
        page = c.new_page()

        def cap(t, ms=2600):
            page.evaluate(CAP, t)
            page.wait_for_timeout(ms)

        def pick(n):
            page.locator(".sl-item").filter(has_text=f"#{n} ").first.click()
            page.wait_for_selector("[data-testid=session-detail]")
            page.wait_for_timeout(500)

        page.goto(BASE)
        page.wait_for_selector(".idle-hint")
        cap(("PROTOTYPE build" if which == "proto" else "FINAL build") + " served as one process (run_server.py): dashboard + API on one address", 2600)
        cap("Analyse: choose a WAV recording ...", 1500)
        page.set_input_files("input[type=file]", wavp)
        page.wait_for_selector(".sp-image", state="visible", timeout=60000)
        page.wait_for_timeout(800)
        cap("... waveform, envelopes and spectrogram come back from the backend (about 0.5 s)", 3200)
        page.mouse.wheel(0, 700)
        cap("No trained weights are installed: the prediction panel says so instead of inventing a class", 3600)
        page.mouse.wheel(0, -700)
        page.get_by_role("button", name="Sessions").click()
        page.wait_for_selector(".sl-item")
        cap("Sessions: five measurements from the (simulated) device SD card, imported by import_sd.py", 3200)
        pick(2)
        cap("One session: three analysis windows passed the quality gate; probabilities of the on-device model", 3400)
        pick(4)
        cap("Sensor not on the skin: every window failed the gate, status INVALID - nothing was classified", 3400)
        if which == "final":
            pick(2)
            page.locator("select").nth(1).select_option("1")
            page.locator("select").nth(2).select_option("1")
            page.get_by_placeholder("DR-01").fill("DR-01")
            cap("A clinician attaches a ground-truth label to the session ...", 2200)
            page.get_by_role("button", name="Save label").click()
            page.wait_for_selector(".ok-text")
            cap("... stored in the database (append-only) - the start of a labelled corpus for tuning", 3000)
            page.get_by_label("Filter by status").select_option("INVALID")
            cap("Filter: INVALID sessions only", 2600)
        page.close()
        c.close()
        b.close()
    vids = [f for f in os.listdir(vd) if f.endswith(".webm")]
    final = LOG + rf"\{TAG}_dashboard.webm"
    if os.path.exists(final):
        os.remove(final)
    shutil.move(os.path.join(vd, vids[0]), final)
    json.dump({"base": BASE, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "build": which}, open(LOG + rf"\{TAG}_footage.json", "w"))
    print("footage written", final)
finally:
    srv.terminate()
    try:
        srv.wait(10)
    except subprocess.TimeoutExpired:
        srv.kill()
