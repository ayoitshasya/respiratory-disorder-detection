"""Task 21 - SM-10 (the measurable part): dashboard load time and click-to-result time in a real browser (Microsoft Edge, headless, Playwright).

    python t21_measure_ui.py --tag prototype      -> logs/t21/t21_ui_timing_<tag>.csv, t21_ui_summary_<tag>.json

Measured: 10 cold page loads (new browser context = empty cache) -> DOMContentLoaded and load event, JS transfer size;
          10 uploads of a 6 s WAV through the file input -> time until the spectrogram image of the analysis is visible.
NOT measured here: usability with real users (SUS, task success) - needs volunteers (SM-10 not completed), Lighthouse score.
"""
import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, r"D:\pulmoscan_tools\libs_misc")
import numpy as np
import requests
import soundfile as sf
from playwright.sync_api import sync_playwright

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
OUT = EX + r"\logs\t21"
PORT = 5072
BASE = f"http://127.0.0.1:{PORT}"


def wav_bytes(seed, dur=6.0, fs=16000):
    rng = np.random.default_rng(seed)
    n = int(dur * fs)
    t = np.arange(n) / fs
    x = 0.02 * rng.standard_normal(n) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t))
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), fs, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    data = tempfile.mkdtemp(prefix="pulmoscan_t21ui_", dir=r"D:\pulmoscan_tools\tmp")
    env = dict(os.environ, PULMOSCAN_PORT=str(PORT), PULMOSCAN_DATA_DIR=data, PULMOSCAN_HOST="127.0.0.1", PYTHONUNBUFFERED="1")
    logf = open(os.path.join(OUT, f"t21_server_ui_{a.tag}.log"), "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, EX + r"\system\deploy\run_server.py"], env=env, stdout=logf, stderr=subprocess.STDOUT, text=True)
    rows = []
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            try:
                if requests.get(BASE + "/api/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                time.sleep(0.5)
        wavp = os.path.join(data, "ui_test.wav")
        open(wavp, "wb").write(wav_bytes(5))
        with sync_playwright() as p:
            b = p.chromium.launch(channel="msedge", headless=True)
            for i in range(10):
                c = b.new_context(viewport={"width": 1280, "height": 820})
                page = c.new_page()
                page.goto(BASE, wait_until="load")
                page.wait_for_selector(".idle-hint")
                nav = page.evaluate("(() => { const n = performance.getEntriesByType('navigation')[0]; return [n.domContentLoadedEventEnd, n.loadEventEnd]; })()")
                js_kb = page.evaluate("(() => performance.getEntriesByType('resource').filter(r => r.name.endsWith('.js')).reduce((s, r) => s + r.transferSize, 0) / 1024)()")
                rows.append(["page load (cold cache)", i + 1, f"{nav[0]:.1f}", f"{nav[1]:.1f}", f"{js_kb:.1f}"])
                c.close()
            c = b.new_context(viewport={"width": 1280, "height": 820})
            page = c.new_page()
            page.goto(BASE, wait_until="load")
            for i in range(10):
                page.goto(BASE, wait_until="load")
                page.wait_for_selector(".idle-hint")
                t = time.perf_counter()
                page.set_input_files("input[type=file]", wavp)
                page.wait_for_selector(".sp-image", state="visible", timeout=60000)
                dt = (time.perf_counter() - t) * 1000
                rows.append(["upload 6 s WAV -> spectrogram visible", i + 1, f"{dt:.1f}", "", ""])
            c.close()
            b.close()
    finally:
        srv.terminate()
        try:
            srv.wait(10)
        except subprocess.TimeoutExpired:
            srv.kill()
        shutil.rmtree(data, ignore_errors=True)
    with open(os.path.join(OUT, f"t21_ui_timing_{a.tag}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["measurement", "trial", "value 1 [ms] (DOMContentLoaded | click-to-result)", "value 2 [ms] (load event)", "JS transferred [kB]"])
        w.writerows(rows)
    summ = {}
    for name in ("page load (cold cache)", "upload 6 s WAV -> spectrogram visible"):
        v1 = np.array([float(r[2]) for r in rows if r[0] == name])
        summ[name] = dict(n=len(v1), median_ms=float(np.median(v1)), p95_ms=float(np.percentile(v1, 95)), max_ms=float(v1.max()), min_ms=float(v1.min()))
    v2 = np.array([float(r[3]) for r in rows if r[0] == "page load (cold cache)"])
    summ["page load (cold cache)"]["load_event_median_ms"] = float(np.median(v2))
    summ["js_kb"] = float(np.median([float(r[4]) for r in rows if r[4]]))
    summ["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summ["tag"] = a.tag
    json.dump(summ, open(os.path.join(OUT, f"t21_ui_summary_{a.tag}.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
