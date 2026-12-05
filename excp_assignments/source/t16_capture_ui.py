"""Task 16/18 - capture the real dashboard (React + Flask) in Microsoft Edge with Playwright.

Prerequisites (see system/README.md):
  * backend running with demo data:   python system/run_integration_demo.py --keep
  * frontend dev server on :3000:     npm run dev   (in respiratory-dashboard/frontend)
  * pip install playwright (uses the installed Edge, no browser download)

    python t16_capture_ui.py shots     -> assets/fig16_*.png
    python t16_capture_ui.py video     -> system/demo_run/ui_walkthrough.webm  (captions burned in via the DOM)
"""
import os
import sys
import time

sys.path.insert(0, r"D:\pulmoscan_tools\libs_misc")
from playwright.sync_api import sync_playwright

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"
RUN = EX + r"\system\demo_run"
BASE = "http://127.0.0.1:3000"
W, H = 1280, 820


def launch(p, **ctx):
    b = p.chromium.launch(channel="msedge", headless=True)
    return b, b.new_context(viewport={"width": W, "height": H}, device_scale_factor=1.5 if "record_video_dir" not in ctx else 1, **ctx)


def goto_sessions(page):
    page.goto(BASE)
    page.get_by_role("button", name="Sessions").click()
    page.wait_for_selector(".sl-item")


def pick(page, n):
    page.locator(".sl-item").filter(has_text=f"#{n} ").first.click()
    page.wait_for_selector("[data-testid=session-detail]")
    page.wait_for_timeout(500)


def shots():
    os.makedirs(A, exist_ok=True)
    with sync_playwright() as p:
        b, c = launch(p)
        page = c.new_page()
        page.goto(BASE)
        page.wait_for_selector(".idle-hint")
        page.screenshot(path=A + r"\fig16_1_analyse_idle.png")

        goto_sessions(page)
        pick(page, 1)
        page.screenshot(path=A + r"\fig16_2_sessions_valid.png", full_page=True)

        pick(page, 4)
        page.screenshot(path=A + r"\fig16_3_session_invalid.png", full_page=True)

        # label form
        pick(page, 2)
        page.locator("select").nth(1).select_option("1")
        page.locator("select").nth(2).select_option("1")
        page.get_by_placeholder("DR-01").fill("DR-01")
        page.get_by_role("button", name="Save label").click()
        page.wait_for_selector(".ok-text")
        page.screenshot(path=A + r"\fig16_4_label_saved.png", full_page=True)

        # analyse in dashboard: stored recording through the existing pipeline
        pick(page, 3)
        page.get_by_role("button", name="Analyse in dashboard").click()
        page.wait_for_selector(".pred-panel", timeout=60000)
        page.wait_for_function("document.querySelector('.pred-panel') && !document.body.innerText.includes('Running inference')", timeout=60000)
        page.wait_for_timeout(1500)
        page.screenshot(path=A + r"\fig16_5_analyse_result.png", full_page=True)

        # light theme + filters
        goto_sessions(page)
        page.get_by_role("button", name="Light Mode").click()
        page.get_by_label("Filter by status").select_option("INVALID")
        page.wait_for_timeout(600)
        page.screenshot(path=A + r"\fig16_6_sessions_light_filtered.png", full_page=True)
        c.close()

        # phone width
        c = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2)
        page = c.new_page()
        goto_sessions(page)
        pick(page, 1)
        page.screenshot(path=A + r"\fig16_7_sessions_phone.png", full_page=True)
        c.close()

        # backend offline (request aborted) -> error banner
        c = b.new_context(viewport={"width": W, "height": 520}, device_scale_factor=1.5)
        page = c.new_page()
        page.route("**/api/sessions*", lambda r: r.abort())
        page.goto(BASE)
        page.get_by_role("button", name="Sessions").click()
        page.wait_for_selector(".error-banner")
        page.screenshot(path=A + r"\fig16_8_backend_offline.png")
        c.close()
        b.close()
    print("screenshots written")


CAPTION_JS = """
(text) => {
  let el = document.getElementById('demo-cap');
  if (!el) {
    el = document.createElement('div'); el.id = 'demo-cap';
    el.style.cssText = 'position:fixed;left:0;right:0;bottom:0;z-index:99999;background:rgba(8,12,20,.92);color:#e2e8f0;font:600 20px "Segoe UI",system-ui,sans-serif;padding:14px 28px;border-top:3px solid #3b82f6;letter-spacing:.2px';
    document.body.appendChild(el);
  }
  el.textContent = text;
}
"""


def video():
    vd = RUN + r"\video_raw"
    os.makedirs(vd, exist_ok=True)
    for f in os.listdir(vd):
        os.remove(os.path.join(vd, f))
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        c = b.new_context(viewport={"width": 1280, "height": 720}, record_video_dir=vd, record_video_size={"width": 1280, "height": 720})
        page = c.new_page()

        def cap(t, ms=2600):
            page.evaluate(CAPTION_JS, t)
            page.wait_for_timeout(ms)

        page.goto(BASE)
        page.wait_for_selector(".idle-hint")
        cap("Dashboard (React) - Analyse view: the existing upload / record workflow", 2500)
        page.get_by_role("button", name="Sessions").click()
        page.wait_for_selector(".sl-item")
        cap("Sessions view: five measurements were imported from the device SD card (POST /api/sessions)", 3200)
        pick(page, 2)
        cap("Session #2: 3 of 3 windows passed the quality gate - per-window probabilities from the on-device model", 3800)
        page.mouse.wheel(0, 380)
        cap("Vitals, recording hash and audio come from meta.json + rec.wav stored by the backend", 3000)
        page.mouse.wheel(0, -380)
        pick(page, 4)
        cap("Session #4: sensor not touching the skin -> all windows failed the gate -> INVALID, nothing was classified", 4000)
        pick(page, 2)
        page.locator("select").nth(1).select_option("1")
        page.locator("select").nth(2).select_option("1")
        page.get_by_placeholder("DR-01").fill("DR-01")
        cap("A clinician attaches ground truth: PUT /api/sessions/2/label", 2200)
        page.get_by_role("button", name="Save label").click()
        page.wait_for_selector(".ok-text")
        cap("Label stored (table 'label') - this builds the on-device fine-tuning corpus", 2800)
        pick(page, 3)
        cap("Now send a stored recording through the dashboard pipeline: POST /api/visualize and /api/predict", 2400)
        page.get_by_role("button", name="Analyse in dashboard").click()
        page.wait_for_selector(".pred-panel", timeout=60000)
        page.wait_for_function("!document.body.innerText.includes('Running inference')", timeout=60000)
        page.wait_for_timeout(1000)
        cap("Waveform, spectrogram and MFCC from the backend; server model weights are not in the repository -> 'Model in Training'", 4200)
        page.mouse.wheel(0, 900)
        cap("The server model reports model_pending because highres_best.keras is absent (honest behaviour, not an error)", 3800)
        page.close()
        c.close()
        b.close()
    vids = [f for f in os.listdir(vd) if f.endswith(".webm")]
    final = RUN + r"\ui_walkthrough.webm"
    if os.path.exists(final):
        os.remove(final)
    os.replace(os.path.join(vd, vids[0]), final)
    print("video written", final)


if __name__ == "__main__":
    {"shots": shots, "video": video}[sys.argv[1]]()
