"""Task 18 - assemble the demonstration video (MP4, 1280x720, no audio).

Scenes: title (with the simulation disclaimer) -> interface diagram -> device run (terminal, taken from the real transcript)
-> SD import + validation (terminal) -> dashboard (Playwright recording) -> summary.
Terminal text is read from logs/t18_integration_transcript.txt, so the video shows what the run printed, not a re-typed version.
"""
import os
import subprocess
import sys

sys.path.insert(0, r"D:\pulmoscan_tools\libs_misc")
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
RUN = EX + r"\system\demo_run"
OUT = EX + r"\Task18_Integration_Demo.mp4"
TMP = r"D:\pulmoscan_tools\tmp\t18_video"
os.makedirs(TMP, exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = 1280, 720, 15
MONO = r"C:\Windows\Fonts\consola.ttf"
SANS = r"C:\Windows\Fonts\segoeui.ttf"
SANSB = r"C:\Windows\Fonts\segoeuib.ttf"
NAVY, BG = (31, 58, 95), (13, 17, 23)


def font(p, s):
    return ImageFont.truetype(p, s)


def encode(frames, name):
    """frames: iterable of PIL images -> mp4 segment."""
    path = os.path.join(TMP, name)
    p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-vcodec", "png", "-i", "-",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20", path], stdin=subprocess.PIPE)
    for im in frames:
        im.save(p.stdin, "PNG")
    p.stdin.close()
    p.wait()
    return path


def hold(im, seconds):
    for _ in range(int(seconds * FPS)):
        yield im


def card(lines, sub=None, bg=NAVY, small=None):
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    y = 150
    for i, t in enumerate(lines):
        f = font(SANSB, 54 if i == 0 else 34)
        d.text((80, y), t, font=f, fill=(255, 255, 255) if i == 0 else (225, 232, 245))
        y += 80 if i == 0 else 52
    if sub:
        y += 20
        for t in sub:
            d.text((80, y), t, font=font(SANS, 26), fill=(255, 214, 120))
            y += 38
    if small:
        d.text((80, H - 60), small, font=font(SANS, 20), fill=(170, 185, 210))
    return im


def terminal(cmd, lines, shown):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 38], fill=(34, 42, 58))
    d.text((16, 6), "PowerShell - PulmoScan integration run", font=font(SANS, 20), fill=(200, 210, 230))
    f = font(MONO, 17)
    y = 52
    d.text((16, y), "PS D:\\respiratory-disorder-detection-main\\excp_assignments\\system> " + cmd, font=f, fill=(120, 220, 140))
    y += 30
    for ln in lines[:shown][-(H - 100) // 23:]:
        col = (230, 230, 230)
        s = ln.strip()
        if "PASS" in s or "imported" in s or "HTTP 409" in s or "HTTP 400" in s or "HTTP 404" in s:
            col = (130, 230, 150)
        if "FAIL" in s or "REJECTED" in s:
            col = (255, 150, 150)
        if s.startswith("[") or s.startswith("---"):
            col = (255, 214, 120)
        d.text((16, y), (ln[:128] + ("..." if len(ln) > 128 else "")), font=f, fill=col)
        y += 23
    return im


def section(txt, a, b):
    i = next(k for k, l in enumerate(txt) if l.startswith(a))
    j = next(k for k, l in enumerate(txt) if k > i and l.startswith(b)) if b else len(txt)
    return txt[i:j]


def type_scene(cmd, lines, per_sec=7, tail=2.5):
    frames = []
    n = len(lines)
    steps = max(int(n / per_sec * FPS), 1)
    for k in range(steps):
        im = terminal(cmd, lines, int(n * (k + 1) / steps))
        frames.append(im)
    frames += [frames[-1]] * int(tail * FPS)
    return frames


def main():
    txt = open(EX + r"\logs\t18_integration_transcript.txt", encoding="utf-8").read().splitlines()
    segs = []
    segs.append(encode(hold(card(["PulmoScan", "End-to-end integration demo (Task 18)", ],
                                 ["IMPORTANT: the Rev A.1 hardware is not built yet. Microphone, sensors, LED and SD card are SIMULATED;",
                                  "the firmware logic (C), the backend, the database and the dashboard are the real code.",
                                  "Audio is synthetic and the model weights are random - the class shown is not a diagnosis."],
                                 small="Somin Shah (LY EXCP) - K. J. Somaiya College of Engineering - group PulmoScan"), 7), "01_title.mp4"))
    segs.append(encode(hold(_fit(os.path.join(EX, "assets", "fig18_1_interface.png")), 8), "02_diagram.mp4"))
    m2 = section(txt, "--- measurement 2", "--- measurement 3")
    m4 = section(txt, "--- measurement 4", "--- measurement 5")
    segs.append(encode(type_scene("python device_sim.py --scenario crackle --subject SUBJ-017", [l[4:] if l.startswith("    ") else l for l in m2 if l.strip()], 3.5, tail=3), "03_device_ok.mp4"))
    segs.append(encode(type_scene("python device_sim.py --scenario silence --subject SUBJ-021   # sensor not on the skin", [l[4:] if l.startswith("    ") else l for l in m4 if l.strip()], 3.5, tail=3), "04_device_invalid.mp4"))
    imp = section(txt, "[2] import", "[4] backend") if any(l.startswith("[4] backend") for l in txt) else section(txt, "[2] import", None)
    segs.append(encode(type_scene("python import_sd.py --sd-dir sd_card   # then the negative tests", [l[4:] if l.startswith("    ") else l for l in imp if l.strip()], 3.0, tail=5), "05_import.mp4"))
    # browser recording -> mp4
    web = RUN + r"\ui_walkthrough.webm"
    p5 = os.path.join(TMP, "06_ui.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", web, "-vf", f"scale={W}:{H},fps={FPS}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", p5], check=True)
    segs.append(p5)
    segs.append(encode(hold(card(["Result", "One complete operation, input to output"],
                                 ["Checks passed: 46 C tests, DSP parity vs scipy/librosa (int8 within 1 LSB), 16 backend tests, 13 deployment checks,",
                                  "5 sessions imported, 7 invalid requests rejected, database unchanged by every rejection.",
                                  "Still to do on the real board: flash firmware, measure ESP32-S3 timing (HM-12), record the hardware segment."],
                                 small="Contribution statement and file list: see the Task 18 document"), 8), "07_end.mp4"))
    lst = os.path.join(TMP, "list.txt")
    open(lst, "w").write("".join(f"file '{s.replace(chr(92), '/')}'\n" for s in segs))
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", OUT], check=True)
    print("video written", OUT, round(os.path.getsize(OUT) / 1e6, 1), "MB")


def _fit(path):
    im = Image.open(path).convert("RGB")
    scale = min(W / im.width, H / im.height)
    im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    bg = Image.new("RGB", (W, H), (255, 255, 255))
    bg.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
    return bg


if __name__ == "__main__":
    main()
