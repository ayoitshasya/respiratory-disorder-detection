"""Small video toolkit for the Task 20 / 27 / 31 videos: scenes made of PIL frames or recorded browser video + SAPI narration, muxed with ffmpeg (imageio-ffmpeg).
Every scene is rendered to H.264/AAC 1280x720 @15 fps, then concatenated, so scenes can freely be mixed."""
import os
import re
import subprocess
import sys
import wave

sys.path.insert(0, r"D:\pulmoscan_tools\libs_misc")
import imageio_ffmpeg
import win32com.client
from PIL import Image, ImageDraw, ImageFont

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = 1280, 720, 15
MONO, SANS, SANSB = r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"
NAVY, BG = (31, 58, 95), (13, 17, 23)
TMP = r"D:\pulmoscan_tools\tmp\vid"
os.makedirs(TMP, exist_ok=True)
_n = [0]


def font(p, s):
    return ImageFont.truetype(p, s)


def _tmp(ext):
    _n[0] += 1
    return os.path.join(TMP, f"seg{_n[0]:03d}{ext}")


def tts(text, rate=-1, voice=1):
    """SAPI text-to-speech -> (wav path, seconds)"""
    path = _tmp(".wav")
    v = win32com.client.Dispatch("SAPI.SpVoice")
    v.Voice = v.GetVoices().Item(voice)
    v.Rate = rate
    st = win32com.client.Dispatch("SAPI.SpFileStream")
    fmt = win32com.client.Dispatch("SAPI.SpAudioFormat")
    fmt.Type = 22
    st.Format = fmt
    st.Open(path, 3)
    v.AudioOutputStream = st
    v.Speak(text)
    st.Close()
    with wave.open(path) as w:
        return path, w.getnframes() / w.getframerate()


def duration(path):
    r = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True)
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _encode_frames(frames):
    path = _tmp(".mp4")
    p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-vcodec", "png", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20", path], stdin=subprocess.PIPE)
    for im in frames:
        im.save(p.stdin, "PNG")
    p.stdin.close()
    p.wait()
    return path


def _mux(video, wav, dur):
    out = _tmp(".mp4")
    vd = duration(video)
    pad = max(dur - vd, 0) + 0.05
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-i", video, "-i", wav, "-filter_complex", f"[0:v]fps={FPS},scale={W}:{H},tpad=stop_mode=clone:stop_duration={pad:.2f}[v];[1:a]aresample=44100,apad[a]",
           "-map", "[v]", "-map", "[a]", "-t", f"{dur:.2f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast", "-c:a", "aac", "-ac", "2", "-ar", "44100", out]
    subprocess.run(cmd, check=True)
    return out


# --------------------------------------------------------------------------------------------- frame makers
def _wrap(text, fnt, maxw):
    words, out, cur = text.split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if fnt.getlength(t) > maxw and cur:
            out.append(cur)
            cur = w_
        else:
            cur = t
    out.append(cur)
    return out


def card_img(lines, sub=None, bg=NAVY, small=None, size0=54, size1=34, subcol=(255, 214, 120), y0=None):
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    n_est = sum(len(_wrap(t, font(SANSB, size0 if i == 0 else size1), W - 160)) for i, t in enumerate(lines))
    y = y0 if y0 is not None else max(50, (H - 120 - n_est * int(size1 * 1.45) - (len(sub or []) * 40)) // 2)
    for i, t in enumerate(lines):
        f = font(SANSB if i == 0 else SANS, size0 if i == 0 else size1)
        for seg in _wrap(t, f, W - 160):
            d.text((80, y), seg, font=f, fill=(255, 255, 255) if i == 0 else (225, 232, 245))
            y += int(size0 * 1.3) if i == 0 else int(size1 * 1.4)
        if i == 0:
            y += 10
    if sub:
        y += 16
        fs = font(SANS, 24)
        for t in sub:
            for seg in _wrap(t, fs, W - 160):
                d.text((80, y), seg, font=fs, fill=subcol)
                y += 34
    if small:
        d.text((80, H - 55), small, font=font(SANS, 19), fill=(170, 185, 210))
    return im


def fit(path, box=(W, H), bg=(255, 255, 255)):
    im = Image.open(path).convert("RGB")
    sc = min(box[0] / im.width, box[1] / im.height)
    im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    out = Image.new("RGB", box, bg)
    out.paste(im, ((box[0] - im.width) // 2, (box[1] - im.height) // 2))
    return out


def captioned(paths, caption, title=None):
    """one or two images fitted on a white canvas with a caption bar at the bottom."""
    im = Image.new("RGB", (W, H), (255, 255, 255))
    top = 70 if title else 0
    area = (W // len(paths) - 20, H - 120 - top)
    for i, p in enumerate(paths):
        f = fit(p, area)
        im.paste(f, (i * (W // len(paths)) + 10, top + 5))
    d = ImageDraw.Draw(im)
    if title:
        d.text((40, 14), title, font=font(SANSB, 34), fill=NAVY)
    d.rectangle([0, H - 105, W, H], fill=(20, 28, 44))
    # wrap caption
    words, lines, cur = caption.split(), [], ""
    for w_ in words:
        if font(SANS, 24).getlength(cur + " " + w_) > W - 80:
            lines.append(cur)
            cur = w_
        else:
            cur = (cur + " " + w_).strip()
    lines.append(cur)
    for k, ln in enumerate(lines[:3]):
        d.text((40, H - 95 + k * 30), ln, font=font(SANS, 24), fill=(235, 240, 250))
    return im


def terminal_img(cmd, lines, shown, colour=None, title="PowerShell - PulmoScan"):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 38], fill=(34, 42, 58))
    d.text((16, 6), title, font=font(SANS, 20), fill=(200, 210, 230))
    f = font(MONO, 17)
    y = 52
    d.text((16, y), "PS D:\\pulmoscan> " + cmd, font=f, fill=(120, 220, 140))
    y += 30
    vis = lines[:shown][-(H - 100) // 23:]
    for ln in vis:
        col = (230, 230, 230)
        if colour:
            col = colour(ln) or col
        elif "PASS" in ln or "HTTP 400" in ln or "HTTP 409" in ln:
            col = (130, 230, 150)
        d.text((16, y), ln[:128] + ("..." if len(ln) > 128 else ""), font=f, fill=col)
        y += 23
    return im


# --------------------------------------------------------------------------------------------- scenes
class Scene:
    def __init__(self, narration, kind, **kw):
        self.narration, self.kind, self.kw = narration, kind, kw


def card(narration, lines, sub=None, small=None, bg=NAVY, **k):
    return Scene(narration, "card", lines=lines, sub=sub, small=small, bg=bg, **k)


def images(narration, paths, caption, title=None):
    return Scene(narration, "images", paths=paths, caption=caption, title=title)


def term(narration, cmd, lines, colour=None, tail=2.0):
    return Scene(narration, "term", cmd=cmd, lines=lines, colour=colour, tail=tail)


def webm(narration, path, start=0.0, length=None):
    return Scene(narration, "webm", path=path, start=start, length=length)


def build(scenes, out, rate=-1, voice=1, min_len=2.5):
    segs = []
    durs = []
    for i, sc in enumerate(scenes, 1):
        wav, nd = tts(sc.narration, rate, voice) if sc.narration else (None, 0)
        dur = max(nd + 0.6, min_len)
        if sc.kind == "card":
            im = card_img(sc.kw["lines"], sc.kw["sub"], sc.kw["bg"], sc.kw["small"], sc.kw.get("size0", 54), sc.kw.get("size1", 34))
            v = _encode_frames([im] * int(dur * FPS))
        elif sc.kind == "images":
            v = _encode_frames([captioned(sc.kw["paths"], sc.kw["caption"], sc.kw["title"])] * int(dur * FPS))
        elif sc.kind == "term":
            lines = sc.kw["lines"]
            tail = sc.kw["tail"]
            n = len(lines)
            steps = max(int((dur - tail) * FPS), 1)
            frames = [terminal_img(sc.kw["cmd"], lines, max(1, int(n * (k + 1) / steps)), sc.kw["colour"]) for k in range(steps)]
            frames += [frames[-1]] * int(tail * FPS)
            v = _encode_frames(frames)
        elif sc.kind == "webm":
            v = _tmp(".mp4")
            cmd = [FFMPEG, "-y", "-loglevel", "error", "-ss", str(sc.kw["start"]), "-i", sc.kw["path"]]
            if sc.kw["length"]:
                cmd += ["-t", str(sc.kw["length"])]
            cmd += ["-vf", f"scale={W}:{H},fps={FPS}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", v]
            subprocess.run(cmd, check=True)
            dur = max(dur, duration(v))
        if wav is None:
            wav = _tmp(".wav")
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=22050:cl=mono", "-t", f"{dur:.2f}", wav], check=True)
        segs.append(_mux(v, wav, dur))
        durs.append(round(dur, 1))
        print(f"  scene {i}/{len(scenes)} {sc.kind:6s} {dur:5.1f} s", flush=True)
    lst = os.path.join(TMP, "list.txt")
    open(lst, "w").write("".join(f"file '{s.replace(chr(92), '/')}'\n" for s in segs))
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], check=True)
    import json
    json.dump(durs, open(out + ".scenes.json", "w"))
    print("video", out, round(os.path.getsize(out) / 1e6, 1), "MB", round(duration(out), 1), "s")
