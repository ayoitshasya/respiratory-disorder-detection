"""
device_sim.py - PulmoScan device simulator (hardware-in-the-loop-less bench).

Runs the REAL firmware logic: the C component `pulmo_core` (feature extraction, quality gate, session state machine,
decision, meta.json writer) is loaded as a DLL and driven through the same pulmo_hal_t function table that the
ESP32-S3 uses.  Only the hardware behind the table is simulated:

    microphone   -> synthetic lung-sound generator or a .wav file        (hal_audio.c on the device)
    inference    -> TFLite interpreter on the host, int8 model          (hal_infer.cc, TFLite-Micro on the device)
    vitals       -> synthetic PPG/IMU run through the C analysis code    (hal_sensors.c)
    SD card      -> a folder on disk with the exact on-card layout       (hal_storage.c)
    LED / buzzer -> console lines                                       (hal_ui.c)

    python device_sim.py --scenario crackle --subject SUBJ-017 --sd-dir sd_card
    python device_sim.py --wav my_recording.wav          # use real audio (>= 6.2 s, 16 kHz mono)
    python device_sim.py --scenario silence              # sensor not on the skin -> INVALID

Synthetic audio is NOT a patient recording and the bundled model has random weights: the printed class is meaningless
(see make_demo_model.py).  What is verified here is the data path and the control logic.
"""
import argparse
import ctypes as C
import datetime as dt
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FW = os.path.join(HERE, "..", "firmware")
DLL = os.path.join(FW, "host", "build", "pulmo_core.dll" if os.name == "nt" else "libpulmo_core.so")
MODEL = os.path.join(HERE, "models", "L1_192f_int8_untrained.tflite")

FS = 16000
WIN, STRIDE, MAXS = 49152, 24576, 49152 + 5 * 24576
STATE = ["BOOT", "IDLE", "CAPTURE", "ANALYSE", "RESULT", "SYNC", "SLEEP", "FAULT"]
HINT = {0: "", 1: " - hint: press firmly, keep still (RGB blue blink)", 2: " - low battery (RGB amber)", 3: " - SD error (RGB yellow flash, result not logged)"}
LED = {"BOOT": "blue", "IDLE": "green", "CAPTURE": "cyan (recording)", "ANALYSE": "magenta (computing)", "RESULT": "", "SLEEP": "off", "FAULT": "red"}


# ----------------------------------------------------------------------------------------------- ctypes mirror of pulmo_core.h
class Vitals(C.Structure):
    _fields_ = [("spo2", C.c_float), ("hr", C.c_float), ("resp_rate", C.c_float), ("motion_ok", C.c_int), ("battery_pct", C.c_float)]


class Result(C.Structure):
    _fields_ = [("cls", C.c_int), ("conf", C.c_float), ("p", C.c_float * 4), ("pd", C.c_float * 7), ("top_diag", C.c_int), ("diag_conf", C.c_float)]


class Window(C.Structure):
    _fields_ = [("rms_dbfs", C.c_float), ("clip_pct", C.c_float), ("t0_ms", C.c_uint32), ("q_ok", C.c_int), ("infer_done", C.c_int),
                ("p", C.c_float * 4), ("pd", C.c_float * 7), ("t_infer_us", C.c_uint32)]


class Session(C.Structure):
    _fields_ = [("session", C.c_char * 12), ("device_id", C.c_char * 16), ("hw_rev", C.c_char * 8), ("fw", C.c_char * 12),
                ("model", C.c_char * 16), ("subject_code", C.c_char * 24), ("ts", C.c_char * 24), ("vitals", Vitals),
                ("n_windows", C.c_int), ("n_valid", C.c_int), ("n_failed", C.c_int), ("win", Window * 6), ("result", Result),
                ("status", C.c_int), ("n_samples", C.c_size_t), ("sd_ok", C.c_int)]


class Cfg(C.Structure):
    _fields_ = [("min_rms_dbfs", C.c_float), ("max_rms_dbfs", C.c_float), ("max_clip_pct", C.c_float), ("in_scale", C.c_float),
                ("in_zp", C.c_int), ("infer_timeout_ms", C.c_uint32), ("audio_timeout_ms", C.c_uint32)]


class DspWs(C.Structure):
    _fields_ = [("sig", C.POINTER(C.c_float)), ("mel", C.POINTER(C.c_float)), ("scratch", C.POINTER(C.c_float))]


V = C.c_void_p
F_START = C.CFUNCTYPE(C.c_int, V)
F_STOP = C.CFUNCTYPE(None, V)
F_WAIT = C.CFUNCTYPE(C.c_size_t, V, C.c_size_t, C.c_uint32)
F_BUF = C.CFUNCTYPE(C.c_void_p, V)     # ctypes callbacks may only return simple types: the buffer address as an int
F_INFER = C.CFUNCTYPE(C.c_int, V, C.POINTER(C.c_int8), C.POINTER(C.c_float), C.POINTER(C.c_float), C.POINTER(C.c_uint32))
F_VIT = C.CFUNCTYPE(C.c_int, V, C.POINTER(Vitals))
F_UIS = C.CFUNCTYPE(None, V, C.c_int, C.c_int)
F_UIR = C.CFUNCTYPE(None, V, C.POINTER(Session))
F_STORE = C.CFUNCTYPE(C.c_int, V, C.POINTER(Session), C.POINTER(C.c_int16), C.c_size_t)
F_MS = C.CFUNCTYPE(C.c_uint32, V)


class Hal(C.Structure):
    _fields_ = [("ctx", V), ("audio_start", F_START), ("audio_stop", F_STOP), ("audio_wait", F_WAIT), ("audio_buf", F_BUF),
                ("infer", F_INFER), ("vitals", F_VIT), ("ui_state", F_UIS), ("ui_result", F_UIR), ("store", F_STORE), ("millis", F_MS)]


def load_core():
    if not os.path.exists(DLL):
        sys.exit(f"{DLL} not found - build it first:  python {os.path.join(FW, 'host', 'build_host.py')}")
    lib = C.CDLL(DLL)
    lib.pulmo_cfg_default.argtypes = [C.POINTER(Cfg)]
    lib.pulmo_run_session.argtypes = [C.POINTER(Hal), C.POINTER(Cfg), C.POINTER(DspWs), C.POINTER(C.c_int8), C.POINTER(Session)]
    lib.pulmo_run_session.restype = C.c_int
    lib.pulmo_session_json.argtypes = [C.POINTER(Session), C.c_char_p, C.c_size_t]
    lib.pulmo_session_json.restype = C.c_int
    lib.pulmo_wav_header.argtypes = [C.POINTER(C.c_uint8), C.c_uint32, C.c_uint32]
    lib.pulmo_class_name.argtypes = [C.c_int]
    lib.pulmo_class_name.restype = C.c_char_p
    lib.pulmo_diag_name.argtypes = [C.c_int]
    lib.pulmo_diag_name.restype = C.c_char_p
    lib.pulmo_ppg_analyse.argtypes = [C.POINTER(C.c_uint32), C.POINTER(C.c_uint32), C.c_size_t, C.c_float, C.POINTER(C.c_float), C.POINTER(C.c_float)]
    lib.pulmo_ppg_analyse.restype = C.c_int
    lib.pulmo_motion_ok.argtypes = [C.POINTER(C.c_float)] * 3 + [C.c_size_t, C.c_float]
    lib.pulmo_motion_ok.restype = C.c_int
    lib.pulmo_dsp_init()
    return lib


# ----------------------------------------------------------------------------------------------- simulated sensors
def synth_audio(scenario, n, seed=1):
    """Synthetic chest-sound stand-ins, 16 kHz. Levels are chosen to sit inside the device's quality gate."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    if scenario == "silence":
        return np.zeros(n)
    breath = 0.5 * (1 - np.cos(2 * np.pi * 0.28 * t))                      # ~17 breaths/min envelope
    noise = rng.standard_normal(n)
    from scipy.signal import butter, lfilter
    b, a = butter(2, [120, 800], btype="band", fs=FS)
    x = lfilter(b, a, noise) * (0.004 + 0.03 * breath)
    if scenario == "crackle":
        for c in rng.choice(np.arange(3000, n - 3000), size=int(n / FS * 5), replace=False):    # ~5 crackles/s
            x[c:c + 80] += 0.15 * rng.standard_normal(80) * np.hanning(80)
    elif scenario == "wheeze":
        x += breath * 0.05 * np.sin(2 * np.pi * (480 + 40 * np.sin(2 * np.pi * 0.28 * t)) * t)
    elif scenario == "noisy":
        x = np.clip(x * 400, -1.2, 1.2)                                     # saturating amplifier / rubbing: clipped
    return x


def load_wav(path, n):
    import soundfile as sf
    d, fs = sf.read(path, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    if fs != FS:
        import librosa
        d = librosa.resample(d, orig_sr=fs, target_sr=FS)
    if len(d) < n:
        raise SystemExit(f"{path} is only {len(d) / FS:.1f} s; need {n / FS:.2f} s for three overlapping windows")
    return d[:n]


def synth_ppg(n=600, fs=100.0, hr_bpm=72.0, spo2=97.5, finger=True):
    ph = 2 * np.pi * (hr_bpm / 60.0) * np.arange(n) / fs
    s = np.sin(ph) + 0.25 * np.sin(2 * ph)
    if not finger:
        return np.full(n, 500, np.uint32), np.full(n, 500, np.uint32)
    R = (110.0 - spo2) / 25.0                                              # inverse of SpO2 = 110 - 25 R
    ir = 100000 + 2000 * s
    red = 80000 + R * 2000 * (80000 / 100000) * s
    return red.astype(np.uint32), ir.astype(np.uint32)


# ----------------------------------------------------------------------------------------------- the simulated device
class Device:
    def __init__(self, scenario, wav, sd_dir, subject, battery, model_path=MODEL, quiet=False, finger=True, still=True, seed=1):
        import tensorflow as tf  # imported late: TF start-up is slow
        self.lib = load_core()
        self.quiet = quiet
        self.sd_dir = sd_dir
        os.makedirs(sd_dir, exist_ok=True)
        self.subject, self.battery = subject, battery
        self.finger, self.still = finger, still
        pcm = load_wav(wav, MAXS) if wav else synth_audio(scenario, MAXS, seed)
        self.pcm = np.ascontiguousarray(np.clip(np.round(pcm * 32768), -32768, 32767).astype(np.int16))
        self.avail = 0
        self.interp = tf.lite.Interpreter(model_path=model_path, num_threads=1)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        outs = self.interp.get_output_details()
        self.o_sound = next(o for o in outs if o["shape"][-1] == 4)         # heads told apart by length, as hal_infer.cc does
        self.o_diag = next(o for o in outs if o["shape"][-1] == 7)
        self.cfg = Cfg()
        self.lib.pulmo_cfg_default(C.byref(self.cfg))
        self.cfg.in_scale, self.cfg.in_zp = self.inp["quantization"][0], int(self.inp["quantization"][1])
        self.keep = []                                                      # keep ctypes callbacks alive
        self.log_lines = []
        self.hal = self._make_hal()

    # ----- console / UI ------------------------------------------------------------------------------
    def say(self, msg):
        self.log_lines.append(msg)
        if not self.quiet:
            print(msg, flush=True)

    # ----- HAL callbacks -----------------------------------------------------------------------------
    def _make_hal(self):
        def audio_start(ctx):
            self.avail = 0
            self.say("[audio]  I2S capture started (16 kHz, 100 ms warm-up discarded)")
            return 0

        def audio_stop(ctx):
            self.say(f"[audio]  I2S capture stopped after {self.avail / FS:.3f} s")

        def audio_wait(ctx, need, timeout):
            self.avail = min(max(self.avail, need), len(self.pcm))           # the stream is pre-recorded: it is "already there"
            return self.avail if need <= len(self.pcm) else len(self.pcm)

        def audio_buf(ctx):
            return self.pcm.ctypes.data

        def infer(ctx, mel, ps, pd, t_us):
            x = np.ctypeslib.as_array(mel, shape=(128 * 192,)).reshape(1, 128, 192, 1).astype(np.int8)
            t0 = time.perf_counter()
            self.interp.set_tensor(self.inp["index"], x)
            self.interp.invoke()
            dt_us = int((time.perf_counter() - t0) * 1e6)
            for det, dst, n in ((self.o_sound, ps, 4), (self.o_diag, pd, 7)):
                q = self.interp.get_tensor(det["index"])[0].astype(np.float32)
                sc, zp = det["quantization"]
                v = (q - zp) * sc
                for i in range(n):
                    dst[i] = float(v[i])
            t_us[0] = dt_us
            self.say(f"[infer]  TFLite int8 model: {dt_us / 1000:.1f} ms on the host (ESP32-S3 time is unknown until measured, Task 10 HM-12)")
            return 0

        def vitals(ctx, v):
            red, ir = synth_ppg(finger=self.finger)
            spo2, hr = C.c_float(-1), C.c_float(-1)
            rc = self.lib.pulmo_ppg_analyse(red.ctypes.data_as(C.POINTER(C.c_uint32)), ir.ctypes.data_as(C.POINTER(C.c_uint32)), len(red), 100.0, C.byref(spo2), C.byref(hr))
            rng = np.random.default_rng(3)
            g = 0.02 if self.still else 0.5
            ax, ay = (0.001 * rng.standard_normal(100)).astype(np.float32), (0.001 * rng.standard_normal(100)).astype(np.float32)
            az = (1.0 + g * rng.standard_normal(100)).astype(np.float32)
            fp = C.POINTER(C.c_float)
            v[0].spo2, v[0].hr, v[0].resp_rate = spo2.value, hr.value, -1.0
            v[0].motion_ok = self.lib.pulmo_motion_ok(ax.ctypes.data_as(fp), ay.ctypes.data_as(fp), az.ctypes.data_as(fp), 100, 0.05)
            v[0].battery_pct = float(self.battery)
            self.say(f"[sensor] MAX30102 -> SpO2 {v[0].spo2:.0f} %  HR {v[0].hr:.0f} bpm (rc {rc});  LSM6DSO motion_ok={bool(v[0].motion_ok)};  battery {self.battery:.0f} %")
            return 0

        def ui_state(ctx, st, hint):
            led = LED.get(STATE[st], "")
            if st in (2, 3) and hint == 0:
                self.say(f"[state]  {STATE[st]:8s} RGB {led}")
            elif hint:
                self.say(f"[state]  {STATE[st]:8s}{HINT.get(hint, '')}")
            elif st != 4:
                self.say(f"[state]  {STATE[st]:8s} RGB {led}")

        def ui_result(ctx, s):
            sp = s[0]
            cls = self.lib.pulmo_class_name(sp.result.cls).decode()
            col = {"Normal": "green", "Crackle": "amber", "Wheeze": "amber", "Both": "red"}.get(cls, "white + 2 short beeps")
            buzz = " + buzzer 3 x 0.2 s" if sp.result.cls > 0 else ""
            self.say(f"[result] {sp.session.decode()}  {cls} (conf {sp.result.conf:.2f})  RGB {col}{buzz}")

        def store(ctx, s, pcm, n):
            sp = s[0]
            folder = os.path.join(self.sd_dir, sp.session.decode())
            os.makedirs(folder, exist_ok=True)
            hdr = (C.c_uint8 * 44)()
            self.lib.pulmo_wav_header(hdr, n, FS)
            with open(os.path.join(folder, "rec.wav"), "wb") as f:
                f.write(bytes(hdr))
                f.write(self.pcm[:n].tobytes())
            buf = C.create_string_buffer(8192)
            ln = self.lib.pulmo_session_json(s, buf, 8192)
            if ln < 0:
                return -1
            with open(os.path.join(folder, "meta.json"), "wb") as f:
                f.write(buf.raw[:ln])
            with open(os.path.join(self.sd_dir, "sync.idx"), "a") as f:
                f.write(sp.session.decode() + "\n")
            self.say(f"[sd]     wrote {folder}{os.sep}rec.wav ({44 + 2 * n} bytes) and meta.json ({ln} bytes); sync.idx updated")
            return 0

        cbs = (F_START(audio_start), F_STOP(audio_stop), F_WAIT(audio_wait), F_BUF(audio_buf), F_INFER(infer), F_VIT(vitals),
               F_UIS(ui_state), F_UIR(ui_result), F_STORE(store), F_MS(lambda ctx: int(time.time() * 1000) & 0xFFFFFFFF))
        self.keep.extend(cbs)
        return Hal(None, *cbs)

    # ----- one measurement ---------------------------------------------------------------------------
    def next_session_id(self):
        n = 0
        idx = os.path.join(self.sd_dir, ".counter")
        if os.path.exists(idx):
            n = int(open(idx).read() or 0)
        n += 1
        open(idx, "w").write(str(n))
        return n

    def measure(self):
        s = Session()
        sid = self.next_session_id()
        s.session = f"S{sid:04d}".encode()
        s.device_id, s.hw_rev, s.fw, s.model = b"PS-0001", b"A.1", b"0.1.0", b"L1-0.1"
        s.subject_code = self.subject.encode()
        s.ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ").encode()
        ws_arrays = [np.zeros(n, np.float32) for n in (49152 + 54, 128 * 193, 4096)]
        ws = DspWs(*[a.ctypes.data_as(C.POINTER(C.c_float)) for a in ws_arrays])
        mel_q = np.zeros(128 * 192, np.int8)
        self.say(f"[button] CAP pressed (30 ms debounce) - session {s.session.decode()}, subject {self.subject}")
        t0 = time.perf_counter()
        rc = self.lib.pulmo_run_session(C.byref(self.hal), C.byref(self.cfg), C.byref(ws), mel_q.ctypes.data_as(C.POINTER(C.c_int8)), C.byref(s))
        dt_s = time.perf_counter() - t0
        self.say(f"[core]   pulmo_run_session returned {rc} in {dt_s:.2f} s: status {['VALID', 'INVALID', 'FAULT'][s.status]}, "
                 f"windows valid/failed/total {s.n_valid}/{s.n_failed}/{s.n_windows}")
        return rc, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="crackle", choices=["normal", "crackle", "wheeze", "silence", "noisy"])
    ap.add_argument("--wav", help="use this recording instead of synthetic audio")
    ap.add_argument("--sd-dir", default=os.path.join(HERE, "sd_card"), help="folder that plays the role of the microSD card")
    ap.add_argument("--subject", default="SUBJ-017")
    ap.add_argument("--battery", type=float, default=81.0)
    ap.add_argument("--no-finger", action="store_true", help="PPG sensor not touched: SpO2/HR unavailable")
    ap.add_argument("--moving", action="store_true", help="IMU reports motion: windows are rejected")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--upload", help="after the measurement run import_sd.py against this backend URL")
    a = ap.parse_args()

    dev = Device(a.scenario, a.wav, a.sd_dir, a.subject, a.battery, a.model, finger=not a.no_finger, still=not a.moving, seed=a.seed)
    rc, s = dev.measure()
    if a.upload:
        import import_sd
        import_sd.sync(a.sd_dir, a.upload)
    sys.exit(0 if rc == 0 else 2)


if __name__ == "__main__":
    main()
