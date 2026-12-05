"""
device_api.py
-------------
Flask blueprint that bridges the dashboard to the PulmoScan proof-of-concept ESP32 over its USB cable
(firmware: LY_Project_hardware/poc_firmware/pulmoscan_usb). The ESP32 only senses (MAX30102 PPG + ICS-43434
microphone); all machine learning stays on this laptop.

    GET /api/device/ports                list of serial ports
    GET /api/device/config               {"port": "COM5", "baud": 921600, "connected": true, "streaming": true, "ports": [...]}
    PUT /api/device/config               {"port": "COM5"}    open another port ("" = disconnect)
    GET /api/device/live?p=<n>&a=<n>     new PPG samples / mic levels since the counters p and a, plus HR, SpO2, flags
    GET /api/device/clip?sec=6           records a clip on the ESP32 microphone and returns it as a 16 kHz mono WAV; the
                                         dashboard then sends that file to /api/visualize and /api/predict like an upload

The wire format is documented at the top of pulmoscan_usb.ino. Only one program can hold a COM port: close the
Arduino Serial Monitor / Plotter before using the dashboard.

Settings (environment variables):  PULMOSCAN_DEVICE_PORT (e.g. COM5; default: auto-detect a USB-serial adapter),
                                   PULMOSCAN_BAUD (default 921600, must match the sketch).

Registered by app.py:  app.register_blueprint(device_bp)
"""
import os
import re
import struct
import threading
import time

import serial
import serial.tools.list_ports
from flask import Blueprint, Response, jsonify, request

device_bp = Blueprint("device", __name__)

BAUD = int(os.environ.get("PULMOSCAN_BAUD", "921600"))
FS = 16000
MAX_CLIP_S = 11.0
CAPTURE_TRIES = 3          # a clip that lost frames in transit is re-recorded, up to this many times in total
CAPTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")
PPG_RING, AUD_RING = 600, 500
SYNC = b"\xa5\x5a"
MAX_PAYLOAD = 640
T_PPG, T_LEVEL, T_STATUS, T_CLIP_START, T_AUDIO, T_CLIP_END = 1, 2, 3, 4, 5, 6
STREAM_TIMEOUT_S = 2.5            # no frame for this long = not streaming
USB_SERIAL_VIDS = {0x10C4, 0x1A86, 0x0403, 0x303A}   # CP210x, CH340, FTDI, Espressif
PORT_RE = re.compile(r"^(COM\d{1,3}|/dev/(tty|cu)[\w.\-]+)$")
SOCKET_RE = re.compile(r"^socket://127\.0\.0\.1:\d{2,5}$")   # loopback only; used by the automated tests


def crc8(data):
    """CRC-8, polynomial 0x07, init 0 - identical to crc8() in the sketch."""
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 0xFF if c & 0x80 else (c << 1) & 0xFF
    return c


class FrameParser:
    """Incremental parser for  A5 5A | type | len u16 | payload | crc8 . Garbage between frames (boot messages, a
    corrupted frame) is skipped by re-synchronising on the next A5 5A."""

    def __init__(self):
        self.buf = bytearray()

    def feed(self, data):
        b = self.buf
        b += data
        out, i = [], 0
        while True:
            j = b.find(SYNC, i)
            if j < 0:
                i = len(b) - 1 if b.endswith(SYNC[:1]) else len(b)
                break
            if len(b) - j < 5:
                i = j
                break
            n = b[j + 3] | (b[j + 4] << 8)
            if n > MAX_PAYLOAD:
                i = j + 1
                continue
            end = j + 5 + n + 1
            if len(b) < end:
                i = j
                break
            if crc8(b[j + 2:j + 5 + n]) == b[end - 1]:
                out.append((b[j + 2], bytes(b[j + 5:j + 5 + n])))
                i = end
            else:
                i = j + 1
        del b[:i]
        return out


def wav_bytes(pcm):
    n = len(pcm)
    return (b"RIFF" + struct.pack("<I", 36 + n) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, FS, FS * 2, 2, 16)
            + b"data" + struct.pack("<I", n) + bytes(pcm))


class Clip:
    def __init__(self, n):
        self.n = n
        self.pcm = bytearray(n * 2)
        self.got = 0
        self.dev_id = None
        self.status = None
        self.dropped = 0
        self.done = threading.Event()


class Device:
    def __init__(self):
        self.lock = threading.Lock()          # guards the data below
        self.io_lock = threading.Lock()       # serialises writes to the port
        self.clip_lock = threading.Lock()     # one recording at a time
        self.clip = None
        self.port = os.environ.get("PULMOSCAN_DEVICE_PORT", "")
        self.ser = None
        self.started = False
        self.gen = 0                          # bumped whenever the port changes so old threads exit
        self.err = ""
        self.clear()

    def clear(self):
        self.ir = [0] * PPG_RING
        self.red = [0] * PPG_RING
        self.ppg_total = 0
        self.rms = [0.0] * AUD_RING
        self.pk = [0.0] * AUD_RING
        self.aud_total = 0
        self.status = {"hr": -1.0, "spo2": -1.0, "lvl": -120.0, "finger": False, "ppg": False, "mic": False,
                       "capturing": False, "uptime_ms": 0, "reset": 0}
        self.last_rx = 0.0

    # ----------------------------------------------------------------- connection
    def ensure_started(self):
        if self.started:
            return
        self.started = True
        if not self.port:
            self.port = self.auto_port()
        self._spawn()

    @staticmethod
    def auto_port():
        found = [p.device for p in serial.tools.list_ports.comports() if p.vid in USB_SERIAL_VIDS]
        return found[0] if len(found) == 1 else ""

    def set_port(self, port):
        self.started = True
        self.port = port
        with self.lock:
            self.clear()
            self.err = ""
        self._spawn()

    def _spawn(self):
        self.gen += 1
        if self.port:
            threading.Thread(target=self._run, args=(self.gen, self.port), daemon=True, name="device-serial").start()

    def streaming(self):
        return self.ser is not None and time.time() - self.last_rx < STREAM_TIMEOUT_S

    def write(self, text):
        with self.io_lock:
            ser = self.ser
            if ser is None:
                raise OSError("port not open")
            ser.write(text.encode("ascii"))

    # ----------------------------------------------------------------- reader thread
    def _open(self, port):
        ser = serial.serial_for_url(port, baudrate=BAUD, timeout=0.1, do_not_open=True)
        try:
            ser.dtr = False        # keep the auto-reset circuit from rebooting the ESP32 when the port opens
            ser.rts = False
        except (AttributeError, ValueError, OSError):
            pass
        ser.open()
        try:                       # Windows' default 4 kB driver buffer overflows if this thread stalls ~100 ms (frames silently lost)
            ser.set_buffer_size(rx_size=262144, tx_size=4096)
        except (AttributeError, serial.SerialException, OSError, ValueError):
            pass                   # not supported (e.g. socket:// test ports, Linux): the OS buffer is already large
        return ser

    def _run(self, gen, port):
        parser = FrameParser()
        while gen == self.gen:
            try:
                ser = self._open(port)
            except (serial.SerialException, OSError, ValueError) as e:
                with self.lock:
                    self.err = f"cannot open {port}: {str(e)[:120]} (is the Arduino Serial Monitor still open?)"
                time.sleep(2.0)
                continue
            with self.io_lock:
                self.ser = ser
            with self.lock:
                self.err = ""
            last_h = 0.0
            try:
                while gen == self.gen:
                    if time.time() - last_h > 1.0:
                        self.write("H\n")
                        last_h = time.time()
                    data = ser.read(max(1, ser.in_waiting))
                    if data:
                        for typ, payload in parser.feed(data):
                            self._frame(typ, payload)
            except (serial.SerialException, OSError) as e:
                with self.lock:
                    self.err = f"lost {port}: {str(e)[:120]}"
            finally:
                with self.io_lock:
                    self.ser = None
                try:
                    ser.close()
                except (serial.SerialException, OSError):
                    pass
            time.sleep(1.0)

    def _frame(self, typ, p):
        now = time.time()
        with self.lock:
            self.last_rx = now
            if typ == T_PPG:
                for i in range(0, len(p) - 5, 6):
                    k = self.ppg_total % PPG_RING
                    self.red[k] = p[i] | (p[i + 1] << 8) | (p[i + 2] << 16)
                    self.ir[k] = p[i + 3] | (p[i + 4] << 8) | (p[i + 5] << 16)
                    self.ppg_total += 1
            elif typ == T_LEVEL:
                for i in range(0, len(p) - 3, 4):
                    r, k = struct.unpack_from("<hh", p, i)
                    j = self.aud_total % AUD_RING
                    self.rms[j], self.pk[j] = r / 10.0, k / 10.0
                    self.aud_total += 1
            elif typ == T_STATUS and len(p) >= 12:
                hr, sp, lvl, flags, up, rst = struct.unpack_from("<hhhBIB", p, 0)
                self.status = {"hr": hr / 10.0, "spo2": sp / 10.0, "lvl": lvl / 10.0, "finger": bool(flags & 1),
                               "ppg": bool(flags & 2), "mic": bool(flags & 4), "capturing": bool(flags & 8),
                               "uptime_ms": up, "reset": rst}
            elif typ == T_CLIP_START and len(p) >= 7 and self.clip is not None:
                self.clip.dev_id = p[0]
            elif typ == T_AUDIO and len(p) >= 5 and self.clip is not None and p[0] == self.clip.dev_id:
                off = struct.unpack_from("<I", p, 1)[0]
                data = p[5:]
                c = self.clip
                if off * 2 + len(data) <= len(c.pcm):
                    c.pcm[off * 2:off * 2 + len(data)] = data
                    c.got += len(data) // 2
            elif typ == T_CLIP_END and len(p) >= 10 and self.clip is not None:
                c = self.clip
                if c.dev_id is None or p[0] == c.dev_id:
                    c.status = p[1]
                    c.dropped = struct.unpack_from("<I", p, 6)[0]
                    c.done.set()

    # ----------------------------------------------------------------- queries
    def live(self, sp, sa):
        with self.lock:
            ptot, atot = self.ppg_total, self.aud_total
            p0 = ptot - PPG_RING if ptot > PPG_RING and sp < ptot - PPG_RING else sp
            p0 = min(p0, ptot)                                   # client ahead (device or port restarted): resync
            pn = min(ptot, p0 + 200)
            a0 = atot - AUD_RING if atot > AUD_RING and sa < atot - AUD_RING else sa
            a0 = min(a0, atot)
            an = min(atot, a0 + 100)
            s = self.status
            return {
                "p0": p0, "pn": pn, "a0": a0, "an": an,
                "ir": [self.ir[i % PPG_RING] for i in range(p0, pn)],
                "red": [self.red[i % PPG_RING] for i in range(p0, pn)],
                "rms": [self.rms[i % AUD_RING] for i in range(a0, an)],
                "pk": [self.pk[i % AUD_RING] for i in range(a0, an)],
                "hr": s["hr"], "spo2": s["spo2"], "finger": s["finger"], "ppg": s["ppg"], "mic": s["mic"],
                "lvl": s["lvl"], "capturing": s["capturing"], "port": self.port,
            }

    def capture(self, sec):
        """Record `sec` seconds on the ESP32. Returns (wav_bytes, None) or (None, (http_status, error_dict))."""
        n = int(sec * FS)
        if not self.clip_lock.acquire(blocking=False):
            return None, (409, {"error": "capture_in_progress"})
        try:
            for attempt in range(CAPTURE_TRIES):
                clip = Clip(n)
                with self.lock:
                    self.clip = clip
                try:
                    self.write(f"CLIP {n}\n")
                except OSError as e:
                    return None, (502, {"error": "device_unreachable", "detail": str(e)[:160]})
                if not clip.done.wait(sec + 8):
                    try:
                        self.write("STOP\n")
                    except OSError:
                        pass
                    return None, (502, {"error": "short_clip", "detail": f"no end-of-clip from the ESP32 (got {clip.got} of {n} samples)"})
                if clip.status == 1:
                    return None, (503, {"error": "mic_no_data",
                                        "detail": "The microphone is delivering no data - check the ICS-43434 wiring (SCK/WS/SD, L/R on GND)."})
                if clip.status == 0 and clip.got == n and not clip.dropped:
                    break
                if clip.status == 0 and not clip.dropped and attempt + 1 < CAPTURE_TRIES:
                    continue                      # the ESP32 sent everything but part was lost on the cable/driver: record again
                return None, (502, {"error": "short_clip",
                                    "detail": f"got {clip.got} of {n} samples, {clip.dropped} dropped on the ESP32 (status {clip.status}), "
                                              f"after {attempt + 1} attempt(s)"})
            wav = wav_bytes(clip.pcm)
            try:                                  # keep every capture so a bad recording can be inspected later
                os.makedirs(CAPTURE_DIR, exist_ok=True)
                with open(os.path.join(CAPTURE_DIR, time.strftime("esp32_%Y%m%d_%H%M%S.wav")), "wb") as f:
                    f.write(wav)
            except OSError:
                pass
            return wav, None
        finally:
            with self.lock:
                self.clip = None
            self.clip_lock.release()


dev = Device()


def _port_list():
    return [{"device": p.device, "description": p.description} for p in sorted(serial.tools.list_ports.comports(), key=lambda p: p.device)]


def _not_streaming():
    with dev.lock:
        err = dev.err
    if not dev.port:
        return jsonify({"error": "no_port", "detail": "No serial port selected - plug in the ESP32 and choose its COM port.", "ports": _port_list()}), 502
    detail = err or f"No data from {dev.port}. Check that pulmoscan_usb.ino is flashed, the baud is {BAUD}, and the Arduino Serial Monitor is closed."
    return jsonify({"error": "device_unreachable", "detail": detail, "port": dev.port}), 502


@device_bp.route("/api/device/ports", methods=["GET"])
def ports():
    return jsonify({"ports": _port_list()})


@device_bp.route("/api/device/config", methods=["GET"])
def get_config():
    dev.ensure_started()
    return jsonify({"port": dev.port, "baud": BAUD, "connected": dev.ser is not None, "streaming": dev.streaming(), "ports": _port_list()})


@device_bp.route("/api/device/config", methods=["PUT"])
def put_config():
    port = ((request.get_json(silent=True) or {}).get("port") or "").strip()
    allow_socket = os.environ.get("PULMOSCAN_ALLOW_SOCKET") == "1" and SOCKET_RE.match(port)
    if port and not (PORT_RE.match(port) or allow_socket):
        return jsonify({"error": "invalid_port", "detail": "expected a serial port such as COM5 or /dev/ttyUSB0"}), 400
    dev.set_port(port)
    return jsonify({"port": dev.port})


@device_bp.route("/api/device/live", methods=["GET"])
def live():
    try:
        p = max(0, int(request.args.get("p", 0)))
        a = max(0, int(request.args.get("a", 0)))
    except ValueError:
        return jsonify({"error": "invalid_args"}), 400
    dev.ensure_started()
    if not dev.streaming():
        return _not_streaming()
    return jsonify(dev.live(p, a))


@device_bp.route("/api/device/clip", methods=["GET"])
def clip():
    try:
        sec = float(request.args.get("sec", 6))
    except ValueError:
        return jsonify({"error": "invalid_args"}), 400
    sec = min(max(sec, 1.0), MAX_CLIP_S)
    dev.ensure_started()
    if not dev.streaming():
        return _not_streaming()
    wav, err = dev.capture(sec)
    if err:
        return jsonify(err[1]), err[0]
    return Response(wav, mimetype="audio/wav")
