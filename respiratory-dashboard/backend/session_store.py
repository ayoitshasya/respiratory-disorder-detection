"""
session_store.py
----------------
SQLite session store of PulmoScan (schema: schema_sessions.sql, Task 13 / Task 17).

The device writes one folder per measurement to its SD card (meta.json + rec.wav).  This module validates such a
pair and stores it:

    meta.json  ->  device, session, recording, window, prediction, diagnosis_pred rows
    rec.wav    ->  <data_dir>/sessions/<session>_<sha8>.wav   (path + SHA-256 kept in `recording`)

Nothing here imports Flask, TensorFlow or librosa, so it can be tested and used from scripts (import_sd.py).

Privacy: only a clinician-assigned pseudonym (`subject_code`) is stored - never a name or date of birth.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import re
import sqlite3
import struct
import threading
from typing import Any, Dict, List, Optional

SOUND_CLASSES = ["Normal", "Crackle", "Wheeze", "Both"]
DIAGNOSIS_CLASSES = ["Healthy", "COPD", "URTI", "Bronchiectasis", "Pneumonia", "Bronchiolitis", "Other"]
THRESHOLD_WEIGHTS = [0.8, 0.5, 2.0, 10.0]      # same as app.py / firmware pulmo_decide()

FS_EXPECTED = 16000
MAX_WINDOWS = 6
MAX_WAV_BYTES = 4 * 1024 * 1024
_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,24}$")
_STATUS = ("VALID", "INVALID", "FAULT")

# Models the firmware may report in meta.json["model"] ("<name>-<version>"); unknown names are registered with NULL metrics.
KNOWN_MODELS = {
    "L1": dict(params=131851, size_kb=144.0, mmac=88.5, icbhi_official=None, macro_score=None,
               trained_on="UNTRAINED - random weights (Task 14); replace after training"),
    "B": dict(params=522763, size_kb=534.5, mmac=346.9, icbhi_official=None, macro_score=None,
              trained_on="Sem 7 Arm B (192 frames); checkpoints not in the repository"),
}


class StoreError(Exception):
    http = 400
    code = "error"

    def __init__(self, message: str, field: Optional[str] = None, **extra):
        super().__init__(message)
        self.message, self.field, self.extra = message, field, extra

    def to_dict(self) -> Dict[str, Any]:
        d = {"success": False, "code": self.code, "error": self.message}
        if self.field:
            d["field"] = self.field
        d.update(self.extra)
        return d


class ValidationError(StoreError):
    http, code = 400, "invalid_upload"


class DuplicateError(StoreError):
    http, code = 409, "duplicate_recording"


class NotFound(StoreError):
    http, code = 404, "not_found"


# ----------------------------------------------------------------------------------------------- validation
def _req(cond: bool, field: str, msg: str):
    if not cond:
        raise ValidationError(msg, field)


def _num(v, field, lo=None, hi=None, nullable=False):
    if v is None and nullable:
        return None
    _req(isinstance(v, (int, float)) and not isinstance(v, bool), field, f"{field} must be a number")
    if lo is not None:
        _req(v >= lo, field, f"{field} must be >= {lo}")
    if hi is not None:
        _req(v <= hi, field, f"{field} must be <= {hi}")
    return float(v)


def parse_ts(ts: str) -> str:
    try:
        d = _dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        raise ValidationError("ts must be ISO 8601, e.g. 2026-10-16T10:15:42Z", "ts")
    if d.tzinfo is None:
        d = d.replace(tzinfo=_dt.timezone.utc)
    return d.astimezone(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_meta(m: Any) -> Dict[str, Any]:
    """Check meta.json (schema 1) and return a normalised copy. Raises ValidationError with the offending field."""
    _req(isinstance(m, dict), "meta", "meta.json must be a JSON object")
    _req(m.get("schema") == 1, "schema", "unsupported schema version (expected 1)")
    for k in ("session", "device_id", "hw_rev", "fw", "model", "subject_code"):
        _req(isinstance(m.get(k), str) and _ID_RE.match(m[k] or ""), k, f"{k} must be 1-24 characters of [A-Za-z0-9_.-]")
    out = dict(m)
    out["ts"] = parse_ts(m.get("ts", "")) if isinstance(m.get("ts"), str) else _req(False, "ts", "ts missing")
    _req(m.get("status") in _STATUS, "status", f"status must be one of {_STATUS}")
    _req(m.get("fs") == FS_EXPECTED, "fs", f"sample rate must be {FS_EXPECTED}")
    _req(isinstance(m.get("n_samples"), int) and 0 <= m["n_samples"] <= 12 * FS_EXPECTED, "n_samples", "n_samples out of range")
    out["battery_pct"] = _num(m.get("battery_pct"), "battery_pct", 0, 100, nullable=True)
    out["spo2"] = _num(m.get("spo2"), "spo2", 50, 100, nullable=True)
    out["hr"] = _num(m.get("hr"), "hr", 20, 250, nullable=True)
    out["resp_rate"] = _num(m.get("resp_rate"), "resp_rate", 0, 80, nullable=True)
    _req(isinstance(m.get("motion_ok"), bool), "motion_ok", "motion_ok must be true/false")
    w = m.get("windows")
    _req(isinstance(w, list) and len(w) <= MAX_WINDOWS, "windows", f"windows must be a list of at most {MAX_WINDOWS}")
    seen = set()
    for i, win in enumerate(w):
        f = f"windows[{i}]"
        _req(isinstance(win, dict), f, "window must be an object")
        _req(isinstance(win.get("idx"), int) and win["idx"] == i, f + ".idx", "window idx must equal its position")
        _num(win.get("t0_ms"), f + ".t0_ms", 0)
        _num(win.get("rms_dbfs"), f + ".rms_dbfs", -140, 0)
        _num(win.get("clip_pct"), f + ".clip_pct", 0, 100)
        _req(isinstance(win.get("q_ok"), bool), f + ".q_ok", "q_ok must be true/false")
        if "p" in win:
            p, pd = win["p"], win.get("pd")
            _req(isinstance(p, list) and len(p) == 4 and all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in p), f + ".p", "p must be 4 probabilities in [0,1]")
            _req(abs(sum(p) - 1.0) <= 0.03, f + ".p", f"p must sum to 1 (got {sum(p):.3f})")
            _req(isinstance(pd, list) and len(pd) == 7 and all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in pd), f + ".pd", "pd must be 7 probabilities in [0,1]")
            _req(win["q_ok"], f + ".q_ok", "a window with predictions must have passed the quality gate")
        seen.add(i)
    return out


def inspect_wav(b: bytes) -> Dict[str, int]:
    """Minimal RIFF/WAVE PCM parser (no external libraries). Returns fs, channels, bits, n_samples."""
    _req(isinstance(b, (bytes, bytearray)) and 0 < len(b) <= MAX_WAV_BYTES, "file", f"WAV missing or larger than {MAX_WAV_BYTES // 1024} kB")
    _req(len(b) >= 44 and b[:4] == b"RIFF" and b[8:12] == b"WAVE", "file", "not a RIFF/WAVE file")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b"fmt " and size >= 16:
            fmt = struct.unpack("<HHIIHH", b[body:body + 16])
        elif cid == b"data":
            data = (body, min(size, len(b) - body))
            break
        pos = body + size + (size & 1)
    _req(fmt is not None and data is not None, "file", "WAV has no fmt/data chunk")
    tag, ch, fs, _, _, bits = fmt
    _req(tag == 1 and bits == 16, "file", "WAV must be 16-bit PCM")
    _req(ch == 1, "file", "WAV must be mono")
    _req(fs == FS_EXPECTED, "file", f"WAV sample rate must be {FS_EXPECTED} (got {fs})")
    return dict(fs=fs, channels=ch, bits=bits, n_samples=data[1] // 2)


def tuned_class(p: List[float]) -> int:
    v = [pi * wi for pi, wi in zip(p, THRESHOLD_WEIGHTS)]
    return max(range(4), key=lambda i: v[i])


# ----------------------------------------------------------------------------------------------- store
class SessionStore:
    def __init__(self, data_dir: str, db_name: str = "pulmoscan.db"):
        self.data_dir = os.path.abspath(data_dir)
        self.audio_dir = os.path.join(self.data_dir, "sessions")
        os.makedirs(self.audio_dir, exist_ok=True)
        self.db_path = os.path.join(self.data_dir, db_name)
        self._lock = threading.Lock()
        with open(os.path.join(os.path.dirname(__file__), "schema_sessions.sql"), encoding="utf-8") as f:
            ddl = f.read()
        with self._conn() as c:      # idempotent: re-opening an existing database keeps its rows
            c.executescript(ddl.replace("CREATE TABLE ", "CREATE TABLE IF NOT EXISTS ")
                               .replace("CREATE INDEX ", "CREATE INDEX IF NOT EXISTS ")
                               .replace("CREATE VIEW ", "CREATE VIEW IF NOT EXISTS "))

    @contextlib.contextmanager
    def _conn(self):
        c = sqlite3.connect(self.db_path, timeout=10)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise
        finally:
            c.close()

    # ------------------------------------------------------------------------- helpers
    def _model_id(self, c, label: str) -> int:
        name, _, version = label.partition("-")
        version = version or "0"
        row = c.execute("SELECT model_id FROM model WHERE name=? AND version=?", (name, version)).fetchone()
        if row:
            return row[0]
        k = KNOWN_MODELS.get(name, {})
        cur = c.execute("INSERT INTO model(name, version, params, size_kb, mmac, icbhi_official, macro_score, trained_on) VALUES (?,?,?,?,?,?,?,?)",
                        (name, version, k.get("params"), k.get("size_kb"), k.get("mmac"), k.get("icbhi_official"), k.get("macro_score"), k.get("trained_on")))
        return cur.lastrowid

    # ------------------------------------------------------------------------- ingest
    def ingest(self, meta: Dict[str, Any], wav: bytes) -> Dict[str, Any]:
        """Validate and store one device session. Raises ValidationError / DuplicateError; atomic (DB + file)."""
        m = validate_meta(meta)
        info = inspect_wav(wav)
        _req(info["n_samples"] == m["n_samples"], "n_samples",
             f"meta n_samples={m['n_samples']} but the WAV holds {info['n_samples']} samples (truncated copy?)")
        sha = hashlib.sha256(wav).hexdigest()
        rel = os.path.join("sessions", f"{m['session']}_{sha[:8]}.wav")
        path = os.path.join(self.data_dir, rel)
        with self._lock:
            with self._conn() as c:
                dup = c.execute("SELECT session_id FROM recording WHERE sha256=?", (sha,)).fetchone()
                if dup:
                    raise DuplicateError("this recording was already imported", session_id=dup[0], sha256=sha)
                mid = self._model_id(c, m["model"])
                c.execute("INSERT INTO device(device_id, hw_rev, fw_version, model_id) VALUES (?,?,?,?) "
                          "ON CONFLICT(device_id) DO UPDATE SET hw_rev=excluded.hw_rev, fw_version=excluded.fw_version, model_id=excluded.model_id",
                          (m["device_id"], m["hw_rev"], m["fw"], mid))
                cur = c.execute("INSERT INTO session(device_id, subject_code, started_at, battery_pct, spo2_pct, hr_bpm, resp_rate_bpm, motion_ok, status) "
                                "VALUES (?,?,?,?,?,?,?,?,?)",
                                (m["device_id"], m["subject_code"], m["ts"], m["battery_pct"], m["spo2"], m["hr"], m["resp_rate"],
                                 1 if m["motion_ok"] else 0, m["status"]))
                sid = cur.lastrowid
                rid = c.execute("INSERT INTO recording(session_id, wav_path, sha256, fs_hz, duration_s, n_windows) VALUES (?,?,?,?,?,?)",
                                (sid, rel.replace("\\", "/"), sha, info["fs"], info["n_samples"] / info["fs"], len(m["windows"]))).lastrowid
                n_pred = 0
                for w in m["windows"]:
                    wid = c.execute("INSERT INTO window(recording_id, idx, start_ms, rms_dbfs, clip_pct, quality_ok) VALUES (?,?,?,?,?,?)",
                                    (rid, w["idx"], int(w["t0_ms"]), w["rms_dbfs"], w["clip_pct"], 1 if w["q_ok"] else 0)).lastrowid
                    if "p" in w:
                        p, pd = w["p"], w["pd"]
                        pid = c.execute("INSERT INTO prediction(window_id, model_id, p_normal, p_crackle, p_wheeze, p_both, top_class, latency_ms) "
                                        "VALUES (?,?,?,?,?,?,?,?)",
                                        (wid, mid, p[0], p[1], p[2], p[3], tuned_class(p),
                                         (w.get("t_infer_us") or 0) / 1000.0 if w.get("t_infer_us") is not None else None)).lastrowid
                        c.executemany("INSERT INTO diagnosis_pred(pred_id, diagnosis_class, probability) VALUES (?,?,?)",
                                      [(pid, i, v) for i, v in enumerate(pd)])
                        n_pred += 1
                tmp = path + ".part"
                with open(tmp, "wb") as f:
                    f.write(wav)
                os.replace(tmp, path)          # file in place before the commit; removed again if the commit fails
                try:
                    c.commit()
                except Exception:
                    os.remove(path)
                    raise
        return {"success": True, "session_id": sid, "recording_id": rid, "sha256": sha, "n_windows": len(m["windows"]),
                "n_predictions": n_pred, "status": m["status"], "wav_path": rel.replace("\\", "/")}

    def ingest_folder(self, folder: str) -> Dict[str, Any]:
        """Import one SD-card session folder (meta.json + rec.wav)."""
        try:
            meta = json.load(open(os.path.join(folder, "meta.json"), encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ValidationError(f"cannot read meta.json in {folder}: {e}", "meta")
        try:
            wav = open(os.path.join(folder, "rec.wav"), "rb").read()
        except OSError as e:
            raise ValidationError(f"cannot read rec.wav in {folder}: {e}", "file")
        return self.ingest(meta, wav)

    # ------------------------------------------------------------------------- queries
    @staticmethod
    def _result(avgp: Optional[List[Optional[float]]]) -> Dict[str, Any]:
        if not avgp or any(v is None for v in avgp):
            return {"class": None, "confidence": None}
        c = tuned_class(avgp)
        return {"class": SOUND_CLASSES[c], "class_index": c, "confidence": round(avgp[c], 4)}

    def list_sessions(self, subject_code=None, device_id=None, status=None, date_from=None, date_to=None, limit=100) -> List[Dict[str, Any]]:
        q = ("SELECT v.session_id, v.subject_code, v.started_at, v.status, v.p_normal, v.p_crackle, v.p_wheeze, v.p_both, s.device_id, "
             "s.spo2_pct, s.hr_bpm, s.battery_pct, "
             "(SELECT COUNT(*) FROM window w JOIN recording r ON r.recording_id=w.recording_id WHERE r.session_id=v.session_id) AS n_windows, "
             "(SELECT COUNT(*) FROM window w JOIN recording r ON r.recording_id=w.recording_id WHERE r.session_id=v.session_id AND w.quality_ok=1) AS n_valid, "
             "(SELECT sound_label FROM label WHERE session_id=v.session_id ORDER BY label_id DESC LIMIT 1) AS sound_label, "
             "(SELECT diagnosis_label FROM label WHERE session_id=v.session_id ORDER BY label_id DESC LIMIT 1) AS diagnosis_label "
             "FROM v_session_result v JOIN session s ON s.session_id=v.session_id WHERE 1=1")
        args: List[Any] = []
        for col, val in (("v.subject_code", subject_code), ("s.device_id", device_id), ("v.status", status)):
            if val:
                q += f" AND {col}=?"
                args.append(val)
        if date_from:
            q += " AND v.started_at>=?"
            args.append(parse_ts(date_from))
        if date_to:
            q += " AND v.started_at<=?"
            args.append(parse_ts(date_to))
        q += " ORDER BY v.started_at DESC, v.session_id DESC LIMIT ?"
        args.append(max(1, min(int(limit), 500)))
        with self._conn() as c:
            rows = c.execute(q, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d.update(self._result([d["p_normal"], d["p_crackle"], d["p_wheeze"], d["p_both"]]))
            d["label"] = SOUND_CLASSES[d["sound_label"]] if d["sound_label"] is not None else None
            out.append(d)
        return out

    def get_session(self, sid: int) -> Dict[str, Any]:
        with self._conn() as c:
            s = c.execute("SELECT s.*, d.hw_rev, d.fw_version, m.name AS model_name, m.version AS model_version, m.trained_on "
                          "FROM session s JOIN device d ON d.device_id=s.device_id LEFT JOIN model m ON m.model_id=d.model_id WHERE s.session_id=?", (sid,)).fetchone()
            if not s:
                raise NotFound(f"session {sid} not found")
            rec = c.execute("SELECT * FROM recording WHERE session_id=?", (sid,)).fetchone()
            wins = c.execute("SELECT * FROM window WHERE recording_id=? ORDER BY idx", (rec["recording_id"],)).fetchall() if rec else []
            out_w = []
            probs = []
            for w in wins:
                d = dict(w)
                pr = c.execute("SELECT * FROM prediction WHERE window_id=?", (w["window_id"],)).fetchone()
                if pr:
                    d["p"] = [pr["p_normal"], pr["p_crackle"], pr["p_wheeze"], pr["p_both"]]
                    d["top_class"] = SOUND_CLASSES[pr["top_class"]]
                    d["latency_ms"] = pr["latency_ms"]
                    d["pd"] = [r["probability"] for r in c.execute("SELECT probability FROM diagnosis_pred WHERE pred_id=? ORDER BY diagnosis_class", (pr["pred_id"],))]
                    probs.append(d["p"])
                out_w.append(d)
            labels = [dict(r) for r in c.execute("SELECT * FROM label WHERE session_id=? ORDER BY label_id DESC", (sid,))]
        avg = [sum(p[i] for p in probs) / len(probs) for i in range(4)] if probs else None
        res = self._result(avg)
        res["mean_probabilities"] = dict(zip(SOUND_CLASSES, [round(v, 4) for v in avg])) if avg else None
        if probs:
            pds = [w["pd"] for w in out_w if "pd" in w]
            md = [sum(p[i] for p in pds) / len(pds) for i in range(7)]
            res["diagnosis"] = DIAGNOSIS_CLASSES[max(range(7), key=lambda i: md[i])]
            res["diagnosis_probabilities"] = dict(zip(DIAGNOSIS_CLASSES, [round(v, 4) for v in md]))
        return {"success": True, "session": dict(s), "recording": dict(rec) if rec else None, "windows": out_w, "result": res, "labels": labels}

    def audio_path(self, sid: int) -> str:
        with self._conn() as c:
            r = c.execute("SELECT wav_path FROM recording WHERE session_id=?", (sid,)).fetchone()
        if not r:
            raise NotFound(f"session {sid} has no recording")
        return os.path.join(self.data_dir, r[0])

    def set_label(self, sid: int, clinician_code: str, sound_label: Optional[int], diagnosis_label: Optional[int]) -> Dict[str, Any]:
        _req(isinstance(clinician_code, str) and _ID_RE.match(clinician_code or ""), "clinician_code", "clinician_code must be 1-24 characters of [A-Za-z0-9_.-]")
        _req(sound_label is not None or diagnosis_label is not None, "sound_label", "give a sound_label and/or a diagnosis_label")
        if sound_label is not None:
            _req(isinstance(sound_label, int) and 0 <= sound_label <= 3, "sound_label", "sound_label must be 0..3")
        if diagnosis_label is not None:
            _req(isinstance(diagnosis_label, int) and 0 <= diagnosis_label <= 6, "diagnosis_label", "diagnosis_label must be 0..6")
        with self._conn() as c:
            if not c.execute("SELECT 1 FROM session WHERE session_id=?", (sid,)).fetchone():
                raise NotFound(f"session {sid} not found")
            lid = c.execute("INSERT INTO label(session_id, clinician_code, sound_label, diagnosis_label) VALUES (?,?,?,?)",
                            (sid, clinician_code, sound_label, diagnosis_label)).lastrowid
        return {"success": True, "label_id": lid, "session_id": sid}

    def active_model(self, device_id: Optional[str] = None) -> Dict[str, Any]:
        with self._conn() as c:
            if device_id:
                r = c.execute("SELECT m.* FROM device d JOIN model m ON m.model_id=d.model_id WHERE d.device_id=?", (device_id,)).fetchone()
            else:
                r = c.execute("SELECT m.* FROM model m ORDER BY m.model_id DESC LIMIT 1").fetchone()
        if not r:
            raise NotFound("no model registered yet")
        return {"success": True, **dict(r)}

    def counts(self) -> Dict[str, int]:
        with self._conn() as c:
            return {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    for t in ("device", "session", "recording", "window", "prediction", "diagnosis_pred", "label", "model")}
