"""
storage_check.py - Task 17: build the data store from scratch and prove that it works.

    python storage_check.py            # writes ../logs/t17_storage_check.txt and .json

Steps: create the SQLite database from schema_sessions.sql -> import real SD-card sessions (the ones produced by the
device simulator in Task 18) -> exercise every constraint (they must REJECT bad data) -> integrity, SHA-256, backup and restore
-> labelled-data export -> load test with 1,000 synthetic sessions -> SD-card capacity estimate.
"""
import csv
import hashlib
import io
import json
import os
import shutil
import sqlite3
import struct
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BACKEND = os.path.join(ROOT, "respiratory-dashboard", "backend")
sys.path.insert(0, BACKEND)
from session_store import SessionStore, ValidationError, DuplicateError   # noqa: E402
import export_labelled                                                       # noqa: E402

LOGS = os.path.join(HERE, "..", "logs")
SD = os.path.join(HERE, "demo_run", "sd_card")
LINES, RES = [], {}


def say(s=""):
    LINES.append(s)
    print(s, flush=True)


def check(name, cond, detail=""):
    RES[name] = bool(cond)
    say(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))


def wav(n, seed):
    import numpy as np
    pcm = np.random.default_rng(seed).normal(0, 600, n).astype("<i2").tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    return b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm


def meta(i, n):
    return {"schema": 1, "session": f"S{i % 10000:04d}", "ts": f"2026-10-{1 + (i // 1000) % 28:02d}T{(i // 60) % 24:02d}:{i % 60:02d}:00Z", "device_id": f"PS-{1 + i % 3:04d}",
            "hw_rev": "A.1", "fw": "0.1.0", "model": "L1-0.1", "subject_code": f"SUBJ-{i % 200:03d}", "battery_pct": 80, "spo2": 97, "hr": 72, "resp_rate": None,
            "motion_ok": True, "status": "VALID", "fs": 16000, "n_samples": n,
            "windows": [{"idx": k, "t0_ms": k * 1536, "rms_dbfs": -40.0, "clip_pct": 0.0, "q_ok": True, "p": [0.25] * 4, "pd": [0.14] * 7} for k in range(3)]}


def main():
    work = tempfile.mkdtemp(prefix="t17_")
    say("=" * 96)
    say("TASK 17 - DATA STORAGE: CREATE, FILL, BREAK, VERIFY   " + time.strftime("%Y-%m-%d %H:%M:%S"))
    say("=" * 96)

    say("\n[1] create the database from design_files/schema_sessions.sql (the file the backend ships)")
    store = SessionStore(os.path.join(work, "data"))
    con = sqlite3.connect(store.db_path)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    idx = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    views = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='view'")]
    say(f"    tables ({len(tables)}): {', '.join(tables)}")
    say(f"    indexes ({len(idx)}): {', '.join(idx)}")
    say(f"    views: {', '.join(views)}")
    check("8 tables, 3 indexes and the v_session_result view exist", len(tables) == 8 and len(idx) == 3 and views == ["v_session_result"])
    say("    columns of 'session':")
    for r in con.execute("PRAGMA table_info(session)"):
        say(f"      {r[1]:16s} {r[2]:8s} {'NOT NULL' if r[3] else '        '} {'PK' if r[5] else ''}")
    with store._conn() as sc:
        check("foreign keys are enforced on every connection", sc.execute("PRAGMA foreign_keys").fetchone()[0] == 1)

    say("\n[2] import the sessions the device wrote to its SD card (Task 18 run)")
    if not os.path.isdir(SD):
        say("    demo_run/sd_card not found: run run_integration_demo.py first")
        return 1
    folders = sorted(d for d in os.listdir(SD) if d.startswith("S"))
    for f in folders:
        r = store.ingest_folder(os.path.join(SD, f))
        say(f"    {f}: session_id {r['session_id']}  {r['n_windows']} windows  {r['n_predictions']} predictions  sha256 {r['sha256'][:12]}...  -> {r['wav_path']}")
    counts = store.counts()
    say(f"    row counts: {counts}")
    check("5 sessions, 5 recordings, 15 windows, 9 predictions, 63 diagnosis rows", (counts["session"], counts["recording"], counts["window"], counts["prediction"], counts["diagnosis_pred"]) == (5, 5, 15, 9, 63))

    say("\n[3] constraints must reject bad data (each statement below is expected to FAIL)")
    c = sqlite3.connect(store.db_path)
    c.execute("PRAGMA foreign_keys = ON")

    def must_fail(name, sql, args=()):
        try:
            c.execute(sql, args)
            c.rollback()
            check(name, False, "accepted!")
        except sqlite3.IntegrityError as e:
            c.rollback()
            check(name, True, str(e)[:70])

    must_fail("session.status outside VALID/INVALID/FAULT", "INSERT INTO session(device_id,subject_code,started_at,motion_ok,status) VALUES ('PS-0001','X','2026-01-01T00:00:00Z',1,'BAD')")
    must_fail("session.motion_ok = 2", "INSERT INTO session(device_id,subject_code,started_at,motion_ok,status) VALUES ('PS-0001','X','2026-01-01T00:00:00Z',2,'VALID')")
    must_fail("session of an unknown device (foreign key)", "INSERT INTO session(device_id,subject_code,started_at,motion_ok,status) VALUES ('NOPE','X','2026-01-01T00:00:00Z',1,'VALID')")
    must_fail("window without recording (foreign key)", "INSERT INTO window(recording_id,idx,start_ms,quality_ok) VALUES (999,0,0,1)")
    must_fail("duplicate window index in a recording (UNIQUE)", "INSERT INTO window(recording_id,idx,start_ms,quality_ok) VALUES (1,0,0,1)")
    must_fail("window.quality_ok = 5", "INSERT INTO window(recording_id,idx,start_ms,quality_ok) VALUES (1,9,0,5)")
    must_fail("prediction.top_class = 7", "INSERT INTO prediction(window_id,model_id,p_normal,p_crackle,p_wheeze,p_both,top_class) VALUES (1,1,.25,.25,.25,.25,7)")
    must_fail("label.sound_label = 4", "INSERT INTO label(session_id,clinician_code,sound_label) VALUES (1,'DR',4)")
    must_fail("label.diagnosis_label = 9", "INSERT INTO label(session_id,clinician_code,diagnosis_label) VALUES (1,'DR',9)")
    must_fail("duplicate model name+version (UNIQUE)", "INSERT INTO model(name,version) VALUES ('L1','0.1')")
    must_fail("diagnosis_pred class 7", "INSERT INTO diagnosis_pred(pred_id,diagnosis_class,probability) VALUES (1,7,.1)")
    try:
        store.ingest_folder(os.path.join(SD, folders[0]))
        check("re-import of the same recording", False, "accepted!")
    except DuplicateError:
        check("re-import of the same recording is refused (SHA-256)", True)
    bad = os.path.join(work, "bad")
    shutil.copytree(os.path.join(SD, folders[0]), bad)
    with open(os.path.join(bad, "rec.wav"), "rb") as f:
        w = bytearray(f.read())
    w[100] ^= 0xFF
    open(os.path.join(bad, "rec.wav"), "wb").write(bytes(w))
    m = json.load(open(os.path.join(bad, "meta.json")))
    m["spo2"] = 140
    json.dump(m, open(os.path.join(bad, "meta.json"), "w"))
    try:
        store.ingest_folder(bad)
        check("SpO2 = 140 %", False, "accepted!")
    except ValidationError as e:
        check("meta.json with SpO2 = 140 % is refused before it reaches the database", True, f"{e.field}: {e.message}")

    say("\n[4] cascade, views and queries")
    before = store.counts()
    c.execute("DELETE FROM session WHERE session_id = 5")
    c.commit()
    after = {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in before}
    check("deleting session 5 removes its recording and windows (ON DELETE CASCADE)", after["session"] == 4 and after["recording"] == 4 and after["window"] == 12,
          f"window rows {before['window']} -> {after['window']}")
    store.ingest_folder(os.path.join(SD, "S0005"))      # put it back (new id 6): data store stays usable after a delete
    say("    v_session_result (average probabilities per session):")
    for r in c.execute("SELECT session_id, subject_code, status, round(p_normal,3), round(p_crackle,3), round(p_wheeze,3), round(p_both,3) FROM v_session_result ORDER BY session_id"):
        say("      " + "  ".join(str(x) for x in r))
    store.set_label(1, "DR-01", 1, 1)
    store.set_label(2, "DR-01", 0, 0)
    store.set_label(2, "DR-02", 2, 1)       # a later label replaces the earlier one in the export
    say("    status counts: " + str(dict(c.execute("SELECT status, COUNT(*) FROM session GROUP BY status").fetchall())))
    check("labels are append-only; two labels on session 2 are both stored", c.execute("SELECT COUNT(*) FROM label WHERE session_id=2").fetchone()[0] == 2)

    say("\n[5] integrity: file hashes, PRAGMA integrity_check, backup and restore")
    bad_files = 0
    for rid, path, sha in c.execute("SELECT recording_id, wav_path, sha256 FROM recording"):
        h = hashlib.sha256(open(os.path.join(store.data_dir, path), "rb").read()).hexdigest()
        bad_files += (h != sha)
    check("every stored WAV matches its SHA-256 in the database", bad_files == 0, f"{c.execute('SELECT COUNT(*) FROM recording').fetchone()[0]} files")
    check("PRAGMA integrity_check = ok", c.execute("PRAGMA integrity_check").fetchone()[0] == "ok")
    check("PRAGMA foreign_key_check finds no orphans", c.execute("PRAGMA foreign_key_check").fetchall() == [])
    bk = os.path.join(work, "backup.db")
    dst = sqlite3.connect(bk)
    c.backup(dst)
    dst.close()
    rest = sqlite3.connect(bk)
    same = all(rest.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("session", "recording", "window", "prediction", "label"))
    check("online backup (sqlite3 backup API) restores to identical row counts", same, f"{os.path.getsize(bk)} bytes")
    rest.close()
    # a flipped byte in a stored WAV must be detected by the hash check
    p = os.path.join(store.data_dir, c.execute("SELECT wav_path FROM recording WHERE session_id=1").fetchone()[0])
    raw = bytearray(open(p, "rb").read())
    raw[500] ^= 0x01
    open(p, "wb").write(bytes(raw))
    r1 = c.execute("SELECT sha256 FROM recording WHERE session_id=1").fetchone()[0]
    check("corruption of a stored WAV is detected by re-hashing", hashlib.sha256(bytes(raw)).hexdigest() != r1)
    raw[500] ^= 0x01
    open(p, "wb").write(bytes(raw))

    say("\n[6] labelled-data export for on-device fine-tuning (export_labelled.py)")
    csv_path = os.path.join(work, "labelled_windows.csv")
    n = export_labelled.export(store.data_dir, csv_path)
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    for r in rows[:4]:
        say("    " + ", ".join(f"{k}={v}" for k, v in r.items() if k in ("session_id", "subject_code", "start_ms", "sound_label", "diagnosis_label", "clinician_code")))
    sess2 = [r for r in rows if r["session_id"] == "2"]
    check("export holds one row per quality-passed window of labelled sessions", n == 6, f"{n} rows")
    check("the most recent label wins (session 2 -> Wheeze by DR-02)", sess2 and all(r["sound_label"] == "2" and r["clinician_code"] == "DR-02" for r in sess2))

    say("\n[7] load test: 1,000 synthetic sessions through the same ingest path")
    st2 = SessionStore(os.path.join(work, "load"))
    n_s = 98304
    t0 = time.time()
    for i in range(1000):
        st2.ingest(meta(i, n_s), wav(n_s, i)) if i < 5 else st2.ingest(meta(i, n_s), wav(n_s, i % 5 + 1000 + i))
    dt = time.time() - t0
    cnt = st2.counts()
    dbsize = os.path.getsize(st2.db_path)
    wavs = sum(os.path.getsize(os.path.join(st2.audio_dir, f)) for f in os.listdir(st2.audio_dir))
    t1 = time.time()
    lst = st2.list_sessions(limit=500)
    t_list = time.time() - t1
    t1 = time.time()
    st2.get_session(500)
    t_get = time.time() - t1
    t1 = time.time()
    f = st2.list_sessions(subject_code="SUBJ-017")
    t_filter = time.time() - t1
    say(f"    {cnt['session']} sessions, {cnt['window']} windows, {cnt['prediction']} predictions, {cnt['diagnosis_pred']} diagnosis rows in {dt:.1f} s ({1000 * dt / 1000:.1f} ms per session including the WAV copy)")
    say(f"    database {dbsize / 1024:.0f} kB ({dbsize / 1000:.0f} bytes per session), WAV files {wavs / 1e6:.0f} MB ({wavs / 1000 / 1024:.0f} kB per session)")
    say(f"    list_sessions(500) {1000 * t_list:.0f} ms   get_session {1000 * t_get:.1f} ms   filter by subject {1000 * t_filter:.1f} ms ({len(f)} rows)")
    check("1,000 sessions stored and queryable well under 1 s per query", cnt["session"] == 1000 and max(t_list, t_get, t_filter) < 1.0)
    RES["load"] = dict(sessions=cnt["session"], seconds=round(dt, 1), db_bytes=dbsize, wav_bytes=wavs, list_ms=round(1000 * t_list), get_ms=round(1000 * t_get, 1))

    say("\n[8] capacity of the device's microSD card")
    per_session = 44 + 2 * 98304 + 900          # WAV + meta.json
    for gb in (2, 8, 32):
        say(f"    {gb:2d} GB card: {int(gb * 1e9 // per_session):,} sessions of 6.144 s ({per_session / 1024:.0f} kB each)")
    check("a 2 GB card holds more than 9,000 sessions", 2e9 // per_session > 9000)
    RES["sd_bytes_per_session"] = per_session
    con.close()
    c.close()
    shutil.rmtree(work, ignore_errors=True)
    passed = all(v for k, v in RES.items() if isinstance(v, bool))
    say("\nRESULT: " + ("ALL CHECKS PASSED" if passed else "CHECKS FAILED"))
    os.makedirs(LOGS, exist_ok=True)
    open(os.path.join(LOGS, "t17_storage_check.txt"), "w", encoding="utf-8").write("\n".join(LINES) + "\n")
    json.dump(RES, open(os.path.join(LOGS, "t17_storage_check.json"), "w"), indent=1)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
