"""
import_sd.py - move sessions from the device's SD card (or the simulator's sd_card folder) into the backend.

    python import_sd.py --sd-dir sd_card --url http://127.0.0.1:5000

Reads <sd>/sync.idx (one session id per line, written by the firmware after each logged session), uploads
<sd>/<id>/meta.json + rec.wav with POST /api/sessions, and rewrites sync.idx with the sessions that still need a retry.
  201 created   -> removed from the list
  409 duplicate -> removed (already imported - the import is idempotent on SHA-256)
  400 invalid   -> kept in <sd>/rejected.txt with the reason, removed from the list (needs a human)
  network error -> kept in sync.idx for the next run
Only the Python standard library is used, so it runs on any PC that can read the card.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import uuid


def multipart(fields):
    """fields: list of (name, filename, content_type, bytes). Returns (body, content_type)."""
    b = uuid.uuid4().hex
    out = []
    for name, fn, ct, data in fields:
        out.append(f'--{b}\r\nContent-Disposition: form-data; name="{name}"; filename="{fn}"\r\nContent-Type: {ct}\r\n\r\n'.encode())
        out.append(data)
        out.append(b"\r\n")
    out.append(f"--{b}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={b}"


def upload(url, folder):
    with open(os.path.join(folder, "meta.json"), "rb") as f:
        meta = f.read()
    with open(os.path.join(folder, "rec.wav"), "rb") as f:
        wav = f.read()
    body, ct = multipart([("meta", "meta.json", "application/json", meta), ("file", "rec.wav", "audio/wav", wav)])
    req = urllib.request.Request(url.rstrip("/") + "/api/sessions", data=body, headers={"Content-Type": ct}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, {"error": str(e)}


def sync(sd_dir, url, quiet=False):
    idx = os.path.join(sd_dir, "sync.idx")
    if not os.path.exists(idx):
        print("nothing to import (no sync.idx)")
        return 0
    with open(idx) as f:
        pending = [ln.strip() for ln in f if ln.strip()]
    keep, done = [], 0
    for sid in dict.fromkeys(pending):
        folder = os.path.join(sd_dir, sid)
        try:
            status, body = upload(url, folder)
        except OSError as e:                                     # backend unreachable or file missing
            print(f"{sid}: cannot upload ({e}) - kept for retry")
            keep.append(sid)
            continue
        if status == 201:
            print(f"{sid}: imported as session {body['session_id']} ({body['n_windows']} windows, {body['n_predictions']} predictions)")
            done += 1
        elif status == 409:
            print(f"{sid}: already imported as session {body.get('session_id')} - skipped")
        else:
            print(f"{sid}: REJECTED ({status}) {body.get('field', '')}: {body.get('error')}")
            with open(os.path.join(sd_dir, "rejected.txt"), "a") as f:
                f.write(f"{sid}\t{status}\t{body.get('field', '')}\t{body.get('error')}\n")
    with open(idx, "w") as f:
        f.write("".join(s + "\n" for s in keep))
    print(f"{done} imported, {len(keep)} left in sync.idx")
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sd-dir", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:5000")
    a = ap.parse_args()
    sync(a.sd_dir, a.url)
