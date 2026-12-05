"""
export_labelled.py - turn clinician-labelled sessions into a training manifest for on-device fine-tuning.

    python export_labelled.py --data-dir data --out labelled_windows.csv [--min-quality-only]

One row per analysis window of every session that has a clinician label (the most recent label wins):
    session_id, subject_code, wav_path, start_ms, duration_ms, quality_ok, sound_label, diagnosis_label, clinician_code, device_id, model
The audio itself stays in <data-dir>/sessions/*.wav; a window is cut with start_ms .. start_ms + 3072 ms.
Only windows that passed the device quality gate are exported unless --all-windows is given.
Subject codes are pseudonyms, so the CSV can be shared with the model-training team; it contains no names.
"""
import argparse
import csv
import os
import sqlite3
import sys

WINDOW_MS = 3072

SQL = """
SELECT s.session_id, s.subject_code, r.wav_path, w.start_ms, w.quality_ok,
       l.sound_label, l.diagnosis_label, l.clinician_code, s.device_id, m.name || '-' || m.version AS model
FROM label l
JOIN (SELECT session_id, MAX(label_id) AS last_id FROM label GROUP BY session_id) lx ON lx.last_id = l.label_id
JOIN session s   ON s.session_id = l.session_id
JOIN recording r ON r.session_id = s.session_id
JOIN window w    ON w.recording_id = r.recording_id
JOIN device d    ON d.device_id = s.device_id
LEFT JOIN model m ON m.model_id = d.model_id
{where}
ORDER BY s.session_id, w.idx
"""


def export(data_dir, out_path, quality_only=True):
    db = os.path.join(data_dir, "pulmoscan.db")
    if not os.path.exists(db):
        sys.exit(f"database not found: {db}")
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    rows = con.execute(SQL.format(where="WHERE w.quality_ok = 1" if quality_only else "")).fetchall()
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["session_id", "subject_code", "wav_path", "start_ms", "duration_ms", "quality_ok", "sound_label", "diagnosis_label", "clinician_code", "device_id", "model"])
        for r in rows:
            wr.writerow([r["session_id"], r["subject_code"], r["wav_path"], r["start_ms"], WINDOW_MS, r["quality_ok"], r["sound_label"], r["diagnosis_label"],
                         r["clinician_code"], r["device_id"], r["model"]])
    con.close()
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=os.environ.get("PULMOSCAN_DATA_DIR", "data"))
    ap.add_argument("--out", default="labelled_windows.csv")
    ap.add_argument("--all-windows", action="store_true", help="also export windows that failed the quality gate")
    a = ap.parse_args()
    n = export(a.data_dir, a.out, quality_only=not a.all_windows)
    print(f"{n} windows written to {a.out}")
