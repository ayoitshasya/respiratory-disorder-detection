-- PulmoScan session store (proposed) - SQLite 3 - Task 13 / Task 12 Fig. 12-7b
PRAGMA foreign_keys = ON;

CREATE TABLE model (
    model_id        INTEGER PRIMARY KEY,
    name            TEXT NOT NULL,
    version         TEXT NOT NULL,
    params          INTEGER,
    size_kb         REAL,
    mmac            REAL,
    icbhi_official  REAL,            -- official ICBHI score (%), validation or pre-registered test
    macro_score     REAL,            -- macro one-vs-rest score (%), kept for continuity
    trained_on      TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (name, version)
);

CREATE TABLE device (
    device_id       TEXT PRIMARY KEY,
    hw_rev          TEXT NOT NULL,
    fw_version      TEXT,
    model_id        INTEGER REFERENCES model(model_id),
    registered_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE session (
    session_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id       TEXT NOT NULL REFERENCES device(device_id),
    subject_code    TEXT NOT NULL,          -- pseudonym entered by the clinician, never a name
    started_at      TEXT NOT NULL,
    battery_pct     REAL,
    spo2_pct        REAL,
    hr_bpm          REAL,
    resp_rate_bpm   REAL,
    motion_ok       INTEGER CHECK (motion_ok IN (0, 1)),
    status          TEXT NOT NULL CHECK (status IN ('VALID', 'INVALID', 'FAULT'))
);
CREATE INDEX idx_session_device_time ON session(device_id, started_at);
CREATE INDEX idx_session_subject ON session(subject_code);

CREATE TABLE recording (
    recording_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL REFERENCES session(session_id) ON DELETE CASCADE,
    wav_path        TEXT NOT NULL,
    sha256          TEXT NOT NULL,
    fs_hz           INTEGER NOT NULL DEFAULT 16000,
    duration_s      REAL NOT NULL,
    n_windows       INTEGER NOT NULL
);

CREATE TABLE window (
    window_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id    INTEGER NOT NULL REFERENCES recording(recording_id) ON DELETE CASCADE,
    idx             INTEGER NOT NULL,
    start_ms        INTEGER NOT NULL,
    rms_dbfs        REAL,
    clip_pct        REAL,
    quality_ok      INTEGER NOT NULL CHECK (quality_ok IN (0, 1)),
    UNIQUE (recording_id, idx)
);

CREATE TABLE prediction (
    pred_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    window_id       INTEGER NOT NULL REFERENCES window(window_id) ON DELETE CASCADE,
    model_id        INTEGER NOT NULL REFERENCES model(model_id),
    p_normal        REAL NOT NULL,
    p_crackle       REAL NOT NULL,
    p_wheeze        REAL NOT NULL,
    p_both          REAL NOT NULL,
    top_class       INTEGER NOT NULL CHECK (top_class BETWEEN 0 AND 3),
    latency_ms      REAL
);
CREATE INDEX idx_pred_window ON prediction(window_id);

CREATE TABLE diagnosis_pred (
    pred_id         INTEGER NOT NULL REFERENCES prediction(pred_id) ON DELETE CASCADE,
    diagnosis_class INTEGER NOT NULL CHECK (diagnosis_class BETWEEN 0 AND 6),
    probability     REAL NOT NULL,
    PRIMARY KEY (pred_id, diagnosis_class)
);

CREATE TABLE label (
    label_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL REFERENCES session(session_id) ON DELETE CASCADE,
    clinician_code  TEXT NOT NULL,
    sound_label     INTEGER CHECK (sound_label BETWEEN 0 AND 3),
    diagnosis_label INTEGER CHECK (diagnosis_label BETWEEN 0 AND 6),
    labelled_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

-- convenience view used by the dashboard history page and by the fine-tuning exporter
CREATE VIEW v_session_result AS
SELECT s.session_id, s.subject_code, s.started_at, s.status,
       AVG(p.p_normal) AS p_normal, AVG(p.p_crackle) AS p_crackle,
       AVG(p.p_wheeze) AS p_wheeze, AVG(p.p_both)    AS p_both,
       l.sound_label, l.diagnosis_label
FROM session s
LEFT JOIN recording r ON r.session_id = s.session_id
LEFT JOIN window w    ON w.recording_id = r.recording_id
LEFT JOIN prediction p ON p.window_id = w.window_id
LEFT JOIN label l     ON l.session_id = s.session_id
GROUP BY s.session_id;
