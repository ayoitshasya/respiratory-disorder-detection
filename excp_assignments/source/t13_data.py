"""Task 13 - single source of truth for the Rev A.1 design data. Importing this module gives Python lists;
running it writes the machine-readable design files (CSV / SQL / YAML / JSON) into design_files/."""
import csv, json, os

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
DF = EX + r"\design_files"

# --------------------------------------------------------------------------------------------- pin map
# (function, net, GPIO, module pad, direction, electrical note)
PINMAP = [
    ("I2S bit clock", "I2S_BCLK", "IO4", 4, "out", "to ICS-43434 SCK; 1.024 MHz"),
    ("I2S word select", "I2S_WS", "IO5", 5, "out", "to ICS-43434 WS; 16 kHz"),
    ("I2S data in", "I2S_DIN", "IO6", 6, "in", "from ICS-43434 SD (left slot)"),
    ("PPG interrupt", "PPG_INT", "IO7", 7, "in", "MAX30102 /INT, active low, 10 k pull-up to +3V3"),
    ("IMU interrupt (opt)", "IMU_INT", "IO15", 8, "in", "LSM6DSO INT1"),
    ("I2C data", "I2C_SDA", "IO8", 12, "bidir", "4.7 k to +3V3; 100 kHz"),
    ("I2C clock", "I2C_SCL", "IO9", 17, "bidir", "4.7 k to +3V3"),
    ("SD chip select", "SD_CS", "IO10", 18, "out", "SPI2 default pin; 10 k pull-up"),
    ("SD MOSI", "SD_MOSI", "IO11", 19, "out", "SPI2 default pin"),
    ("SD SCK", "SD_SCK", "IO12", 20, "out", "SPI2 default pin"),
    ("SD MISO", "SD_MISO", "IO13", 21, "in", "SPI2 default pin; 10 k pull-up"),
    ("Buzzer gate", "BUZ_PWM", "IO14", 22, "out", "LEDC 2.7 kHz; 100 ohm to gate of Q1; 100 k pull-down"),
    ("RGB status LED", "RGB_DIN", "IO48", 25, "out", "WS2812B data via 100 ohm (see risk R-3)"),
    ("Capture button", "BTN_CAP", "IO1", 39, "in", "to GND; 10 k pull-up + 100 nF"),
    ("Mode / BLE button", "BTN_MODE", "IO2", 38, "in", "to GND; 10 k pull-up"),
    ("Charger status", "CHG_STAT", "IO38", 31, "in", "BQ24074 /CHG open-drain; 100 k pull-up"),
    ("Charger power-good", "CHG_PG", "IO39", 32, "in", "BQ24074 /PGOOD open-drain; 100 k pull-up"),
    ("Rail enable (opt)", "RAIL_EN", "IO40", 33, "out", "firmware power-down; 100 k pull-down"),
    ("USB D-", "USB_DN", "IO19", 13, "bidir", "native USB (CDC + JTAG) via TPD4E05U06"),
    ("USB D+", "USB_DP", "IO20", 14, "bidir", "native USB"),
    ("UART0 TX (debug)", "U0TXD", "IO43", 37, "out", "console header"),
    ("UART0 RX (debug)", "U0RXD", "IO44", 36, "in", "console header"),
    ("Enable / reset", "EN", "EN", 3, "in", "10 k to +3V3, 1 uF to GND, RESET button"),
    ("Boot strap", "BOOT", "IO0", 27, "in", "BOOT button to GND (flash mode); do not use otherwise"),
    ("Reserved (expansion)", "-", "IO16/17/18", "9/10/11", "-", "expansion header (3 spare GPIO)"),
    ("Reserved (expansion)", "-", "IO21/41/42/47", "23/34/35/24", "-", "expansion header"),
    ("Keep clear", "-", "IO3, IO45, IO46", "15/26/16", "-", "strapping pins"),
    ("Keep clear", "-", "IO26-IO37", "internal", "-", "octal flash / PSRAM on N16R8"),
]

# --------------------------------------------------------------------------------------------- BOM
# (ref, part / MPN, value, package, qty, function, note)
BOM = [
    ("U1", "ESP32-S3-WROOM-1-N16R8", "16 MB flash / 8 MB octal PSRAM", "module 18 x 25.5 mm", 1, "MCU, BLE 5, inference", ""),
    ("U2", "BQ24074RGTR", "", "VQFN-16 3x3", 1, "power-path Li-ion charger", "EN2 = 1, EN1 = 0 (ILIM mode)"),
    ("U3", "MAX17048G+T", "", "TDFN-8", 1, "ModelGauge fuel gauge", "I2C 0x36"),
    ("U4", "TPS63021DSJR", "3.3 V fixed", "VSON-14", 1, "2 A buck-boost", "EN to VIN via 10 k; PS/SYNC to GND"),
    ("U5", "TPS7A2030PDBVR", "3.0 V", "SOT-23-5", 1, "microphone LDO", "Rev A.1: was TPS7A2033 (= 3.3 V option)"),
    ("U6", "MIC5504-1.8YM5-TR", "1.8 V", "SOT-23-5", 1, "MAX30102 core LDO", ""),
    ("U7", "MAX30102EFD+T", "", "OLGA-14", 1, "SpO2 / HR / PPG", "I2C 0x57"),
    ("U8", "ICS-43434", "", "LGA-6 3.5x2.65", 1, "I2S MEMS microphone", "L/R = GND"),
    ("U8b", "ICS-43434", "", "LGA-6", 0, "reference mic (DNP footprint)", "L/R = +3V0_MIC"),
    ("U9", "LSM6DSOTR", "", "LGA-14", 1, "IMU (optional)", "I2C 0x6A (SA0 = GND)"),
    ("U10", "SSD1306 128x64 OLED module", "", "module", 0, "display (optional)", "I2C 0x3C"),
    ("Q1", "AO3400A", "30 V / 5.7 A", "SOT-23", 1, "buzzer low-side switch", "Rev A.1: replaces 2N7002"),
    ("D1", "1N4148W", "", "SOD-123", 1, "buzzer flyback", ""),
    ("MK1", "Magnetic transducer 3 V", "16-42 ohm, 2.7 kHz", "12 mm", 1, "alert buzzer", "if piezo: delete Q1, drive from GPIO"),
    ("DS1", "WS2812B-2020 (V6) or alternative", "", "2020", 1, "RGB status", "R-3: check VDD range / alternative"),
    ("L1", "XFL4020-152ME", "1.5 uH, 2.4 A", "4 x 4 mm", 1, "buck-boost inductor", ""),
    ("BT1", "LiPo 1S + PCM", "3.7 V 2000 mAh", "JST-PH 2 pin", 1, "battery", ""),
    ("J1", "USB-C 16-pin receptacle", "", "SMD", 1, "charge + programming", "CC1/CC2: 5.1 k to GND each"),
    ("D2", "TPD4E05U06", "", "USON-10", 1, "USB D+/D- ESD", ""),
    ("D3", "SMAJ5.0A", "5 V TVS", "SMA", 1, "VBUS surge", ""),
    ("J2", "microSD push-push", "", "SMD", 1, "storage", ""),
    ("SW1-SW4", "Tact switch 3.5 x 6 mm", "", "SMD", 4, "CAP, MODE, BOOT, RESET", ""),
    ("FB1", "BLM18PG121SN1", "120 ohm @ 100 MHz", "0603", 1, "mic supply ferrite", "with 1 uF + 100 nF + 10 uF"),
    ("FB2", "BLM18PG121SN1", "120 ohm @ 100 MHz", "0603", 1, "VLED / buzzer ferrite", ""),
    ("C1", "Polymer capacitor", "470 uF / 6.3 V", "7.3 x 4.3", 1, "+3V3 bulk at module", "ESR ~10 mohm"),
    ("C2", "Polymer capacitor", "220 uF / 6.3 V", "7.3 x 4.3", 1, "+3V3 bulk on rail", ""),
    ("C3-C6", "MLCC X5R", "22 uF / 10 V", "0805", 4, "buck-boost input (1) + output (2) + 22 uF rail (1)", "derate 50 % at 3.3 V DC bias"),
    ("C7-C14", "MLCC X7R", "100 nF / 16 V", "0402", 8, "decoupling at every IC and module 3V3 pin", ""),
    ("C15-C17", "MLCC X5R", "10 uF / 10 V", "0603", 3, "BQ24074 IN, OUT; mic supply", ""),
    ("C18-C20", "MLCC X5R", "1 uF / 10 V", "0402", 3, "LDO in/out, EN pin cap", ""),
    ("R1, R2", "Resistor 1 %", "4.7 k", "0402", 2, "I2C pull-ups (single pair on board)", "breakout pull-ups removed"),
    ("R3", "Resistor 1 %", "10 k", "0402", 1, "ESP32 EN pull-up", ""),
    ("R4", "Resistor 1 %", "10 k", "0402", 1, "PPG_INT pull-up", ""),
    ("R5", "Resistor 1 %", "100", "0402", 1, "Q1 gate series", ""),
    ("R6", "Resistor 1 %", "100 k", "0402", 1, "Q1 gate pull-down", ""),
    ("R7", "Resistor 1 %", "100", "0402", 1, "RGB data series", ""),
    ("R8", "Resistor 1 % E96", "1.13 k", "0402", 1, "BQ24074 R_ISET (0.79 A)", "I_CHG = K_ISET / R_ISET"),
    ("R9", "Resistor 1 % E96", "1.13 k", "0402", 1, "BQ24074 R_ILIM (1.42 A)", "I_IN = K_ILIM / R_ILIM"),
    ("R10", "Resistor 1 % E96", "49.9 k", "0402", 1, "BQ24074 R_TMR", "30 min precharge / 5 h fast-charge limit"),
    ("R11", "Resistor 1 %", "10 k", "0402", 1, "BQ24074 TS (no NTC fitted)", "or 10 k NTC if the cell has one"),
    ("R12, R13", "Resistor 1 %", "100 k", "0402", 2, "CHG_STAT / CHG_PG pull-ups", ""),
    ("R14", "Resistor 1 %", "100 k", "0402", 1, "RAIL_EN pull-down", ""),
    ("R15, R16", "Resistor 1 %", "10 k", "0402", 2, "BTN_CAP / BTN_MODE pull-ups", ""),
    ("R17", "Resistor 1 %", "10 k", "0402", 1, "TPS63021 EN to VIN", ""),
    ("R18, R19", "Resistor 1 %", "10 k", "0402", 2, "SD_CS / SD_MISO pull-ups", ""),
    ("R20, R21", "Resistor 1 %", "5.1 k", "0402", 2, "USB-C CC1 / CC2 to GND", ""),
    ("C21", "MLCC X7R", "100 nF", "0402", 1, "BTN_CAP debounce", ""),
    ("TP1-TP10", "Test point", "", "1 mm pad", 10, "GND, +3V3, +3V0_MIC, +1V8, SYS, VBAT, I2S x3 ... (see table)", ""),
]

# --------------------------------------------------------------------------------------------- netlist (net -> nodes)
NETS = [
    ("VBUS", "J1.VBUS, D3.A (TVS to GND), U2.IN, U2.EN2, C15 (10 uF)"),
    ("USB_DP / USB_DN", "J1.D+, J1.D-, D2.ch1/ch2, U1.IO20 / U1.IO19"),
    ("SYS", "U2.OUT, U4.VIN, U4.VINA(via 10 ohm), C16, C3 (22 uF)"),
    ("VBAT", "BT1.+, U2.BAT, U3.CELL, U3.VDD(via 100 nF)"),
    ("+3V3", "U4.VOUT, U1.3V3 (pad 2), C1, C2, C4-C6, U5.IN, U6.IN, U7.VLED+(via FB2), U9.VDD/VDDIO, J2.VDD, DS1.VDD, R1, R2, R3, R4, R12, R13, R15-R19"),
    ("+3V0_MIC", "U5.OUT -> FB1 -> C17 (10 uF), C18 (1 uF), C7 (100 nF) -> U8.VDD (and U8b.VDD, L/R of U8b)"),
    ("+1V8", "U6.OUT, U7.VDD, C19 (1 uF)"),
    ("GND", "single plane; analog ground pour under mic joined at one point below U1"),
    ("I2S_BCLK / I2S_WS / I2S_DIN", "U1.IO4 / IO5 / IO6 <-> U8.SCK / WS / SD (U8b shares the same three nets)"),
    ("I2C_SDA / I2C_SCL", "U1.IO8 / IO9, U7.SDA/SCL, U9.SDA/SCL, U3.SDA/SCL, U10.SDA/SCL, R1 / R2 (4.7 k to +3V3)"),
    ("PPG_INT", "U7./INT, R4 (10 k to +3V3), U1.IO7"),
    ("IMU_INT", "U9.INT1, U1.IO15"),
    ("SD_CS / SD_MOSI / SD_SCK / SD_MISO", "U1.IO10 / IO11 / IO12 / IO13 <-> J2.DAT3 / CMD / CLK / DAT0 (R18, R19 pull-ups)"),
    ("BUZ_PWM", "U1.IO14 -> R5 (100) -> Q1.G; R6 (100 k) Q1.G to GND"),
    ("BUZ_DRAIN", "Q1.D, D1.A, MK1.- ; D1.K and MK1.+ on +3V3 via FB2"),
    ("RGB_DIN", "U1.IO48 -> R7 (100) -> DS1.DIN"),
    ("BTN_CAP / BTN_MODE", "U1.IO1 / IO2, SW1 / SW2 to GND, R15 / R16, C21"),
    ("CHG_STAT / CHG_PG", "U2./CHG -> U1.IO38 (R12); U2./PGOOD -> U1.IO39 (R13)"),
    ("ISET / ILIM / TMR / TS", "U2.ISET-R8-GND; U2.ILIM-R9-GND; U2.TMR-R10-GND; U2.TS-R11-GND"),
    ("U2 control", "U2.EN2 = VBUS (high), U2.EN1 = GND  -> input current limit set by R9 (ILIM mode)"),
    ("TPS63021", "U4.L1 - L1 - U4.L2; U4.EN -> R17 -> SYS; U4.PS/SYNC -> GND; U4.FB -> +3V3 (fixed-output version)"),
    ("EN (reset)", "U1.EN, R3 (10 k to +3V3), C (1 uF to GND), SW4 to GND"),
    ("BOOT", "U1.IO0, SW3 to GND"),
    ("CC1 / CC2", "J1.CC1 / CC2 -> R20 / R21 (5.1 k) to GND"),
]

# --------------------------------------------------------------------------------------------- test points
TESTPOINTS = [("TP1", "GND"), ("TP2", "+3V3"), ("TP3", "+3V0_MIC"), ("TP4", "+1V8"), ("TP5", "SYS"), ("TP6", "VBAT"),
              ("TP7", "I2S_BCLK"), ("TP8", "I2S_WS"), ("TP9", "I2S_DIN"), ("TP10", "BUZ_DRAIN (Q1.D)")]

SQL = """-- PulmoScan session store (proposed) - SQLite 3 - Task 13 / Task 12 Fig. 12-7b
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
"""

OPENAPI = """openapi: 3.0.3
info:
  title: PulmoScan API
  version: "1.1-draft"
  description: >
    /api/predict, /api/visualize and /api/health are IMPLEMENTED (respiratory-dashboard/backend/app.py).
    Endpoints marked x-status: proposed belong to the session store of Task 13.
servers:
  - url: http://localhost:5000
paths:
  /api/health:
    get:
      summary: Model status and class lists
      x-status: implemented
      responses:
        "200":
          description: ok
          content:
            application/json:
              schema:
                type: object
                properties:
                  status: {type: string, example: ok}
                  model_ready: {type: boolean}
                  model_path: {type: string}
                  sound_classes: {type: array, items: {type: string}}
                  diagnosis_classes: {type: array, items: {type: string}}
  /api/predict:
    post:
      summary: Classify one .wav (sound class + diagnosis)
      x-status: implemented
      requestBody:
        required: true
        content:
          multipart/form-data:
            schema:
              type: object
              required: [file]
              properties:
                file: {type: string, format: binary, description: ".wav only"}
      responses:
        "200":
          description: prediction, or model_pending when weights are missing
          content:
            application/json:
              schema:
                type: object
                properties:
                  success: {type: boolean}
                  model_pending: {type: boolean}
                  message: {type: string}
                  top_prediction: {$ref: "#/components/schemas/Pred"}
                  predictions: {type: array, items: {$ref: "#/components/schemas/Pred"}}
                  top_diagnosis: {$ref: "#/components/schemas/Pred"}
                  diagnosis_predictions: {type: array, items: {$ref: "#/components/schemas/Pred"}}
        "400": {description: no file / not .wav}
        "500": {description: exception - body has error and trace}
  /api/visualize:
    post:
      summary: Waveform, RMS, spectral centroid, ZCR, MFCC and mel images for a .wav
      x-status: implemented
      requestBody:
        required: true
        content:
          multipart/form-data:
            schema:
              type: object
              required: [file]
              properties:
                file: {type: string, format: binary}
      responses:
        "200": {description: JSON with series and base64 PNGs}
        "400": {description: no file / not .wav}
        "500": {description: exception}
  /api/sessions:
    get:
      summary: List sessions (filter by subject_code, device_id, date)
      x-status: proposed
      responses:
        "200": {description: array of session summaries from v_session_result}
    post:
      summary: Register a session uploaded from the device (meta.json + WAV)
      x-status: proposed
      responses:
        "201": {description: created session_id}
  /api/sessions/{id}:
    get:
      summary: Session detail incl. windows and predictions
      x-status: proposed
      parameters:
        - {name: id, in: path, required: true, schema: {type: integer}}
      responses:
        "200": {description: session}
        "404": {description: not found}
  /api/sessions/{id}/label:
    put:
      summary: Attach clinician ground truth (sound_label, diagnosis_label)
      x-status: proposed
      parameters:
        - {name: id, in: path, required: true, schema: {type: integer}}
      responses:
        "200": {description: label saved}
  /api/models/active:
    get:
      summary: Active model metadata (for OTA)
      x-status: proposed
      responses:
        "200": {description: model row}
components:
  schemas:
    Pred:
      type: object
      properties:
        disease: {type: string, example: Crackle}
        probability: {type: number, format: float, example: 0.4123}
"""

META_JSON = {
    "schema": 1, "session": "S0001", "ts": "2026-10-09T10:15:42Z", "device_id": "PS-0001", "hw_rev": "A.1", "fw": "0.1.0", "model": "L1-0.1",
    "subject_code": "SUBJ-017", "battery_pct": 81, "spo2": 97, "hr": 74, "resp_rate": 16, "motion_ok": True,
    "windows": [{"idx": 0, "t0_ms": 0, "rms_dbfs": -38.2, "clip_pct": 0.0, "q_ok": True, "p": [0.62, 0.21, 0.12, 0.05], "pd": [0.1, 0.5, 0.1, 0.05, 0.1, 0.05, 0.1]}],
    "class": "Normal", "conf": 0.58, "label": None}


def write_all():
    os.makedirs(DF, exist_ok=True)
    with open(DF + r"\pinmap_esp32s3.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["function", "net", "gpio", "module_pad", "direction", "note"])
        w.writerows(PINMAP)
    with open(DF + r"\bom_revA1.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ref", "part_mpn", "value", "package", "qty", "function", "note"])
        w.writerows(BOM)
    with open(DF + r"\netlist_revA1.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["net", "nodes"])
        w.writerows(NETS)
    open(DF + r"\schema_sessions.sql", "w", encoding="utf-8").write(SQL)
    open(DF + r"\api_spec.yaml", "w", encoding="utf-8").write(OPENAPI)
    json.dump(META_JSON, open(DF + r"\sd_meta_example.json", "w"), indent=1)


if __name__ == "__main__":
    write_all()
    print("design files written")
