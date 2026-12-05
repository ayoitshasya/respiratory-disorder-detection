"""Tests of the device-session store and API (python -m unittest discover -s tests -v   from backend/).

Includes a contract test against the C firmware: the meta.json written by pulmo_session_json() (host test bench)
must be accepted by the backend validator.
"""
import copy
import io
import json
import os
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from session_store import SessionStore, ValidationError, DuplicateError, NotFound, inspect_wav, validate_meta, tuned_class

FW_META = os.path.join(HERE, "..", "..", "..", "excp_assignments", "system", "firmware", "host", "build", "host_session_meta.json")


def make_wav(n=98304, fs=16000, seed=0, ch=1, bits=16, amp=800):
    rng = np.random.default_rng(seed)
    pcm = (rng.standard_normal(n) * amp).astype("<i2").tobytes()
    fmt = struct.pack("<HHIIHH", 1, ch, fs, fs * ch * bits // 8, ch * bits // 8, bits)
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm)


def good_meta(n=98304, session="S0001"):
    w = []
    for i in range(3):
        w.append({"idx": i, "t0_ms": i * 1536, "rms_dbfs": -38.2, "clip_pct": 0.0, "q_ok": True, "t_infer_us": 910000,
                  "p": [0.62, 0.21, 0.12, 0.05], "pd": [0.1, 0.5, 0.1, 0.05, 0.1, 0.05, 0.1]})
    return {"schema": 1, "session": session, "ts": "2026-10-16T10:15:42Z", "device_id": "PS-0001", "hw_rev": "A.1", "fw": "0.1.0",
            "model": "L1-0.1", "subject_code": "SUBJ-017", "battery_pct": 81, "spo2": 97, "hr": 74, "resp_rate": None, "motion_ok": True,
            "status": "VALID", "fs": 16000, "n_samples": n, "windows": w, "class": "Normal", "conf": 0.62, "label": None}


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_ingest_valid_creates_all_rows(self):
        r = self.store.ingest(good_meta(), make_wav())
        self.assertTrue(r["success"])
        c = self.store.counts()
        self.assertEqual((c["session"], c["recording"], c["window"], c["prediction"], c["diagnosis_pred"], c["device"]), (1, 1, 3, 3, 21, 1))
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, r["wav_path"])))

    def test_duplicate_recording_rejected_and_nothing_added(self):
        wav = make_wav()
        self.store.ingest(good_meta(), wav)
        with self.assertRaises(DuplicateError) as cm:
            self.store.ingest(good_meta(session="S0002"), wav)
        self.assertEqual(cm.exception.http, 409)
        self.assertEqual(self.store.counts()["session"], 1)

    def test_truncated_wav_rejected(self):
        wav = make_wav(n=50000)                      # meta claims 98304 samples
        with self.assertRaises(ValidationError) as cm:
            self.store.ingest(good_meta(), wav)
        self.assertEqual(cm.exception.field, "n_samples")
        self.assertEqual(self.store.counts()["session"], 0)

    def test_wrong_sample_rate_and_stereo_rejected(self):
        with self.assertRaises(ValidationError):
            inspect_wav(make_wav(fs=44100))
        with self.assertRaises(ValidationError):
            inspect_wav(make_wav(ch=2))
        with self.assertRaises(ValidationError):
            inspect_wav(b"not a wav at all" * 10)

    def test_meta_validation_messages_name_the_field(self):
        m = good_meta()
        m["windows"][1]["p"] = [0.9, 0.9, 0.1, 0.1]
        with self.assertRaises(ValidationError) as cm:
            validate_meta(m)
        self.assertEqual(cm.exception.field, "windows[1].p")
        for key, bad in (("status", "BROKEN"), ("subject_code", "John Smith"), ("spo2", 140), ("schema", 2), ("ts", "yesterday")):
            m = copy.deepcopy(good_meta())
            m[key] = bad
            with self.assertRaises(ValidationError, msg=key) as cm:
                validate_meta(m)
            self.assertEqual(cm.exception.field, key)

    def test_failed_window_has_no_prediction_but_is_stored(self):
        m = good_meta()
        m["windows"][1] = {"idx": 1, "t0_ms": 1536, "rms_dbfs": -95.0, "clip_pct": 0.0, "q_ok": False}
        self.store.ingest(m, make_wav())
        c = self.store.counts()
        self.assertEqual((c["window"], c["prediction"]), (3, 2))
        d = self.store.get_session(1)
        self.assertEqual([w["quality_ok"] for w in d["windows"]], [1, 0, 1])

    def test_prediction_without_quality_ok_is_inconsistent(self):
        m = good_meta()
        m["windows"][0]["q_ok"] = False
        with self.assertRaises(ValidationError):
            validate_meta(m)

    def test_invalid_session_without_window_predictions(self):
        m = good_meta()
        m["status"] = "INVALID"
        m["windows"] = [{"idx": i, "t0_ms": i * 1536, "rms_dbfs": -99.0, "clip_pct": 0.0, "q_ok": False} for i in range(3)]
        m["class"] = "INVALID"
        self.store.ingest(m, make_wav())
        d = self.store.get_session(1)
        self.assertIsNone(d["result"]["class"])
        self.assertEqual(self.store.list_sessions()[0]["status"], "INVALID")

    def test_threshold_weights_applied_like_device(self):
        self.assertEqual(tuned_class([0.5, 0.1, 0.3, 0.1]), 3)       # same example as firmware test [2]
        self.assertEqual(tuned_class([0.9, 0.05, 0.03, 0.02]), 0)

    def test_list_filters_and_order(self):
        self.store.ingest(good_meta(session="S0001"), make_wav(seed=1))
        m = good_meta(session="S0002")
        m["subject_code"] = "SUBJ-018"
        m["ts"] = "2026-10-16T11:00:00Z"
        self.store.ingest(m, make_wav(seed=2))
        self.assertEqual([s["subject_code"] for s in self.store.list_sessions()], ["SUBJ-018", "SUBJ-017"])
        self.assertEqual(len(self.store.list_sessions(subject_code="SUBJ-017")), 1)
        self.assertEqual(len(self.store.list_sessions(date_from="2026-10-16T10:30:00Z")), 1)
        self.assertEqual(self.store.list_sessions()[0]["n_valid"], 3)

    def test_label_validation_and_view(self):
        self.store.ingest(good_meta(), make_wav())
        self.store.set_label(1, "DR-01", 2, 1)
        s = self.store.list_sessions()[0]
        self.assertEqual((s["sound_label"], s["label"]), (2, "Wheeze"))
        for bad in ((9, None), (None, 12), (None, None)):
            with self.assertRaises(ValidationError):
                self.store.set_label(1, "DR-01", *bad)
        with self.assertRaises(NotFound):
            self.store.set_label(99, "DR-01", 1, None)

    def test_model_registry(self):
        self.store.ingest(good_meta(), make_wav())
        m = self.store.active_model("PS-0001")
        self.assertEqual((m["name"], m["version"], m["params"]), ("L1", "0.1", 131851))
        self.assertIn("UNTRAINED", m["trained_on"])


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        import session_api
        session_api.set_store(SessionStore(cls.tmp.name))
        from flask import Flask
        app = Flask(__name__)
        app.register_blueprint(session_api.sessions_bp)
        cls.client = app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def post(self, meta, wav, as_file=True):
        data = {"file": (io.BytesIO(wav), "rec.wav")}
        data["meta"] = (io.BytesIO(json.dumps(meta).encode()), "meta.json") if as_file else json.dumps(meta)
        return self.client.post("/api/sessions", data=data, content_type="multipart/form-data")

    def test_1_full_cycle(self):
        r = self.post(good_meta(), make_wav(seed=11))
        self.assertEqual(r.status_code, 201, r.get_json())
        sid = r.get_json()["session_id"]
        self.assertEqual(self.client.get("/api/sessions").get_json()["count"], 1)
        d = self.client.get(f"/api/sessions/{sid}").get_json()
        self.assertEqual(d["result"]["class"], "Both")           # 0.05*10 > 0.62*0.8, as the device would report
        self.assertEqual(len(d["windows"]), 3)
        a = self.client.get(f"/api/sessions/{sid}/audio")
        self.assertEqual((a.status_code, a.mimetype), (200, "audio/wav"))
        self.assertEqual(inspect_wav(a.data)["n_samples"], 98304)
        lab = self.client.put(f"/api/sessions/{sid}/label", json={"sound_label": 0, "diagnosis_label": 0, "clinician_code": "DR-01"})
        self.assertEqual(lab.status_code, 200)
        self.assertEqual(self.client.get(f"/api/sessions/{sid}").get_json()["labels"][0]["sound_label"], 0)
        self.assertEqual(self.client.get("/api/models/active").get_json()["name"], "L1")

    def test_2_error_responses(self):
        wav = make_wav(seed=12)
        self.assertEqual(self.post(good_meta(session="S0009"), wav).status_code, 201)
        r = self.post(good_meta(session="S0010"), wav)               # same audio again
        self.assertEqual((r.status_code, r.get_json()["code"]), (409, "duplicate_recording"))
        m = good_meta(session="S0011")
        m["status"] = "OK"
        r = self.post(m, make_wav(seed=13))
        self.assertEqual((r.status_code, r.get_json()["field"]), (400, "status"))
        self.assertEqual(self.client.post("/api/sessions", data={}, content_type="multipart/form-data").status_code, 400)
        r = self.client.post("/api/sessions", data={"meta": "{not json", "file": (io.BytesIO(b"x"), "rec.wav")}, content_type="multipart/form-data")
        self.assertEqual(r.get_json()["field"], "meta")
        self.assertEqual(self.client.get("/api/sessions/9999").status_code, 404)
        self.assertEqual(self.client.put("/api/sessions/1/label", json={"sound_label": 7, "clinician_code": "DR-01"}).status_code, 400)
        self.assertEqual(self.client.put("/api/sessions/1/label", data="nope").status_code, 400)

    def test_3_meta_as_form_field(self):
        self.assertEqual(self.post(good_meta(session="S0020"), make_wav(seed=20), as_file=False).status_code, 201)


@unittest.skipUnless(os.path.exists(FW_META), "run firmware/host/build_host.py --run first to produce host_session_meta.json")
class FirmwareContractTest(unittest.TestCase):
    def test_meta_written_by_c_code_is_accepted(self):
        with open(FW_META, encoding="utf-8") as f:
            meta = json.load(f)
        with tempfile.TemporaryDirectory() as t:
            r = SessionStore(t).ingest(meta, make_wav(n=meta["n_samples"], seed=5))
        self.assertEqual((r["n_windows"], r["n_predictions"]), (3, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
