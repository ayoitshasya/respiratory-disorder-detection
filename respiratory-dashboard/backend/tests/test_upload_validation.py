"""Upload validation of /api/predict and /api/visualize (python -m unittest discover -s tests -v   from backend/).

These cases come from the Task 21 / SM-9 run on the prototype build, where
  * /api/predict answered 200 (model_pending) to a missing file, a .mp3 name, an empty and a corrupt .wav,
  * /api/visualize answered 500 with a Python traceback in the JSON body to an empty or corrupt .wav,
  * an upload was stored under the client's file name (two uploads of the same name could overwrite / delete each other).
"""
import io
import os
import struct
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np

_TMP = tempfile.mkdtemp(prefix="pulmoscan_upl_")
os.environ.setdefault("PULMOSCAN_DATA_DIR", _TMP)
_cwd = os.getcwd()
os.chdir(_TMP)                       # app.py creates ./uploads relative to the working directory
import app as backend                # noqa: E402
os.chdir(_cwd)


def make_wav(seconds=3.0, fs=16000, seed=0):
    n = int(seconds * fs)
    pcm = (np.random.default_rng(seed).standard_normal(n) * 800).astype("<i2").tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, fs, fs * 2, 2, 16)
    return b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm


class UploadValidation(unittest.TestCase):
    def setUp(self):
        self.c = backend.app.test_client()
        self.up = backend.app.config["UPLOAD_FOLDER"]
        self.before = set(os.listdir(self.up)) if os.path.isdir(self.up) else set()

    def post(self, ep, name=None, data=None):
        if name is None:
            return self.c.post(ep, data={"x": "1"}, content_type="multipart/form-data")
        return self.c.post(ep, data={"file": (io.BytesIO(data), name)}, content_type="multipart/form-data")

    def left_over(self):
        return set(os.listdir(self.up)) - self.before

    def test_bad_requests_are_400_on_both_endpoints(self):
        for ep in ("/api/predict", "/api/visualize"):
            cases = {"no file": self.post(ep), "mp3 name": self.post(ep, "a.mp3", make_wav()), "empty wav": self.post(ep, "e.wav", b""),
                     "corrupt wav": self.post(ep, "c.wav", os.urandom(20000)), "0.05 s wav": self.post(ep, "s.wav", make_wav(0.05))}
            for name, r in cases.items():
                with self.subTest(ep=ep, case=name):
                    self.assertEqual(r.status_code, 400, r.get_data(as_text=True)[:200])
                    self.assertTrue(r.is_json)
                    self.assertNotIn("Traceback", r.get_data(as_text=True))
                    self.assertNotIn("uploads", r.get_data(as_text=True), "no internal path in the answer")
                    self.assertNotIn("trace", r.get_json())
        self.assertEqual(self.left_over(), set(), "no file may be left in uploads/")

    def test_valid_wav_is_not_rejected(self):
        r = self.post("/api/visualize", "breath.wav", make_wav())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["metadata"]["filename"], "breath.wav", "the user's file name is shown, not the internal unique name")
        r = self.post("/api/predict", "breath.wav", make_wav())
        self.assertEqual(r.status_code, 200)
        if not backend.MODEL_READY:
            self.assertTrue(r.get_json()["model_pending"])
        self.assertEqual(self.left_over(), set())

    def test_oversize_upload_is_413_json(self):
        big = b"RIFF" + b"\0" * ((backend.MAX_UPLOAD_MB + 1) * 1024 * 1024)
        r = self.post("/api/visualize", "huge.wav", big)
        self.assertEqual(r.status_code, 413)
        self.assertEqual(r.get_json()["error"], "file_too_large")

    def test_same_file_name_in_parallel_does_not_collide(self):
        codes = []

        def one(i):
            codes.append(backend.app.test_client().post("/api/visualize", data={"file": (io.BytesIO(make_wav(2.0, seed=i)), "rec.wav")},
                                                        content_type="multipart/form-data").status_code)
        th = [threading.Thread(target=one, args=(i,)) for i in range(4)]
        [t.start() for t in th]
        [t.join() for t in th]
        self.assertEqual(codes, [200] * 4)
        self.assertEqual(self.left_over(), set())


if __name__ == "__main__":
    unittest.main()
