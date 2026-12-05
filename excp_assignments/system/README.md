# PulmoScan – integrated system (Tasks 15–19)

Everything the Task 15–19 documents refer to. Each folder can be run on its own; the commands assume Windows + Python 3.13 (works on Python 3.11+).

| Folder | What it is | Status |
|---|---|---|
| `firmware/` | ESP32-S3 firmware (ESP-IDF): portable core `components/pulmo_core` (DSP, quality gate, session state machine, decision, meta.json), hardware layer `components/pulmo_hal_esp32`, `main/main.c` | core: **built and tested on a PC** (46 checks + parity with scipy/librosa); hardware layer + `app_main`: **not compiled** (no ESP-IDF, no board) |
| `device_sim/` | simulated device: runs the real C core through ctypes with a synthetic microphone / sensors, TFLite model (random weights), SD-card folder; `import_sd.py` uploads cards to the server | executed |
| `../../respiratory-dashboard/backend/` | `session_store.py`, `session_api.py`, `export_labelled.py`, `schema_sessions.sql`, `tests/` (new); `app.py` (+3 lines) | 16 tests pass |
| `../../respiratory-dashboard/frontend/src/` | `components/SessionsView.jsx/.css` (new), `App.jsx` (navigation, ~20 lines) | built, screenshots + video recorded |
| `pcb/` | PCB layout generator (`pcb_lib.py`, `pcb_flow.py`, `gen_pcb.py`) and `out/pulmoscan_revA1.kicad_pcb` (+ images, placement, netlist, checks) | generated + independently checked; **not opened in KiCad**, simplified footprints |
| `cad/` | parametric casing (`enclosure.py`), renders (`render_cad.py`), dimensioned drawing (`drawing.py`), `out/*.step *.stl fit_check.json` | fit check passes; nothing printed |
| `deploy/` | `run_server.py` (API + dashboard in one process), requirements, Dockerfile, compose, start scripts, systemd unit, `smoke_test.py`, `package_release.py` | smoke test passes; Docker not built |
| `run_integration_demo.py`, `storage_check.py` | Task 18 end-to-end run and Task 17 storage check | executed, logs in `../logs/` |
| `demo_run/` | output of the last integration run (database, WAVs, SD-card folders, recorded browser video) | generated |

## Quick start (everything on a PC)

```
# 1  firmware logic: build + tests (needs a C compiler; `pip install ziglang` provides one)
python firmware/host/build_host.py --run          # 46 checks
python firmware/host/test_dsp_vs_python.py        # C features vs scipy/librosa

# 2  device simulator model (random weights) and one measurement
cd device_sim && python make_demo_model.py && python device_sim.py --scenario crackle

# 3  backend tests, then the whole chain with checks
cd ../../../respiratory-dashboard/backend && python -m unittest discover -s tests
cd ../../excp_assignments/system && python run_integration_demo.py --keep      # backend stays up on :5000

# 4  dashboard
cd ../../respiratory-dashboard/frontend && npm install && npm run dev        # http://localhost:3000 -> Sessions tab

# 5  one-process deployment (API + dashboard) and its smoke test
python deploy/smoke_test.py
python deploy/run_server.py                       # http://localhost:5000
```

Rebuilding the PCB (`python pcb/gen_pcb.py`, ~3 min) and the casing (`pip install cadquery`; `python cad/enclosure.py`, `python cad/render_cad.py`) needs the packages named in the scripts' docstrings.

## Important limits (read before relying on anything here)
* **No hardware exists yet.** Microphone, sensors, LED, buzzer and SD card are simulated; timing of the ESP32-S3, power, acoustics are unmeasured.
* **The model has random weights** (`device_sim/models/L1_192f_int8_untrained.tflite`); no trained checkpoint is in the repository. Classes shown are meaningless.
* PCB land patterns are simplified (pads named by function); casing component heights need confirming against the real parts.
* The Dockerfile and the ESP-IDF build/flash steps were written from documentation and not executed.
