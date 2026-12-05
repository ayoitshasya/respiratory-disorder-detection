import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from docx_lib import Doc
import t13_data as T

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"

d = Doc(13, "Implementation-ready design files")
d.cover(
    "Implementation-ready design files",
    ["Turn the block diagram into an implementable design with interfaces, inputs, outputs and operating conditions.",
     "**Hardware:** circuit or wiring design, component values, pin mapping, power needs and a PCB or other assembly plan.  **Software:** screen map, module and API design, database schema or alternate storage design.",
     "Submit design files and an explanation."],
    "Implementation-ready hardware and software design files for PulmoScan Rev A.1 (circuit/wiring, pin map, BOM with values, power budget, PCB + assembly plan; screen map, modules, API, SQL schema, BLE profile).",
    ["Somin Shah (LY EXCP) \u2013 I completed the Rev A schematic-level design into Rev A.1: component values and calculations, net list, ESP32-S3 pin map, BOM, PCB floorplan and assembly/bring-up plan, "
     "and folded in the changes my simulations required (logic-level buzzer FET, correct microphone-LDO part, compact model). For the software side I documented the implemented dashboard and Flask API from the repository "
     "and designed the firmware modules, BLE profile and SQLite session schema that the device needs. The dashboard and backend code itself was written by the IT members.",
     "No Gerber/KiCad files exist yet \u2013 this package is the specification a PCB designer or firmware developer can start from. [Edit so it matches exactly what you did.]"],
    files="design_files/: pinmap_esp32s3.csv \u00b7 bom_revA1.csv \u00b7 netlist_revA1.csv \u00b7 schema_sessions.sql \u00b7 api_spec.yaml \u00b7 sd_meta_example.json \u00b7 task13_circuit_wiring_screens.drawio \u00b7 assets/fig13_*.png/.pdf \u00b7 source/t13_*.py")

# ======================================================================================= 1
d.h1("1  Design basis")
d.h2("1.1  Rev A \u2192 Rev A.1 change log")
rows = [["#", "Change", "Reason", "Evidence"],
        ["C1", "Buzzer switch Q1: 2N7002 \u2192 AO3400A (logic-level N-FET)", "2N7002 drops 1.44 V (44 % of 3.3 V) into an 8 \u03a9 transducer and 0.58 V into 32 \u03a9", "Task 14, H4 vs H4b: drop 1.44 V \u2192 16 mV, loss 79 \u2192 1.1 mW"],
        ["C2", "Microphone LDO U5: TPS7A2033 \u2192 **TPS7A2030** (3.0 V)", "TPS7A2033 is the 3.3 V option; a 3.3 V LDO on a 3.3 V rail has no headroom", "Distributor listings (confirm in TI ordering table); Task 14 \u00a72.3"],
        ["C3", "On-device model must be a compact variant (\u2248 90 MMAC), not the 347 MMAC model B", "Model B needs 2.3 s per window vs 1.536 s cadence at the assumed 150 MMAC/s", "Task 14 \u00a73.2 (measured MACs)"],
        ["C4", "Completed the charger and USB circuit: R_TMR 49.9 k\u03a9, R_TS 10 k\u03a9, EN2 = VBUS / EN1 = GND, CC1/CC2 5.1 k\u03a9, TVS + USB ESD", "Rev A sheet listed the parts but not these pin strappings", "BQ24074 datasheet pin functions"],
        ["C5", "Added test points TP1\u2013TP10 and pull-ups for SD_CS / SD_MISO", "Needed to run the Task 10 measurements and to keep SPI SD cards stable at boot", "\u2013"],
        ["C6", "Firmware must filter forward-and-backward (zero phase) on the captured window", "Training features use scipy filtfilt (\u22126 dB at 100 and 2000 Hz); a causal filter would change magnitude and phase", "Task 14, PoC A"]]
d.table(rows, [0.9, 5.6, 6.0, 4.7], caption="Change log", size=8)
d.h2("1.2  Open risks carried in the design")
rows = [["ID", "Risk", "Mitigation / decision rule"],
        ["R-1", "BQ24074 programming constants (K_ISET \u2248 890 A\u03a9, K_ILIM \u2248 1600 A\u03a9, K_TMR \u2248 0.036 s/\u03a9) are taken from the Rev A model and my reading of the datasheet", "Confirm against the datasheet table before ordering resistors; measure I_CHG with a DMM (Task 10, HM-8). Valid ranges: R_ISET 590 \u03a9\u20138.9 k\u03a9, R_ILIM 1.1\u20138 k\u03a9, R_TMR 18\u201372 k\u03a9 \u2013 all values here are inside"],
        ["R-2", "ESP-NN throughput 150 MMAC/s and DSP time 0.15 s are estimates", "Measure on the first board (Task 10, HM-12); if < 65 MMAC/s fall back to model L2 (separable convolutions, 15 MMAC)"],
        ["R-3", "WS2812B-2020: one datasheet revision specifies V_DD 3.7\u20135.3 V with V_IH = 0.7 V_DD; the V6 revision 3.3\u20135.3 V with V_IH = 0.55 V_DD", "Buy V6 parts and verify at 3.3 V; fallback: common-anode RGB LED on reserved IO16/17/18 with LEDC PWM and 3 \u00d7 330 \u03a9"],
        ["R-4", "ESP32-S3-WROOM-1 pad numbers in the pin map were transcribed from the module pinout", "Re-verify against the Espressif datasheet when creating the footprint (GPIO names are authoritative)"],
        ["R-5", "Regulator and PSRR models in LTspice are behavioural", "Re-run H1\u2013H3 with TI PSpice models at layout time"],
        ["R-6", "Acoustic coupler response and domain shift cannot be simulated", "Bench test with reference stethoscope recordings (Task 10, HM-6); collect SD corpus for fine-tuning"]]
d.table(rows, [1.0, 7.4, 8.8], caption="Risks", size=8)

# ======================================================================================= 2
d.h1("2  Hardware design")
d.h2("2.1  Interfaces, inputs, outputs and operating conditions")
rows = [["Interface", "Direction", "Signal / level", "Operating limits"],
        ["USB-C VBUS", "in", "5 V \u00b1 5 %, \u2264 1.42 A (limit set by R9)", "Absolute max 28 V at charger IN; TVS clamps surges"],
        ["USB data", "bidir", "D+ / D\u2212, 3.3 V full-speed", "ESD-protected; programming + console"],
        ["Battery", "bidir", "1S LiPo 3.0\u20134.2 V, charge 0.79 A (CC/CV)", "Charge only 0\u201345 \u00b0C (TS monitoring or firmware limit); protection circuit in pack"],
        ["Chest sound", "in", "Acoustic pressure, 100\u20131000 Hz useful, 30\u201365 dB SPL", "Mic AOP 120 dB SPL; SNR 65 dB(A)"],
        ["Finger PPG", "in", "Red/IR reflectance", "Skin contact; ambient light shielded"],
        ["+3V3 rail", "internal", "3.3 V \u00b1 2 %, 2 A", "Brown-out design floor 3.00 V (measured V_min 3.293 V)"],
        ["+3V0_MIC / +1V8", "internal", "3.0 V / 1.8 V, \u2264 300 mA", "Mic noise 4 \u00b5Vrms (10 Hz\u2013100 kHz)"],
        ["RGB, buzzer, OLED", "out", "Single-wire / PWM 2.7 kHz / I\u00b2C", "Buzzer coil current \u2264 320 mA peak (8 \u03a9), 200 mA typical"],
        ["BLE antenna", "radio", "2.4 GHz, \u2264 +9 dBm", "Antenna keep-out 6.5 mm, board edge"],
        ["Environment", "\u2013", "Indoor clinical use 10\u201340 \u00b0C, 20\u201385 % RH non-condensing", "Simulations at 27 \u00b0C; charger Tj \u2248 68 \u00b0C at 25 \u00b0C ambient"]]
d.table(rows, [3.0, 1.8, 6.2, 6.2], caption="Hardware interfaces and operating conditions", size=8)

d.new_section(True)
d.h2("2.2  Circuit design")
d.image(A + r"\fig13_1_power_circuit.png", caption="Fig. 13-1  Power-stage circuit with component values (editable: task13_circuit_wiring_screens.drawio, page 1).", max_h_cm=14.6)
d.image(A + r"\fig13_2_interface_wiring.png", caption="Fig. 13-2  ESP32-S3 interface wiring with module pad numbers (editable: page 2).", max_h_cm=14.6)

d.h2("2.3  Net-by-net wiring (netlist_revA1.csv)")
rows = [["Net", "Nodes"]] + [[n, nodes] for n, nodes in T.NETS]
d.table(rows, [5.2, 20.4], caption="Netlist (reference designators as in the BOM)", size=7.8)

d.h2("2.4  Pin mapping (pinmap_esp32s3.csv)")
rows = [["Function", "Net", "GPIO", "Pad", "Dir.", "Note"]] + [[str(x) for x in r] for r in T.PINMAP]
d.table(rows, [4.4, 3.0, 2.8, 1.5, 1.3, 12.6], caption="ESP32-S3 pin map", size=7.8)

d.h2("2.5  Component values and the calculations behind them")
rows = [["Item", "Formula and numbers", "Result", "Check"],
        ["Charge current (R8)", "I_CHG = K_ISET / R_ISET = 890 A\u03a9 / 1.13 k\u03a9", "0.79 A (0.39 C)", "\u2264 0.5 C for the 2000 mAh cell"],
        ["Input limit (R9)", "I_IN,max = K_ILIM / R_ILIM = 1600 A\u03a9 / 1.13 k\u03a9", "1.42 A", "0.15 A system + 0.79 A charge = 0.94 A < 1.42 A"],
        ["Charge time", "t \u2248 1.5 \u00b7 C / I_CHG = 1.5 \u00b7 2.0 Ah / 0.79 A", "3.8 h", "< 5 h safety timer (R10 = 49.9 k\u03a9)"],
        ["Charger dissipation", "P = (V_IN \u2212 V_BAT) \u00b7 I_CHG = (5 \u2212 3.87) V \u00b7 0.79 A; T_j = T_a + P \u00b7 \u03b8_JA (45 \u00b0C/W)", "0.89 W, T_j \u2248 65\u201368 \u00b0C", "< 125 \u00b0C"],
        ["Bulk capacitance", "\u0394V = \u0394I \u00b7 (ESR + t_resp / C) = 0.45 A \u00b7 (12 m\u03a9 + 2 \u00b5s / 470 \u00b5F)", "7 mV \u2192 V_min 3.293 V", "LTspice 3.2931 V; > 3.00 V"],
        ["Buck-boost inductor L1", "1.5 \u00b5H, I_sat 2.4 A (XFL4020-152), peak switch current < 2 A", "1.5 \u00b5H", "Per TPS63021 datasheet recommendation"],
        ["I\u00b2C pull-ups R1, R2", "t_r = 0.8473 \u00b7 R \u00b7 C = 0.8473 \u00b7 4.7 k\u03a9 \u00b7 150 pF; R_min = (3.3 \u2212 0.4) V / 3 mA", "t_r = 597 ns; window 967\u20137868 \u03a9", "LTspice 598 ns; \u2264 1000 ns (100 kHz)"],
        ["Buzzer gate network", "R5 = 100 \u03a9 with C_iss 630 pF \u2192 \u03c4 = 63 ns; R6 = 100 k\u03a9 keeps Q1 off during boot", "\u03c4 = 63 ns", "Gate edge \u226a 185 \u00b5s half-period"],
        ["Buzzer FET loss", "P = I\u00b2 \u00b7 R_ds(on) \u00b7 duty = (0.318 A)\u00b2 \u00b7 0.04 \u03a9 \u00b7 0.5 (8 \u03a9 coil, worst case)", "\u2248 2 mW (sim 1.1 mW avg)", "SOT-23 limit 200 mW"],
        ["Mic supply filtering", "PSRR 30\u201360 dB (pessimistic model) \u2192 0.33 mVpp at the mic pin; FB1 + 10 \u00b5F + 1 \u00b5F + 100 nF", "\u2212135.7 dBFS", "44.7 dB below \u221291 dBFS(A) floor"],
        ["TPS7A2030 headroom", "V_in \u2212 V_out = 3.3 \u2212 3.0 V; dropout \u2248 0.17 V at 200 mA", "300 mV vs 2 mV needed", "\u2713 (a 3.3 V part would have 0 mV)"],
        ["Button debounce", "R15 10 k\u03a9 \u00b7 C21 100 nF \u2192 \u03c4 = 1 ms (+ 30 ms firmware debounce)", "1 ms", "\u2713"],
        ["Fuel-gauge decoupling", "100 nF at VDD/CELL", "\u2013", "Per MAX17048 datasheet"]]
d.table(rows, [3.4, 11.0, 4.2, 7.0], caption="Component value calculations", size=7.8)

d.h2("2.6  Bill of materials (bom_revA1.csv)")
rows = [["Ref", "Part / MPN", "Value", "Package", "Qty", "Function", "Note"]] + [[str(x) for x in r] for r in T.BOM]
d.table(rows, [1.9, 5.2, 3.6, 2.7, 0.9, 6.2, 5.1], caption="BOM, Rev A.1", size=7.5)

d.new_section(False)
d.h2("2.7  Power needs")
rows = [["State", "ESP32-S3", "Sensors", "Audio + SD", "Rail average", "Duty (nominal)", "Source"],
        ["Deep sleep", "20 \u00b5A", "2 \u00b5A", "\u2013", "\u2248 40 \u00b5A", "20 %", "datasheets"],
        ["Idle / BLE advertising", "45 mA", "6 mA", "1 mA", "\u2248 55 mA", "70 %", "datasheets"],
        ["Capture + inference", "110 mA", "12 mA", "60 mA burst", "\u2248 150 mA", "10 %", "datasheets (to be measured)"],
        ["Alert (buzzer + RGB)", "\u2013", "\u2013", "\u2013", "\u2248 200 mA", "short bursts", "bench 04b: 100 mA avg coil + LED"],
        ["Charging", "\u2013", "\u2013", "\u2013", "+ 0.79 A from VBUS", "\u2248 3.8 h", "R8 = 1.13 k\u03a9"]]
d.table(rows, [3.4, 2.0, 1.8, 2.2, 2.6, 2.2, 3.5], caption="Operating-state currents", size=8)
rows = [["Quantity", "Value", "Basis"],
        ["Average rail current (10 / 70 / 20 %)", "53.5 mA", "pulmoscan_sim.py power_budget()"],
        ["Battery run-time, duty-cycled", "\u2248 34.5 h", "2000 mAh, 90 % DoD, buck-boost \u03b7 \u2248 93 %"],
        ["Battery run-time, continuous capture", "\u2248 13 h", "same model"],
        ["Energy per classification (L1 / B)", "185 mJ / 725 mJ", "Task 14 re-run with measured MMAC"],
        ["Peak rail step", "120 \u2192 520 mA in 500 ns edges", "LTspice test 01 load profile"],
        ["USB input budget", "1.42 A limit; 0.94 A used while charging + running", "R9, section 2.5"],
        ["Rail capacities", "+3V3 2 A; +3V0_MIC and +1V8 300 mA each", "Part ratings; mic needs \u2264 2 mA"]]
d.table(rows, [6.5, 5.2, 5.5], caption="Power summary", size=8)

d.h2("2.8  PCB plan")
d.image(A + r"\fig13_4_pcb_floorplan.png", caption="Fig. 13-4  PCB floorplan and keep-outs.", max_h_cm=10.5)
rows = [["Item", "Specification"],
        ["Board", "72 \u00d7 50 mm, 4 layers, 1.6 mm FR-4, ENIG, 0.1 mm / 0.1 mm min trace/space, 0.3 mm via; hand-held spot-check form factor"],
        ["Stack-up", "L1 signal + components / L2 solid GND / L3 power (+3V3, SYS, +3V0_MIC islands) + routing / L4 signal + J2 (bottom)"],
        ["Zones", "Power (left-bottom), acoustic (left-top, isolated), MCU (centre-right), sensors (right edge), storage (bottom-right), UI (centre-bottom) \u2013 Fig. 13-4"],
        ["Antenna", "ESP32 antenna end overhangs the top edge region: no copper, vias or parts in the 19 \u00d7 6.5 mm keep-out on all layers; keep \u2265 15 mm away from the LiPo and metal"],
        ["Acoustic path", "ICS-43434 bottom port aligned with the 3D-printed coupler through a foam gasket (~1 cm\u00b3 sealed cavity); mic PCB area decoupled by silicone grommets and slots; analog ground pour tied to system ground at a single point under U1"],
        ["Power layout", "U4, L1, C3\u2013C5 in a tight loop (< 10 mm\u00b2 area); C1 (470 \u00b5F) within 5 mm of the module 3V3 pads; U2 with thermal pad to a copper pour (0.9 W); U5 close to the mic with FB1 + caps on its output"],
        ["Digital routing", "I\u00b2S three signals \u2264 50 mm, adjacent, ground-referenced, series 33 \u03a9 optional at the ESP32 side; SPI to J2 \u2264 40 mm; USB D\u00b1 90 \u03a9 differential with ESD at the connector"],
        ["Connectors", "J1 USB-C (left edge), BT1 JST-PH, J2 microSD (bottom side), SWD/UART/JTAG test header, expansion header (IO16/17/18/21/41/42/47)"],
        ["Test points", ", ".join(f"{a}={b}" for a, b in T.TESTPOINTS)],
        ["Mechanical", "LiPo pocket 55 \u00d7 40 \u00d7 6 mm under the board; chestpiece boom on the top-left; finger cradle at the right edge; M2 mounting holes at the four corners"]]
d.table(rows, [3.2, 14.0], caption="PCB specification", size=8)

d.h2("2.9  Assembly and bring-up plan")
rows = [["Step", "Action", "Check / expected result", "Task 10 ID"],
        ["1", "Bare-board inspection; resistance GND\u2013+3V3, GND\u2013SYS, GND\u2013VBUS > 1 k\u03a9 (no shorts)", "No shorts", "\u2013"],
        ["2", "Reflow top side (paste, stencil 0.12 mm); hand-place M\u2011PSRAM module U1 last with hot air if not in reflow; reflow bottom J2", "Visual + AOI/microscope", "\u2013"],
        ["3", "Apply 5 V from a current-limited bench supply (200 mA) to VBUS without battery", "SYS \u2248 4.4\u20135 V; +3V3 = 3.30 V \u00b1 2 %; +3V0_MIC = 3.00 V; +1V8 = 1.80 V", "HM-1"],
        ["4", "Measure +3V3 ripple/dip with a scope on TP2 while the ESP32 runs a BLE advertising + SD write loop", "V_min > 3.00 V; ripple < 50 mVpp (simulated 6.4 mVpp)", "HM-1, HM-2"],
        ["5", "Connect LiPo (with PCM); measure charge current and TS behaviour", "I_CHG \u2248 0.79 A; /CHG low, /PGOOD low", "HM-8"],
        ["6", "Flash bootloader over USB (IO0 low at reset); read chip ID, PSRAM size", "8 MB PSRAM detected", "\u2013"],
        ["7", "I\u00b2C scan", "0x36, 0x57, 0x6A, (0x3C) present; rise time 598 ns \u00b1 15 %", "HM-9"],
        ["8", "Record 10 s of silence and 1 kHz tone through the sealed coupler", "Noise floor \u2264 \u221291 dBFS(A) + 6 dB; no 217 Hz buzz", "HM-3, HM-4, HM-5"],
        ["9", "Buzzer test at 2.7 kHz into the real transducer", "Q1 V_DS < 50 mV; coil current as simulated", "HM-10"],
        ["10", "Run inference benchmark on the compact model with a stored mel tensor", "t_infer per window < 0.9 s (budget 1.536 s \u2212 DSP)", "HM-12"]]
d.table(rows, [1.0, 7.4, 6.8, 2.0], caption="Assembly and bring-up sequence", size=8)

# ======================================================================================= 3
d.new_section(True)
d.h1("3  Software design")
d.h2("3.1  Screen map")
d.image(A + r"\fig13_3_screen_map.png", caption="Fig. 13-3  Screen map of the dashboard (S1\u2013S7) and the device (D1\u2013D7).", max_h_cm=13.0)
rows = [["Screen", "Components (file)", "API calls", "States / data shown", "Status"],
        ["S1 Home / upload", "UploadZone.jsx, Recorder.jsx, StatusBadge.jsx", "\u2013", "Idle, file chosen, recording", "Implemented"],
        ["S2 Analysing", "StatusBadge.jsx", "POST /api/visualize and /api/predict", "uploading, processing", "Implemented"],
        ["S3 Analysis result", "MetadataBar.jsx, WaveformPanel.jsx, SpectrogramPanel.jsx, PredictionPanel.jsx", "responses of the two calls", "waveform, RMS, centroid, MFCC, mel image, 4 sound + 7 diagnosis probabilities", "Implemented"],
        ["S4 Error / model pending", "App.jsx banner", "error body (400, 500, model_pending)", "message text", "Implemented"],
        ["S5 Session history", "new SessionList.jsx", "GET /api/sessions", "table by subject/date/status", "Proposed"],
        ["S6 Session detail + label", "new SessionDetail.jsx", "GET /api/sessions/{id}, PUT \u2026/label", "windows, probabilities, label form", "Proposed"],
        ["S7 Device / model", "new DevicePanel.jsx", "GET /api/models/active, /api/health", "model version, OTA state", "Proposed"],
        ["D1\u2013D7 device screens", "firmware ui_manager", "\u2013", "LED colours / OLED text per state (Fig. 12-3)", "Design"]]
d.table(rows, [3.3, 8.0, 5.2, 7.0, 2.1], caption="Screen specification", size=8)

d.new_section(False)
d.h2("3.2  Module design")
d.h3("Device firmware (ESP-IDF, C/C++, FreeRTOS) \u2013 design")
rows = [["Module", "Public interface (C)", "Task / priority", "Notes"],
        ["audio_capture", "`esp_err_t audio_start(void); size_t audio_read(int16_t *dst, size_t n, TickType_t to);`", "capture, prio 20, 4 kB stack", "I\u00b2S0 RX, 16 kHz, 32-bit slot \u2192 int16; DMA 6 \u00d7 1024 samples; 4 s ring in PSRAM"],
        ["dsp_filter", "`void bpf_filtfilt(const int16_t *in, float *out, size_t n);`", "analysis, prio 10", "4 SOS sections, forward then backward pass to match scipy filtfilt (zero phase); coefficients generated by scipy.signal.butter(4, [100, 2000], fs = 16000, output = \"sos\")"],
        ["features", "`void logmel_128x192(const float *pcm, int8_t *out);`", "analysis", "n_fft 2048, hop 256, 128 mel, 50\u20132000 Hz, power 2, dB re max, z-score, int8 quantise with model scale/zero-point; librosa centre padding replicated"],
        ["infer", "`esp_err_t infer_run(const int8_t *mel, float ps[4], float pd[7], uint32_t *t_us);`", "analysis", "TFLite-Micro, arena in PSRAM; reports latency for E-INF gate"],
        ["decision", "`result_t decide(const float ps[4], const float pd[7], const quality_t *q);`", "analysis", "average windows, class weights [0.8, 0.5, 2.0, 10.0], INVALID rule"],
        ["sensors", "`esp_err_t sensors_read(vitals_t *v); bool motion_ok(void);`", "sensor, prio 6, 25 Hz", "MAX30102 FIFO, LSM6DSO, MAX17048"],
        ["ui_manager", "`void ui_set_state(app_state_t s); void ui_result(const result_t *r);`", "ui, prio 5", "WS2812 via RMT, buzzer via LEDC, OLED I\u00b2C"],
        ["storage", "`esp_err_t sd_save_session(const session_t *s, const int16_t *pcm, size_t n);`", "storage, prio 4", "FATFS over SPI2; writes rec.wav + meta.json (sd_meta_example.json)"],
        ["ble_service", "`void ble_notify_result(const result_t *r); esp_err_t ble_offload(uint32_t sid);`", "ble, prio 6", "GATT profile in \u00a73.6; OTA via signed .tflite"],
        ["power_mgr", "`void pm_tick(void); soc_t pm_soc(void); bool pm_usb(void);`", "app, prio 8", "sleep/wake, low-battery thresholds, charger GPIOs"],
        ["app_fsm", "`void fsm_post(event_t e);`", "app, prio 8", "state machine of Fig. 12-3; single owner of state"]]
d.table(rows, [2.5, 6.4, 3.0, 5.3], caption="Firmware modules", size=7.8)
d.h3("Backend (Flask) \u2013 implemented in respiratory-dashboard/backend/app.py")
rows = [["Function", "Role"],
        ["`allowed_file(name)`, `load_audio(path)`", "validate extension; librosa.load @ 16 kHz"],
        ["`butterworth_filter(y, fs)`, `preprocess_for_model(y, sr)`", "4th-order band-pass 100\u20132000 Hz (filtfilt) \u2192 mel (n_fft 2048, hop 256, 128 mels, 50\u20132000 Hz) \u2192 z-score \u2192 pad/crop to TARGET_FRAMES"],
        ["`tta_augmentations(y, sr)`", "five variants: original, \u00d70.93, \u00d71.08, +noise (\u2248 35 dB SNR), +0.5 semitone"],
        ["`run_model(y, sr)`", "batched forward pass, mean softmax, multiply by THRESHOLD_WEIGHTS, sort with tuned class first"],
        ["`build_model()`, `get_model()`", "rebuild architecture and load weights lazily (model_pending when file missing)"],
        ["`compute_*` helpers, `audio_metadata`", "waveform, RMS, spectral centroid, ZCR, MFCC, mel/MFCC images (base64)"],
        ["`predict()`, `visualize()`, `health()`", "the three routes"]]
d.table(rows, [6.5, 10.7], caption="Backend functions", size=8)
d.callout("Configuration inconsistency found while documenting the backend",
          ["app.py sets TARGET_FRAMES = 126 and rebuilds the model with SE blocks (highres variant), whereas the adopted pipeline uses 192 frames and plain blocks (scripts/train_multitask.py, Sem 7 brief \u00a76). "
           "When the 192-frame (or compact) model is deployed, TARGET_FRAMES, build_model() and the weights file must be changed together; the table of constants in \u00a73.8 lists what must stay in sync."],
          fill="FFF4E5", border="C9772B")

d.h2("3.3  API design (api_spec.yaml)")
rows = [["Endpoint", "Request", "Response (200)", "Errors", "Status"],
        ["GET /api/health", "\u2013", "{status, model_ready, model_path, sound_classes[4], diagnosis_classes[7]}", "\u2013", "Implemented"],
        ["POST /api/predict", "multipart: file (.wav)", "{success, model_pending, top_prediction{disease, probability}, predictions[4], top_diagnosis{...}, diagnosis_predictions[7]}; or {success: true, model_pending: true, message}", "400 no/invalid file; 500 {error, trace}", "Implemented"],
        ["POST /api/visualize", "multipart: file (.wav)", "waveform, RMS envelope, spectral centroid, ZCR, MFCC mean/over time, mel + MFCC PNG (base64), metadata", "400, 500", "Implemented"],
        ["GET /api/sessions", "query: subject_code, device_id, from, to", "[{session_id, subject_code, started_at, status, p_normal \u2026 p_both, sound_label}]", "\u2013", "Proposed"],
        ["POST /api/sessions", "multipart: meta.json + rec.wav", "201 {session_id}", "400 schema; 409 duplicate sha256", "Proposed"],
        ["GET /api/sessions/{id}", "\u2013", "session + recordings + windows + predictions", "404", "Proposed"],
        ["PUT /api/sessions/{id}/label", "{sound_label, diagnosis_label, clinician_code}", "{label_id}", "400, 404", "Proposed"],
        ["GET /api/models/active", "\u2013", "model row (name, version, size_kb, mmac, icbhi_official)", "404", "Proposed"]]
d.table(rows, [3.4, 3.2, 7.2, 2.2, 1.6], caption="REST API", size=7.8)
d.p("**Example response of the implemented /api/predict** (field names exactly as returned by app.py):", keep=True)
d.p('{ "success": true, "model_pending": false, "top_prediction": {"disease": "Normal", "probability": 0.6125}, "predictions": [{"disease": "Normal", "probability": 0.6125}, \u2026], '
    '"top_diagnosis": {"disease": "COPD", "probability": 0.74}, "diagnosis_predictions": [{"disease": "COPD", "probability": 0.74}, \u2026] }', size=8.5, italic=True)

d.h2("3.4  Database schema and alternate storage design")
d.p("The implemented system needs no database (files only, see Task 12 Fig. 12-7a). For the clinic workflow \u2013 history, clinician labels and the fine-tuning corpus \u2013 I propose **SQLite 3** (single file, no server, runs on the backend PC and in a phone app). "
    "The full DDL is in design_files/schema_sessions.sql; the tables and keys are summarised here.")
rows = [["Table", "Primary key", "Foreign keys", "Key columns", "Index"],
        ["model", "model_id", "\u2013", "name, version (unique), params, size_kb, mmac, icbhi_official, macro_score", "\u2013"],
        ["device", "device_id", "model_id", "hw_rev, fw_version, registered_at", "\u2013"],
        ["session", "session_id", "device_id", "subject_code (pseudonym), started_at, battery_pct, spo2_pct, hr_bpm, resp_rate_bpm, motion_ok, status", "(device_id, started_at); subject_code"],
        ["recording", "recording_id", "session_id", "wav_path, sha256, fs_hz, duration_s, n_windows", "\u2013"],
        ["window", "window_id", "recording_id", "idx, start_ms, rms_dbfs, clip_pct, quality_ok", "unique (recording_id, idx)"],
        ["prediction", "pred_id", "window_id, model_id", "p_normal, p_crackle, p_wheeze, p_both, top_class, latency_ms", "window_id"],
        ["diagnosis_pred", "(pred_id, diagnosis_class)", "pred_id", "probability (7 rows per prediction)", "\u2013"],
        ["label", "label_id", "session_id", "clinician_code, sound_label 0\u20133, diagnosis_label 0\u20136, labelled_at", "\u2013"]]
d.table(rows, [2.6, 3.0, 2.8, 7.2, 2.2], caption="Tables", size=8)
d.p("**Alternate storage on the device** (no SQL on the ESP32): one folder per session on the SD card containing `rec.wav` (16 kHz mono int16) and `meta.json`, plus `sync.idx` listing sessions not yet offloaded. "
    "The dashboard imports these folders into SQLite (idempotent on sha256). Example meta.json: design_files/sd_meta_example.json. Retention: sessions are kept until the card is 90 % full, oldest synced first.")
d.p("**Privacy:** no names or birth dates anywhere; `subject_code` is assigned by the clinician; WAV files are linked to labels only through that code.")

d.h2("3.5  BLE profile")
rows = [["Characteristic", "Properties", "Payload", "Use"],
        ["Device info (read)", "read", "hw_rev, fw, model_ver, device_id (UTF-8)", "pairing screen S7"],
        ["Result (notify)", "notify", "session id, class (1 B), probabilities (4 \u00d7 uint8), confidence, SpO\u2082, HR, battery", "result display on phone / dashboard"],
        ["Control (write)", "write", "opcodes: START_CAPTURE, SYNC_BEGIN, SET_LABEL(session, class), TIME_SYNC", "remote start, labelling"],
        ["Transfer (indicate)", "indicate + ACK write", "244-byte chunks with sequence number + CRC16", "WAV offload (est. 50 kB/s)"],
        ["OTA (write)", "write without response", "signed .tflite blocks, then COMMIT with SHA-256", "model update; rollback to previous model if self-test fails"]]
d.table(rows, [3.4, 2.8, 8.2, 3.0], caption="GATT characteristics (UUIDs to be allocated)", size=8)

d.h2("3.6  Configuration constants that must stay in sync")
rows = [["Constant", "Training (scripts/ + src/)", "Backend (app.py)", "Firmware (design)"],
        ["Sample rate", "16 kHz", "16 kHz", "16 kHz"],
        ["Band-pass", "Butterworth 4, 100\u20132000 Hz, filtfilt", "same", "SOS, forward-backward"],
        ["Mel", "n_fft 2048, hop 256, 128 mels, 50\u20132000 Hz, power 2", "same", "same"],
        ["Frames", "63 (Sem 6) \u2192 192 (Sem 7, adopted)", "**126** (to update)", "192"],
        ["Class weights", "\u2013", "[0.8, 0.5, 2.0, 10.0] (tuned on validation)", "same; re-tune on a train-derived hold-out"],
        ["Architecture", "plain 4-block CNN, 522,763 params", "SE-block variant (to update)", "compact variant L1 (131,851 params, 88.5 MMAC) pending training"]]
d.table(rows, [3.2, 7.0, 5.8, 6.1], caption="Parameters shared between components", size=8)

d.h2("3.7  Requirements traceability")
rows = [["Requirement", "Design element", "Verified by"],
        ["Classify 4 sound classes + 7 diagnoses", "infer + decision; backend run_model", "Task 14 PoC B/C; Task 10 SM-1\u2026SM-4"],
        ["Result < 2 s per window", "L1 compact model; infer latency gate E-INF", "Task 10 HM-12; Task 14 \u00a73.2"],
        ["Run from battery \u2265 8 h of active use", "TPS63021, 2000 mAh, duty cycling", "Task 14 analytical model; Task 10 HM-7"],
        ["Contact-stethoscope audio path", "coupler + ICS-43434, isolated mount", "Task 10 HM-6"],
        ["No data leakage between splits", "patient_id split, assertions", "Task 10 SM-5"],
        ["Build an on-device corpus", "SD sessions + labels table", "Task 12 Fig. 12-7"],
        ["Safe charging while running", "BQ24074 power-path, R8/R9/R10", "Task 10 HM-8"]]
d.table(rows, [6.0, 6.6, 4.6], caption="Traceability", size=8)

d.h1("4  Files delivered")
d.bullets(["**design_files/** pinmap_esp32s3.csv, bom_revA1.csv, netlist_revA1.csv, schema_sessions.sql, api_spec.yaml (OpenAPI 3), sd_meta_example.json, task13_circuit_wiring_screens.drawio (3 pages).",
           "**assets/** fig13_1\u2026fig13_4 (PNG + PDF).  **source/** t13_data.py (single source of truth for the CSV/SQL/YAML), t13_figures.py, t13_doc.py.",
           "Not yet produced (next steps): KiCad schematic/PCB from this netlist, firmware skeleton, SessionList/SessionDetail React components."])
d.save(EX + r"\Task13_Implementation_Ready_Design_Files.docx")
print("saved task 13")
