"""ESP32 proof-of-concept technical report (Word + PDF).
Numbers come from the files on disk: backend/captures/*.wav, logs/poc/hr_comparison.csv and the source tree.
usage:  python t_poc_figs.py   (figures)   then   python t_poc_report.py"""
import csv
import glob
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from t20_31_common import *   # noqa  (Doc, EX, ROOT, BACKEND, FRONT, add_toc, loc ...)
from docx.shared import Pt, Cm, RGBColor
from docx_lib import GREY, NAVY, STUDENT, PROJECT, INSTITUTE, GROUP

FW = r"D:\LY_Project_hardware\poc_firmware"
SKETCH = FW + r"\pulmoscan_usb\pulmoscan_usb.ino"
FIG = EX + r"\assets\poc"
DATE = "17 November 2026"
OUT = "PulmoScan_ESP32_PoC_Technical_Report.docx"


# ------------------------------------------------------------------------------------------------ numbers from the data
def hr_stats():
    rows = [r for r in csv.DictReader(open(EX + r"\logs\poc\hr_comparison.csv")) if r["kind"] == "TRIAL"]
    t = np.array([float(r["true_bpm"]) for r in rows]); nz = np.array([float(r["noise"]) for r in rows])
    o = np.array([float(r["old"]) for r in rows]); n = np.array([float(r["new"]) for r in rows])
    s = {"trials": len(rows), "old_ok": 100 * np.mean(np.abs(o - t) <= 5), "new_ok": 100 * np.mean(np.abs(n - t) <= 5),
         "new_rej": 100 * np.mean(n < 0)}
    for L in (0.05, 0.15, 0.30):
        m = nz == L
        s[f"new_ok_{L}"] = 100 * np.mean(np.abs(n[m] - t[m]) <= 5)
        m88 = m & (t == 88)
        s[f"old88_{L}"] = float(np.median(o[m88][o[m88] > 0])); s[f"new88_{L}"] = float(np.median(n[m88][n[m88] > 0]))
    ok = n > 0
    s["new_bias"] = float(np.median(n[ok] - t[ok])); s["old_min"] = float(np.min(o[o > 0])); s["old_max"] = float(o.max())
    return s


def capture_stats():
    files = sorted(glob.glob(BACKEND + r"\captures\*.wav"))
    rows = []
    for f in files:
        w = wave.open(f); x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float); w.close()
        d = x - x.mean()
        rows.append({"file": os.path.basename(f), "sec": len(x) / 16000.0, "rms": float(np.sqrt(np.mean(d ** 2))), "pk": float(np.abs(x).max()),
                     "distinct": int(len(np.unique(x))), "zero": float(np.mean(x == 0))})
    return rows


FIG_ARCH, FIG_WIRING, FIG_FW, FIG_FRAME, FIG_SEQ, FIG_UI, FIG_HR, FIG_MIC = range(1, 9)
TAB_PIN = 5
HR = hr_stats()
CAP = capture_stats()
BAD = [c for c in CAP if c["zero"] > 0.5]
GOOD = [c for c in CAP if c["zero"] <= 0.5]
CLIPPED = [c for c in GOOD if c["pk"] >= 32000]
FAULTY = BAD[0]


def lines(*paths):
    return sum(loc(p) for p in paths)


# ------------------------------------------------------------------------------------------------ document class
class RDoc(Doc):
    def __init__(self):
        super().__init__("PoC", "ESP32 Proof of Concept", margins_cm=2.0, base_pt=10.5)
        hp = self.d.sections[0].header.paragraphs[0]
        for r_ in hp.runs[:-1]:
            r_.text = ""
        hp.runs[-1].text = "PulmoScan  |  ESP32 Proof-of-Concept Technical Report  |  " + STUDENT
        self.nf = 0
        self.nt = 0

    def fig(self, name, caption, width_cm=None, max_h_cm=None, expect=None):
        self.nf += 1
        assert expect is None or expect == self.nf, (name, self.nf)
        self.image(os.path.join(FIG, name), width_cm=width_cm, caption=f"Figure {self.nf}. {caption}", max_h_cm=max_h_cm)
        return self.nf

    def num(self, items):
        """numbered list that restarts at 1 for every call (the stock 'List Number' style keeps counting across lists)"""
        for i, t in enumerate(items, 1):
            para = self.d.add_paragraph()
            pf = para.paragraph_format
            pf.left_indent = Cm(0.8)
            pf.first_line_indent = Cm(-0.8)
            pf.space_after = Pt(3)
            pf.tab_stops.add_tab_stop(Cm(0.8))
            self._runs(para, f"{i}.	" + t)

    def T(self, rows, widths, caption, expect=None, **kw):
        self.nt += 1
        assert expect is None or expect == self.nt, (caption, self.nt)
        cp = self.d.add_paragraph()
        r = cp.add_run(f"Table {self.nt}. {caption}")
        r.bold = True
        r.font.size = Pt(self.base - 1)
        r.font.color.rgb = NAVY
        cp.paragraph_format.keep_with_next = True
        cp.paragraph_format.space_after = Pt(2)
        cp.paragraph_format.space_before = Pt(4)
        return self.table(rows, widths_cm=widths, **kw)


d = RDoc()
W = d.usable_width_cm()
d.d.core_properties.author = "Somin Shah"
d.d.core_properties.title = "PulmoScan ESP32 Proof of Concept - Technical Report"

# ================================================================================================ cover
for _ in range(3):
    d.p("", after=14)
d.p("TECHNICAL REPORT", bold=True, size=11, color=GREY, after=2)
d.p("ESP32 Proof of Concept for Respiratory Sound and Vital-Sign Capture", bold=True, size=26, color=NAVY, after=6)
d.p("Live PPG, microphone and on-laptop CNN analysis over a single USB cable", size=14, color=GREY, after=16)
d.p(PROJECT, size=11, color=GREY, after=18)
d.table([["Field", "Detail"],
         ["Institution", INSTITUTE],
         ["Author", STUDENT],
         ["Project group", GROUP],
         ["Report date", DATE + "   (hardware work carried out 28 to 31 October 2026)"],
         ["Hardware", "ESP32 NodeMCU-32S (classic ESP32-D0WD-V3) · MAX30102 pulse-oximeter breakout · ICS-43434 I2S MEMS microphone"],
         ["Software", "Arduino firmware pulmoscan_usb.ino · Flask serial bridge (device_api.py) · React 'Live device' tab · existing PulmoScan CNN backend"],
         ["Status", "Proof of concept, working end to end on the bench. Research prototype, not a medical device."]],
        [3.4, W - 3.4], size=9.5, bold_first_col=True, zebra=False)
d.p("", after=10)
d.callout("Evidence labels used in this report",
          ["**Verified on hardware**: seen working on the author's board (from the author's reports and the saved capture files).",
           "**Verified in simulation / on a PC**: tested against a mock device, a PC-compiled copy of the firmware code, or synthetic signals.",
           "**Not verified**: written but not exercised, or no reference measurement was taken. Each such item is listed in section 11."],
          fill="EEF3FA", border="1F3A5F")
d.callout("Author's contribution (draft - edit so it matches exactly what you did, and add any disclosure your course requires)",
          ["Selected the sub-set of hardware for the proof of concept, wired the ESP32, MAX30102 and ICS-43434, and flashed the firmware.",
           "Diagnosed the board bring-up problems on the bench (boot loop, upload failures, wrong sketch, microphone channel), "
           "ran the captures and compared the heart rate against a smartwatch.",
           "The firmware, serial bridge, dashboard changes and this report were developed with an AI coding assistant (Claude Code) working under the author's direction; see section 14."],
          fill="FFF4B8", border="C9A100")
d.page_break()

# ================================================================================================ abstract + contents
d.h1("Abstract")
d.p("PulmoScan is a wearable respiratory-screening system: a stethoscope-style microphone and a pulse-oximeter feed a multitask convolutional "
    "neural network (CNN) that labels lung sounds (Normal, Crackle, Wheeze, Both) and estimates a diagnosis class. Until October 2026 the "
    "software stack had only ever been exercised against simulated sensors. This report documents the first proof of concept (PoC) in which "
    "**real sensors feed the real software**, using only three parts of the full hardware list: an ESP32 development board, a MAX30102 PPG sensor "
    "and an ICS-43434 digital microphone.")
d.p("The ESP32 samples the microphone at 16 kHz and the PPG sensor at 100 samples per second and streams both, with a heart-rate and SpO\u2082 estimate, "
    "to a laptop over USB. A Flask bridge decodes the stream; a new **Live device** tab in the existing React dashboard shows the signals in real time "
    "and, on request, records a 3, 6 or 10 s microphone clip that is analysed by the unchanged PulmoScan pipeline (waveform, spectrogram, CNN). "
    "Clips can be saved to the dashboard's Sessions store for labelling.")
d.p("The report covers the design decisions (including the change from Wi-Fi to a wired link), the hardware, firmware, wire protocol, laptop software and dashboard, "
    "the test evidence, and a candid log of the seven problems met during bring-up and how each was resolved. It also states what is not yet proven: "
    "SpO\u2082 is uncalibrated, heart rate has not been validated against a reference beyond a spot check, and the CNN has not been evaluated on audio from this microphone.")
d.table([["Outcome", "Result"],
         ["Live PPG and microphone level on the dashboard", "Working on hardware (250 ms refresh)"],
         ["Heart rate", f"Replaced a peak counter that read ~{HR['old88_0.15']:.0f} BPM for a true 88 BPM with an autocorrelation method "
                        f"(synthetic test: {HR['new_ok']:.0f} % of {HR['trials']} readings within 5 BPM versus {HR['old_ok']:.0f} %)"],
         ["Microphone clip capture", f"Working; {len(GOOD)} usable clips of 6 s saved after the channel fix; transport loss is retried automatically"],
         ["Clip to CNN result on the dashboard", "Working end to end on hardware (confirmed by the author)"],
         ["Save clip as a labelled session", "Implemented; verified through the session store with a real clip; button path build-checked"]],
        [6.2, W - 6.2], size=9.5, bold_first_col=True, caption=None)
d.p("**Contents**", after=2)
add_toc(d, "1-1")

# ================================================================================================ 1 introduction
d.h1("1. Introduction").paragraph_format.page_break_before = True
d.h2("1.1 Background")
d.p("The PulmoScan project aims to detect respiratory disorders from chest-auscultation audio. The machine-learning side is a four-block multitask CNN "
    "trained on the ICBHI 2017 respiratory sound database [2]: one output head classifies sound type (Normal, Crackle, Wheeze, Both) and a second head "
    "estimates one of seven diagnosis classes. The planned product is a battery-powered wearable built around an ESP32-S3 with an ICS-43434 microphone, "
    "a MAX30102 PPG sensor, a microSD card and a status LED.")
d.p("The earlier course tasks (hardware architecture, firmware core, backend and session store, integration, enclosure) were developed and verified against a "
    "hardware-abstraction layer that simulates the sensors. No physical sensor was connected to that software. The proof of concept in this report closes that gap "
    "at the smallest possible cost: it needs one development board and two sensor breakouts, and it reuses the dashboard and CNN backend that already exist.")
d.h2("1.2 Objectives")
d.num([
    "Show **live signals** from the MAX30102 (PPG, heart rate, SpO\u2082) and the ICS-43434 (sound level) on the existing PulmoScan dashboard.",
    "Record a short **audio clip** from the microphone in the format the CNN pipeline expects (16 kHz, 16-bit, mono) and analyse it with the existing backend.",
    "Run the neural network **on the laptop**, not on the ESP32, because the model does not fit the proof-of-concept board.",
    "Use **one USB cable** for power, programming and data.",
    "Store captured clips with a subject code and vitals in the existing **Sessions** database so that they can be labelled and exported.",
    "Document the work, including what went wrong and what is not yet verified."])
d.h2("1.3 Scope")
d.T([["In scope", "Out of scope (and why)"],
     ["ESP32 dev board, MAX30102, ICS-43434, USB cable", "ESP32-S3 wearable PCB, battery, microSD, LED, buzzer, enclosure (parts not used in the PoC)"],
     ["Sensor acquisition, HR and SpO\u2082 estimates, clip recording", "On-device CNN inference (the int8 model needs ~960 kB of tensor arena; the board has no PSRAM)"],
     ["USB serial protocol, Flask bridge, React Live tab, Save as session", "Wi-Fi/Bluetooth transport (built first, then dropped; see 2.2)"],
     ["Bench verification and bring-up log", "Clinical validation, calibration of SpO\u2082, accuracy study of the CNN on this microphone"]],
    [W / 2, W / 2], "Scope of the proof of concept.")
d.h2("1.4 How to read this report")
d.p("Sections 2 to 8 describe the system top-down: decisions, hardware, firmware, protocol, laptop software, dashboard and the machine-learning path. "
    "Section 9 gives the test evidence and section 10 the bring-up log. Section 11 collects results and limitations, section 12 future work. "
    "Appendices give the run instructions and the file inventory. Line counts and measurements are taken from the files in the repository; "
    "nothing in the tables was typed in from memory.")

# ================================================================================================ 2 requirements
d.h1("2. Requirements and design decisions")
d.p(f"Figure {FIG_ARCH} shows the system that resulted. Sensing is on the left; everything that needs computing power is on the laptop.")
d.fig("f1_architecture.png", "System architecture of the proof of concept.", width_cm=15.0, expect=FIG_ARCH)
d.h2("2.1 Requirements")
d.T([["ID", "Requirement", "How the design meets it"],
     ["R1", "Live view of PPG and microphone level with at most a few hundred ms delay", "100 sps PPG and 50 level values/s streamed continuously; dashboard polls every 250 ms"],
     ["R2", "Heart rate and SpO\u2082 estimate when a finger is on the sensor", "Port of the project's ratio-of-ratios SpO\u2082; autocorrelation heart rate (section 4.5)"],
     ["R3", "Clip in the CNN's input format", "16 kHz, int16, mono WAV built by the bridge; same top-16-of-24-bit conversion as the project firmware"],
     ["R4", "Reuse the existing analysis path unchanged", "The captured WAV is handed to the same function that handles an uploaded file"],
     ["R5", "One cable, no Wi-Fi set-up", "921 600 baud USB serial through the board's CP2102 bridge"],
     ["R6", "Keep clips with subject code and vitals", "POST to the existing /api/sessions endpoint; copy of every clip in backend/captures"],
     ["R7", "Fail visibly and recover where possible", "CRC per frame, resynchronising parser, clear error codes, automatic re-record on transport loss"]],
    [1.1, 6.6, W - 7.7], "Requirements and the design response.", size=9)
d.h2("2.2 Key design decisions")
d.T([["Decision", "Rationale", "Alternative rejected"],
     ["Run the CNN on the laptop", "Measured model B needs 346.9 MMAC per window, 534.5 kB int8 weights and ~960 kB of tensor arena; the classic ESP32 board has no PSRAM", "Port a TFLite-Micro model to the dev board (would need the S3 N16R8 module and a shrunken model)"],
     ["Wired USB link instead of a Wi-Fi hotspot", "The first version served a web page from the ESP32 over its own access point. The hotspot never appeared (the real cause was a boot loop, section 10.1), and a wire removes radio set-up, brown-out risk from the Wi-Fi transmitter and the need to join a network", "Router-based Wi-Fi with mDNS (kept in the repository as pulmoscan_web.ino, not used)"],
     ["Binary frames with CRC-8", "~33 kB/s must share one serial line with PPG and level data; text would use more bandwidth and give no integrity check", "ASCII/CSV lines (used only for the human-readable status when no dashboard is attached)"],
     ["Extend the existing dashboard", "Analyse tab, charts and Sessions already exist; the PoC adds one tab and one Flask blueprint", "A separate stand-alone viewer"],
     ["Firmware only senses and streams", "Keeps the PoC small enough to debug on the bench; all heavy processing and the model stay in Python", "Compute spectrograms on the ESP32"]],
    [3.2, 8.0, W - 11.2], "Design decisions.", size=9)
d.p("The Wi-Fi route is worth a note because it shaped the bring-up. The first sketch worked in simulation and compiled, but the board never showed a hotspot. "
    "Reading the board's boot text over the USB serial port showed the real cause: a corrupt partition table, so no sketch ever ran. The decision to move to USB "
    "was taken before this was known; it turned out to be the right design choice anyway, and the diagnosis transferred unchanged to the new firmware.")

# ================================================================================================ 3 hardware
d.h1("3. Hardware")
d.h2("3.1 Components")
d.T([["Part", "Role", "Key facts"],
     ["ESP32 NodeMCU-32S", "Controller, I2S master, I2C master, USB-serial bridge", "ESP32-D0WD-V3 revision v3.1, dual core 240 MHz, no PSRAM, CP2102 USB-UART bridge (enumerates as a COM port)"],
     ["MAX30102 breakout", "RED + IR photoplethysmography", "I2C address 0x57, part ID 0x15, 18-bit samples, 32-sample FIFO; used at 100 samples/s"],
     ["ICS-43434 breakout", "Digital MEMS microphone", "I2S output, 24-bit data in a 32-bit slot; L/R pin selects the left or right I2S slot"],
     ["USB micro-B cable", "Power, programming, data", "Must be a data cable; a charge-only or poor cable caused two of the bring-up failures"]],
    [3.4, 4.6, W - 8.0], "Parts used in the proof of concept.", size=9)
d.h2("3.2 Connections")
d.fig("f2_wiring.png", "Wiring of the proof of concept (classic ESP32 pin assignment).", width_cm=14.5, expect=FIG_WIRING)
d.T([["Signal", "ESP32 pin", "Connects to", "Note"],
     ["I2S bit clock (BCLK)", "GPIO26", "ICS-43434 SCK", "1.024 MHz = 16 000 x 64"],
     ["I2S word select (WS)", "GPIO25", "ICS-43434 WS", "16 kHz frame clock"],
     ["I2S data in", "GPIO33", "ICS-43434 SD", "Input-only pin is fine for an input"],
     ["Microphone slot select", "GND or 3V3", "ICS-43434 L/R", "Sketch constant MIC_SLOT_LEFT must match (section 10.3)"],
     ["I2C data (SDA)", "GPIO21", "MAX30102 SDA", "Default Wire pins"],
     ["I2C clock (SCL)", "GPIO22", "MAX30102 SCL", "Default Wire pins"],
     ["Supply", "3V3 and GND", "Both breakouts", "Powered from the USB bus through the board regulator"]],
    [4.3, 2.4, 3.6, W - 10.3], "Pin map for the classic ESP32. The sketch selects BCLK 4, WS 5, DIN 6, SDA 8, SCL 9 automatically on an ESP32-S3 (the project's Rev A.1 pins).", size=9, expect=TAB_PIN)
d.h2("3.3 Microphone interface")
d.p("The ICS-43434 is a 24-bit I2S microphone. The ESP32 generates the bit clock and word select and reads the data line. Two details matter in practice:")
d.bullets([
    "**Slot selection.** The microphone drives its data line only during its own channel's slot (left if L/R is on GND, right if on 3V3) and leaves the line "
    "high-impedance during the other slot. Reading the wrong slot returns a floating line, not silence. Section 10.3 shows exactly what that looks like in the data.",
    "**Clock and sample rate.** The datasheet defines a low-power mode for 6.25 to 18.75 kHz sampling and a high-performance mode for 23 to 51.6 kHz [1]. "
    "The PoC samples at 16 kHz (BCLK = 64 x fs = 1.024 MHz), inside the low-power band, matching the project's firmware and the CNN's training rate.",
    "**Level.** Levels are reported in dBFS relative to the 24-bit full scale of 2\u00b2\u00b3 counts. They are not sound-pressure levels; no acoustic calibration was done."])
d.h2("3.4 PPG sensor settings")
d.p("The MAX30102 is configured over I2C with raw register writes (no library): FIFO rollover enabled with no averaging, SpO\u2082 mode (RED + IR), 4096 nA ADC range, "
    "100 samples per second, 411 \u00b5s pulse width (18-bit resolution), and a LED current of 0x24 (about 7 mA, the project's value). A finger is declared present when the mean IR "
    "count over the 6 s window exceeds 20 000, the same threshold as the project's pulmo_logic.c. If the IR signal is too weak the sketch comment suggests raising the LED current to 0x3F (about 12 mA).")
d.h2("3.5 Power and USB behaviour")
d.p("Everything is powered from the USB bus. The bring-up (section 10) showed that this board is sensitive to the quality of the USB path: with a marginal cable the "
    "board dropped off the USB bus during a flash write, and flash contents read back inconsistently. A short data cable straight into a laptop port is the recommended set-up. "
    "The firmware has no special brown-out handling; a bulk capacitor on 3V3 or the USB supply is the suggested remedy if resets recur.")

# ================================================================================================ 4 firmware
d.h1("4. Firmware")
d.h2("4.1 Overview")
d.p(f"The firmware is a single Arduino sketch of {loc(SKETCH)} lines (pulmoscan_usb.ino) for the ESP32 Arduino core 3.x. It uses the new IDF 5 I2S driver "
    "(driver/i2s_std.h) and no external libraries. One FreeRTOS task (audioTask) services the microphone; the Arduino loop() services the PPG sensor, the host link and the "
    f"clip state machine. Figure {FIG_FW} shows the data flow.")
d.fig("f3_firmware.png", "Firmware structure: one audio task, one loop, two ring buffers and the serial link.", width_cm=15.0, expect=FIG_FW)
d.h2("4.2 Audio path")
d.p("The I2S peripheral runs as master in 32-bit Philips (standard) mode, mono, at 16 kHz, with DMA reads of 256 frames. audioTask discards the first 100 ms (microphone start-up "
    "settling) and then processes each 32-bit sample twice:")
d.bullets([
    "**Level meter.** The sample is shifted right by 8 to obtain the 24-bit value. Over each block of 320 samples (20 ms, giving 50 values per second) the task computes the "
    "mean-removed RMS and the peak amplitude and converts both to dBFS: 20 log\u2081\u2080(RMS / 2\u00b2\u00b3). The last 500 values (10 s) are kept in a ring that doubles as the send queue. "
    "A smoothed level over about 200 ms feeds the status frame.",
    "**Microphone health.** If the data line is constant over a block the microphone is declared 'no data'. This flag guards clip recording (status 1). It detects a stuck or "
    "disconnected line but not a floating line with random glitches, which is what the wrong-slot fault produced (section 10.3).",
    "**Clip samples.** While a clip is being recorded the sample is shifted right by 16, keeping the top 16 of the 24 bits, exactly as the project's hal_audio.c does. "
    "The int16 values go into a 16 384-sample ring (1 s) that loop() drains."])
d.h2("4.3 PPG acquisition")
d.p("loop() reads the MAX30102 write and read pointers, computes how many samples are waiting in the 32-deep FIFO, and reads each 6-byte RED + IR pair. Each pair is added to a 600-sample "
    "sliding window used for analysis and to a 600-sample send queue. Once per second the window is analysed for SpO\u2082 and heart rate (4.4, 4.5). "
    "If the sensor is absent or the part ID is wrong, the firmware prints the reason and continues with the microphone only.")
d.h2("4.4 SpO\u2082")
d.p("SpO\u2082 follows the project's pulmo_ppg_analyse(): the AC component of each channel is the RMS of the signal minus its 1 s moving average, the DC component is the window mean, "
    "and R = (AC_red / DC_red) / (AC_ir / DC_ir). The estimate is SpO\u2082 = 110 \u2212 25 R, limited to 70 to 100 %. This is the usual empirical straight line, **not calibrated** against a "
    "reference oximeter, so the dashboard labels the tile 'SpO\u2082 (uncalibrated)' and the value should be read as a trend indicator only.")
d.h2("4.5 Heart rate")
d.p(f"The first version copied the project's peak counter: take every local maximum of the detrended IR signal that lies more than 0.33 s after the previous one and average the intervals. "
    f"On the bench this read about 140 BPM for a resting heart rate of 88 BPM on a smartwatch. The cause is structural. A real pulse wave contains a secondary dicrotic bump after each beat, "
    f"and any noise ripple or lighting flicker adds more local maxima; the 0.33 s rule (a ceiling of 180 BPM) accepts all of them, so the count is biased high. "
    f"In the synthetic test of section 9 the old method returned between {HR['old_min']:.0f} and {HR['old_max']:.0f} BPM whatever the true rate.")
d.p("The replacement, hrAutocorr(), measures how regularly the waveform repeats instead of counting bumps:")
d.num([
    "Remove the baseline by subtracting a 1 s moving average from the IR window and smooth with a 50 ms (5-sample) average. This leaves 396 samples of the 600.",
    "Compute the normalised autocorrelation for lags of 33 to 150 samples (180 down to 40 BPM at 100 sps).",
    "Reject the window if the strongest correlation is below 0.4 (no clear rhythm: finger moving or poor contact); the dashboard then shows '--'.",
    "Take the shortest lag that is a local maximum and at least 85 % of the strongest, which avoids picking a multiple of the period.",
    "Refine the lag by parabolic interpolation and convert to BPM = 60 x fs / lag.",
    "A median of the last five one-per-second results is shown, and the history restarts whenever there is no valid reading."])
d.p("The routine is self-contained and bracketed by HR BEGIN / HR END markers in the sketch, so the identical text could be compiled and tested on a PC (section 9.2).")
d.h2("4.6 Clip recording state machine")
d.p("The host asks for a clip with the line CLIP n. The firmware clamps n to 8 000 to 176 000 samples (0.5 to 11 s) and runs a small state machine driven from loop() that never blocks:")
d.T([["Step", "Firmware action"],
     ["Start", "Refuse with CLIP_END status 3 if a clip is already running; with status 1 if the microphone has no data. Otherwise send CLIP_START (id, samples, rate), empty the ring and arm the capture counter."],
     ["Run", "audioTask copies samples into the ring while the counter is non-zero; clipPump() sends full 256-sample AUDIO frames (512 bytes) as soon as they exist and a shorter last frame at the end. Live PPG and level frames keep flowing."],
     ["Overflow", "If the ring is full the sample is counted as dropped and reported in CLIP_END; the backend rejects any clip with drops."],
     ["End", "CLIP_END carries status 0 (ok), 2 (timeout after n / 16 ms + 3 s), 3 (aborted by STOP or by the host disappearing), the sent count and the dropped count."]],
    [2.4, W - 2.4], "Clip recording state machine.", size=9)
d.h2("4.7 Streaming policy and build settings")
d.p("The firmware streams binary frames only while the host has sent a keep-alive line in the last 3 s. With no host attached it prints a readable status line every 2 s, so a Serial Monitor "
    "(set to 921 600 baud) can be used for wiring checks. loop() runs about every 2 ms.")
d.T([["Item", "Value"],
     ["Board / core", "ESP32 Dev Module (classic ESP32), esp32 by Espressif core 3.3.12, esptool v5.3.1"],
     ["Reliable upload settings", "Upload speed 115200, flash frequency 40 MHz, flash mode DIO, erase-all disabled; hold BOOT while 'Connecting...' is shown"],
     ["Serial", "921 600 baud, 8N1, TX buffer 2 048 bytes"],
     ["Image size for context", "The earlier Wi-Fi build was 1 017 452 bytes (77 % of the 1 310 720-byte app partition) with 100 240 bytes (30 %) of RAM; the size of the final no-Wi-Fi build was not recorded"]],
    [4.2, W - 4.2], "Build and upload settings.", size=9)

# ================================================================================================ 5 protocol
d.h1("5. Communication protocol")
d.h2("5.1 Frame format")
d.p("Everything from the device to the laptop is carried in binary frames, so that PPG, level, status and 16 kHz audio can share the serial line and a damaged frame can be detected and skipped.")
d.fig("f4_frame.png", "Frame layout. All multi-byte fields are little-endian.", width_cm=15.5, expect=FIG_FRAME)
d.T([["Type", "Name", "Payload", "Rate"],
     ["1", "PPG", "n x { RED u24, IR u24 }", "100 samples/s, batches of 10 or more"],
     ["2", "LEVEL", "n x { RMS x10 i16, peak x10 i16 } in dBFS", "50 values/s, batches of 5 or more"],
     ["3", "STATUS", "HR x10, SpO\u2082 x10, level x10 (i16), flags u8, uptime ms u32, reset reason u8", "1 per second"],
     ["4", "CLIP_START", "clip id u8, samples u32, rate u16", "once per clip"],
     ["5", "AUDIO", "clip id u8, offset u32 (in samples), up to 256 x int16", "62.5 frames/s during a clip"],
     ["6", "CLIP_END", "clip id u8, status u8, sent u32, dropped u32", "once per clip"]],
    [1.3, 2.6, W - 8.8, 4.9], "Device-to-host frames. STATUS flags: bit 0 finger, bit 1 PPG sensor present, bit 2 microphone has data, bit 3 clip recording.", size=9)
d.T([["Host command", "Meaning"],
     ["H", "Keep-alive. Streaming runs while one arrives at least every 3 s; the bridge sends one every second."],
     ["CLIP n", "Record n samples (8 000 to 176 000) and stream them as AUDIO frames."],
     ["STOP", "Abort a running clip."]],
    [3.2, W - 3.2], "Host-to-device commands (text lines ending in a newline).", size=9)
d.h2("5.2 Bandwidth budget")
d.T([["Stream", "Payload (B/s)", "Framing overhead (B/s)"],
     ["Audio, during a clip only (16 000 x 2 B)", "32 000", "688  (11 B per 512 B of samples)"],
     ["PPG (100 x 6 B)", "600", "up to 60"],
     ["Level (50 x 4 B)", "200", "up to 60"],
     ["Status", "12", "6"],
     ["Total while a clip records", "about 33.6 kB/s", "36 % of the 92.2 kB/s a 921 600 baud link can carry (10 bits per byte)"],
     ["Total otherwise", "about 0.9 kB/s", "1 %"]],
    [6.4, 3.4, W - 9.8], "Estimated serial load (computed from the frame definitions, not measured on the wire).", size=9)
d.h2("5.3 Robustness")
d.bullets([
    "**Integrity.** CRC-8 (polynomial 0x07, initial value 0) over type, length and payload. A frame with a bad CRC is discarded; the parser resumes at the next sync pair.",
    "**Resynchronisation.** The parser scans for A5 5A, validates the length against a maximum and the CRC, and on failure advances by one byte, so boot messages or a corrupted frame cost only that frame.",
    "**Cross-check.** The protocol block of the sketch (crc8, field packers, sendFrame) is compiled unchanged on a PC and its output is parsed by the Python parser: all fields, resynchronisation and CRC rejection were checked.",
    "**Known weakness.** The protocol has no sequence numbers or retransmission. A lost frame is detected by the clip length check and handled by re-recording (section 6.3); live data simply skips a sample batch."])

# ================================================================================================ 6 backend
d.h1("6. Laptop software: the serial bridge")
d.h2("6.1 Structure")
d.p(f"The bridge is a Flask blueprint, device_api.py ({loc(BACKEND + chr(92) + 'device_api.py')} lines), registered by app.py with two added lines. A daemon thread owns the serial port, "
    "parses frames and fills ring buffers under a lock; HTTP handlers only read those buffers, so a slow browser never blocks the serial reader.")
d.bullets([
    "**Port selection.** If exactly one USB-serial adapter is present (vendor IDs of Silicon Labs, WCH, FTDI or Espressif) it is chosen automatically; otherwise the dashboard offers a list. "
    "The environment variables PULMOSCAN_DEVICE_PORT and PULMOSCAN_BAUD override the choice.",
    "**Opening the port.** DTR and RTS are held low before opening so that the auto-reset circuit does not reboot the ESP32, and the driver's receive buffer is enlarged to 256 kB (section 6.3).",
    "**Keep-alive and recovery.** The thread sends H every second and reopens the port after two seconds if it is lost, reporting the reason (for example the port being held by the Arduino Serial Monitor)."])
d.T([["Endpoint", "Purpose"],
     ["GET /api/device/ports", "List serial ports with descriptions"],
     ["GET, PUT /api/device/config", "Current port, baud and connection state; choose or release a port (an empty port disconnects)"],
     ["GET /api/device/live?p=&a=", "New PPG samples and level values since the client's counters, plus the latest vitals (at most 200 PPG and 100 level values per call)"],
     ["GET /api/device/clip?sec=", "Record a clip of 1 to 11 s and return it as a WAV file"]],
    [5.4, W - 5.4], "Bridge endpoints.", size=9)
d.fig("f8_sequence.png", "Sequence of a 'Capture & analyse' action, followed by 'Save as session'.", width_cm=13.5, expect=FIG_SEQ)
d.h2("6.2 Error reporting")
d.T([["Code (HTTP)", "Meaning", "Typical cause"],
     ["no_port (502)", "No serial port selected", "Board not plugged in, or several adapters present"],
     ["device_unreachable (502)", "Port open but no frames, or the port could not be opened", "Wrong sketch, wrong baud, Serial Monitor open, charge-only cable"],
     ["mic_no_data (503)", "Microphone line is constant", "Wiring of SCK/WS/SD or the L/R pin"],
     ["short_clip (502)", "Clip incomplete after all attempts", "Frames lost on the cable or driver (6.3)"],
     ["capture_in_progress (409)", "Another recording is running", "Double click"],
     ["invalid_port (400)", "Port name not of the form COMn or /dev/ttyXXX", "Typing error"]],
    [4.2, 6.0, W - 10.2], "Error codes returned by the bridge.", size=9)
d.h2("6.3 Transport loss: finding and fixing a dropped frame")
d.p("After the first working captures the dashboard reported 'got 95 744 of 96 000 samples, 0 dropped on the ESP32 (status 0)'. The shortfall of 256 samples is exactly one audio frame, "
    "and the ESP32 had reported nothing dropped, so one frame was lost between the board and the Python program. The most likely cause is the Windows serial driver's small default receive buffer (a few kilobytes): "
    "if the Python reader thread is paused for about 100 ms, which can happen while the CNN or plotting runs in the same process, the driver silently discards bytes. This explanation is plausible and consistent with the symptom; "
    "it was not confirmed by instrumenting the driver.")
d.p("Two changes were made. The port is opened with a 256 kB receive buffer, and capture() now makes up to three attempts when the device reports status 0, nothing dropped, but fewer samples than requested. "
    "A simulated device that loses one frame on its first attempt now returns a complete clip after two attempts; if every attempt loses data the error text ends '... after 3 attempt(s)'. "
    "After the change the author confirmed that captures work. The price of a retry is one extra clip length of waiting.")
d.h2("6.4 Saved captures")
d.p(f"Every successful clip is also written to backend/captures/esp32_<date>_<time>.wav. This was added to diagnose the microphone fault and turned out to be generally useful: "
    f"the folder held {len(CAP)} clips at the time of writing and is the source of the data in sections 9 and 10.")

# ================================================================================================ 7 dashboard
d.h1("7. Dashboard")
d.h2("7.1 The Live device tab")
d.p(f"The React component LiveDevice.jsx ({loc(FRONT + chr(92) + 'components' + chr(92) + 'LiveDevice.jsx')} lines) adds a third tab next to Analyse and Sessions. Figure {FIG_UI} is a schematic of the layout "
    "(a drawing, not a screenshot).")
d.fig("f7_ui.png", "Schematic of the Live device tab.", width_cm=13.0, expect=FIG_UI)
d.bullets([
    "**Connection bar.** A port drop-down with Refresh and Connect/Disconnect, and a status pill (connecting, connected, offline). When offline, the page explains the usual causes.",
    "**Tiles.** Heart rate, SpO\u2082 (uncalibrated), finger present, microphone level in dBFS and microphone status. A value is shown as '--' when no valid reading exists.",
    "**Charts.** Canvas plots of the last 6 s of RED and IR PPG (each auto-scaled) and the last 10 s of microphone RMS and peak level. The page polls /api/device/live every 250 ms and never pauses, "
    "because the ESP32 keeps streaming while it records.",
    "**Capture & analyse.** Choose 3, 6 or 10 s and press the button. The button counts the recording progress, then the clip appears in an audio player and is sent through the existing "
    "/api/visualize and /api/predict calls. Results appear on the same tab, below the live view; the live charts keep running.",
    "**Save as session.** After a capture, a subject-code box (remembered in the browser, default S001) and a Save as session button appear."])
d.h2("7.2 Sessions")
d.p("The Sessions tab and its backend (session_api.py, session_store.py, export_labelled.py) predate the proof of concept. In the finished product the wearable uploads each recording with a "
    "meta.json; a clinician then labels the recording, and the labelled windows can be exported as a CSV manifest for fine-tuning the model. The PoC feeds this store through the same endpoint.")
d.T([["meta.json field", "Value written by Save as session"],
     ["schema, session", "1; 'poc' + timestamp (at most 24 characters)"],
     ["device_id, hw_rev, fw, model", "ESP32-POC, poc, usb-1, highres-laptop"],
     ["subject_code", "As typed (1 to 24 characters of letters, digits, '_', '.', '-')"],
     ["ts, status", "Time of saving (UTC); VALID"],
     ["fs, n_samples", "16 000; computed from the WAV size"],
     ["hr, spo2", "Vitals at the end of the recording, or null if there was no valid reading"],
     ["battery_pct, resp_rate", "null (no battery or respiration estimate in the PoC)"],
     ["motion_ok, windows", "true; empty list (no on-device per-window predictions: the CNN runs on the laptop)"]],
    [5.2, W - 5.2], "Metadata sent by the Save as session button.", size=9)
d.p("The store validates every field, refuses a recording whose SHA-256 matches one already stored (saving the same clip twice shows 'already imported'), and writes the WAV and the database rows atomically. "
    "Labels (sound type, diagnosis, clinician code) are then added in the Sessions tab.")

# ================================================================================================ 8 ML
d.h1("8. Machine-learning path")
d.p("The captured WAV takes the same route as any uploaded file. The backend (app.py) loads the audio, runs the following pipeline and returns two sets of probabilities:")
d.T([["Stage", "Setting in app.py"],
     ["Resample", "to 16 kHz if needed (clips from the ESP32 are already 16 kHz)"],
     ["Band-pass", "4th-order Butterworth, 100 to 2000 Hz, zero-phase (filtfilt)"],
     ["Mel spectrogram", "FFT 2048, hop 256, 128 mel bands, 50 to 2000 Hz, power 2, converted to dB and normalised to zero mean and unit variance"],
     ["Frames", "Exactly 126 time frames (padded with zeros or truncated); input tensor 128 x 126 x 1"],
     ["Test-time augmentation", "Five variants (original, time-stretch 0.93 and 1.08, light noise, +0.5 semitone) are passed in one batch and their softmax outputs averaged"],
     ["Decision", "Sound-class probabilities are multiplied by weights [Normal 0.8, Crackle 0.5, Wheeze 2.0, Both 10.0] before the arg-max; the diagnosis head (7 classes) is averaged without weights"],
     ["Weights", "highres_best.keras (6.4 MB) in the backend folder; the network is rebuilt in code and the weights loaded into it"]],
    [3.8, W - 3.8], "Inference pipeline used for uploaded and captured audio.", size=9)
d.h2("8.1 What this means for captured clips")
d.bullets([
    "**Only about the first 2 s are classified.** 126 frames at a hop of 256 samples and 16 kHz cover 126 x 256 / 16 000 = 2.0 s. Anything after that is truncated. A 6 s or 10 s capture therefore "
    "gives a longer waveform and spectrogram on screen, but the CNN sees only the first two seconds. The firmware's design window is 3.072 s (192 frames), a different model variant; the two have not been reconciled.",
    "**First predictions are a plumbing check.** The CNN was trained on ICBHI recordings made with clinical stethoscopes and microphones. The ICS-43434 on a breakout board has a different frequency response, "
    "noise floor and coupling to the chest, so predictions on its audio are untested. The PoC proves the path works, not that the answer is right.",
    "**Performance figures are not re-evaluated here.** The model's docstring quotes ICBHI scores; the project's earlier reports (Tasks 22 and 23) record unresolved differences between the quoted and the re-computed official scores. This report does not rely on any of them."])

# ================================================================================================ 9 verification
d.h1("9. Verification and test evidence")
d.h2("9.1 Test matrix")
d.T([["Area", "Method", "Result", "Level"],
     ["Firmware syntax", "xtensa g++ -fsyntax-only with the ESP32 core 3.3.12 include paths on the final sketch", "Compiles with no errors", "PC"],
     ["Protocol", "Sketch's PROTOCOL block compiled on a PC; output parsed by the Python FrameParser", "All fields, resync and CRC rejection correct", "PC"],
     ["Bridge + dashboard", "Mock ESP32 behind a socket:// port; Playwright drives Edge against the real React page", "Live rates, exact-length clip, live feed continues during a recording, port picker and disconnect", "Simulation"],
     ["Heart rate", f"{HR['trials']} synthetic IR windows (7 rates x 3 noise levels x 40) through the old and the new routine, new routine taken verbatim from the sketch", f"New: {HR['new_ok']:.0f} % within 5 BPM; old: {HR['old_ok']:.0f} %", "PC"],
     ["Capture retry", "Simulated device that loses one frame on attempt 1; and one that always loses data", "Clip returned after 2 attempts; clear error after 3", "Simulation"],
     ["Session store", "Real captured WAV and the exact metadata the button builds, into a temporary database", "Stored and read back; second save refused as duplicate", "PC"],
     ["Frontend build", "vite build", "Builds without errors", "PC"],
     ["Boot, USB stream, live view", "Flash to the board; observe Serial Monitor and dashboard", "Board ran 326 s without a reset (seen on the Wi-Fi build); USB build streams to the live dashboard", "Hardware"],
     ["Microphone audio", "Saved clips analysed (section 9.3)", "Real audio after the slot fix", "Hardware"],
     ["Heart rate vs watch", "Resting, seated, smartwatch as reference", "Was ~140 vs 88 BPM; author reports agreement after the fix; no numeric log kept", "Hardware (spot check)"],
     ["Capture, CNN result", "Press Capture & analyse; read the result panel", "Works end to end (author's confirmation)", "Hardware"]],
    [2.9, 6.0, 5.6, W - 14.5], "Test matrix.", size=8.6)
d.h2("9.2 Heart-rate algorithm test")
d.p(f"Each synthetic window is six seconds of IR signal at 100 sps: a pulse with a systolic peak and a dicrotic bump, 0.25 Hz baseline drift, Gaussian noise at three levels and an aliased 50 Hz flicker. "
    f"For a true 88 BPM at moderate noise the old routine's median output was {HR['old88_0.15']:.0f} BPM, the new one's {HR['new88_0.15']:.1f} BPM. "
    f"Across all {HR['trials']} windows the new routine had a median bias of {HR['new_bias']:+.1f} BPM and rejected {HR['new_rej']:.1f} % of windows as too irregular; "
    f"its share within 5 BPM was {HR['new_ok_0.05']:.0f} %, {HR['new_ok_0.15']:.0f} % and {HR['new_ok_0.3']:.0f} % at low, moderate and high noise (Figure {FIG_HR}).")
d.fig("f6_hr.png", "Old peak counter versus the autocorrelation routine on synthetic IR windows (from logs/poc/hr_comparison.csv).", width_cm=15.0, expect=FIG_HR)
d.p("This is a test of the algorithm on a model of the signal, not of the sensor: real fingertip PPG has motion artefacts, pressure effects and ambient-light leakage that the simulation does not include. "
    "It explains why the old routine failed and shows the new one is robust to the noise it models; it is not a measurement of accuracy on people.")
d.h2("9.3 Captured microphone clips")
d.T([["Property", f"Faulty clip ({FAULTY['file'][6:21]})", f"Working clips (n = {len(GOOD)})"],
     ["Share of samples exactly 0", f"{100 * FAULTY['zero']:.0f} %", f"{100 * min(c['zero'] for c in GOOD):.0f} to {100 * max(c['zero'] for c in GOOD):.0f} %"],
     ["Distinct sample values in 96 000", f"{FAULTY['distinct']}", f"{min(c['distinct'] for c in GOOD)} to {max(c['distinct'] for c in GOOD)}"],
     ["RMS after removing DC (int16 counts)", f"{FAULTY['rms']:.0f}", f"{min(c['rms'] for c in GOOD):.0f} to {max(c['rms'] for c in GOOD):.0f} (median {np.median([c['rms'] for c in GOOD]):.0f})"],
     ["Clips with a peak at or near full scale (\u2265 32 000)", "0 of 1", f"{len(CLIPPED)} of {len(GOOD)}"]],
    [6.4, 5.0, W - 11.4], "Statistics of the saved clips (computed from backend/captures).", size=9)
d.p(f"{len(CLIPPED)} of the working clips reach the int16 full-scale limit. The ICS-43434 has headroom to very high sound levels, so these peaks are most likely contact or handling transients "
    "(the microphone touching skin or a table) rather than genuine acoustic level. This was not investigated further; for auscultation the microphone should be coupled to the chest through a diaphragm or chamber and not touched directly.")

# ================================================================================================ 10 bring-up log
d.h1("10. Bring-up log: problems and resolutions")
d.p("Seven problems were met between the first flash and a working system. They are recorded in order because several had the same visible symptom (the board 'not connecting') but different causes.")
d.T([["#", "Symptom", "Evidence", "Cause", "Resolution"],
     ["1", "Wi-Fi hotspot not discoverable; later, dashboard 'not connecting'", "Boot text read from COM4 at 115200: 'partition 0 invalid magic number', repeating", "Corrupt partition table; no sketch ever ran", "Reflash with correct settings (10.1)"],
     ["2", "Uploads failing: 'Wrong boot mode (0x13)', 'serial data stream stopped', board vanished from USB", "esptool log; COM port missing in Windows", "BOOT button not held; marginal USB power or cable", "Hold BOOT, short data cable, 115200 upload, no erase-all"],
     ["3", "Upload stopped at 98.5 % and the port dropped", "esptool log: 'No more data to read from the serial port'", "Power or cable under flash-write current", "Retry on a better cable/port; no further occurrence reported"],
     ["4", "Serial Monitor showed lines ending 'clients 0'", "pulmoscan_usb.ino on disk was byte-identical to pulmoscan_web.ino", "The Wi-Fi sketch had been saved over the USB sketch", "Restored the USB sketch (10.2)"],
     ["5", "Recording played back as noise", f"{100 * FAULTY['zero']:.0f} % zeros, {FAULTY['distinct']} distinct values (Figure {FIG_MIC})", "Reading the wrong I2S slot (floating data line)", "MIC_SLOT_LEFT set to match L/R wiring (10.3)"],
     ["6", "Heart rate 140 BPM at rest versus 88 on a smartwatch", "Synthetic reproduction: old routine gives ~155 BPM", "Peak counter counts the dicrotic notch and noise", "Autocorrelation routine (4.5)"],
     ["7", "'got 95 744 of 96 000 samples, 0 dropped'", "Shortfall = one 256-sample frame; device reported none dropped", "Frame lost between USB driver and Python", "256 kB RX buffer and automatic retry (6.3)"]],
    [0.6, 3.6, 4.4, 4.1, W - 12.7], "Problems met during bring-up.", size=8.4)
d.h2("10.1 The boot loop and the upload failures (problems 1 to 3)")
d.p("The first sketch used Wi-Fi, and the hotspot never appeared. Instead of guessing at radio settings, the board's own boot text was read: with the serial port opened at 115200 baud and DTR/RTS held low, "
    "the ROM bootloader printed 'flash_parts: partition 0 invalid magic number ... Failed to verify partition table' on every restart, with a different garbage value each time (0x6d65, then 0xef65). "
    "A valid partition table starts with 0x50AA, so the flash content was damaged or being read unreliably. At 921 600 baud the same text looks like random bytes, which also explains why the "
    "USB dashboard saw no frames.")
d.p("Re-flashing was harder than expected. The esp32 core's esptool 5.3.1 could not put this board into download mode automatically ('Wrong boot mode detected (0x13)'), so the BOOT button had to be held while the tool printed 'Connecting...'. "
    "An erase-all upload then failed with 'Serial data stream stopped: possible serial noise or corruption', and for a while Windows no longer listed the CP210x device at all. Later an upload wrote the bootloader, "
    "partition table and boot_app0 (each verified by hash) and then stopped at 98.5 % of the application with the port lost. Because the same fault occurred with the sensors unplugged, "
    "the chip's supply was the main suspect, and the improvement that followed a better cable and port is consistent with that, though the exact cause was never isolated.")
d.h2("10.2 The wrong sketch (problem 4)")
d.p("After a successful flash the Serial Monitor showed lines such as '[  304s] mic NO DATA -180.0 dBFS | IR 0 finger no | HR -1 SpO2 -1 | clients 0'. The uptime proved the board was healthy. "
    "The 'clients' field belongs to the Wi-Fi sketch. A search showed that pulmoscan_usb.ino on disk had been replaced by a byte-identical copy of pulmoscan_web.ino (same size and content, saved later than the original). "
    "How it happened is not known; saving the open Wi-Fi tab over the USB file in the IDE would do it. The USB sketch was reconstructed from the record of its creation (there was no later edit to lose) and "
    "re-flashed. Lesson: keep sketches under version control; the dashboard folder is not a git repository and the firmware folder had no history to restore from.")
d.h2("10.3 The microphone that delivered nothing (problem 5)")
d.p(f"The first saved clip made the fault visible (Figure {FIG_MIC}a, c). Of its 96 000 samples, {100 * FAULTY['zero']:.0f} % were exactly 0 and nearly all the rest exactly \u22122 048, with {FAULTY['distinct']} distinct values in total. "
    "A real signal takes thousands of values and a coloured spectrum. A value of \u22122 048 after the shift by 16 means only the top five bits of the 32-bit word were ever set, the signature of a data line sampled "
    "while nobody drives it. The dashboard's 'mic OK' flag had stayed green because it only checks that the line is not constant.")
d.fig("f5_mic.png", "Microphone data before and after the I2S slot fix. (a), (c) the first capture; (b) a later capture; (d) average spectra.", width_cm=14.8, expect=FIG_MIC)
d.p(f"Switching the sketch constant MIC_SLOT_LEFT from true to false made the microphone deliver real audio (Figure {FIG_MIC}b, d: a continuous waveform and a spectrum with structure). "
    "The behaviour fits an L/R pin tied high, which places the microphone in the right slot; the exact wiring of that pin on the author's board was not inspected. "
    "A possible improvement is to have the firmware try both slots at start-up and choose the one with real signal.")
d.h2("10.4 Heart rate and frame loss (problems 6 and 7)")
d.p("These are described with their evidence in sections 4.5, 9.2 and 6.3. In both cases the diagnosis came from reproducing the symptom first (a synthetic signal for the heart rate, a simulated dropped frame for the transport) and "
    "then confirming that the change removed it, before asking the author to try it on the bench.")
d.h2("10.5 Lessons")
d.bullets([
    "Read the board's boot text early. Ten seconds with a serial reader separated a software problem from a corrupt flash.",
    "A health flag must test what can actually fail. 'Line not constant' did not catch a floating line; a spectral or value-spread check would.",
    "Make failures visible at the layer that sees them: the clip length check, CRC and error codes each paid for themselves.",
    "Reproduce before fixing: the synthetic heart-rate test and the simulated lost frame gave a pass/fail measure that did not depend on the hardware being on the desk.",
    "Control the physical layer: cable, port, BOOT button and file versions caused more delay than any algorithm."])

# ================================================================================================ 11 results and limitations
d.h1("11. Results and limitations")
d.h2("11.1 Objectives against outcome")
d.T([["Objective", "Outcome", "Evidence level"],
     ["1. Live signals on the dashboard", "Met", "Hardware"],
     ["2. 16 kHz clip analysed by the existing backend", "Met; only the first ~2 s reach the CNN (8.1)", "Hardware"],
     ["3. CNN on the laptop", "Met", "Hardware"],
     ["4. One USB cable", "Met", "Hardware"],
     ["5. Clips in the Sessions store", "Implemented; storage path verified, button not yet confirmed by the author", "PC (partly)"],
     ["6. Documentation including failures", "This report", "n/a"]],
    [7.0, W - 11.4, 4.4], "Objectives and outcomes.", size=9)
d.h2("11.2 Limitations and what is not verified")
d.bullets([
    "**SpO\u2082 is uncalibrated.** The straight-line formula was never compared with a reference oximeter. Treat the tile as a trend, not a measurement.",
    "**Heart rate is a spot check.** The synthetic test explains the fault and shows the fix works on a model of the signal. The only real-world comparison was a seated smartwatch reading; no numeric series was logged.",
    "**The CNN is untested on this microphone.** No labelled data was recorded with it; predictions are a demonstration of the path, not evidence of diagnostic accuracy.",
    "**Only about 2 s of each clip is classified** by the current backend (section 8.1).",
    "**Microphone level is not calibrated** and several clips contain full-scale transients; acoustic coupling to the chest has not been engineered.",
    "**Windows only.** Port handling, DTR/RTS behaviour and the receive-buffer change were exercised on the author's Windows machine with a CP210x bridge. Linux and macOS are untested.",
    "**No safety features.** The firmware has no brown-out handling, watchdog reporting or authentication; the backend runs in Flask debug mode listening on all interfaces, as in the original app, which is unsuitable outside a bench setting.",
    "**Not a medical device.** Nothing here has been assessed for clinical use."])

# ================================================================================================ 12 future work, 13 conclusion
d.h1("12. Future work")
d.num([
    "**Use the whole clip.** Slide the 126-frame window over a 6 to 10 s capture and average or vote, or retrain/export a 192-frame model to match the firmware's 3.072 s window.",
    "**Record labelled data with this hardware.** Use Save as session with a clinician label to collect recordings from the ICS-43434 and measure how the CNN behaves on them.",
    "**Validate heart rate and calibrate SpO\u2082.** Log a numeric comparison with a reference device and fit the SpO\u2082 curve against a reference oximeter.",
    "**Harden the microphone path.** Auto-select the I2S slot, add a spectral-spread health check, and design a stethoscope-style acoustic coupling.",
    "**Add sequence numbers and a cheap retransmit** for audio frames so a lost frame no longer costs a whole re-recording.",
    "**Move toward the product.** Port the sketch's pins to the ESP32-S3 board (already supported by the pin table), add the microSD session store and, if the model is shrunk, on-device inference.",
    "**Put the firmware and dashboard under version control** and add the heart-rate and protocol tests to an automated check."])
d.h1("13. Conclusion")
d.p("With one development board and two sensor breakouts the project now has a working live path from real sensors to the PulmoScan CNN: signals stream to the dashboard over a single USB cable, "
    "a microphone clip can be recorded and analysed on the laptop, and clips can be saved and labelled in the Sessions store. Seven bring-up problems, from a corrupt flash and a wrong file to a floating microphone line, "
    "a biased heart-rate algorithm and a lost serial frame, were diagnosed from evidence and fixed. The proof of concept demonstrates the architecture; it does not yet demonstrate clinical accuracy, "
    "and the main next steps are to use the full recording in the CNN and to collect labelled audio with this hardware.")

# ================================================================================================ 14 method
d.h1("14. Development method and disclosure")
d.p("The firmware, the serial bridge, the dashboard additions, the tests and this report were produced in an interactive session between the author and an AI coding assistant (Claude Code). "
    "The assistant wrote and edited the code and ran the PC-side tests; the author performed every action on the physical board (wiring, flashing, running captures, comparing with the smartwatch) "
    "and reported the results that shaped each fix. Statements about hardware behaviour in this report rest on those reports and on the saved capture files. "
    "The author should review the report, edit the contribution statement on the cover, and add any disclosure required by the course.")

# ================================================================================================ appendices
d.h1("Appendix A. Running the proof of concept")
d.num([
    "Install the esp32 core 3.x in the Arduino IDE. Open pulmoscan_usb.ino from d:\\LY_Project_hardware\\poc_firmware\\pulmoscan_usb. Check the settings at the top (MIC_SLOT_LEFT must match the L/R wiring).",
    f"Wire the parts as in Table {TAB_PIN} and Figure {FIG_WIRING}, using a short USB data cable straight into the laptop.",
    "Select the board 'ESP32 Dev Module', upload speed 115200, and upload; hold BOOT while 'Connecting...' is displayed if the upload cannot connect.",
    "Optional check: open the Serial Monitor at 921 600 baud. The banner '=== PulmoScan PoC (USB stream)' and a status line every 2 s should appear. Close the Serial Monitor afterwards.",
    "In respiratory-dashboard/backend run  pip install -r requirements.txt  (adds pyserial) and  python app.py. Keep highres_best.keras in the same folder and start the backend from that folder.",
    "In respiratory-dashboard/frontend run  npm install  and  npm run dev, then open http://localhost:3000.",
    "Open the Live device tab, choose the COM port if it was not picked automatically, wait for 'connected', place a finger on the MAX30102, and press Capture & analyse.",
    "Press Save as session, enter a subject code, and label the recording in the Sessions tab."])
d.h1("Appendix B. Troubleshooting guide")
d.p("Collected from the bring-up in section 10. Work down the list; the first rows are the commonest.", keep=True)
d.T([["Symptom", "Likely cause", "What to do"],
     ["Dashboard offline: 'cannot open COMn' or 'access denied'", "Another program holds the port (Arduino Serial Monitor or Plotter, another dashboard)", "Close it, or unplug and replug the board, then press Connect"],
     ["Offline: 'No data from COMn'", "Wrong sketch, wrong baud rate, charge-only cable", "Open the Serial Monitor at 921 600 baud: the banner '=== PulmoScan PoC (USB stream)' must appear and no line may contain 'clients'; use a data cable"],
     ["Upload: 'Wrong boot mode detected (0x13)'", "Board did not enter download mode", "Hold BOOT while 'Connecting......' is shown; release when 'Writing at' appears"],
     ["Upload stops partway; COM port vanishes", "USB power or cable marginal during flash writes", "Short data cable straight into the laptop, upload speed 115200, erase-all off, sensors unplugged; try a capacitor on 3V3"],
     ["Boot text repeats 'invalid magic number' / 'load partition table error'", "Flash or partition table corrupt", "Re-flash; confirm 'Hash of data verified' for the bootloader, partition table, boot_app0 and application"],
     ["Microphone status NO DATA", "SCK, WS or SD wiring; L/R pin floating", "Check the three signal wires and tie L/R firmly to GND or 3V3"],
     ["Microphone status OK but the clip is noise (about 95 % zero samples)", "Reading the wrong I2S slot", "Set MIC_SLOT_LEFT to the opposite value and re-upload; check where L/R is wired"],
     ["Heart rate shows '--'", "No finger, moving finger, weak IR signal", "Rest the fingertip lightly and still on the sensor; raise LED_CURRENT to 0x3F if the IR level stays low"],
     ["Heart rate or SpO₂ erratic", "Pressing too hard, motion, ambient light", "Light, steady contact; shade the sensor from room light"],
     ["'got X of N samples ... after 3 attempt(s)'", "Serial frames lost on the cable or driver", "Retry; shorter cable; close heavy programs; as a last resort use 460 800 baud in the sketch and PULMOSCAN_BAUD"],
     ["Result panel says model pending", "highres_best.keras not found", "Put the file in the backend folder and start the backend from that folder"],
     ["Save as session says 'already imported'", "The same WAV is already stored", "Capture a new clip"]],
    [5.0, 5.0, W - 10.0], "Symptoms, causes and remedies.", size=8.6)
d.h1("Appendix C. Firmware configuration constants")
import re as _re
_defs = {}
for _ln in open(SKETCH, encoding="utf-8"):
    _m = _re.match(r"\s*#define\s+(\w+)\s+(\(?[^/]+?\)?)\s*(?://\s*(.*))?$", _ln.rstrip())
    if _m and _m.group(1) in ("SERIAL_BAUD", "MIC_FS", "MIC_SLOT_LEFT", "MIC_CHUNK", "AUD_BLOCK", "AUD_RING", "MAX_ADDR", "PPG_FS", "PPG_N", "PPG_RING",
                              "LED_CURRENT", "FINGER_IR_MIN", "CLIP_MIN", "CLIP_MAX", "HOST_TIMEOUT_MS", "CAP_RING"):
        _defs[_m.group(1)] = (_m.group(2).strip(), (_m.group(3) or "").strip())
d.p("The settings block at the top of pulmoscan_usb.ino. The values below are read from the file as it stands when this report was generated.")
d.T([["Constant", "Value", "Meaning (from the source comment)"]] + [[k, v[0], v[1] or "-"] for k, v in _defs.items()],
    [3.8, 2.6, W - 6.4], "Configuration constants in the sketch.", size=8.6)
d.p("MIC_SLOT_LEFT is false in the author's working build; the comment text in the sketch ('L/R pin on GND -> left slot') describes the original wiring assumption and predates the fix in section 10.3.", size=9)
d.h1("Appendix D. File inventory")
inv = [["File", "Lines", "Role"],
       ["LY_Project_hardware/poc_firmware/pulmoscan_usb/pulmoscan_usb.ino", str(loc(SKETCH)), "Final firmware (USB stream)"],
       ["LY_Project_hardware/poc_firmware/pulmoscan_web/pulmoscan_web.ino", str(loc(FW + r"\pulmoscan_web\pulmoscan_web.ino")), "Superseded Wi-Fi version"],
       ["LY_Project_hardware/poc_firmware/pulmoscan_poc/pulmoscan_poc.ino", str(loc(FW + r"\pulmoscan_poc\pulmoscan_poc.ino")), "First serial-only sketch"],
       ["respiratory-dashboard/backend/device_api.py", str(loc(BACKEND + r"\device_api.py")), "Serial bridge blueprint"],
       ["respiratory-dashboard/frontend/src/components/LiveDevice.jsx", str(loc(FRONT + r"\components\LiveDevice.jsx")), "Live device tab"],
       ["respiratory-dashboard/frontend/src/components/LiveDevice.css", str(loc(FRONT + r"\components\LiveDevice.css")), "Live tab styles"],
       ["respiratory-dashboard/backend/app.py", str(loc(BACKEND + r"\app.py")), "Existing backend; two lines added to register the bridge"],
       ["respiratory-dashboard/backend/captures/", f"{len(CAP)} WAV", "Every captured clip"],
       ["excp_assignments/logs/poc/hr_comparison.csv", str(loc(EX + r"\logs\poc\hr_comparison.csv")), "Heart-rate test results"],
       ["excp_assignments/source/t_poc_figs.py, t_poc_report.py", str(lines(EX + r"\source\t_poc_figs.py", EX + r"\source\t_poc_report.py")), "Generators for this report's figures and text"]]
d.T(inv, [10.4, 1.6, W - 12.0], "Files produced or changed for the proof of concept.", size=8.6)
d.h1("References")
refs = [
    "[1] TDK InvenSense, 'Sampling frequency for ICS-43434' (support note) and ICS-43434 datasheet DS-000069. https://adm.invensense.tdk.com/sampling-frequency-ics-43434  (the note was read; the datasheet itself was not opened for this report).",
    "[2] B. M. Rocha et al., 'An open access database for the evaluation of respiratory sound classification algorithms,' Physiological Measurement, vol. 40, no. 3, 035001, 2019 (ICBHI 2017 database).",
    "[3] Espressif Systems, Arduino-ESP32 core documentation and ESP-IDF I2S standard-mode driver documentation.",
    "[4] Maxim Integrated (Analog Devices), MAX30102 high-sensitivity pulse oximeter and heart-rate sensor datasheet.",
    "[5] Espressif Systems, esptool troubleshooting guide. https://docs.espressif.com/projects/esptool/en/latest/troubleshooting.html",
    "[6] pySerial documentation (serial_for_url, set_buffer_size); Flask documentation.",
    "[7] Project documents: Tasks 11 to 31 in excp_assignments (architecture, firmware core, session store, integration)."]
for r_ in refs:
    d.p(r_, size=9, after=3)


# ================================================================================================ save + export with Word
def export(path):
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    pdf = os.path.splitext(path)[0] + ".pdf"
    try:
        doc = word.Documents.Open(path)
        doc.Fields.Update()
        for name, size in (("TOC 1", 10), ("TOC 2", 9.5)):      # compact entries so the contents fit under the abstract
            st = doc.Styles(name)
            st.ParagraphFormat.SpaceBefore = 0
            st.ParagraphFormat.SpaceAfter = 0
            st.Font.Size = size
        for toc in doc.TablesOfContents:
            toc.Update()
        doc.Save()
        doc.ExportAsFixedFormat(pdf, 17)
        n = doc.ComputeStatistics(2)
        doc.Close(False)
    finally:
        word.Quit()
    return pdf, n


if __name__ == "__main__":
    path = os.path.join(EX, OUT)
    d.save(path)
    pdf, n = export(path)
    print("saved", path, "->", pdf, n, "pages", round(os.path.getsize(pdf) / 1e6, 2), "MB")
