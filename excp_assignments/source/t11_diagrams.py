"""Task 11 - system architecture block diagrams (hardware, software, context). Outputs PNG/PDF + editable .drawio"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from diagram_lib import Diagram, save_drawio

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"
D = EX + r"\design_files"

# ============================================================== 11-1 hardware ====================================
h = Diagram("11-1 Hardware block diagram", 1560, 900, "Fig. 11-1  PulmoScan Rev A.1 - hardware system block diagram")
h.add("g_af", 20, 40, 530, 215, "ACOUSTIC FRONT END", "group", "audio")
h.add("g_se", 570, 40, 420, 215, "SENSORS  (I\u00b2C bus, 4.7 k\u03a9 pull-ups, 100 kHz)", "group", "sensor")
h.add("g_ui", 1010, 40, 530, 215, "USER INTERFACE / PHYSICAL OUTPUT", "group", "io")
h.add("g_cp", 20, 295, 1520, 215, "COMPUTE, STORAGE, COMMS", "group", "compute")
h.add("g_pw", 20, 545, 1520, 335, "POWER  (single 1S LiPo, USB-C charge, dynamic power-path)", "group", "power")
# acoustic
h.add("chest", 35, 95, 125, 70, "Chestpiece\n\u00d844 mm diaphragm\n100\u20131000 Hz tuned", "box", "audio", size=8.5)
h.add("coupl", 190, 95, 150, 70, "Silicone tube \u224840 mm\n+ sealed coupler\n~1 cm\u00b3 + foam gasket", "box", "audio", size=8.5)
h.add("mic", 370, 95, 165, 70, "ICS-43434 U8\n24-bit I\u00b2S MEMS mic\n(+ optional ref. mic U8b)", "box", "audio", size=8.5)
h.add("tag_mic", 370, 190, 165, 28, "\u25b2 +3V0_MIC (from U5)", "round", "power", size=8)
h.add("af_note", 35, 190, 300, 50, "silicone grommet mount \u00b7 analog GND pour,\nsingle-point tie under the module", "text", size=8, align="left")
h.link("chest", "coupl", "", ("r", "l"), style="dash", color="#3a8a3a")
h.link("coupl", "mic", "", ("r", "l"), style="dash", color="#3a8a3a")
# sensors
h.add("ppg", 580, 95, 125, 70, "MAX30102 U7\nSpO\u2082 / HR / PPG\n0x57 \u00b7 INT\u2192IO7", "box", "sensor", size=8.5)
h.add("imu", 715, 95, 125, 70, "LSM6DSO U9 (opt)\nmotion gating\n0x6A \u00b7 INT\u2192IO15", "box", "sensor", size=8.5)
h.add("gauge", 850, 95, 125, 70, "MAX17048 U3\nfuel gauge\n0x36 \u00b7 VBAT sense", "box", "sensor", size=8.5)
h.add("tag_ppg", 580, 190, 215, 28, "\u25b2 +1V8 core (U6) \u00b7 +3V3 VLED", "round", "power", size=8)
h.add("se_note", 805, 185, 175, 50, "finger cradle on side;\nbreakout pull-ups removed", "text", size=8)
# UI
h.add("rgb", 1030, 95, 105, 70, "WS2812B DS1\nRGB status LED\nIO48 + 100 \u03a9", "box", "io", size=8.5)
h.add("buz", 1150, 95, 135, 70, "Buzzer MK1\nlogic-level FET Q1\n(AO3400) + 1N4148W", "box", "io", size=8.5)
h.add("btn", 1300, 95, 100, 70, "Buttons\nCAP IO1\nMODE IO2", "box", "io", size=8.5)
h.add("oled", 1415, 95, 110, 70, "SSD1306 OLED\n128\u00d764 (opt)\nI\u00b2C 0x3C", "box", "io", size=8.5)
h.add("ui_note", 1030, 190, 495, 50, "Rev A.1 change: 2N7002 \u2192 logic-level FET (drop 1.44 V \u2192 16 mV into 8 \u03a9, see Task 14)", "text", size=8)
# compute
h.add("sd", 40, 350, 190, 110, "microSD J2 (SPI)\nraw 16 kHz WAV +\nJSON sensor snapshot\n\u2192 fine-tuning corpus", "db", "store", size=8.5)
h.add("mcu", 330, 340, 920, 130,
      "ESP32-S3-WROOM-1-N16R8  (U1)\n240 MHz Xtensa LX7 (128-bit SIMD, ESP-NN) \u00b7 512 kB SRAM \u00b7 8 MB octal PSRAM \u00b7 16 MB flash\n"
      "I\u00b2S RX \u00b7 I\u00b2C \u00b7 SPI \u00b7 LEDC PWM \u00b7 GPIO/RMT \u00b7 BLE 5 \u00b7 USB-OTG\n"
      "Firmware: capture \u2192 DSP \u2192 TFLite-Micro inference \u2192 UI / BLE / SD", "box", "compute", size=10, bold=True)
h.add("rf", 1290, 350, 230, 110, "Wireless + USB\nBLE 5 (PCB antenna,\nkeep-out) \u00b7 USB-C D\u00b1\nIO19/20 \u00b7 UART0 IO43/44", "box", "compute", size=8.5)


def mx(x):
    return (x - 330) / 920.0


h.link("mic", "mcu", "", ("b", "t"), style="bus", color="#3a8a3a", dp=mx(452.5))
h.link("ppg", "mcu", "", ("b", "t"), style="bus", color="#7b4aa0", dp=mx(642.5))
h.link("imu", "mcu", "", ("b", "t"), style="bus", color="#7b4aa0", dp=mx(777.5))
h.link("gauge", "mcu", "", ("b", "t"), style="bus", color="#7b4aa0", dp=mx(912.5))
h.link("mcu", "rgb", "", ("t", "b"), style="bus", color="#b09a1a", sp=mx(1082.5))
h.link("mcu", "buz", "", ("t", "b"), style="bus", color="#b09a1a", sp=mx(1217.5))
h.add("lab_i2s", 468, 268, 130, 20, "I\u00b2S BCLK/WS/DIN\n(IO4/5/6)", "text", size=8)
h.add("lab_i2c", 660, 268, 250, 20, "I\u00b2C SDA/SCL (IO8/IO9) + INT lines", "text", size=8)
h.add("lab_io", 1090, 268, 300, 20, "IO48 RGB \u00b7 IO14 BUZ_PWM \u00b7 IO1/2 buttons", "text", size=8)
h.link("mcu", "sd", "SPI IO10-13", ("l", "r"), style="bus", color="#666666", both=True, lpos=0.45, loff=(0, -10))
h.link("mcu", "rf", "", ("r", "l"), style="bus", color="#2a6db0", both=True)
# power
h.add("rail", 40, 585, 1480, 26, "+3V3 SYSTEM RAIL   (TPS63021 output \u00b7 470 \u00b5F polymer + 220 \u00b5F + 2\u00d722 \u00b5F + 100 nF at the module pins)", "box", "power", size=9, bold=True)
h.add("usb", 45, 660, 135, 70, "USB-C J1\n5 V in + data\nESD TPD4E05U06\n+ TVS SMAJ5.0A", "box", "power", size=8.5)
h.add("chg", 270, 660, 190, 80, "BQ24074 U2\n1.5 A power-path charger\nR_ISET = R_ILIM = 1.13 k\u03a9\n(0.79 A charge)", "box", "power", size=8.5)
h.add("bat", 540, 660, 160, 80, "LiPo BT1\n1S 3.7 V 2000 mAh\n+ protection (PCM)\nJST-PH", "box", "power", size=8.5)
h.add("bb", 770, 660, 190, 80, "TPS63021 U4\n2 A buck-boost\nfixed 3.3 V\nL1 1.5 \u00b5H shielded", "box", "power", size=8.5)
h.add("ldom", 1030, 660, 235, 80, "TPS7A2033 U5\n3.0 V low-noise LDO (4 \u00b5Vrms)\n\u2192 microphone only\n\u25bc +3V0_MIC", "box", "power", size=8.5)
h.add("ld18", 1285, 660, 230, 80, "MIC5504-1.8 U6\n1.8 V LDO (300 mA)\n\u2192 MAX30102 core\n\u25bc +1V8", "box", "power", size=8.5)
h.add("chg_note", 270, 790, 520, 50, "Charger status \u2192 CHG_STAT IO38, CHG_PG IO39 (open-drain, 100 k pull-ups)\nRAIL_EN IO40 (optional firmware power-down) \u00b7 VBAT sense \u2192 U3 (I\u00b2C)", "text", size=8, align="left")


def rx(x):
    return (x - 40) / 1480.0


h.link("usb", "chg", "VBUS 5 V", ("r", "l"), color="#c9772b", lpos=0.5, loff=(0, -10))
h.link("chg", "bat", "BAT", ("r", "l"), both=True, color="#c9772b", lpos=0.5, loff=(0, -10))
h.link("chg", "bb", "SYS 3.0\u20135.0 V", ("b", "b"), via=[(365, 770), (865, 770)], color="#c9772b", lpos=0.5, loff=(0, -9))
h.link("bb", "rail", "+3V3", ("t", "b"), color="#c9772b", dp=rx(865), lpos=0.5, loff=(20, 0))
h.link("rail", "ldom", "", ("b", "t"), color="#c9772b", sp=rx(1147.5))
h.link("rail", "ld18", "", ("b", "t"), color="#c9772b", sp=rx(1400))
h.link("rail", "mcu", "+3V3", ("t", "b"), color="#c9772b", sp=rx(790), lpos=0.4, loff=(20, 0))
h.add("legend", 1010, 770, 510, 100,
      "Legend\n\u2501\u2501 data bus (I\u00b2S / I\u00b2C / SPI / GPIO)     \u2504\u2504 acoustic path     \u2500\u25b6 power\nTags \u25b2 / \u25bc = rail distributed by net label (schematic convention)\nDashed groups = functional zones on the PCB", "note", size=8, align="left")
h.render(A + r"\fig11_1_hardware_block.png", A + r"\fig11_1_hardware_block.pdf")

# ============================================================== 11-2 software ====================================
s = Diagram("11-2 Software block diagram", 1600, 1000, "Fig. 11-2  PulmoScan - software architecture (device firmware, backend, dashboard, offline training)")
s.add("g_fw", 20, 45, 560, 905, "DEVICE FIRMWARE  (ESP32-S3, ESP-IDF / FreeRTOS)", "group", "compute")
s.add("g_be", 610, 45, 480, 520, "BACKEND SERVICE  (Flask API, Python 3)", "group", "sw")
s.add("g_ui", 610, 590, 480, 360, "USER INTERFACE  (React + Vite dashboard, browser)", "group", "audio")
s.add("g_ml", 1120, 45, 460, 905, "OFFLINE TRAINING + STORAGE  (Python / TensorFlow)", "group", "ml")
# firmware
s.add("cap", 40, 90, 250, 70, "I\u00b2S capture task\nDMA ring buffer 4 s\n16 kHz \u00b7 24-bit \u2192 int16", "box", "compute", size=8.5)
s.add("dsp", 40, 190, 250, 70, "DSP module\n4th-order Butterworth 100\u20132000 Hz\n(biquad cascade)", "box", "compute", size=8.5)
s.add("mel", 40, 290, 250, 70, "Feature module\nlog-mel 128 \u00d7 192 frames\nn_fft 2048 \u00b7 hop 256 \u00b7 z-score", "box", "compute", size=8.5)
s.add("inf", 40, 390, 250, 70, "Inference module\nTFLite-Micro int8 CNN\nsound head + diagnosis head", "box", "ml", size=8.5)
s.add("res", 40, 490, 250, 70, "Decision logic\nthreshold weights \u00b7 quality gate\n(SNR, motion, SpO\u2082 context)", "box", "compute", size=8.5)
for a_, b_ in zip(["cap", "dsp", "mel", "inf"], ["dsp", "mel", "inf", "res"]):
    s.link(a_, b_, "", ("b", "t"))
s.add("bus", 306, 90, 14, 470, "", "box", "plain")
s.add("bus_l", 296, 565, 34, 40, "event\nqueue", "text", size=7.5)
s.add("sens", 340, 90, 220, 90, "Sensor service\nMAX30102 SpO\u2082/HR/resp-rate\nLSM6DSO \u00b7 MAX17048 SoC\n(I\u00b2C driver, 25 Hz poll)", "box", "sensor", size=8.5)
s.add("ui", 340, 210, 220, 80, "UI manager\nWS2812 colour states\nbuzzer PWM \u00b7 buttons \u00b7 OLED", "box", "io", size=8.5)
s.add("stor", 340, 320, 220, 80, "Storage service\nFATFS on microSD (SPI)\nWAV + JSON per session", "box", "store", size=8.5)
s.add("ble", 340, 430, 220, 80, "BLE service (GATT)\nresult notify \u00b7 WAV offload\nOTA model update", "box", "compute", size=8.5)
s.add("pwr", 340, 540, 220, 70, "Power manager\nsleep/wake \u00b7 low-battery \u00b7 charge", "box", "power", size=8.5)
s.add("fsm", 40, 600, 250, 80, "Application state machine\nBOOT \u00b7 IDLE \u00b7 CAPTURE \u00b7 ANALYSE\nRESULT \u00b7 SYNC \u00b7 FAULT \u00b7 SLEEP", "box", "plain", bold=True, size=8.5)
s.add("drv", 40, 720, 520, 60, "Drivers / HAL:  I\u00b2S \u00b7 I\u00b2C \u00b7 SPI \u00b7 LEDC \u00b7 GPIO \u00b7 NVS config", "box", "plain", size=8.5)
s.add("hw", 40, 830, 520, 70, "Hardware (Fig. 11-1)", "box", "ext", bold=True)
s.add("tag_ota", 340, 640, 220, 50, "\u25c4 OTA .tflite from\nexport_tflite.py (offline)", "round", "ml", size=8)
s.link("res", "bus", "", ("r", "l"), both=True)
s.link("sens", "bus", "", ("l", "r"), dp=0.05)
s.link("bus", "ui", "", ("r", "l"), sp=0.25)
s.link("bus", "stor", "", ("r", "l"), sp=0.49)
s.link("bus", "ble", "", ("r", "l"), sp=0.72)
s.link("drv", "hw", "", ("b", "t"), both=True)
# backend
s.add("api", 640, 90, 420, 70, "REST API  (Flask + CORS)\nPOST /api/predict \u00b7 POST /api/visualize \u00b7 GET /api/health", "box", "sw", bold=True, size=8.5)
s.add("val", 640, 195, 190, 75, "Upload validation\n.wav only \u00b7 secure_filename\nsize + format checks", "box", "sw", size=8.5)
s.add("pre", 850, 195, 210, 75, "Preprocess module\nresample 16 kHz \u2192 Butterworth\n\u2192 mel \u2192 z-score \u2192 crop/pad", "box", "sw", size=8.5)
s.add("tta", 640, 305, 190, 75, "TTA module (5 variants)\norig \u00b7 \u00d70.93 \u00b7 \u00d71.08\nnoise \u00b7 +0.5 semitone", "box", "sw", size=8.5)
s.add("mdl", 850, 305, 210, 75, "Model service\nKeras multitask CNN\nsoftmax avg \u00d7 threshold weights", "box", "ml", size=8.5)
s.add("viz", 640, 415, 420, 75, "Visualisation module\nwaveform \u00b7 RMS envelope \u00b7 spectral centroid \u00b7 ZCR\nMFCC + mel spectrogram PNG (base64)", "box", "sw", size=8.5)
s.add("bk_note", 640, 500, 420, 40, "SR 16 kHz \u00b7 hop 256 \u00b7 128 mels \u00b7 class weights [0.8, 0.5, 2.0, 10.0]", "text", size=8)
s.link("api", "val", "", ("b", "t"), sp=0.22, dp=0.5)
s.link("val", "pre", "", ("r", "l"))
s.link("val", "tta", "", ("b", "t"))
s.link("pre", "mdl", "", ("b", "t"))
s.link("tta", "mdl", "", ("r", "l"))
s.link("api", "viz", "", ("l", "l"), via=[(625, 125), (625, 452)], style="dash")
# UI
ui = [("up", "UploadZone\ndrag-and-drop .wav", 640, 640), ("rec", "Recorder\nbrowser mic capture", 860, 640),
      ("wf", "WaveformPanel\nraw + RMS envelope", 640, 740), ("sp", "SpectrogramPanel\nmel + MFCC images", 860, 740),
      ("pp", "PredictionPanel\nsound class + diagnosis", 640, 840), ("mb", "MetadataBar + StatusBadge\nduration \u00b7 RMS \u00b7 status", 860, 840)]
for k, t, x, y in ui:
    s.add(k, x, y, 200, 75, t, "box", "audio", size=8.5)
s.link("up", "api", "multipart .wav", ("t", "r"), via=[(740, 618), (1070, 618), (1070, 125)], color="#23808a", lpos=0.62, loff=(-42, 0))
s.link("rec", "up", "", ("l", "r"), style="dash", color="#3a8a3a")
s.link("api", "pp", "JSON result", ("r", "b"), via=[(1082, 125), (1082, 935), (740, 935)], style="dash", color="#23808a", lpos=0.45, loff=(0, 0))
# ml side
ml = [("ds", "ICBHI 2017 dataset\n920 recordings \u00b7 6,898 cycles\n126 subjects", 90, "store"),
      ("ld", "data_loader + manifest.csv\npatient-level split (63/19/19 pts)\nstratified by diagnosis", 195, "ml"),
      ("fe", "preprocessing.py\nButterworth \u2192 mel \u2192 cache .npy\nduration clamp 2\u20138 s", 300, "ml"),
      ("tr", "scripts/train_multitask.py\nCNN + focal loss \u00b7 3 seeds (0,1,2)\nearly-stop on val ICBHI", 405, "ml"),
      ("ev", "Evaluation\nofficial ICBHI Se/Sp/score + macro\nper-class recall \u00b7 confusion matrix", 510, "ml"),
      ("ex", "export_tflite.py\nint8 post-training quantisation\nsize \u00b7 MAC \u00b7 latency gate", 615, "ml")]
for k, t, y, c_ in ml:
    s.add(k, 1150, y, 400, 78, t, "box", c_, size=8.5)
for a_, b_ in zip(["ds", "ld", "fe", "tr", "ev"], ["ld", "fe", "tr", "ev", "ex"]):
    s.link(a_, b_, "", ("b", "t"))
s.add("st2", 1150, 740, 190, 90, "data/processed\nmanifest.csv \u00b7 *.npy\nresults PNGs", "db", "store", size=8.5)
s.add("st1", 1360, 740, 190, 90, "checkpoints\n*.keras / *.tflite\nrun ledger (JSON)", "db", "store", size=8.5)
s.add("st3", 1150, 850, 190, 90, "uploads/\ntemp .wav\n(backend)", "db", "store", size=8.5)
s.add("st4", 1360, 850, 190, 90, "SD-card corpus\ndevice WAV + labels\n(fine-tuning set)", "db", "store", size=8.5)
s.link("fe", "st2", "", ("r", "t"), via=[(1565, 339), (1565, 705), (1245, 705)], color="#666666")
s.link("tr", "st1", "", ("r", "t"), via=[(1572, 444), (1572, 722), (1455, 722)], color="#b03a3a")
s.render(A + r"\fig11_2_software_block.png", A + r"\fig11_2_software_block.pdf")

# ============================================================== 11-3 context ====================================
c = Diagram("11-3 System context", 1500, 560, "Fig. 11-3  System context - how the device, dashboard and training pipeline connect")
c.add("pat", 40, 200, 150, 90, "Patient\n(chest + finger)", "round", "ext")
c.add("dev", 270, 170, 260, 150, "PulmoScan device\ncoupled stethoscope + ESP32-S3\nlocal inference (int8 CNN)\nSpO\u2082 / HR / motion context\nLED + buzzer feedback", "box", "compute", bold=True)
c.add("clin", 270, 400, 260, 80, "Clinician / user\nbutton press, label entry", "round", "ext")
c.add("app", 640, 170, 260, 150, "Companion dashboard\nReact UI + Flask API\n(upload / record, waveform,\nspectrogram, prediction)", "box", "sw", bold=True)
c.add("tr", 1010, 170, 260, 150, "Training pipeline\nICBHI + device corpus\nmulti-seed training, int8 export\npre-registered test protocol", "box", "ml", bold=True)
c.add("ds", 1010, 400, 260, 80, "ICBHI 2017 (public)\n+ SD-card recordings", "db", "store")
c.add("rep", 640, 400, 260, 80, "Report / history\n(CSV or SQLite sessions)", "db", "store")
c.link("pat", "dev", "lung sound\n+ PPG", ("r", "l"), color="#3a8a3a")
c.link("clin", "dev", "start / label", ("t", "b"))
c.link("dev", "app", "result + WAV\n(BLE / SD, planned)", ("r", "l"), both=True, style="dash", color="#23808a")
c.link("app", "rep", "save session", ("b", "t"))
c.link("app", "tr", "labelled WAV\n(corpus)", ("r", "l"), style="dash", color="#b03a3a")
c.link("ds", "tr", "", ("t", "b"))
c.link("tr", "dev", "OTA .tflite", ("t", "t"), via=[(1140, 110), (400, 110), (400, 170)], style="dash", color="#b03a3a", lpos=0.5, loff=(0, -9))
c.link("tr", "app", "weights", ("t", "t"), via=[(1190, 140), (770, 140), (770, 170)], style="dash", color="#b03a3a", sp=0.7, lpos=0.5, loff=(0, 9))
c.render(A + r"\fig11_3_context.png", A + r"\fig11_3_context.pdf")

save_drawio(D + r"\task11_system_architecture.drawio", [h, s, c])
print("task 11 diagrams done")
