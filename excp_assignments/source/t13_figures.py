"""Task 13 figures: power-stage circuit, ESP32 interface wiring, screen map, PCB floorplan."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from diagram_lib import Diagram, save_drawio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
A = EX + r"\assets"
D = EX + r"\design_files"
ALL = []

# ============================================================ 13-1 power-stage circuit
p = Diagram("13-1 Power stage circuit", 1560, 900, "Fig. 13-1  Power-stage circuit with component values (Rev A.1)")
p.add("usb", 20, 60, 140, 100, "J1 USB-C\nVBUS 5 V\nCC1, CC2: 5.1 k\u03a9\nto GND (R20, R21)", "box", "power", size=8.5)
p.add("prot", 190, 60, 130, 100, "D3 SMAJ5.0A\n(TVS, VBUS\u2192GND)\nD2 TPD4E05U06\n(D+ / D\u2212)", "box", "plain", size=8.5)
p.add("u2", 370, 40, 280, 260,
      "U2  BQ24074RGTR\n\nIN \u2190 VBUS (C15 10 \u00b5F)\nEN2 = VBUS  EN1 = GND  (ILIM mode)\nILIM \u2192 R9 1.13 k\u03a9 \u2192 GND   (1.42 A)\nISET \u2192 R8 1.13 k\u03a9 \u2192 GND   (0.79 A)\n"
      "TMR \u2192 R10 49.9 k\u03a9 \u2192 GND  (5 h)\nTS \u2192 R11 10 k\u03a9 \u2192 GND\n/CHG \u2192 IO38 (R12 100 k\u03a9 \u2191 +3V3)\n/PGOOD \u2192 IO39 (R13 100 k\u03a9)\nOUT = SYS (C16 10 \u00b5F)   BAT \u2194 cell",
      "box", "power", size=8.5, align="left")
p.add("bt", 370, 340, 150, 90, "BT1  LiPo 1S\n3.7 V 2000 mAh\n+ PCM, JST-PH", "box", "power", size=8.5)
p.add("u3", 560, 340, 220, 110, "U3 MAX17048G+\nCELL, VDD \u2190 VBAT\n(VDD 100 nF)  CTG, QSTRT = GND\nSDA/SCL \u2192 I\u00b2C (0x36)", "box", "sensor", size=8.5)
p.add("u4", 760, 40, 300, 260,
      "U4  TPS63021DSJR  (3.3 V fixed)\n\nVIN \u2190 SYS   (C3 22 \u00b5F)\nVINA \u2190 VIN via 10 \u03a9 + 100 nF\nEN \u2192 R17 10 k\u03a9 \u2192 VIN\nPS/SYNC \u2192 GND\nL1 \u2500\u2500 L1 1.5 \u00b5H (XFL4020-152) \u2500\u2500 L2\n"
      "FB \u2192 VOUT (fixed version)\nVOUT = +3V3\n  C4, C5 22 \u00b5F  +  C2 220 \u00b5F  +  C1 470 \u00b5F\nPGND/GND \u2192 plane",
      "box", "power", size=8.5, align="left")
p.add("rail", 1090, 40, 440, 80, "+3V3 rail  \u2192  U1 (pads 2, local 470 \u00b5F + 2\u00d7100 nF), U5, U6, U7 VLED (via FB2), U9, J2, DS1,\npull-ups R1\u2013R4, R12\u2013R19", "box", "power", size=8.5, bold=True)
p.add("u5", 1090, 170, 220, 150, "U5  TPS7A2030PDBVR\n(3.0 V, 300 mA)\nIN \u2190 +3V3\nEN \u2190 +3V3  C 1 \u00b5F in/out\nOUT \u2192 FB1 (BLM18PG121)", "box", "power", size=8.5)
p.add("mic", 1090, 360, 220, 150, "+3V0_MIC\nC17 10 \u00b5F + C18 1 \u00b5F +\nC7 100 nF at U8 VDD\n\u2192 U8 ICS-43434 (and U8b)", "box", "audio", size=8.5)
p.add("u6", 1330, 170, 200, 150, "U6  MIC5504-1.8YM5\n(1.8 V, 300 mA)\nIN \u2190 +3V3  EN \u2190 +3V3\nC 1 \u00b5F in/out\nOUT = +1V8", "box", "power", size=8.5)
p.add("v18", 1330, 360, 200, 150, "+1V8\n\u2192 U7 MAX30102 VDD\n(core)\nVLED+ from +3V3\nthrough FB2", "box", "sensor", size=8.5)
p.add("buz", 20, 560, 560, 200,
      "Buzzer stage (Rev A.1)\n\nIO14 BUZ_PWM \u2192 R5 100 \u03a9 \u2192 Q1 gate;  R6 100 k\u03a9 gate\u2192GND\nQ1 AO3400A  (N-FET, SOT-23): source GND, drain \u2192 MK1 \u2212\nMK1 + \u2192 FB2 \u2192 +3V3\nD1 1N4148W across MK1: anode = drain, cathode = +3V3\n\n"
      "Simulation (Task 14, bench 04b): on-state drop 16 mV into 8 \u03a9,\nP_FET 1.1 mW, flyback clamp 4.3 V\n(2N7002 version: drop 1.44 V, P 79 mW)",
      "note", size=8.5, align="left")
p.add("i2c", 620, 560, 440, 200,
      "I\u00b2C bus + pull-ups\n\nR1, R2 = 4.7 k\u03a9 to +3V3 (one pair for the whole board)\nBus capacitance \u2248 150 pF  \u2192  t_r = 0.8473 \u00b7 4.7 k\u03a9 \u00b7 150 pF = 597 ns\n"
      "(\u2264 1000 ns for 100 kHz; bench 05 measured 598 ns)\nIf 400 kHz is needed: 2.2 k\u03a9 (280 ns)\nRemove pull-ups on every breakout module\nPPG /INT: R4 10 k\u03a9 \u2192 +3V3", "note", size=8.5, align="left")
p.add("chk", 1090, 560, 440, 200,
      "Design checks\n\nI_CHG = K_ISET / R_ISET \u2248 890 / 1130 = 0.79 A (0.4 C)\nI_IN,max = K_ILIM / R_ILIM \u2248 1600 / 1130 = 1.42 A\nSYS load 0.15 A + charge 0.79 A = 0.94 A < 1.42 A\n"
      "Charge time \u2248 1.5 \u00b7 2.0 Ah / 0.79 A \u2248 3.8 h  < 5 h timer\nCharger loss: P = (5 \u2212 3.87) V \u00b7 0.79 A = 0.9 W \u2192 Tj \u2248 68 \u00b0C\nBuck-boost drop-out: none (3.0\u20134.2 V in, 3.3 V out)", "note", size=8.5, align="left")
p.link("usb", "prot", "", ("r", "l"), color="#c9772b")
p.link("prot", "u2", "VBUS", ("r", "l"), color="#c9772b", loff=(0, -10))
p.link("u2", "bt", "BAT", ("b", "t"), both=True, color="#c9772b", sp=0.2, dp=0.5, loff=(14, 0))
p.link("bt", "u3", "VBAT", ("r", "l"), color="#c9772b", loff=(0, -10))
p.link("u2", "u4", "SYS", ("r", "l"), color="#c9772b", loff=(0, -10))
p.link("u4", "rail", "", ("r", "l"), color="#c9772b", sp=0.15)
p.link("rail", "u5", "", ("b", "t"), color="#c9772b", sp=0.15, dp=0.5)
p.link("rail", "u6", "", ("b", "t"), color="#c9772b", sp=0.85, dp=0.5)
p.link("u5", "mic", "", ("b", "t"), color="#3a8a3a")
p.link("u6", "v18", "", ("b", "t"), color="#7b4aa0")
fin_p = p
ALL.append(p)
p.render(A + r"\fig13_1_power_circuit.png", A + r"\fig13_1_power_circuit.pdf")

# ============================================================ 13-2 ESP32 interface wiring
w = Diagram("13-2 Interface wiring", 1500, 980, "Fig. 13-2  ESP32-S3 interface wiring (module pad numbers in brackets)")
w.add("u1", 560, 160, 380, 640,
      "U1  ESP32-S3-WROOM-1-N16R8\n\n3V3 [2]  \u2190 +3V3 (470 \u00b5F + 2\u00d7100 nF)\nGND [1, 40, 41]\nEN [3] \u2190 R3 10 k\u03a9, 1 \u00b5F, SW4\nIO0 [27] \u2190 SW3 (BOOT)\n\nIO4 [4]  I2S_BCLK\nIO5 [5]  I2S_WS\nIO6 [6]  I2S_DIN\n\nIO8 [12] I2C_SDA\nIO9 [17] I2C_SCL\nIO7 [7]  PPG_INT\nIO15 [8] IMU_INT\n\n"
      "IO10 [18] SD_CS\nIO11 [19] SD_MOSI\nIO12 [20] SD_SCK\nIO13 [21] SD_MISO\n\nIO14 [22] BUZ_PWM\nIO48 [25] RGB_DIN\nIO1 [39] BTN_CAP\nIO2 [38] BTN_MODE\n\nIO38 [31] CHG_STAT\nIO39 [32] CHG_PG\nIO40 [33] RAIL_EN\nIO19/20 [13/14] USB D\u2212/D+\nIO43/44 [37/36] UART0",
      "box", "compute", size=8.5, align="left")
w.add("mic", 60, 160, 330, 90, "U8 ICS-43434\nSCK \u2190 BCLK \u00b7 WS \u2190 WS \u00b7 SD \u2192 DIN\nVDD = +3V0_MIC \u00b7 L/R = GND", "box", "audio", size=8.5)
w.add("i2c", 60, 300, 330, 190, "I\u00b2C devices (4.7 k\u03a9 pull-ups R1, R2)\nU7 MAX30102 0x57  /INT \u2192 IO7 (R4)\nU9 LSM6DSO 0x6A  INT1 \u2192 IO15\nU3 MAX17048 0x36\nU10 SSD1306 0x3C (opt)", "box", "sensor", size=8.5)
w.add("sd", 60, 540, 330, 120, "J2 microSD (SPI mode)\nDAT3 \u2190 CS \u00b7 CMD \u2190 MOSI \u00b7 CLK \u2190 SCK\nDAT0 \u2192 MISO\nR18, R19 10 k\u03a9 pull-ups", "box", "store", size=8.5)
w.add("chg", 60, 710, 330, 90, "U2 BQ24074\n/CHG \u2192 IO38 \u00b7 /PGOOD \u2192 IO39\n(R12, R13 100 k\u03a9 to +3V3)", "box", "power", size=8.5)
w.add("buz", 1110, 160, 330, 120, "Buzzer stage\nIO14 \u2192 R5 100 \u03a9 \u2192 Q1 gate\nR6 100 k\u03a9 to GND \u00b7 D1 flyback\nMK1 on +3V3 (FB2)", "box", "io", size=8.5)
w.add("rgb", 1110, 320, 330, 90, "DS1 WS2812B\nIO48 \u2192 R7 100 \u03a9 \u2192 DIN\nVDD = +3V3 (R-3)", "box", "io", size=8.5)
w.add("btn", 1110, 450, 330, 110, "SW1 CAP \u2192 IO1 (R15 10 k\u03a9, C21 100 nF)\nSW2 MODE \u2192 IO2 (R16 10 k\u03a9)\nSW3 BOOT \u2192 IO0\nSW4 RESET \u2192 EN", "box", "io", size=8.5)
w.add("usb", 1110, 600, 330, 110, "J1 USB-C\nD+ \u2192 IO20, D\u2212 \u2192 IO19\nvia D2 TPD4E05U06\n(CDC + JTAG, programming)", "box", "power", size=8.5)
w.add("dbg", 1110, 750, 330, 50, "UART0 header: IO43 TX, IO44 RX", "box", "plain", size=8.5)
w.add("keep", 60, 850, 1380, 90,
      "Keep clear: IO0 (BOOT only), IO3, IO45, IO46 (strapping) \u00b7 IO19/20 (USB) \u00b7 IO26\u201337 (octal flash + PSRAM on N16R8) \u00b7 Reserved expansion header: IO16, IO17, IO18, IO21, IO41, IO42, IO47\n"
      "Peripheral instances: I2S0 (RX only), I2C0, SPI2 (FSPI, default pins IO10\u201313), LEDC ch0 (buzzer), RMT (WS2812B), GPIO interrupts for PPG_INT, IMU_INT, buttons", "note", size=8.5, align="left")
for k, side in (("mic", "r"), ("i2c", "r"), ("sd", "r"), ("chg", "r")):
    w.link(k, "u1", "", (side, "l"), style="bus", color="#555555", both=True if k in ("i2c", "sd") else False)
for k in ("buz", "rgb", "btn", "usb", "dbg"):
    w.link("u1", k, "", ("r", "l"), style="bus", color="#555555", both=True if k in ("usb", "btn") else False)
w.shift(-110)
ALL.append(w)
w.render(A + r"\fig13_2_interface_wiring.png", A + r"\fig13_2_interface_wiring.pdf")

# ============================================================ 13-3 screen map
s = Diagram("13-3 Screen map", 1500, 880, "Fig. 13-3  Screen map: companion dashboard (top) and device LED / OLED screens (bottom)")
s.add("g1", 20, 40, 1460, 400, "COMPANION DASHBOARD  (React; * = proposed screen)", "group", "sw")
s.add("S1", 50, 100, 230, 120, "S1  Home / upload\nUploadZone (drag & drop .wav)\nRecorder (browser mic)\nStatusBadge", "box", "audio", size=8.5)
s.add("S2", 340, 100, 230, 120, "S2  Analysing\nStatusBadge: uploading \u2192\nprocessing; progress", "box", "audio", size=8.5)
s.add("S3", 630, 100, 330, 150, "S3  Analysis result (single page)\nMetadataBar \u00b7 WaveformPanel \u00b7 SpectrogramPanel\nPredictionPanel: sound class bars +\ndiagnosis gauge", "box", "audio", size=8.5, bold=True)
s.add("S4", 340, 290, 230, 100, "S4  Error / model pending\nmessage from API (400, 500,\nmodel_pending)", "box", "err", size=8.5)
s.add("S5", 1020, 100, 210, 120, "S5  Session history *\nlist by subject / date\nfilters", "box", "sw", size=8.5)
s.add("S6", 1020, 270, 210, 120, "S6  Session detail + label *\nwindows, probabilities,\nclinician label form", "box", "sw", size=8.5)
s.add("S7", 1270, 100, 190, 120, "S7  Device / model *\nOTA status, model\nversion, health", "box", "sw", size=8.5)
s.link("S1", "S2", "Analyse", ("r", "l"), loff=(0, -10))
s.link("S2", "S3", "JSON", ("r", "l"), loff=(0, -10), dp=0.3)
s.link("S2", "S4", "error", ("b", "t"), loff=(18, 0), color="#b03a3a")
s.link("S4", "S1", "retry", ("l", "b"), via=[(165, 340)], color="#b03a3a", loff=(0, -10))
s.link("S3", "S1", "new file", ("t", "t"), via=[(795, 70), (165, 70)], lpos=0.5, loff=(0, -9), style="dash")
s.link("S3", "S5", "save", ("r", "l"), style="dash", loff=(0, -10))
s.link("S5", "S6", "open", ("b", "t"), style="dash")
s.link("S6", "S3", "view analysis", ("l", "b"), via=[(795, 330)], style="dash", loff=(0, -10))
s.link("S5", "S7", "", ("r", "l"), style="dash")
s.add("g2", 20, 470, 1460, 390, "DEVICE  (RGB LED + optional 128\u00d764 OLED + buzzer)", "group", "compute")
dev = [("D1", "BOOT\nOLED: logo, fw version\nLED: white", 50), ("D2", "IDLE\nOLED: battery %, BLE icon,\n\"Press CAP\"   LED: green breathing", 270),
       ("D3", "CAPTURING\nOLED: bar 0\u2013100 %, SpO\u2082/HR\nLED: green solid\nhint: blue blink", 530), ("D4", "ANALYSING\nOLED: \"Analysing\u2026\"\nLED: cyan", 780),
       ("D5", "RESULT\nOLED: class + confidence\nLED: green / amber / red / white\nbuzzer if abnormal", 1010), ("D6", "FAULT / LOW BATTERY\nOLED: code E-xxx or battery\nLED: red / amber", 1250)]
for k, t, x in dev:
    s.add(k, x, 540, 210 if k != "D2" else 230, 150, t, "box", "ml" if k == "D5" else ("err" if k == "D6" else "compute"), size=8.5)
s.add("D7", 530, 740, 260, 90, "SYNC\nOLED: \"Syncing n/N\"  LED: blue pulse", "box", "compute", size=8.5)
s.link("D1", "D2", "", ("r", "l"))
s.link("D2", "D3", "CAP", ("r", "l"), loff=(0, -10))
s.link("D3", "D4", "3 windows", ("r", "l"), loff=(0, -10))
s.link("D4", "D5", "", ("r", "l"))
s.link("D5", "D2", "5 s / CAP", ("t", "t"), via=[(1115, 510), (385, 510)], lpos=0.5, loff=(0, -9))
s.link("D2", "D7", "MODE", ("b", "t"), via=[(385, 765), ], loff=(0, -10)) if False else None
s.link("D2", "D7", "MODE", ("b", "l"), via=[(385, 785)], loff=(-30, -10))
s.link("D3", "D6", "fault", ("b", "b"), via=[(635, 710), (1355, 710)], style="dash", color="#b03a3a", lpos=0.8, loff=(0, 10))
s.add("legend3", 880, 740, 380, 90, "* proposed screens (need the session store, Task 13 \u00a73.4)\nS1\u2013S4 exist today: App.jsx + components/*.jsx", "note", size=8.5, align="left")
ALL.append(s)
s.render(A + r"\fig13_3_screen_map.png", A + r"\fig13_3_screen_map.pdf")
save_drawio(D + r"\task13_circuit_wiring_screens.drawio", ALL)

# ============================================================ 13-4 PCB floorplan (matplotlib, mm)
fig, ax = plt.subplots(figsize=(11, 8.2))
BW, BH = 72, 50
ax.add_patch(Rectangle((0, 0), BW, BH, fc="#0f5132", ec="k", lw=2, alpha=0.18))


def zone(x, y, w, h, label, col, ha="center", fs=8, ls="-", alpha=0.35, tc="k"):
    ax.add_patch(Rectangle((x, y), w, h, fc=col, ec="#333", lw=1.2, ls=ls, alpha=alpha))
    ax.text(x + w / 2, y + h / 2, label, ha=ha, va="center", fontsize=fs, color=tc)


zone(0.5, 0.5, 27, 23, "POWER\nUSB-C J1 (left edge) \u00b7 U2 \u00b7 U4 + L1\nU5/U6 \u00b7 battery connector\nbulk C1\u2013C6 next to U4/U1", "#f4b183")
zone(0.5, 27, 21, 22.5, "ACOUSTIC (isolated)\nU8 mic on silicone\ngrommets, port aligned\nwith coupler; own GND\npour, FB1, C17\u2013C18\nslot cut-outs", "#a9d18e")
zone(24.5, 4, 16, 18, "UI\nSW1\u20134, buzzer MK1\nQ1/D1, RGB DS1", "#ffe699")
zone(41, 21, 19, 27.5, "U1  ESP32-S3-WROOM-1\n18 \u00d7 25.5 mm\nantenna toward the top edge", "#9dc3e6", fs=9)
ax.add_patch(Rectangle((41, 43.5), 19, 6.5, fc="none", ec="#c00000", lw=1.5, ls="--", hatch="////", alpha=0.7))
ax.text(50.5, 46.8, "ANTENNA KEEP-OUT\nno copper / parts, all layers", ha="center", va="center", fontsize=7, color="#c00000")
zone(61, 17, 10.5, 28, "SENSORS\nU7 MAX30102\n(finger cradle\non board edge)\nU9 IMU", "#d9b3e6", fs=7.5)
zone(42, 0.5, 20, 17, "STORAGE\nJ2 microSD (bottom side)\nSPI routes < 40 mm", "#d0d0d0", fs=8)
zone(63, 0.5, 8.5, 14, "TP\nheader\nUART/\nJTAG", "#eeeeee", fs=7)
for (x, y, lab) in ((12, 14, "U2"), (20, 6, "U4"), (6, 8, "J1"), (16, 18, "BT conn")):
    pass
# arrows / notes
ax.annotate("", xy=(21.5, 38), xytext=(41, 38), arrowprops=dict(arrowstyle="<->", color="#2e7d32", lw=1.5))
ax.text(31.2, 39.2, "I\u00b2S 3 wires\n< 50 mm, guarded", ha="center", fontsize=7, color="#2e7d32")
ax.text(BW / 2, -3.2, f"Board {BW} \u00d7 {BH} mm, 4 layers (SIG / GND / PWR / SIG), 1.6 mm FR-4, ENIG.  Components on top except J2 (bottom).  LiPo 2000 mAh pocket under the board (\u2248 55 \u00d7 40 \u00d7 6 mm).",
        ha="center", fontsize=8)
ax.set_xlim(-2, BW + 2)
ax.set_ylim(-5, BH + 4)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("Fig. 13-4  PCB floorplan and keep-outs (top view, mm)", fontsize=12, weight="bold")
fig.savefig(A + r"\fig13_4_pcb_floorplan.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("task 13 figures done")
