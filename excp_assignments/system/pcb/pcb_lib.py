"""
pcb_lib.py - footprint library and design data for the PulmoScan Rev A.1 board (Task 16).

Single source of truth for the layout generator (gen_pcb.py).  Everything is in millimetres, board origin bottom-left,
Y up (the KiCad exporter flips Y).  Footprints are SIMPLIFIED LAND PATTERNS built from package dimensions:
  * passives / SOT / SOD / SMA: standard IPC-like dimensions
  * multi-pin ICs, the ESP32 module, connectors: pads are named by FUNCTION (e.g. "SCK", "VOUT"), not by datasheet
    pin number, and positions follow the package outline only.  Before fabrication import the manufacturer
    footprints and re-map the pad names (the nets and positions of the parts are what this layout fixes).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DF = os.path.join(HERE, "..", "..", "design_files")

BW, BH = 72.0, 50.0


@dataclass
class Pad:
    name: str
    x: float
    y: float
    w: float
    h: float
    kind: str = "smd"          # smd | tht | npth
    shape: str = "rect"        # rect | roundrect | circle
    drill: float = 0.0


@dataclass
class FP:
    name: str
    pads: List[Pad]
    court: Tuple[float, float, float, float]    # x0,y0,x1,y1 local
    descr: str = ""


def _two(name, dx, w, h, court, descr=""):
    return FP(name, [Pad("1", -dx, 0, w, h, shape="roundrect"), Pad("2", dx, 0, w, h, shape="roundrect")], court, descr)


def _rows(names, x_left, x_right, pitch, w, h, ycenter=0.0):
    """two vertical columns of pads: first half at x_left (top->bottom), second half at x_right (bottom->top)."""
    n = len(names) // 2
    pads = []
    for i in range(n):
        pads.append(Pad(names[i], x_left, ycenter + (n - 1) * pitch / 2 - i * pitch, w, h))
        pads.append(Pad(names[n + i], x_right, ycenter - (n - 1) * pitch / 2 + i * pitch, w, h))
    return pads


def _qfn(names, half, pitch, plen, pw, ep=None):
    """4 sides, names ordered left (top->bottom), bottom (l->r), right (b->t), top (r->l)."""
    n = len(names) // 4
    pads = []
    off = (n - 1) * pitch / 2
    for i in range(n):
        pads.append(Pad(names[i], -half, off - i * pitch, plen, pw))
        pads.append(Pad(names[n + i], -off + i * pitch, -half, pw, plen))
        pads.append(Pad(names[2 * n + i], half, -off + i * pitch, plen, pw))
        pads.append(Pad(names[3 * n + i], off - i * pitch, half, pw, plen))
    if ep:
        pads.append(Pad("EP", 0, 0, ep, ep))
    return pads


FOOTPRINTS: Dict[str, FP] = {}


def _reg(fp: FP):
    FOOTPRINTS[fp.name] = fp


_reg(_two("R_0402", 0.48, 0.56, 0.62, (-1.0, -0.5, 1.0, 0.5), "0402 chip"))
_reg(_two("C_0402", 0.48, 0.56, 0.62, (-1.0, -0.5, 1.0, 0.5), "0402 chip"))
_reg(_two("C_0603", 0.80, 0.80, 0.95, (-1.6, -0.8, 1.6, 0.8), "0603 chip"))
_reg(_two("FB_0603", 0.80, 0.80, 0.95, (-1.6, -0.8, 1.6, 0.8), "0603 ferrite bead"))
_reg(_two("C_0805", 1.00, 1.00, 1.45, (-1.8, -1.0, 1.8, 1.0), "0805 chip"))
_reg(_two("C_Polymer_7343", 3.10, 2.2, 2.4, (-4.4, -2.7, 4.4, 2.7), "polymer / tantalum 7.3 x 4.3 mm"))
_reg(_two("L_4x4", 1.60, 1.4, 3.4, (-2.4, -2.2, 2.4, 2.2), "XFL4020 4 x 4 mm"))
_reg(_two("SW_Tact_3p5x6", 2.80, 1.5, 1.7, (-3.6, -2.0, 3.6, 2.0), "SMD tact switch (two terminals shown)"))
_reg(_two("Buzzer_12mm", 5.00, 2.6, 2.2, (-6.3, -2.6, 6.3, 2.6), "12 mm SMD magnetic transducer"))
_reg(FP("SOD-123", [Pad("K", -1.65, 0, 0.9, 1.2, shape="roundrect"), Pad("A", 1.65, 0, 0.9, 1.2, shape="roundrect")], (-2.6, -1.1, 2.6, 1.1)))
_reg(FP("SMA", [Pad("K", -2.0, 0, 1.6, 2.2), Pad("A", 2.0, 0, 1.6, 2.2)], (-3.4, -2.4, 3.4, 2.4), "DO-214AC TVS"))
_reg(FP("SOT-23", [Pad("G", -0.95, -1.0, 0.8, 0.9), Pad("S", 0.95, -1.0, 0.8, 0.9), Pad("D", 0, 1.0, 0.8, 0.9)], (-1.7, -1.6, 1.7, 1.6)))
_reg(FP("SOT-23-5", [Pad("IN", -0.95, -1.25, 0.6, 1.1), Pad("GND", 0, -1.25, 0.6, 1.1), Pad("EN", 0.95, -1.25, 0.6, 1.1),
                     Pad("NC", 0.95, 1.25, 0.6, 1.1), Pad("OUT", -0.95, 1.25, 0.6, 1.1)], (-1.7, -1.9, 1.7, 1.9), "SOT-23-5 (functional pad names)"))
_reg(FP("WS2812B_2020", [Pad("VDD", -0.85, -0.85, 0.7, 0.7), Pad("DOUT", 0.85, -0.85, 0.7, 0.7), Pad("GND", 0.85, 0.85, 0.7, 0.7),
                         Pad("DIN", -0.85, 0.85, 0.7, 0.7)], (-1.3, -1.3, 1.3, 1.3), "2020 RGB LED (functional pad names)"))
_reg(FP("TP_D1.0", [Pad("1", 0, 0, 1.0, 1.0, shape="circle")], (-0.7, -0.7, 0.7, 0.7), "test point 1 mm"))
_reg(FP("MountingHole_M2", [Pad("", 0, 0, 3.6, 3.6, kind="npth", shape="circle", drill=2.2)], (-2.2, -2.2, 2.2, 2.2), "M2 screw, 2.2 mm NPTH"))
_reg(FP("PinHeader_1x4_P2.54", [Pad(str(i + 1), 0, 3.81 - i * 2.54, 1.7, 1.7, kind="tht", shape="circle", drill=1.0) for i in range(4)],
        (-1.4, -5.3, 1.4, 5.3), "1 x 4 header, vertical"))

_reg(FP("VQFN-16_3x3", _qfn(["IN", "OUT", "OUT2", "BAT", "BAT2", "ISET", "ILIM", "TMR", "TS", "EN1", "EN2", "CHG", "PGOOD", "NC1", "NC2", "GND"],
                            1.45, 0.5, 0.6, 0.28, ep=1.7), (-2.0, -2.0, 2.0, 2.0), "BQ24074 land pattern (functional pad names)"))
_reg(FP("VSON-14_3x4", _rows(["VIN", "VIN2", "L1a", "L1b", "GND", "EN", "PSSYNC", "VINA", "FB", "GND2", "VOUT", "VOUT2", "L2a", "L2b"],
                             -1.45, 1.45, 0.5, 0.6, 0.28) + [Pad("EP", 0, 0, 1.65, 2.4)], (-2.0, -2.4, 2.0, 2.4), "TPS63021 land pattern (functional pad names)"))
_reg(FP("LGA-6_mic", [Pad("SCK", -1.0, 0.9, 0.5, 0.7), Pad("WS", 0, 0.9, 0.5, 0.7), Pad("SD", 1.0, 0.9, 0.5, 0.7),
                      Pad("LR", -1.0, -0.9, 0.5, 0.7), Pad("VDD", 0, -0.9, 0.5, 0.7), Pad("GND", 1.0, -0.9, 0.5, 0.7),
                      Pad("PORT", 0.0, 0.0, 0.9, 0.9, kind="npth", shape="circle", drill=0.9)], (-1.9, -1.5, 1.9, 1.5),
        "ICS-43434 3.5 x 2.65; bottom sound port over a 0.9 mm PCB hole (functional pad names)"))
_reg(FP("OLGA-14_MAX30102", _rows(["SCL", "SDA", "INT", "VDD", "VLED_A", "VLED_B", "PGND", "GND", "NC1", "NC2", "NC3", "NC4", "NC5", "NC6"],
                                  -1.5, 1.5, 0.8, 0.9, 0.5), (-2.0, -3.1, 2.0, 3.1), "MAX30102 land pattern (functional pad names)"))
_reg(FP("LGA-14_LSM6DSO", _rows(["SCL", "SDA", "INT1", "VDD", "VDDIO", "GND1", "GND2", "SA0", "CS", "NC1", "NC2", "NC3", "INT2", "NC4"],
                                -1.1, 1.1, 0.5, 0.6, 0.3), (-1.7, -2.0, 1.7, 2.0), "LSM6DSO land pattern (functional pad names)"))
_reg(FP("TDFN-8_2x2", _qfn(["CELL", "VDD", "SCL", "SDA", "GND", "QSTRT", "ALRT", "NC"], 0.95, 0.5, 0.5, 0.25, ep=0.9), (-1.4, -1.4, 1.4, 1.4),
        "MAX17048 land pattern (functional pad names)"))
_reg(FP("USON-10_TVS", [Pad(n, -1.0 + 0.5 * i, 0.6, 0.28, 0.5) for i, n in enumerate(["CH1", "CH2", "GND1", "CH3", "CH4"])]
        + [Pad(n, 1.0 - 0.5 * i, -0.6, 0.28, 0.5) for i, n in enumerate(["N1", "N2", "GND2", "N3", "N4"])], (-1.5, -1.0, 1.5, 1.0),
        "TPD4E05U06 land pattern (functional pad names)"))
_reg(FP("USB-C_16P", [Pad(n, 0, -2.5 + i * 1.0, 1.4, 0.5) for i, n in enumerate(["GND", "VBUS", "CC1", "DP", "DN", "CC2"])]
        + [Pad("SH1", 0.4, -5.6, 2.6, 2.0), Pad("SH2", 0.4, 5.6, 2.6, 2.0)], (-5.0, -6.8, 1.6, 6.8),
        "USB-C receptacle, simplified (functional pad names, mouth toward the left board edge)"))
_reg(FP("microSD_push_push", [Pad(n, -4.4 + 1.1 * i, -5.3, 0.7, 1.6) for i, n in enumerate(["DAT2", "CS", "CMD", "VDD", "CLK", "VSS", "DAT0", "DAT1"])]
        + [Pad("SH1", -7.0, 1.0, 1.6, 2.2), Pad("SH2", 7.0, 1.0, 1.6, 2.2)], (-7.8, -6.5, 7.8, 8.5), "microSD socket, on the bottom side"))
_reg(FP("JST_PH_2P_SMD", [Pad("P", -1.0, 0, 1.0, 3.4), Pad("N", 1.0, 0, 1.0, 3.4)], (-4.0, -2.6, 4.0, 2.6), "JST PH side-entry, 2 pins"))
_reg(FP("ESP32-S3-WROOM-1", [Pad(str(i + 1), -8.25, 5.45 - 1.27 * i, 1.5, 0.9) for i in range(14)]
        + [Pad(str(15 + i), -6.985 + 1.27 * i, -12.0, 0.9, 1.5) for i in range(12)]
        + [Pad(str(27 + i), 8.25, -11.06 + 1.27 * i, 1.5, 0.9) for i in range(14)]
        + [Pad("41", 0, -5.5, 3.9, 3.9)], (-9.0, -12.75, 9.0, 12.75), "ESP32-S3-WROOM-1 18 x 25.5 mm; pads 1-40 + EP(41), antenna end at +Y"))


# ---------------------------------------------------------------------------------------- design data
def _bom():
    rows = {}
    with open(os.path.join(DF, "bom_revA1.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["ref"]] = r
    return rows


BOM = _bom()


@dataclass
class Part:
    ref: str
    fp: str
    value: str
    nets: Dict[str, str]                       # pad name -> net
    at: Optional[Tuple[float, float, int]] = None   # fixed placement (x, y, rot)
    near: Optional[Tuple[str, str]] = None     # auto placement near (ref, pad)
    side: str = "top"
    mpn: str = ""
    rot_ok: Tuple[int, ...] = (0, 90)


def _mpn(ref):
    r = BOM.get(ref)
    return r["part_mpn"] if r else ""


P: List[Part] = []


def add(ref, fp, value, nets, **kw):
    P.append(Part(ref, fp, value, nets, mpn=kw.pop("mpn", _mpn(ref)), **kw))


# ---- ICs, connectors, mechanical (fixed)
u1 = {"1": "GND", "2": "+3V3", "3": "EN", "4": "I2S_BCLK", "5": "I2S_WS", "6": "I2S_DIN", "7": "PPG_INT", "8": "IMU_INT", "12": "I2C_SDA", "13": "USB_DN",
      "14": "USB_DP", "17": "I2C_SCL", "18": "SD_CS", "19": "SD_MOSI", "20": "SD_SCK", "21": "SD_MISO", "22": "BUZ_PWM", "25": "RGB_DIN", "27": "BOOT",
      "31": "CHG_STAT", "32": "CHG_PG", "33": "RAIL_EN", "36": "U0RXD", "37": "U0TXD", "38": "BTN_MODE", "39": "BTN_CAP", "40": "GND", "41": "GND"}
add("U1", "ESP32-S3-WROOM-1", "ESP32-S3-WROOM-1-N16R8", u1, at=(50.5, 36.5, 0))
add("J1", "USB-C_16P", "USB-C", {"GND": "GND", "VBUS": "VBUS", "CC1": "CC1", "DP": "USB_DP", "DN": "USB_DN", "CC2": "CC2", "SH1": "GND", "SH2": "GND"}, at=(6.0, 13.2, 0))
add("D3", "SMA", "SMAJ5.0A", {"K": "VBUS", "A": "GND"}, at=(11.8, 21.6, 0))
add("D2", "USON-10_TVS", "TPD4E05U06", {"CH1": "USB_DP", "CH2": "USB_DN", "GND1": "GND", "GND2": "GND"}, at=(10.5, 7.2, 0))
add("U2", "VQFN-16_3x3", "BQ24074", {"IN": "VBUS", "OUT": "SYS", "OUT2": "SYS", "BAT": "VBAT", "BAT2": "VBAT", "ISET": "ISET", "ILIM": "ILIM", "TMR": "TMR", "TS": "TS",
                                    "EN1": "GND", "EN2": "VBUS", "CHG": "CHG_STAT", "PGOOD": "CHG_PG", "GND": "GND", "EP": "GND"}, at=(16.8, 13.0, 0))
add("U4", "VSON-14_3x4", "TPS63021", {"VIN": "SYS", "VIN2": "SYS", "VINA": "SYS", "L1a": "BB_L1", "L1b": "BB_L1", "L2a": "BB_L2", "L2b": "BB_L2", "VOUT": "+3V3",
                                     "VOUT2": "+3V3", "FB": "+3V3", "GND": "GND", "GND2": "GND", "EN": "BB_EN", "PSSYNC": "GND", "EP": "GND"}, at=(24.5, 12.0, 0))
add("L1", "L_4x4", "1.5 uH", {"1": "BB_L1", "2": "BB_L2"}, at=(24.5, 19.0, 0))
add("U3", "TDFN-8_2x2", "MAX17048", {"CELL": "VBAT", "VDD": "VBAT", "SCL": "I2C_SCL", "SDA": "I2C_SDA", "GND": "GND", "EP": "GND"}, at=(17.5, 4.8, 0))
add("BT1", "JST_PH_2P_SMD", "LiPo 1S", {"P": "VBAT", "N": "GND"}, at=(9.8, 3.4, 0))
add("U5", "SOT-23-5", "3.0 V LDO", {"IN": "+3V3", "GND": "GND", "EN": "+3V3", "OUT": "MIC_LDO"}, at=(19.0, 27.0, 0))
add("U8", "LGA-6_mic", "ICS-43434", {"SCK": "I2S_BCLK", "WS": "I2S_WS", "SD": "I2S_DIN", "LR": "GND", "VDD": "+3V0_MIC", "GND": "GND"}, at=(11.0, 38.0, 0))
add("U6", "SOT-23-5", "1.8 V LDO", {"IN": "+3V3", "GND": "GND", "EN": "+3V3", "OUT": "+1V8"}, at=(65.5, 20.5, 0))
add("U7", "OLGA-14_MAX30102", "MAX30102", {"SCL": "I2C_SCL", "SDA": "I2C_SDA", "INT": "PPG_INT", "VDD": "+1V8", "VLED_A": "VLED_BUZ", "VLED_B": "VLED_BUZ",
                                         "PGND": "GND", "GND": "GND"}, at=(68.0, 37.0, 0))
add("U9", "LGA-14_LSM6DSO", "LSM6DSO", {"SCL": "I2C_SCL", "SDA": "I2C_SDA", "INT1": "IMU_INT", "VDD": "+3V3", "VDDIO": "+3V3", "GND1": "GND", "GND2": "GND",
                                       "SA0": "GND", "CS": "+3V3"}, at=(65.0, 28.5, 0))
add("J2", "microSD_push_push", "microSD", {"DAT2": "", "CS": "SD_CS", "CMD": "SD_MOSI", "VDD": "+3V3", "CLK": "SD_SCK", "VSS": "GND", "DAT0": "SD_MISO",
                                          "DAT1": "", "SH1": "GND", "SH2": "GND"}, at=(52.0, 9.0, 180), side="bottom")   # rot 180: card mouth faces the board edge y = 0
add("MK1", "Buzzer_12mm", "3 V magnetic", {"1": "VLED_BUZ", "2": "BUZ_DRAIN"}, at=(35.5, 5.2, 0))
add("DS1", "WS2812B_2020", "WS2812B-2020", {"VDD": "+3V3", "GND": "GND", "DIN": "DS1_DIN"}, at=(38.5, 21.6, 0))
add("SW1", "SW_Tact_3p5x6", "CAP", {"1": "BTN_CAP", "2": "GND"}, at=(32.0, 17.0, 0))
add("SW2", "SW_Tact_3p5x6", "MODE", {"1": "BTN_MODE", "2": "GND"}, at=(32.0, 12.2, 0))
add("SW3", "SW_Tact_3p5x6", "BOOT", {"1": "BOOT", "2": "GND"}, at=(39.7, 17.0, 0))
add("SW4", "SW_Tact_3p5x6", "RESET", {"1": "EN", "2": "GND"}, at=(39.7, 12.2, 0))
add("J3", "PinHeader_1x4_P2.54", "OLED 3V3/GND/SDA/SCL", {"1": "+3V3", "2": "GND", "3": "I2C_SDA", "4": "I2C_SCL"}, at=(69.5, 11.8, 0), mpn="optional OLED module header")
add("J4", "PinHeader_1x4_P2.54", "UART/console", {"1": "+3V3", "2": "U0TXD", "3": "U0RXD", "4": "GND"}, at=(65.0, 11.8, 0), mpn="test header")
for i, (x, y) in enumerate(((3.0, 3.0), (69.0, 3.0), (3.0, 47.0), (69.0, 47.0)), 1):
    add(f"H{i}", "MountingHole_M2", "M2", {}, at=(x, y, 0), mpn="")
add("Q1", "SOT-23", "AO3400A", {"G": "Q1G", "S": "GND", "D": "BUZ_DRAIN"}, near=("MK1", "2"))

# ---- passives (auto-placed near the pad they serve)
def r(ref, a, b, value, anchor):
    add(ref, "R_0402", value, {"1": a, "2": b}, near=anchor)


def c(ref, a, b, value, anchor, fp="C_0402"):
    add(ref, fp, value, {"1": a, "2": b}, near=anchor)


r("R1", "I2C_SDA", "+3V3", "4.7k", ("U1", "12"))
r("R2", "I2C_SCL", "+3V3", "4.7k", ("U1", "17"))
r("R3", "EN", "+3V3", "10k", ("U1", "3"))
r("R4", "PPG_INT", "+3V3", "10k", ("U1", "7"))
r("R5", "BUZ_PWM", "Q1G", "100", ("Q1", "G"))
r("R6", "Q1G", "GND", "100k", ("Q1", "G"))
r("R7", "RGB_DIN", "DS1_DIN", "100", ("DS1", "DIN"))
r("R8", "ISET", "GND", "1.13k", ("U2", "ISET"))
r("R9", "ILIM", "GND", "1.13k", ("U2", "ILIM"))
r("R10", "TMR", "GND", "49.9k", ("U2", "TMR"))
r("R11", "TS", "GND", "10k", ("U2", "TS"))
r("R12", "CHG_STAT", "+3V3", "100k", ("U1", "31"))
r("R13", "CHG_PG", "+3V3", "100k", ("U1", "32"))
r("R14", "RAIL_EN", "GND", "100k", ("U1", "33"))
r("R15", "BTN_CAP", "+3V3", "10k", ("U1", "39"))
r("R16", "BTN_MODE", "+3V3", "10k", ("U1", "38"))
r("R17", "SYS", "BB_EN", "10k", ("U4", "EN"))
r("R18", "SD_CS", "+3V3", "10k", ("U1", "18"))
r("R19", "SD_MISO", "+3V3", "10k", ("U1", "21"))
r("R20", "CC1", "GND", "5.1k", ("J1", "CC1"))
r("R21", "CC2", "GND", "5.1k", ("J1", "CC2"))
add("FB1", "FB_0603", "120R@100MHz", {"1": "MIC_LDO", "2": "+3V0_MIC"}, near=("U5", "OUT"), mpn=_mpn("FB1"))
add("FB2", "FB_0603", "120R@100MHz", {"1": "+3V3", "2": "VLED_BUZ"}, near=("MK1", "1"), mpn=_mpn("FB2"))
add("C1", "C_Polymer_7343", "470u/6.3V", {"1": "+3V3", "2": "GND"}, at=(35.0, 41.5, 0), mpn=_mpn("C1"))
add("C2", "C_Polymer_7343", "220u/6.3V", {"1": "+3V3", "2": "GND"}, at=(35.0, 34.5, 0), mpn=_mpn("C2"))
c("C3", "SYS", "GND", "22u", ("U4", "VIN"), "C_0805")
c("C4", "+3V3", "GND", "22u", ("U4", "VOUT"), "C_0805")
c("C5", "+3V3", "GND", "22u", ("U4", "VOUT2"), "C_0805")
c("C6", "+3V3", "GND", "22u", ("U5", "IN"), "C_0805")
c("C7", "+3V0_MIC", "GND", "100n", ("U8", "VDD"))
c("C8", "+3V3", "GND", "100n", ("U1", "2"))
c("C9", "+3V3", "GND", "100n", ("U9", "VDD"))
c("C10", "+1V8", "GND", "100n", ("U7", "VDD"))
c("C11", "+3V3", "GND", "100n", ("U6", "IN"))
c("C12", "VBAT", "GND", "100n", ("U3", "VDD"))
add("C13", "C_0402", "100n", {"1": "+3V3", "2": "GND"}, at=(55.5, 18.0, 0))      # decoupling of J2 VDD (socket is on the bottom side; via to its pad)
c("C14", "+3V3", "GND", "100n", ("DS1", "VDD"))
c("C15", "VBUS", "GND", "10u", ("U2", "IN"), "C_0603")
c("C16", "SYS", "GND", "10u", ("U2", "OUT"), "C_0603")
c("C17", "+3V0_MIC", "GND", "10u", ("U8", "VDD"), "C_0603")
c("C18", "+3V0_MIC", "GND", "1u", ("U8", "VDD"))
c("C19", "+1V8", "GND", "1u", ("U6", "OUT"))
c("C20", "+3V3", "GND", "1u", ("U5", "IN"))
c("C21", "BTN_CAP", "GND", "100n", ("SW1", "1"))
add("D1", "SOD-123", "1N4148W", {"K": "VLED_BUZ", "A": "BUZ_DRAIN"}, near=("Q1", "D"))
for i, (net, anchor) in enumerate((("GND", ("U2", "EP")), ("+3V3", ("U4", "VOUT")), ("+3V0_MIC", ("U8", "VDD")), ("+1V8", ("U6", "OUT")),
                                   ("SYS", ("U2", "OUT")), ("VBAT", ("BT1", "P")), ("I2S_BCLK", ("U1", "4")), ("I2S_WS", ("U1", "5")),
                                   ("I2S_DIN", ("U1", "6")), ("BUZ_DRAIN", ("Q1", "D"))), 1):
    add(f"TP{i}", "TP_D1.0", net, {"1": net}, near=anchor, mpn="test point")

# net class: width (mm)
POWER_NETS = {"VBUS", "SYS", "VBAT", "+3V3", "+3V0_MIC", "+1V8", "MIC_LDO", "VLED_BUZ", "BB_L1", "BB_L2"}
HIGH_CURRENT = {"VBUS", "SYS", "VBAT", "BB_L1", "BB_L2", "+3V3"}
ROUTE_ORDER_FIRST = ["I2S_BCLK", "I2S_WS", "I2S_DIN", "USB_DP", "USB_DN"]
