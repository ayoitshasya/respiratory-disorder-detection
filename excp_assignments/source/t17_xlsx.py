"""Task 17 - editable evidence workbook for the hardware assembly (photo log, inspection checklist, power-up measurements, prototype wiring).
The cells the student must fill in are yellow; nothing in them has been filled by this script."""
import csv
import os
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

EX = r"D:\respiratory-disorder-detection-main\excp_assignments"
SYS = EX + r"\system"
sys.path.insert(0, SYS + r"\pcb")
import pcb_lib as L

HDR = PatternFill("solid", fgColor="1F3A5F")
FILL = PatternFill("solid", fgColor="FFF4B8")
thin = Side(style="thin", color="999999")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)


def sheet(wb, title, header, rows, widths, fill_cols=(), note=None):
    ws = wb.create_sheet(title)
    r0 = 1
    if note:
        ws.cell(1, 1, note).font = Font(italic=True, color="7a5c00")
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(header))
        ws.row_dimensions[1].height = 34
        ws.cell(1, 1).alignment = Alignment(wrap_text=True, vertical="top")
        r0 = 2
    for j, h in enumerate(header, 1):
        c = ws.cell(r0, j, h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HDR
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.border = BOX
    for i, row in enumerate(rows, r0 + 1):
        for j, v in enumerate(row, 1):
            c = ws.cell(i, j, v)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = BOX
            if (j - 1) in fill_cols:
                c.fill = FILL
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = ws.cell(r0 + 1, 1)
    return ws


def main():
    wb = Workbook()
    wb.remove(wb.active)
    photo = [
        ("P1", "Student soldering", "Your hands, the soldering iron and the joint being made must be visible in the same photo (task requirement). Include the board in its fixture.", "", "", ""),
        ("P2", "Finished joints \u2013 USB-C J1", "close-up, joint fillets visible, scale reference (ruler / 1 mm grid)", "", "", ""),
        ("P3", "Finished joints \u2013 ESP32-S3 module U1 (edge pads + ground pad)", "close-up of the left, bottom and right pad rows", "", "", ""),
        ("P4", "Finished joints \u2013 fine-pitch parts U2, U4 (QFN / VSON)", "microscope or macro; no bridges, fillet at pad ends", "", "", ""),
        ("P5", "Finished joints \u2013 microphone U8 and sensors U7, U9", "close-up; microphone port hole visible from the bottom", "", "", ""),
        ("P6", "Finished joints \u2013 passives (0402 / 0603 / 0805), buttons, buzzer", "a row of passives showing even fillets, no tombstones", "", "", ""),
        ("P7", "Finished joints \u2013 headers J3 / J4, battery connector BT1", "through-hole fillets on both sides", "", "", ""),
        ("P8", "Whole board, top", "perpendicular, good light", "", "", ""),
        ("P9", "Whole board, bottom (microSD J2, test points)", "perpendicular, good light", "", "", ""),
        ("P10", "Bench power-up", "supply display and multimeter reading at TP2 (+3V3)", "", "", ""),
        ("P11", "Working check \u2013 I\u00b2C scan", "serial monitor screenshot listing 0x36, 0x57, 0x6A", "", "", ""),
        ("P12", "Working check \u2013 microphone recording", "waveform of a 10 s capture in the dashboard or an editor", "", "", ""),
    ]
    sheet(wb, "Photo log", ["ID", "What it shows", "What the photo must show", "File name", "Taken by", "Date"], photo, [6, 38, 60, 26, 16, 12], fill_cols=(3, 4, 5),
          note="Fill in the yellow cells with YOUR OWN photos. No photo has been created or filled in by the assistant. Required by the task: a photo showing the student soldering and clear photos of the finished joints.")

    insp = [
        ("I1", "Bare board", "No shorts: resistance GND\u2013+3V3, GND\u2013SYS, GND\u2013VBUS", "> 1 k\u03a9 each", "", ""),
        ("I2", "Solder joints (all)", "Wetting: concave fillet, smooth and shiny, solder flows onto pad and lead (IPC-A-610 Class 2 acceptable)", "visual / 10x", "", ""),
        ("I3", "Solder joints (all)", "No bridges between adjacent pads (especially U2, U4, U7, U9, U1 pad rows)", "visual / 10x", "", ""),
        ("I4", "0402 / 0603 chips", "No tombstoning, no skew > 50 % of pad width", "visual", "", ""),
        ("I5", "ESP32 module", "Module flat, all edge pads wetted, ground pad soldered (heat sink pad)", "visual / X-ray if available", "", ""),
        ("I6", "microSD socket J2", "Shield tabs and all contact pads wetted, card inserts and ejects", "visual + card test", "", ""),
        ("I7", "USB-C J1", "Shell tabs soldered, no solder in the mouth, plug seats fully", "visual + plug test", "", ""),
        ("I8", "Polarity", "Diodes D1 (cathode to VLED_BUZ), D3 TVS, tantalum/polymer C1, C2, battery connector polarity", "visual vs. silkscreen", "", ""),
        ("I9", "Flux residue", "Cleaned with isopropanol; none under the microphone port", "visual", "", ""),
        ("I10", "Microphone", "Port hole free, gasket seated, no flux in the hole", "visual", "", ""),
    ]
    sheet(wb, "Inspection checklist", ["ID", "Item", "Criterion", "Method / limit", "Result (OK / defect)", "Remark / rework"], insp, [6, 24, 70, 24, 18, 30], fill_cols=(4, 5))

    pw = [
        ("M1", "VBUS (TP5 side of D3)", "5.0 V \u00b1 5 %", "bench supply 5 V, current limit 200 mA, no battery", "", "", ""),
        ("M2", "SYS (TP5)", "4.4 \u2026 5.0 V", "charger power-path", "", "", ""),
        ("M3", "+3V3 (TP2)", "3.30 V \u00b1 2 % (3.23 \u2026 3.37)", "TPS63021 output", "", "", ""),
        ("M4", "+3V0_MIC (TP3)", "3.00 V \u00b1 3 %", "TPS7A2030 (not TPS7A2033)", "", "", ""),
        ("M5", "+1V8 (TP4)", "1.80 V \u00b1 3 %", "MIC5504-1.8", "", "", ""),
        ("M6", "Supply current, idle firmware", "about 55 mA (design budget, to be measured)", "DMM in series with VBUS", "", "", ""),
        ("M7", "Charge current with LiPo (Task 10 HM-8)", "0.79 A (R8 = 1.13 k\u03a9)", "DMM in series with the battery", "", "", ""),
        ("M8", "I\u00b2C scan", "0x36, 0x57, 0x6A present; rise time about 600 ns", "ESP32 console / scope on SDA", "", "", ""),
        ("M9", "I\u00b2S microphone noise floor (Task 10 HM-3)", "\u2264 \u221285 dBFS(A) (\u221291 + 6 dB)", "10 s capture in a quiet room", "", "", ""),
        ("M10", "Buzzer FET drop (Task 10 HM-10)", "V_DS < 50 mV with the transducer running", "scope on TP10", "", "", ""),
    ]
    sheet(wb, "Power-up measurements", ["ID", "Quantity", "Expected (from the design)", "Condition", "Measured", "Pass / fail", "Date / instrument"], pw, [6, 38, 34, 38, 14, 12, 22], fill_cols=(4, 5, 6),
          note="Expected values come from Task 13 / Task 14. The 'Measured' column is deliberately empty.")

    pins = []
    with open(SYS.replace("\\system", "") + r"\design_files\pinmap_esp32s3.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["gpio"].startswith("IO") and r["direction"] != "-" and "Keep clear" not in r["function"] and "Reserved" not in r["function"]:
                pins.append((r["function"], r["net"], r["gpio"], r["note"], "", ""))
    sheet(wb, "Prototype wiring", ["Function", "Net", "ESP32-S3 GPIO", "Connect to / note (from the Rev A.1 pin map)", "Wire colour used", "Checked (continuity)"], pins, [26, 14, 14, 70, 16, 16], fill_cols=(4, 5),
          note="For a first prototype on breakout modules (ESP32-S3-DevKitC-1 with N16R8 module + ICS-43434, MAX30102, LSM6DSO, MAX17048, microSD breakouts): use the same GPIO numbers so that the firmware pin map in hal_esp32.h does not change.")
    wb.save(EX + r"\Task17_Assembly_Evidence_Log.xlsx")
    print("saved xlsx")


if __name__ == "__main__":
    main()
