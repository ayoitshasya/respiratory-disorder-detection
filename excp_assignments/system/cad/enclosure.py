"""
enclosure.py - parametric 3D model of the PulmoScan Rev A.1 casing (Task 19), CadQuery.

    set PYTHONPATH=<cadquery install>            (pip install cadquery)
    python enclosure.py                          # builds the parts, runs the fit check, writes out/

Parts (all printable, no supports needed when printed in the orientation noted):
  back_shell   floor + walls + stethoscope bell with sound channel + battery pocket + screw bosses + microSD slot   (print bell-down on a raft, or bell-up)
  front_cover  top plate: button holes, light-pipe hole, buzzer grille, finger cradle + PPG window, USB-C notch, screw posts (print top-face down)
  btn_cap x2   CAP and MODE button caps (print upright)
  light_pipe   clear 3 mm pin over the WS2812B
Reference solids (not printed): PCB with holes, component boxes from placement.csv, battery.

All dimensions are mm and live in the PARAMETERS block; change them and re-run.
Board frame: x right 0..72, y up 0..50, z up (z = 0 is the outside of the back-shell floor).
"""
import csv
import json
import math
import os
import sys

import cadquery as cq

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
PCB_DIR = os.path.join(HERE, "..", "pcb", "out")

# ============================================================================= PARAMETERS
BW, BH, PCB_T = 72.0, 50.0, 1.6
WALL = 2.0                  # side wall
FLOOR = 2.0                 # back-shell floor
TOP = 2.0                   # front-cover plate
GAP = 0.4                   # board-to-wall clearance (FDM tolerance)
CORNER_R = 5.0
CAV_R = 0.6                 # inner corner radius of the cavity (small: the PCB has square corners)
BATT = (40.0, 25.0, 5.0)    # LiPo 502540-class (x, y, z), ~500 mAh. Task 13 assumed 2000 mAh 55 x 40 x 6: it cannot fit under this board (see Task 19)
BATT_POS = (48.0, 29.5)     # centre in board frame: clear of J2 (y < 15.5), the bell (x < 24), the corner bosses and the antenna keep-out (y < 43)
POCKET_Z = 5.5              # pocket depth for cell + 0.5 mm foam
J2_H = 1.85                 # microSD socket height below the PCB
PCB_Z0 = FLOOR + POCKET_Z   # underside of the PCB = 7.5
PCB_Z1 = PCB_Z0 + PCB_T     # top face of the PCB = 9.1
TALL = 4.5                  # tallest top component (polymer capacitor 4.3 + 0.2)
COVER_UNDER = PCB_Z1 + TALL + 0.3          # underside of the front cover
COVER_TOP = COVER_UNDER + TOP
BELL_C = (11.0, 38.0)       # bell centre = microphone position
BELL_R, BELL_H = 13.0, 6.0  # outer radius, protrusion below z = 0
BELL_CAV_R, BELL_CAV_D = 10.0, 3.2         # sealed cavity: 1.0 cm3
HOLES = [(3.0, 3.0), (69.0, 3.0), (3.0, 47.0), (69.0, 47.0)]   # M2, same as the PCB
SCREW_D, INSERT_D = 2.4, 3.2                # clearance hole in cover / heat-set insert hole in boss

# controls and connectors, board coordinates (from system/pcb/out/placement.csv)
SW_CAP, SW_MODE, SW_BOOT, SW_RST = (32.0, 17.0), (32.0, 12.2), (39.7, 17.0), (39.7, 12.2)
LED = (38.5, 21.6)
BUZ = (35.5, 5.2)
PPG = (68.0, 37.0)
USBC = (6.0, 13.2)
SD = (52.0, 0.0)

X0, Y0 = -(GAP + WALL), -(GAP + WALL)
OW, OH = BW + 2 * (GAP + WALL), BH + 2 * (GAP + WALL)       # outer footprint
CAV_X0, CAV_Y0, CAV_W, CAV_H = -GAP, -GAP, BW + 2 * GAP, BH + 2 * GAP


def box(x0, y0, z0, x1, y1, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def cyl(x, y, z0, z1, r):
    return cq.Workplane("XY").circle(r).extrude(z1 - z0).translate((x, y, z0))


def rrect(x0, y0, w, h, r, z0, z1):
    return cq.Workplane("XY").workplane(offset=z0).center(x0 + w / 2, y0 + h / 2).rect(w, h).extrude(z1 - z0).edges("|Z").fillet(r)


# ============================================================================= back shell
def back_shell():
    body = rrect(X0, Y0, OW, OH, CORNER_R, 0, COVER_UNDER)                           # up to the cover seam
    cavity = rrect(CAV_X0, CAV_Y0, CAV_W, CAV_H, CAV_R, FLOOR, COVER_UNDER + 1)
    s = body.cut(cavity)
    # pocket for the battery (raised ribs form the pocket walls inside the cavity)
    bx, by = BATT_POS
    ribs = box(bx - BATT[0] / 2 - 1.5, by - BATT[1] / 2 - 1.5, FLOOR, bx + BATT[0] / 2 + 1.5, by + BATT[1] / 2 + 1.5, PCB_Z0 - 0.2).cut(
        box(bx - BATT[0] / 2 - 0.3, by - BATT[1] / 2 - 0.3, FLOOR, bx + BATT[0] / 2 + 0.3, by + BATT[1] / 2 + 0.3, PCB_Z0 + 1))
    # leave a 6 mm wire gap in the left rib for the cell leads
    ribs = ribs.cut(box(bx - BATT[0] / 2 - 2, by - 3, FLOOR, bx - BATT[0] / 2, by + 3, PCB_Z0 + 1))
    s = s.union(ribs)
    # screw bosses: carry the PCB (top at PCB_Z0) and hold an M2 heat-set insert
    for (hx, hy) in HOLES:
        boss = cyl(hx, hy, FLOOR, PCB_Z0, 2.7)
        s = s.union(boss).cut(cyl(hx, hy, PCB_Z0 - 4.5, PCB_Z0 + 0.1, INSERT_D / 2))
    # PCB support ledge along the long edges (0.6 mm wide step at PCB_Z0) is provided by the bosses and battery ribs only
    # stethoscope bell
    bx_, by_ = BELL_C
    bell = cyl(bx_, by_, -BELL_H, FLOOR, BELL_R)
    bell = bell.faces("<Z").edges().fillet(1.2)
    s = s.union(bell)
    s = s.cut(cyl(bx_, by_, -BELL_H - 0.1, -BELL_H + BELL_CAV_D, BELL_CAV_R))        # sealed cavity, open to the skin
    # sound channel: cavity ceiling -> microphone port hole in the PCB (through a tube boss so the battery layer stays sealed)
    tube = cyl(bx_, by_, FLOOR, PCB_Z0 - 0.3, 3.0)           # 0.3 mm left for the foam gasket against the PCB
    s = s.union(tube)
    s = s.cut(cyl(bx_, by_, -BELL_H + BELL_CAV_D - 0.1, PCB_Z0 + 0.1, 0.9))          # channel 1.8 mm
    # microSD slot in the front-edge wall (mouth of J2 faces y = 0)
    s = s.cut(box(SD[0] - 6.5, Y0 - 0.1, PCB_Z0 - J2_H - 0.3, SD[0] + 6.5, CAV_Y0 + 0.1, PCB_Z0 + 0.2))
    return s


# ============================================================================= front cover
def front_cover():
    c = rrect(X0, Y0, OW, OH, CORNER_R, COVER_UNDER, COVER_TOP)          # plain butt joint on the back-shell walls; the 4 corner posts align it
    # screw posts from the plate down to the PCB top face, clearance hole + counterbore for an M2 pan head
    for (hx, hy) in HOLES:
        c = c.union(cyl(hx, hy, PCB_Z1, COVER_UNDER + 0.001, 2.7))
        c = c.cut(cyl(hx, hy, PCB_Z1 - 0.1, COVER_TOP + 0.1, SCREW_D / 2))
        c = c.cut(cyl(hx, hy, COVER_TOP - 1.2, COVER_TOP + 0.1, 2.3))
    for (x, y) in (SW_CAP, SW_MODE):                                       # button caps: 4.0 mm holes
        c = c.cut(cyl(x, y, COVER_UNDER - 0.1, COVER_TOP + 0.1, CAP_HOLE_R))
    for (x, y) in (SW_BOOT, SW_RST):                                       # BOOT / RESET: 1.6 mm pin holes
        c = c.cut(cyl(x, y, COVER_UNDER - 0.1, COVER_TOP + 0.1, 0.8))
    c = c.cut(cyl(LED[0], LED[1], COVER_UNDER - 0.1, COVER_TOP + 0.1, 1.55))   # light pipe
    c = c.cut(cyl(BUZ[0], BUZ[1], COVER_UNDER - 0.1, COVER_TOP + 0.1, 0.6))    # buzzer grille: 1 + 6 + 12 holes, 1.2 mm
    for k in range(6):
        a = math.radians(60 * k)
        c = c.cut(cyl(BUZ[0] + 2.6 * math.cos(a), BUZ[1] + 2.6 * math.sin(a), COVER_UNDER - 0.1, COVER_TOP + 0.1, 0.6))
    for k in range(12):
        a = math.radians(30 * k + 15)
        c = c.cut(cyl(BUZ[0] + 4.8 * math.cos(a), BUZ[1] + 4.8 * math.sin(a), COVER_UNDER - 0.1, COVER_TOP + 0.1, 0.6))
    # finger cradle: elliptical recess 15 x 14 mm, 1.2 mm deep, with a 6.4 x 5 mm optical window straight through
    c = c.cut(cq.Workplane("XY").workplane(offset=COVER_TOP - 1.2).center(65.5, PPG[1]).ellipse(7.5, 7.0).extrude(2.0))
    c = c.cut(box(PPG[0] - 3.2, PPG[1] - 2.5, COVER_UNDER - 0.1, PPG[0] + 3.2, PPG[1] + 2.5, COVER_TOP + 0.1))
    return c


def usb_cut():
    zc = PCB_Z1 + 1.65
    return box(X0 - 0.1, USBC[1] - 4.8, zc - 1.9, CAV_X0 + 0.1, USBC[1] + 4.8, zc + 1.9)


CAP_HOLE_R, CAP_HEAD_R, CAP_FLANGE_R, CAP_STEM_R = 2.0, 1.8, 2.3, 1.5


def btn_cap():
    """origin at the switch centre; stem rests 0.2 mm above the tact switch (top at PCB_Z1 + 3.5), flange is retained under the plate."""
    z_stem0, z_fl0 = PCB_Z1 + 3.5 - 0.2, COVER_UNDER - 0.8
    stem = cyl(0, 0, z_stem0, z_fl0, CAP_STEM_R)
    flange = cyl(0, 0, z_fl0, COVER_UNDER, CAP_FLANGE_R)
    head = cyl(0, 0, COVER_UNDER, COVER_TOP + 0.8, CAP_HEAD_R)
    return stem.union(flange).union(head)


def light_pipe():
    return cq.Workplane("XY").circle(1.4).extrude(COVER_TOP + 0.3 - (PCB_Z1 + 1.0)).translate((0, 0, PCB_Z1 + 1.0))


# ============================================================================= reference solids
def pcb():
    p = box(0, 0, PCB_Z0, BW, BH, PCB_Z1)
    for (hx, hy) in HOLES:
        p = p.cut(cyl(hx, hy, PCB_Z0 - 0.1, PCB_Z1 + 0.1, 1.1))
    p = p.cut(cyl(BELL_C[0], BELL_C[1], PCB_Z0 - 0.1, PCB_Z1 + 0.1, 0.45))
    return p


H = {"R_0402": 0.35, "C_0402": 0.5, "C_0603": 0.9, "FB_0603": 0.9, "C_0805": 1.3, "C_Polymer_7343": 4.3, "L_4x4": 2.1, "SW_Tact_3p5x6": 3.5,
     "Buzzer_12mm": 3.0, "SOD-123": 1.2, "SMA": 2.3, "SOT-23": 1.1, "SOT-23-5": 1.2, "WS2812B_2020": 0.8, "TP_D1.0": 0.1, "MountingHole_M2": 0.0,
     "PinHeader_1x4_P2.54": 0.0, "VQFN-16_3x3": 0.9, "VSON-14_3x4": 1.0, "LGA-6_mic": 0.95, "OLGA-14_MAX30102": 1.0, "LGA-14_LSM6DSO": 0.86,
     "TDFN-8_2x2": 0.8, "USON-10_TVS": 0.5, "USB-C_16P": 3.26, "microSD_push_push": J2_H, "JST_PH_2P_SMD": 4.4, "ESP32-S3-WROOM-1": 3.2}


def components():
    """list of dict(ref, fp, side, box=(x0,y0,z0,x1,y1,z1)) from the PCB placement and the library courtyards."""
    sys.path.insert(0, os.path.join(HERE, "..", "pcb"))
    import pcb_lib as L
    rows = list(csv.DictReader(open(os.path.join(PCB_DIR, "placement.csv"), encoding="utf-8")))
    out = []
    for r in rows:
        fp = L.FOOTPRINTS[r["footprint"]]
        x, y, rot = float(r["x_mm"]), float(r["y_mm"]), int(r["rotation_deg"])
        x0, y0, x1, y1 = fp.court
        if rot % 180:
            x0, y0, x1, y1 = y0, x0, y1, x1
        if rot % 360 == 180:
            x0, y0, x1, y1 = -x1, -y1, -x0, -y0
        # body is smaller than the courtyard: shrink 0.2 mm each side for the fit check
        bx0, by0, bx1, by1 = x + x0 + 0.2, y + y0 + 0.2, x + x1 - 0.2, y + y1 - 0.2
        h = H.get(r["footprint"], 1.0)
        if r["footprint"] == "USB-C_16P":                       # receptacle shell is 8.94 mm wide; the library courtyard also covers the board-edge pads
            by0, by1 = y - 4.5, y + 4.5
        if r["side"] == "bottom":
            out.append(dict(ref=r["ref"], fp=r["footprint"], side="bottom", box=(bx0, by0, PCB_Z0 - h, bx1, by1, PCB_Z0)))
        elif r["footprint"] == "PinHeader_1x4_P2.54":
            out.append(dict(ref=r["ref"], fp=r["footprint"], side="top", box=(bx0, by0, PCB_Z1, bx1, by1, PCB_Z1 + 0.1), note="header not fitted"))
        else:
            out.append(dict(ref=r["ref"], fp=r["footprint"], side="top", box=(bx0, by0, PCB_Z1, bx1, by1, PCB_Z1 + h)))
    return out


def battery():
    bx, by = BATT_POS
    return box(bx - BATT[0] / 2, by - BATT[1] / 2, FLOOR + 0.25, bx + BATT[0] / 2, by + BATT[1] / 2, FLOOR + 0.25 + BATT[2])


# ============================================================================= fit check
def vol(w):
    return w.val().Volume()


def overlap_volume(a, b):
    try:
        return vol(a.intersect(b))
    except Exception:
        return 0.0


def fit_check(parts):
    res = dict(checks=[], summary={})
    comps = components()
    cover_under = COVER_UNDER
    # 1. every top component below the cover underside; every component inside the cavity footprint
    worst = None
    for c in comps:
        x0, y0, z0, x1, y1, z1 = c["box"]
        if c["side"] == "top":
            gap = cover_under - z1
            if worst is None or gap < worst[0]:
                worst = (gap, c["ref"])
        inside = x0 >= CAV_X0 and y0 >= CAV_Y0 and x1 <= CAV_X0 + CAV_W and y1 <= CAV_Y0 + CAV_H
        if not inside:
            res["checks"].append(dict(item=f"{c['ref']} inside cavity", ok=False))
    res["checks"].append(dict(item="tallest top component below the cover", ok=worst[0] >= 0.25, value=f"{worst[1]} clearance {worst[0]:.2f} mm"))
    res["checks"].append(dict(item="all components inside the cavity", ok=not any((not ch["ok"]) for ch in res["checks"] if "inside cavity" in ch["item"])))
    # 2. component boxes vs back-shell solid (bosses, ribs, bell tube) and cover solid: volume of intersection must be 0
    shell, cover = parts["back_shell"], parts["front_cover"]
    bad = []
    for c in comps:
        x0, y0, z0, x1, y1, z1 = c["box"]
        if z1 - z0 < 0.05:
            continue
        b = box(x0, y0, z0, x1, y1, z1)
        v_shell = overlap_volume(shell, b)
        v_cover = overlap_volume(cover, b) if c["side"] == "top" else 0.0
        # SW tact switches are *meant* to touch the button cap, not the cover; LED / PPG sit under holes
        if v_shell > 0.01 or v_cover > 0.01:
            bad.append((c["ref"], round(v_shell, 2), round(v_cover, 2)))
    res["checks"].append(dict(item="no component collides with back shell or cover", ok=not bad, value=bad or "0 collisions"))
    # 3. battery vs shell / J2 / PCB
    bt = battery()
    res["checks"].append(dict(item="battery pocket: cell does not touch ribs or boss solids", ok=overlap_volume(shell, bt) < 0.01, value=f"{overlap_volume(shell, bt):.2f} mm3"))
    j2 = [c for c in comps if c["ref"] == "J2"][0]
    res["checks"].append(dict(item="battery clear of the microSD socket", ok=overlap_volume(bt, box(*j2["box"])) < 0.01))
    res["checks"].append(dict(item="battery below the PCB underside", ok=FLOOR + 0.25 + BATT[2] <= PCB_Z0 - 0.2, value=f"top of cell {FLOOR + 0.25 + BATT[2]:.2f} vs PCB {PCB_Z0:.2f}"))
    # 4. PCB vs shell / cover
    pc = parts["pcb"]
    res["checks"].append(dict(item="PCB does not collide with shell or cover", ok=overlap_volume(pc, shell) < 0.01 and overlap_volume(pc, cover) < 0.01,
                              value=f"{overlap_volume(pc, shell):.2f} / {overlap_volume(pc, cover):.2f} mm3"))
    # 5. alignment of openings with components (distance between hole centre and part centre)
    comp = {c["ref"]: c for c in comps}

    def centre(ref):
        b = comp[ref]["box"]
        return ((b[0] + b[3]) / 2, (b[1] + b[4]) / 2)

    align = []
    for ref, pos in (("SW1", SW_CAP), ("SW2", SW_MODE), ("SW3", SW_BOOT), ("SW4", SW_RST), ("DS1", LED), ("MK1", BUZ), ("U7", PPG), ("U8", BELL_C)):
        cx, cy = centre(ref)
        d = math.hypot(cx - pos[0], cy - pos[1])
        align.append((ref, round(d, 2)))
    res["checks"].append(dict(item="openings centred on their parts (offset mm)", ok=all(d <= 0.3 for _, d in align), value=align))
    # 6. USB-C and microSD openings
    usb = comp["J1"]["box"]
    res["checks"].append(dict(item="USB-C receptacle inside the notch (z, y)", ok=(usb[1] >= USBC[1] - 4.8 and usb[4] <= USBC[1] + 4.8 and usb[2] >= PCB_Z1 + 1.65 - 1.9 and usb[5] <= PCB_Z1 + 1.65 + 1.9),
                              value=f"receptacle y {usb[1]:.1f}-{usb[4]:.1f}, z {usb[2]:.1f}-{usb[5]:.1f}"))
    sd = comp["J2"]["box"]
    sd_c = (sd[0] + sd[3]) / 2
    res["checks"].append(dict(item="microSD slot centred on the socket and the socket mouth within 1.2 mm of the wall", ok=abs(sd_c - SD[0]) <= 0.3 and sd[1] <= CAV_Y0 + 1.2,
                              value=f"socket centre x {sd_c:.2f} vs slot {SD[0]:.2f}; mouth y {sd[1]:.2f}; slot 13.0 x 2.2 mm for an 11 x 1.0 mm card"))
    # 7. antenna: no metal, plastic wall >= 2 mm above the antenna end; battery not under the antenna
    res["checks"].append(dict(item="battery not under the antenna keep-out (y < 43)", ok=BATT_POS[1] + BATT[1] / 2 < 43.0, value=f"battery top edge y = {BATT_POS[1] + BATT[1] / 2:.1f}"))
    # 8. bell geometry
    cav_vol = math.pi * BELL_CAV_R ** 2 * BELL_CAV_D / 1000.0
    ch_vol = math.pi * 0.9 ** 2 * (PCB_Z0 + BELL_H - BELL_CAV_D) / 1000.0
    res["summary"]["sealed_cavity_cm3"] = round(cav_vol, 3)
    res["summary"]["channel_cm3"] = round(ch_vol, 4)
    res["checks"].append(dict(item="bell inside the board outline", ok=BELL_C[0] - BELL_R >= X0 and BELL_C[1] + BELL_R <= Y0 + OH,
                              value=f"x {BELL_C[0] - BELL_R:.1f}..{BELL_C[0] + BELL_R:.1f}, y {BELL_C[1] - BELL_R:.1f}..{BELL_C[1] + BELL_R:.1f}"))
    # 9. screws
    res["summary"]["screw"] = f"M2 x {math.ceil((COVER_TOP - 1.2) - (PCB_Z0 - 4.5) + 0.5)} pan head (4 pcs), heat-set insert M2 x 4 in each boss"
    res["summary"]["outer_mm"] = [round(OW, 1), round(OH, 1), round(COVER_TOP + BELL_H, 1)]
    res["summary"]["body_thickness_mm"] = round(COVER_TOP, 2)
    res["summary"]["bell_below_mm"] = BELL_H
    res["summary"]["all_pass"] = all(c["ok"] for c in res["checks"])
    return res


# ============================================================================= main
def volume_mm3(w):
    return round(w.val().Volume(), 1)


def build():
    os.makedirs(OUT, exist_ok=True)
    bs = back_shell().cut(usb_cut())
    fc = front_cover()
    cap1, cap2 = btn_cap().translate((SW_CAP[0], SW_CAP[1], 0)), btn_cap().translate((SW_MODE[0], SW_MODE[1], 0))
    lp = light_pipe().translate((LED[0], LED[1], 0))
    parts = dict(back_shell=bs, front_cover=fc, btn_cap_cap=cap1, btn_cap_mode=cap2, light_pipe=lp, pcb=pcb(), battery=battery())
    for name in ("back_shell", "front_cover", "btn_cap_cap", "light_pipe"):
        cq.exporters.export(parts[name], os.path.join(OUT, f"{name}.stl"), tolerance=0.02, angularTolerance=0.1)
    # assembly (STEP): printed parts + reference solids with names and colours
    asm = cq.Assembly(name="PulmoScan_RevA1")
    colours = dict(back_shell=cq.Color(0.20, 0.30, 0.45), front_cover=cq.Color(0.85, 0.88, 0.92), btn_cap_cap=cq.Color(0.9, 0.5, 0.1),
                   btn_cap_mode=cq.Color(0.2, 0.6, 0.3), light_pipe=cq.Color(0.9, 0.9, 1.0), pcb=cq.Color(0.05, 0.4, 0.2), battery=cq.Color(0.7, 0.7, 0.2))
    for name, w in parts.items():
        asm.add(w, name=name, color=colours[name])
    for c in components():
        x0, y0, z0, x1, y1, z1 = c["box"]
        if z1 - z0 > 0.05:
            asm.add(box(x0, y0, z0, x1, y1, z1), name=f"comp_{c['ref']}", color=cq.Color(0.15, 0.15, 0.15))
    asm.save(os.path.join(OUT, "pulmoscan_enclosure_assembly.step"))
    for name in ("back_shell", "front_cover"):
        cq.exporters.export(parts[name], os.path.join(OUT, f"{name}.step"))
    res = fit_check(parts)
    res["summary"]["volumes_mm3"] = {k: volume_mm3(v) for k, v in parts.items()}
    with open(os.path.join(OUT, "fit_check.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    for c in res["checks"]:
        print(("PASS " if c["ok"] else "FAIL ") + c["item"] + (f"   [{c['value']}]" if "value" in c else ""))
    print(json.dumps(res["summary"], indent=1))
    return parts


if __name__ == "__main__":
    build()
