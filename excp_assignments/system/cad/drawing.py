"""drawing.py - dimensioned 2D drawing of the enclosure (plan view, vertical stack, key-dimension table), matplotlib.
Every number comes from enclosure.py, so the drawing cannot drift from the model."""
import math
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle

import enclosure as E

OUT = E.OUT
ASSETS = os.path.abspath(os.path.join(E.HERE, "..", "..", "assets"))


def dim(ax, p0, p1, text, off=4.0, vertical=False, fs=7.5):
    """dimension line with arrows and text; off = offset of the dimension line from the measured points."""
    (x0, y0), (x1, y1) = p0, p1
    if vertical:
        xo = x0 + off
        ax.annotate("", xy=(xo, y0), xytext=(xo, y1), arrowprops=dict(arrowstyle="<->", lw=0.7, color="#222"))
        ax.plot([x0, xo + 0.8 * np.sign(off)], [y0, y0], lw=0.4, color="#666")
        ax.plot([x1, xo + 0.8 * np.sign(off)], [y1, y1], lw=0.4, color="#666")
        ax.text(xo + 0.6 * np.sign(off), (y0 + y1) / 2, text, rotation=90, va="center", ha="left" if off > 0 else "right", fontsize=fs)
    else:
        yo = y0 + off
        ax.annotate("", xy=(x0, yo), xytext=(x1, yo), arrowprops=dict(arrowstyle="<->", lw=0.7, color="#222"))
        ax.plot([x0, x0], [y0, yo + 0.8 * np.sign(off)], lw=0.4, color="#666")
        ax.plot([x1, x1], [y1, yo + 0.8 * np.sign(off)], lw=0.4, color="#666")
        ax.text((x0 + x1) / 2, yo + 0.6 * np.sign(off), text, ha="center", va="bottom" if off > 0 else "top", fontsize=fs)


def drawing():
    fig = plt.figure(figsize=(16, 11.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.22, wspace=0.12)

    # ---------------- plan view
    ax = fig.add_subplot(gs[0, :])
    ax.set_aspect("equal")
    ax.add_patch(FancyBboxPatch((E.X0, E.Y0), E.OW, E.OH, boxstyle=f"round,pad=0,rounding_size={E.CORNER_R}", fc="#eef1f6", ec="k", lw=1.6))
    ax.add_patch(Rectangle((0, 0), E.BW, E.BH, fc="none", ec="#2b8a3e", lw=1.0, ls="--"))
    ax.text(30.0, E.BH - 1.6, "PCB 72 x 50 (dashed)", color="#2b8a3e", fontsize=7)
    for (hx, hy) in E.HOLES:
        ax.add_patch(Circle((hx, hy), E.SCREW_D / 2, fc="white", ec="k", lw=0.8))
        ax.add_patch(Circle((hx, hy), 2.3, fc="none", ec="k", lw=0.5, ls=":"))
    for nm, (x, y), r in (("CAP", E.SW_CAP, E.CAP_HOLE_R), ("MODE", E.SW_MODE, E.CAP_HOLE_R), ("BOOT", E.SW_BOOT, 0.8), ("RESET", E.SW_RST, 0.8)):
        ax.add_patch(Circle((x, y), r, fc="#ffd9a8" if r > 1 else "white", ec="k", lw=0.8))
        ax.annotate(nm, (x, y), xytext=(x + 3.0, y - 0.9), fontsize=7)
    ax.add_patch(Circle(E.LED, 1.55, fc="#d6e6ff", ec="k", lw=0.8))
    ax.annotate("RGB light pipe", E.LED, xytext=(E.LED[0] - 14, E.LED[1] + 1.0), fontsize=7)
    grille = [(E.BUZ[0], E.BUZ[1])] + [(E.BUZ[0] + 2.6 * math.cos(math.radians(60 * k)), E.BUZ[1] + 2.6 * math.sin(math.radians(60 * k))) for k in range(6)] \
        + [(E.BUZ[0] + 4.8 * math.cos(math.radians(30 * k + 15)), E.BUZ[1] + 4.8 * math.sin(math.radians(30 * k + 15))) for k in range(12)]
    for (bx, by) in grille:
        ax.add_patch(Circle((bx, by), 0.6, fc="white", ec="k", lw=0.5))
    ax.annotate("buzzer grille (19 holes, 1.2 mm)", E.BUZ, xytext=(E.BUZ[0] - 14, E.BUZ[1] - 12.0), fontsize=7)
    ax.add_patch(Ellipse((65.5, E.PPG[1]), 15, 14, fc="#e7f5e1", ec="k", lw=0.8, ls="--"))
    ax.add_patch(Rectangle((E.PPG[0] - 3.2, E.PPG[1] - 2.5), 6.4, 5.0, fc="#aab", ec="k", lw=0.8))
    ax.annotate("finger cradle 15 x 14 x 1.2 + PPG window 6.4 x 5", (65.5, E.PPG[1] + 7.0), xytext=(34, 51.0), fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.add_patch(Circle(E.BELL_C, E.BELL_R, fc="none", ec="#a33", lw=1.0, ls="-."))
    ax.add_patch(Circle(E.BELL_C, E.BELL_CAV_R, fc="none", ec="#a33", lw=0.6, ls=":"))
    ax.annotate("bell (underside) R13, cavity R10", E.BELL_C, xytext=(-1.5, 22.0), fontsize=7, color="#a33")
    ax.add_patch(Rectangle((E.BATT_POS[0] - E.BATT[0] / 2, E.BATT_POS[1] - E.BATT[1] / 2), E.BATT[0], E.BATT[1], fc="none", ec="#b8860b", lw=1.0, ls="--"))
    ax.text(E.BATT_POS[0] + 6, E.BATT_POS[1] + 9, "battery 40 x 25 (below the PCB)", ha="center", va="center", fontsize=7, color="#b8860b")
    ax.add_patch(Rectangle((E.SD[0] - 6.5, E.Y0), 13, E.WALL + E.GAP, fc="#556", ec="k"))
    ax.annotate("microSD slot 13 x 2.2 (bottom wall)", (E.SD[0], E.Y0), xytext=(E.SD[0] - 16, E.Y0 - 4.0), fontsize=7)
    ax.add_patch(Rectangle((E.X0, E.USBC[1] - 4.8), E.WALL + E.GAP, 9.6, fc="#556", ec="k"))
    ax.annotate("USB-C notch 9.6 x 3.8 (left wall)", (E.X0, E.USBC[1]), xytext=(E.X0 - 1, E.USBC[1] - 13.0), fontsize=7)
    dim(ax, (E.X0, E.Y0), (E.X0 + E.OW, E.Y0), f"{E.OW:.1f}", off=-9.0)
    dim(ax, (E.X0 + E.OW, E.Y0), (E.X0 + E.OW, E.Y0 + E.OH), f"{E.OH:.1f}", off=6.5, vertical=True)
    dim(ax, (0, E.BH), (E.BW, E.BH), "72 (PCB)", off=5.5)
    ax.set_xlim(E.X0 - 8, E.X0 + E.OW + 12)
    ax.set_ylim(E.Y0 - 15, E.Y0 + E.OH + 9)
    ax.set_title("A - Plan view of the front cover (mm). Positions are board coordinates (origin = PCB lower-left corner)", fontsize=10, weight="bold")
    ax.axis("off")

    # ---------------- vertical stack
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_aspect("equal")
    W = 30
    zs = [("back-shell floor", 0, E.FLOOR, "#6f86a8"), ("battery pocket (cell 5.0 + 0.5 foam)", E.FLOOR, E.PCB_Z0, "#e8d98a"), ("PCB 1.6", E.PCB_Z0, E.PCB_Z1, "#2f9e5f"),
          ("component zone (tallest 4.3 + 0.5 + 0.3)", E.PCB_Z1, E.COVER_UNDER, "#d9d9de"), ("front cover 2.0", E.COVER_UNDER, E.COVER_TOP, "#b9c3d6")]
    for nm, z0, z1, col in zs:
        ax2.add_patch(Rectangle((0, z0), W, z1 - z0, fc=col, ec="k", lw=0.8))
        ax2.text(W / 2, (z0 + z1) / 2, f"{nm}   z {z0:.1f} - {z1:.1f}", ha="center", va="center", fontsize=7.5)
    ax2.add_patch(Rectangle((W * 0.12, -E.BELL_H), W * 0.45, E.BELL_H, fc="#a9b8d3", ec="k", lw=0.8))
    ax2.add_patch(Rectangle((W * 0.12 + 3.0, -E.BELL_H), W * 0.45 - 6.0, E.BELL_CAV_D, fc="white", ec="k", lw=0.6))
    ax2.text(W * 0.345, -E.BELL_H + 1.6, "sealed cavity 1.0 cm3", ha="center", fontsize=7)
    ax2.text(W * 0.345, -E.BELL_H - 1.8, f"bell {E.BELL_H:.0f} mm", ha="center", fontsize=7)
    dim(ax2, (W, 0), (W, E.COVER_TOP), f"{E.COVER_TOP:.1f}", off=2.5, vertical=True)
    dim(ax2, (0, -E.BELL_H), (0, E.COVER_TOP), f"{E.COVER_TOP + E.BELL_H:.1f} overall", off=-2.5, vertical=True)
    ax2.set_xlim(-9, W + 8)
    ax2.set_ylim(-E.BELL_H - 4, E.COVER_TOP + 3)
    ax2.set_title("B - Vertical stack (section schematic, mm)", fontsize=10, weight="bold")
    ax2.axis("off")

    # ---------------- key dimensions
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    rows = [("Outer size (L x W x H body)", f"{E.OW:.1f} x {E.OH:.1f} x {E.COVER_TOP:.1f} mm  (+ {E.BELL_H:.0f} mm bell)"),
            ("Wall / floor / cover", f"{E.WALL} / {E.FLOOR} / {E.TOP} mm,  PCB clearance {E.GAP} mm"),
            ("Corner radius outer / inner", f"{E.CORNER_R} / {E.CAV_R} mm"),
            ("Screws / inserts", "4 x M2 x 13 pan head, heat-set insert M2 x 4 (hole 3.2)"),
            ("Battery pocket", f"cell {E.BATT[0]:.0f} x {E.BATT[1]:.0f} x {E.BATT[2]:.0f}, pocket {E.BATT[0] + 0.6:.1f} x {E.BATT[1] + 0.6:.1f} x {E.POCKET_Z}"),
            ("PCB seat", f"z {E.PCB_Z0:.1f} - {E.PCB_Z1:.1f}  (on 4 bosses R2.7)"),
            ("Cover underside / component ceiling", f"z {E.COVER_UNDER:.1f}; tallest part C1/C2 top z {E.PCB_Z1 + 4.3:.1f}"),
            ("Button caps (CAP, MODE)", f"hole R{E.CAP_HOLE_R}, head R{E.CAP_HEAD_R}, flange R{E.CAP_FLANGE_R}, rest gap 0.2"),
            ("USB-C notch", "9.6 x 3.8 mm, centre z 10.75, y 13.2"),
            ("microSD slot", "13.0 x 2.2 mm, centre x 52.0, bottom wall"),
            ("Sound path", "R10 x 3.2 cavity > 1.8 mm channel > PCB hole 0.9; foam 0.3"),
            ("Printing", "PETG/PLA 0.2 mm, 3 walls, 20 % gyroid; MJF PA12 for series")]
    for i, (a, b) in enumerate(rows):
        y = 1.0 - i * 0.082
        ax3.text(0.0, y, a, fontsize=8.2, weight="bold", va="top")
        ax3.text(0.42, y, b, fontsize=8.2, va="top")
        ax3.plot([0, 1], [y - 0.06, y - 0.06], lw=0.3, color="#999")
    ax3.set_title("C - Key dimensions", fontsize=10, weight="bold")
    fig.savefig(os.path.join(OUT, "drawing_dimensions.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)
    shutil.copy(os.path.join(OUT, "drawing_dimensions.png"), os.path.join(ASSETS, "fig19_8_dimensions.png"))


if __name__ == "__main__":
    drawing()
    print("drawing written")
