"""
render_cad.py - shaded views of the enclosure (VTK off-screen) + dimensioned drawing (matplotlib).

    set PYTHONPATH=<cadquery install>   &   python render_cad.py
Writes out/view_*.png and out/drawing_dimensions.png (copied to ../../assets/fig19_*).
"""
import math
import os
import shutil
import sys

import cadquery as cq
import numpy as np
import vtk
from vtk.util import numpy_support

import enclosure as E

OUT = E.OUT
ASSETS = os.path.abspath(os.path.join(E.HERE, "..", "..", "assets"))


def poly(shape, color, opacity=1.0, dz=0.0):
    """CadQuery shape -> VTK actor via tessellation."""
    verts, tris = [], []
    for s in shape.vals() if hasattr(shape, "vals") else [shape]:
        v, t = s.tessellate(0.05, 0.2)
        off = len(verts)
        verts += [(p.x, p.y, p.z + dz) for p in v]
        tris += [(a + off, b + off, c + off) for a, b, c in t]
    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(np.array(verts, float), deep=True))
    cells = vtk.vtkCellArray()
    for a, b, c in tris:
        cells.InsertNextCell(3, [a, b, c])
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(cells)
    nrm = vtk.vtkPolyDataNormals()
    nrm.SetInputData(pd)
    nrm.SetFeatureAngle(40)
    nrm.SplittingOn()
    nrm.ConsistencyOff()
    nrm.AutoOrientNormalsOff()
    m = vtk.vtkPolyDataMapper()
    m.SetInputConnection(nrm.GetOutputPort())
    a = vtk.vtkActor()
    a.SetMapper(m)
    p = a.GetProperty()
    p.SetColor(*color)
    p.SetOpacity(opacity)
    p.SetSpecular(0.25)
    p.SetSpecularPower(25)
    p.BackfaceCullingOff()
    return a


def render(actors, path, eye, focal, up=(0, 0, 1), size=(1500, 1000), bg=(0.97, 0.97, 0.98), parallel=None, title=None):
    ren = vtk.vtkRenderer()
    ren.SetBackground(*bg)
    ren.SetBackground2(0.82, 0.85, 0.9)
    ren.GradientBackgroundOn()
    for a in actors:
        ren.AddActor(a)
    cam = ren.GetActiveCamera()
    cam.SetPosition(*eye)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(*up)
    if parallel:
        cam.ParallelProjectionOn()
        cam.SetParallelScale(parallel)
    light = vtk.vtkLight()
    light.SetLightTypeToHeadlight()
    ren.AddLight(light)
    ren.TwoSidedLightingOn()
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetMultiSamples(8)
    rw.AddRenderer(ren)
    rw.SetSize(*size)
    rw.Render()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.Update()
    wr = vtk.vtkPNGWriter()
    wr.SetFileName(path)
    wr.SetInputConnection(w2i.GetOutputPort())
    wr.Write()


def main():
    os.makedirs(OUT, exist_ok=True)
    import drawing
    drawing.drawing()
    parts = E.build()
    comps = E.components()
    cx, cy = E.BW / 2, E.BH / 2
    zmid = (E.COVER_TOP - E.BELL_H) / 2

    def actors(explode=0.0, section=None, show_comps=True, cover_op=1.0, shell_op=1.0):
        out = []
        out.append(poly(parts["back_shell"], (0.22, 0.32, 0.48), shell_op, dz=-explode))
        if show_comps:
            out.append(poly(parts["battery"], (0.85, 0.75, 0.2), 1.0, dz=-explode * 0.4))
            out.append(poly(parts["pcb"], (0.05, 0.45, 0.25), 1.0, dz=0))
            for c in comps:
                x0, y0, z0, x1, y1, z1 = c["box"]
                if z1 - z0 > 0.05:
                    col = (0.9, 0.85, 0.7) if c["ref"] in ("J1", "J2", "BT1") else ((0.12, 0.12, 0.14) if c["ref"].startswith("U") else (0.35, 0.35, 0.38))
                    out.append(poly(E.box(x0, y0, z0, x1, y1, z1), col, 1.0, dz=(-explode * 0.4 if c["side"] == "bottom" else 0)))
        out.append(poly(parts["front_cover"], (0.88, 0.9, 0.94), cover_op, dz=explode * 1.2))
        out.append(poly(parts["btn_cap_cap"], (0.95, 0.55, 0.12), 1.0, dz=explode * 1.5))
        out.append(poly(parts["btn_cap_mode"], (0.2, 0.65, 0.35), 1.0, dz=explode * 1.5))
        out.append(poly(parts["light_pipe"], (0.9, 0.95, 1.0), 0.85, dz=explode * 1.3))
        return out

    # 1 assembled, front/top, iso
    render(actors(show_comps=False), os.path.join(OUT, "view_assembled_front.png"), (cx - 95, cy - 120, 95), (cx, cy, 8))
    # 2 assembled, back with the bell
    render(actors(show_comps=False), os.path.join(OUT, "view_assembled_back.png"), (cx + 70, cy - 110, -85), (cx, cy, 6), up=(0, 0, 1))
    # 3 exploded
    render(actors(explode=16), os.path.join(OUT, "view_exploded.png"), (cx - 110, cy - 150, 80), (cx, cy, 10), size=(1500, 1150))
    # 4 section through the bell and the PCB (cut plane y = 38): build a clipped shell by boolean and render both halves
    cutter = E.box(-10, 38.0, -20, 90, 80, 40)
    half = {k: v.cut(cutter) for k, v in parts.items() if k in ("back_shell", "front_cover", "pcb")}
    acts = [poly(half["back_shell"], (0.22, 0.32, 0.48)), poly(half["front_cover"], (0.88, 0.9, 0.94)), poly(half["pcb"], (0.05, 0.45, 0.25))]
    for c in comps:
        x0, y0, z0, x1, y1, z1 = c["box"]
        if z1 - z0 > 0.05 and y0 < 38.0:
            acts.append(poly(E.box(x0, y0, z0, x1, min(y1, 38.0), z1), (0.15, 0.15, 0.17)))
    render(acts, os.path.join(OUT, "view_section_y38.png"), (30, 38 + 130, 20), (30, 38, 7), size=(1600, 900), parallel=30)
    # 5 section through the USB-C / battery region at x = 48 (battery) looking along x
    cutter2 = E.box(48.0, -10, -20, 100, 80, 40)
    half2 = {k: v.cut(cutter2) for k, v in parts.items() if k in ("back_shell", "front_cover", "pcb", "battery")}
    acts = [poly(half2["back_shell"], (0.22, 0.32, 0.48)), poly(half2["front_cover"], (0.88, 0.9, 0.94)), poly(half2["pcb"], (0.05, 0.45, 0.25)),
            poly(half2["battery"], (0.85, 0.75, 0.2))]
    for c in comps:
        x0, y0, z0, x1, y1, z1 = c["box"]
        if z1 - z0 > 0.05 and x0 < 48.0:
            acts.append(poly(E.box(x0, y0, z0, min(x1, 48.0), y1, z1), (0.15, 0.15, 0.17)))
    render(acts, os.path.join(OUT, "view_section_x48.png"), (48 + 130, 26, 15), (48, 26, 8), size=(1600, 900), parallel=33)
    # 6 plan view (top), ortho
    render(actors(show_comps=False), os.path.join(OUT, "view_top.png"), (cx, cy, 200), (cx, cy, 0), up=(0, 1, 0), size=(1500, 1100), parallel=34)
    # 7 inside: back shell + components with the cover removed (plan, 3/4)
    a = actors(show_comps=True)
    a = [x for x in a][:-4]            # drop cover + caps + light pipe
    render(a, os.path.join(OUT, "view_inside.png"), (cx - 60, cy - 110, 110), (cx, cy, 8))
    for src, dst in (("view_assembled_front.png", "fig19_1_assembled_front.png"), ("view_assembled_back.png", "fig19_2_assembled_back.png"),
                     ("view_exploded.png", "fig19_3_exploded.png"), ("view_section_y38.png", "fig19_4_section_bell.png"),
                     ("view_section_x48.png", "fig19_5_section_battery.png"), ("view_inside.png", "fig19_6_inside_fit.png"), ("view_top.png", "fig19_7_top_plan.png")):
        shutil.copy(os.path.join(OUT, src), os.path.join(ASSETS, dst))
    print("rendered")


if __name__ == "__main__":
    main()
