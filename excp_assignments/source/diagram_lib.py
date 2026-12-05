"""
diagram_lib.py - tiny diagram engine used for Tasks 11, 12 and 13.
One definition -> (1) PNG/PDF via matplotlib, (2) editable .drawio (diagrams.net) XML.

Coordinates: pixels, origin top-left, y grows downward (same as draw.io).
Node kinds : box, round, term (terminator), decision, io, db, group, note, text, state, start, end
Edges      : Edge(src, dst, label, sides=("b","t"), via=[(x,y),...], style="solid|dash|bus", color)
"""
from dataclasses import dataclass, field
from xml.sax.saxutils import escape
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, Rectangle, FancyArrowPatch, Circle

PALETTE = {
    "power":   ("#fde8d0", "#c9772b"),
    "compute": ("#d6e6f7", "#2a6db0"),
    "audio":   ("#dcf1dc", "#3a8a3a"),
    "sensor":  ("#efe2f7", "#7b4aa0"),
    "io":      ("#fff6c9", "#b09a1a"),
    "store":   ("#e6e6e6", "#666666"),
    "sw":      ("#d9f0f2", "#23808a"),
    "ml":      ("#fbdcdc", "#b03a3a"),
    "ext":     ("#ffffff", "#444444"),
    "err":     ("#f9d0d0", "#b03a3a"),
    "ok":      ("#d5efd5", "#2f7d2f"),
    "dec":     ("#fff2b8", "#a8870f"),
    "proc":    ("#e3ecf7", "#2a6db0"),
    "plain":   ("#f4f4f4", "#555555"),
}


@dataclass
class Node:
    id: str
    x: float
    y: float
    w: float
    h: float
    label: str
    kind: str = "box"
    color: str = "plain"
    size: float = 9.0
    bold: bool = False
    align: str = "center"   # for group/ text: left/center
    valign: str = "center"  # group labels go to top


@dataclass
class Edge:
    src: str
    dst: str
    label: str = ""
    sides: tuple = ("b", "t")
    via: list = field(default_factory=list)
    style: str = "solid"
    color: str = "#333333"
    both: bool = False
    lpos: float = 0.5       # label position along the path 0..1
    loff: tuple = (0, 0)
    size: float = 8.0
    sp: float = 0.5         # source port offset along the side (0..1)
    dp: float = 0.5         # dest port offset along the side (0..1)


class Diagram:
    def __init__(self, name, width, height, title=None):
        self.name, self.W, self.H, self.title = name, width, height, title
        self.nodes, self.edges, self.order = {}, [], []

    # -- building
    def add(self, *a, **k):
        n = Node(*a, **k)
        self.nodes[n.id] = n
        self.order.append(n.id)
        return n

    def link(self, *a, **k):
        e = Edge(*a, **k)
        self.edges.append(e)
        return e

    def shift(self, dy, grow=True):
        for n in self.nodes.values():
            n.y += dy
        for e in self.edges:
            e.via = [(x, y + dy) for x, y in e.via]
        if grow:
            self.H += dy

    # -- geometry helpers
    def port(self, nid, side, off=0.5):
        n = self.nodes[nid]
        if side == "t":
            return (n.x + n.w * off, n.y)
        if side == "b":
            return (n.x + n.w * off, n.y + n.h)
        if side == "l":
            return (n.x, n.y + n.h * off)
        if side == "r":
            return (n.x + n.w, n.y + n.h * off)
        raise ValueError(side)

    def path(self, e):
        p0 = self.port(e.src, e.sides[0], e.sp)
        p1 = self.port(e.dst, e.sides[1], e.dp)
        pts = [p0] + list(e.via) + [p1]
        if not e.via:     # auto elbow when axes differ
            (x0, y0), (x1, y1) = p0, p1
            s0, s1 = e.sides
            if abs(x0 - x1) > 1 and abs(y0 - y1) > 1:
                if s0 in "bt" and s1 in "bt":
                    ym = (y0 + y1) / 2
                    pts = [p0, (x0, ym), (x1, ym), p1]
                elif s0 in "lr" and s1 in "lr":
                    xm = (x0 + x1) / 2
                    pts = [p0, (xm, y0), (xm, y1), p1]
                elif s0 in "bt" and s1 in "lr":
                    pts = [p0, (x0, y1), p1]
                else:
                    pts = [p0, (x1, y0), p1]
        return pts

    # -- matplotlib
    def render(self, path_png, path_pdf=None, dpi=170):
        fig = plt.figure(figsize=(self.W / 100, self.H / 100))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, self.W)
        ax.set_ylim(self.H, 0)
        ax.axis("off")
        if self.title:
            ax.text(self.W / 2, 16, self.title, ha="center", va="center", fontsize=13, weight="bold")
        # groups first
        for nid in self.order:
            n = self.nodes[nid]
            if n.kind == "group":
                self._draw_node(ax, n)
        for e in self.edges:
            self._draw_edge(ax, e)
        for nid in self.order:
            n = self.nodes[nid]
            if n.kind != "group":
                self._draw_node(ax, n)
        for e in self.edges:   # labels on top
            self._draw_edge_label(ax, e)
        fig.savefig(path_png, dpi=dpi, facecolor="white")
        if path_pdf:
            fig.savefig(path_pdf, facecolor="white")
        plt.close(fig)

    def _draw_node(self, ax, n):
        fc, ec = PALETTE.get(n.color, PALETTE["plain"])
        k = n.kind
        if k == "group":
            ax.add_patch(FancyBboxPatch((n.x, n.y), n.w, n.h, boxstyle="round,pad=0,rounding_size=10", fc=fc if n.color != "plain" else "none",
                                        ec=ec, lw=1.3, ls=(0, (5, 3)), alpha=0.35 if n.color != "plain" else 1, zorder=0))
            ax.text(n.x + 10, n.y + 8, n.label, ha="left", va="top", fontsize=n.size + 1.5, weight="bold", color=ec, zorder=1)
            return
        if k in ("box", "round", "state"):
            r = 4 if k == "box" else 12
            ax.add_patch(FancyBboxPatch((n.x, n.y), n.w, n.h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=1.4, zorder=2))
        elif k == "term":
            ax.add_patch(FancyBboxPatch((n.x, n.y), n.w, n.h, boxstyle=f"round,pad=0,rounding_size={n.h/2}", fc=fc, ec=ec, lw=1.6, zorder=2))
        elif k == "decision":
            pts = [(n.x + n.w / 2, n.y), (n.x + n.w, n.y + n.h / 2), (n.x + n.w / 2, n.y + n.h), (n.x, n.y + n.h / 2)]
            ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.4, zorder=2))
        elif k == "io":
            s = 14
            pts = [(n.x + s, n.y), (n.x + n.w, n.y), (n.x + n.w - s, n.y + n.h), (n.x, n.y + n.h)]
            ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.4, zorder=2))
        elif k == "db":
            ax.add_patch(Rectangle((n.x, n.y + 8), n.w, n.h - 16, fc=fc, ec=ec, lw=1.4, zorder=2))
            ax.add_patch(Ellipse((n.x + n.w / 2, n.y + 8), n.w, 16, fc=fc, ec=ec, lw=1.4, zorder=3))
            ax.add_patch(Ellipse((n.x + n.w / 2, n.y + n.h - 8), n.w, 16, fc=fc, ec=ec, lw=1.4, zorder=1))
            ax.add_patch(Rectangle((n.x + 1, n.y + 8), n.w - 2, n.h - 16, fc=fc, ec="none", zorder=2.5))
            ax.plot([n.x, n.x], [n.y + 8, n.y + n.h - 8], color=ec, lw=1.4, zorder=2.6)
            ax.plot([n.x + n.w, n.x + n.w], [n.y + 8, n.y + n.h - 8], color=ec, lw=1.4, zorder=2.6)
        elif k == "start":
            ax.add_patch(Circle((n.x + n.w / 2, n.y + n.h / 2), min(n.w, n.h) / 2, fc="#222", ec="#222", zorder=2))
            return
        elif k == "end":
            c = (n.x + n.w / 2, n.y + n.h / 2)
            r = min(n.w, n.h) / 2
            ax.add_patch(Circle(c, r, fc="white", ec="#222", lw=1.6, zorder=2))
            ax.add_patch(Circle(c, r * 0.55, fc="#222", ec="#222", zorder=3))
            return
        elif k == "note":
            ax.add_patch(Polygon([(n.x, n.y), (n.x + n.w - 10, n.y), (n.x + n.w, n.y + 10), (n.x + n.w, n.y + n.h), (n.x, n.y + n.h)],
                                 closed=True, fc="#fffbe0", ec="#b09a1a", lw=1.0, zorder=2))
        elif k == "text":
            pass
        ha = "left" if n.align == "left" else "center"
        tx = n.x + (8 if n.align == "left" else n.w / 2)
        top = n.kind == "note" and n.align == "left"
        ax.text(tx, n.y + (8 if top else n.h / 2), n.label, ha=ha, va="top" if top else "center", fontsize=n.size, weight="bold" if n.bold else "normal",
                color="#111", zorder=5, linespacing=1.25)

    def _draw_edge(self, ax, e):
        pts = self.path(e)
        col = e.color
        ls = {"solid": "-", "dash": (0, (5, 3)), "bus": "-"}[e.style]
        lw = 3.0 if e.style == "bus" else 1.3
        xs, ys = zip(*pts)
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=col, lw=lw, ls=ls, zorder=1.5, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=11 if e.style != "bus" else 14,
                                     lw=lw, color=col, ls=ls, zorder=1.6, shrinkA=0, shrinkB=0))
        if e.both:
            ax.add_patch(FancyArrowPatch(pts[1], pts[0], arrowstyle="-|>", mutation_scale=11 if e.style != "bus" else 14,
                                         lw=lw, color=col, ls=ls, zorder=1.6, shrinkA=0, shrinkB=0))

    def _draw_edge_label(self, ax, e):
        if not e.label:
            return
        pts = self.path(e)
        seglen = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        tot = sum(seglen)
        target = tot * e.lpos
        acc = 0
        for i, L in enumerate(seglen):
            if acc + L >= target:
                t = (target - acc) / L if L else 0
                x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t
                y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t
                break
            acc += L
        ax.text(x + e.loff[0], y + e.loff[1], e.label, ha="center", va="center", fontsize=e.size, color="#222", zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92), linespacing=1.15)

    # -- draw.io export (returns the <diagram> element string)
    def drawio_page(self):
        cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']

        def style_for(n):
            fc, ec = PALETTE.get(n.color, PALETTE["plain"])
            base = f"html=1;whiteSpace=wrap;fontSize={int(n.size+3)};fillColor={fc};strokeColor={ec};"
            if n.bold:
                base += "fontStyle=1;"
            if n.kind == "box":
                return "rounded=1;arcSize=8;" + base
            if n.kind in ("round", "state"):
                return "rounded=1;arcSize=25;" + base
            if n.kind == "term":
                return "rounded=1;arcSize=50;" + base
            if n.kind == "decision":
                return "rhombus;" + base
            if n.kind == "io":
                return "shape=parallelogram;perimeter=parallelogramPerimeter;" + base
            if n.kind == "db":
                return "shape=cylinder3;boundedLbl=1;size=10;" + base
            if n.kind == "group":
                f = fc if n.color != "plain" else "none"
                return (f"rounded=1;arcSize=4;dashed=1;verticalAlign=top;align=left;spacingLeft=8;fontStyle=1;html=1;whiteSpace=wrap;"
                        f"fontSize={int(n.size+4)};fillColor={f};strokeColor={ec};fontColor={ec};opacity=60;")
            if n.kind == "note":
                return "shape=note;size=10;align=left;verticalAlign=top;spacingLeft=6;" + base.replace(fc, "#fffbe0").replace(ec, "#b09a1a")
            if n.kind == "start":
                return "ellipse;html=1;fillColor=#222222;strokeColor=#222222;"
            if n.kind == "end":
                return "ellipse;html=1;fillColor=#ffffff;strokeColor=#222222;strokeWidth=3;"
            if n.kind == "text":
                return f"text;html=1;whiteSpace=wrap;fontSize={int(n.size+3)};align=center;"
            return base

        # groups first so they sit behind
        for nid in sorted(self.order, key=lambda i: 0 if self.nodes[i].kind == "group" else 1):
            n = self.nodes[nid]
            lab = escape(n.label).replace("\n", "&lt;br&gt;") if n.kind not in ("start", "end") else ""
            cells.append(f'<mxCell id="n_{n.id}" value="{lab}" style="{style_for(n)}" vertex="1" parent="1">'
                         f'<mxGeometry x="{n.x:.0f}" y="{n.y:.0f}" width="{n.w:.0f}" height="{n.h:.0f}" as="geometry"/></mxCell>')
        side_xy = {"t": (0.5, 0), "b": (0.5, 1), "l": (0, 0.5), "r": (1, 0.5)}
        for i, e in enumerate(self.edges):
            s0, s1 = e.sides
            def xy(side, off):
                x, y = side_xy[side]
                if side in "tb":
                    x = off
                else:
                    y = off
                return x, y
            ex, ey = xy(s0, e.sp)
            nx, ny = xy(s1, e.dp)
            st = (f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;strokeColor={e.color};"
                  f"strokeWidth={3 if e.style=='bus' else 1.5};fontSize={int(e.size+3)};"
                  f"exitX={ex};exitY={ey};exitDx=0;exitDy=0;entryX={nx};entryY={ny};entryDx=0;entryDy=0;")
            if e.style == "dash":
                st += "dashed=1;"
            if e.both:
                st += "startArrow=block;startFill=1;"
            pts = self.path(e)[1:-1] if e.via else []
            geo = '<mxGeometry relative="1" as="geometry">'
            if pts:
                geo += '<Array as="points">' + "".join(f'<mxPoint x="{x:.0f}" y="{y:.0f}"/>' for x, y in pts) + "</Array>"
            geo += "</mxGeometry>"
            cells.append(f'<mxCell id="e_{i}" value="{escape(e.label).replace(chr(10), "&lt;br&gt;")}" style="{st}" edge="1" parent="1" '
                         f'source="n_{e.src}" target="n_{e.dst}">{geo}</mxCell>')
        title = ""
        if self.title:
            title = (f'<mxCell id="title" value="{escape(self.title)}" style="text;html=1;fontSize=18;fontStyle=1;align=center;" vertex="1" parent="1">'
                     f'<mxGeometry x="0" y="0" width="{self.W}" height="30" as="geometry"/></mxCell>')
        return (f'<diagram name="{escape(self.name)}" id="d_{abs(hash(self.name)) % 10**8}"><mxGraphModel dx="{self.W}" dy="{self.H}" grid="1" gridSize="10" '
                f'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.W}" pageHeight="{self.H}" math="0" shadow="0">'
                f'<root>{"".join(cells)}{title}</root></mxGraphModel></diagram>')


def save_drawio(path, diagrams):
    xml = '<?xml version="1.0" encoding="UTF-8"?>\n<mxfile host="app.diagrams.net" type="device">' + "".join(d.drawio_page() for d in diagrams) + "</mxfile>"
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)
