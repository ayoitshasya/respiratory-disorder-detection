"""
pcb_flow.py - placement and routing for the PulmoScan Rev A.1 board (Task 16).

  place()   fixed parts keep their coordinates; passives are placed automatically at the nearest free spot next to the
            pad they serve (no courtyard overlaps, inside the board, outside the antenna keep-out)
  route()   grid router (0.1 mm), two signal layers (F.Cu / B.Cu), 8-neighbour A*, vias, per-net width classes;
            GND is connected by a via to the solid In1.Cu ground plane next to every GND pad
The result is only as good as this router: unrouted connections are reported and stay as ratsnest lines in KiCad.
"""
import heapq
import math
import time
from collections import defaultdict

import numpy as np
from scipy import ndimage

import pcb_lib as L

RES = 0.1
NX, NY = int(round(L.BW / RES)) + 1, int(round(L.BH / RES)) + 1
CLR = 0.12                      # guaranteed copper-to-copper clearance (fab minimum 0.1); the router adds half a grid cell on top of it
HALF = RES / 2                  # conservative rasterisation margin
EDGE = 0.45                     # copper-to-board-edge clearance
VIA_D, VIA_DRILL = 0.6, 0.3
ANT = (41.0, 43.0, 60.0, 50.0)  # antenna keep-out rectangle (x0, y0, x1, y1), all layers


# --------------------------------------------------------------------------------------------------- placement
def rot_pt(x, y, rot):
    r = rot % 360
    if r == 0:
        return x, y
    if r == 90:
        return -y, x
    if r == 180:
        return -x, -y
    return y, -x


class Placed:
    """A part with absolute geometry."""

    def __init__(self, part, x, y, rot):
        self.part, self.x, self.y, self.rot = part, x, y, rot
        fp = L.FOOTPRINTS[part.fp]
        self.fp = fp
        self.pads = []
        for p in fp.pads:
            px, py = rot_pt(p.x, p.y, rot)
            w, h = (p.w, p.h) if rot % 180 == 0 else (p.h, p.w)
            self.pads.append(dict(name=p.name, x=x + px, y=y + py, w=w, h=h, kind=p.kind, shape=p.shape, drill=p.drill,
                                  net=part.nets.get(p.name, ""), ref=part.ref, side=part.side))
        x0, y0, x1, y1 = fp.court
        c = [rot_pt(x0, y0, rot), rot_pt(x1, y1, rot)]
        self.court = (x + min(c[0][0], c[1][0]), y + min(c[0][1], c[1][1]), x + max(c[0][0], c[1][0]), y + max(c[0][1], c[1][1]))
        self.tht = any(p.kind in ("tht", "npth") for p in fp.pads)


def _overlap(a, b, m=0.0):
    return not (a[2] + m <= b[0] or b[2] + m <= a[0] or a[3] + m <= b[1] or b[3] + m <= a[1])


def place():
    placed = {}
    fixed = [p for p in L.P if p.at]
    for p in fixed:
        placed[p.ref] = Placed(p, p.at[0], p.at[1], p.at[2])
    blockers = [(ANT[0], ANT[1], ANT[2], ANT[3])]

    def pad_xy(ref, pad):
        pp = placed[ref]
        for d in pp.pads:
            if d["name"] == pad:
                return d["x"], d["y"]
        raise KeyError((ref, pad))

    def free(cand, side, tht):
        c = cand.court
        if c[0] < 0.8 or c[1] < 0.8 or c[2] > L.BW - 0.8 or c[3] > L.BH - 0.8:
            return False
        for b in blockers:
            if _overlap(c, b):
                return False
        for o in placed.values():
            if o is cand:
                continue
            if (o.part.side == side or o.tht or tht) and _overlap(c, o.court, 0.15):
                return False
        return True

    autos = [p for p in L.P if not p.at]
    for p in autos:
        ax, ay = pad_xy(*p.near)
        best = None
        fine = L.FOOTPRINTS[placed[p.near[0]].part.fp].name in ("VQFN-16_3x3", "VSON-14_3x4", "TDFN-8_2x2", "USON-10_TVS", "LGA-6_mic",
                                                                "OLGA-14_MAX30102", "LGA-14_LSM6DSO", "WS2812B_2020")
        for rad in np.arange(2.6 if fine else 1.2, 20.0, 0.4):     # fine-pitch ICs need an escape channel next to their pads
            for ang in range(0, 360, 20):
                for rot in p.rot_ok:
                    cx, cy = ax + rad * math.cos(math.radians(ang)), ay + rad * math.sin(math.radians(ang))
                    cand = Placed(p, round(cx * 20) / 20, round(cy * 20) / 20, rot)
                    if free(cand, p.side, cand.tht):
                        score = rad + (0.15 if rot else 0)
                        if best is None or score < best[0]:
                            best = (score, cand)
            if best and rad > best[0] + 0.4:
                break
        if best is None:
            raise RuntimeError(f"no free position for {p.ref}")
        placed[p.ref] = best[1]
    return placed


# --------------------------------------------------------------------------------------------------- rasterisation
def _ij(x, y):
    return int(round(x / RES)), int(round(y / RES))


def _rect_mask(x0, y0, x1, y1, arr):
    i0, j0 = _ij(x0, y0)
    i1, j1 = _ij(x1, y1)
    arr[max(j0, 0):min(j1, NY - 1) + 1, max(i0, 0):min(i1, NX - 1) + 1] = True


def _disk_mask(x, y, r, arr):
    i, j = _ij(x, y)
    rr = int(math.ceil(r / RES))
    j0, j1, i0, i1 = max(j - rr, 0), min(j + rr, NY - 1), max(i - rr, 0), min(i + rr, NX - 1)
    yy, xx = np.mgrid[j0:j1 + 1, i0:i1 + 1]
    arr[j0:j1 + 1, i0:i1 + 1] |= ((xx - i) ** 2 + (yy - j) ** 2) * RES * RES <= r * r + 1e-9


def _line_mask(x0, y0, x1, y1, w, arr):
    n = max(int(math.hypot(x1 - x0, y1 - y0) / (RES / 2)), 1)
    for k in range(n + 1):
        _disk_mask(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, w / 2, arr)


class Board:
    def __init__(self, placed):
        self.placed = placed
        self.nets = sorted({n for pp in placed.values() for n in pp.part.nets.values() if n})
        self.raw = {n: [np.zeros((NY, NX), bool), np.zeros((NY, NX), bool)] for n in self.nets}   # copper per net per layer
        self.hard = [np.zeros((NY, NX), bool), np.zeros((NY, NX), bool)]                            # unconnected copper, holes, keep-outs
        self.pads = defaultdict(list)            # net -> list of pad dicts
        self.tracks = []                         # dict(net, layer, pts, width)
        self.vias = []                           # dict(net, x, y)
        self.unrouted = []
        for pp in placed.values():
            for d in pp.pads:
                self._add_pad(d)
        for l in (0, 1):                         # board edge + antenna keep-out
            self.hard[l][:int(EDGE / RES), :] = True
            self.hard[l][-int(EDGE / RES):, :] = True
            self.hard[l][:, :int(EDGE / RES)] = True
            self.hard[l][:, -int(EDGE / RES):] = True
            _rect_mask(*ANT, self.hard[l])

    def layers_of(self, d):
        if d["kind"] in ("tht", "npth"):
            return (0, 1)
        return (0,) if d["side"] == "top" else (1,)

    def _add_pad(self, d):
        for l in self.layers_of(d):
            tgt = self.raw[d["net"]][l] if (d["net"] and d["kind"] != "npth") else self.hard[l]
            if d["shape"] == "circle":
                _disk_mask(d["x"], d["y"], d["w"] / 2, tgt)
            else:      # expanded by half a cell: the raster may never under-estimate a pad
                _rect_mask(d["x"] - d["w"] / 2 - HALF, d["y"] - d["h"] / 2 - HALF, d["x"] + d["w"] / 2 + HALF, d["y"] + d["h"] / 2 + HALF, tgt)
        if d["net"] and d["kind"] != "npth":
            self.pads[d["net"]].append(d)

    # ---- fields used by the router
    def foreign_distance(self, net):
        """distance (mm) from every cell to the nearest copper of OTHER nets / hard obstacles, per layer."""
        out = []
        for l in (0, 1):
            f = self.hard[l].copy()
            for n, arrs in self.raw.items():
                if n != net:
                    f |= arrs[l]
            out.append(ndimage.distance_transform_edt(~f) * RES)
        return out


# --------------------------------------------------------------------------------------------------- A*
SQ2 = 1.41421356
ORTH = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DIAG = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def astar(starts, goals, free, viaok, bbox, via_cost=9.0):
    """starts: list of (l,i,j); goals: set of (l,i,j).  free[l] / viaok: bytearray (NY*NX).  Returns list of (l,i,j) or None."""
    if not goals:
        return None
    gl = list(goals)
    gi = sum(g[1] for g in gl) / len(gl)
    gj = sum(g[2] for g in gl) / len(gl)
    i_lo, i_hi, j_lo, j_hi = bbox

    def h(i, j):
        dx, dy = abs(i - gi), abs(j - gj)
        return (dx + dy) + (SQ2 - 2) * min(dx, dy)

    g = {}
    par = {}
    heap = []
    for s in starts:
        g[s] = 0.0
        heapq.heappush(heap, (h(s[1], s[2]), 0.0, s))
    n = 0
    while heap:
        f, gc, cur = heapq.heappop(heap)
        if gc > g.get(cur, 1e18):
            continue
        if cur in goals:
            path = [cur]
            while cur in par:
                cur = par[cur]
                path.append(cur)
            return path[::-1]
        n += 1
        if n > 600000:
            return None
        l, i, j = cur
        fr = free[l]
        base = j * NX + i
        # via
        if viaok[base]:
            nxt = (1 - l, i, j)
            ng = gc + via_cost
            if ng < g.get(nxt, 1e18) and free[1 - l][base]:
                g[nxt] = ng
                par[nxt] = cur
                heapq.heappush(heap, (ng + h(i, j), ng, nxt))
        for di, dj in ORTH:
            ni, nj = i + di, j + dj
            if ni < i_lo or ni > i_hi or nj < j_lo or nj > j_hi:
                continue
            if not fr[nj * NX + ni]:
                continue
            pref = (dj == 0) if l == 0 else (di == 0)
            ng = gc + (1.0 if pref else 1.35)
            nxt = (l, ni, nj)
            if ng < g.get(nxt, 1e18):
                g[nxt] = ng
                par[nxt] = cur
                heapq.heappush(heap, (ng + h(ni, nj), ng, nxt))
        for di, dj in DIAG:
            ni, nj = i + di, j + dj
            if ni < i_lo or ni > i_hi or nj < j_lo or nj > j_hi:
                continue
            if not (fr[nj * NX + ni] and fr[j * NX + ni] and fr[nj * NX + i]):
                continue
            ng = gc + SQ2 * 1.15
            nxt = (l, ni, nj)
            if ng < g.get(nxt, 1e18):
                g[nxt] = ng
                par[nxt] = cur
                heapq.heappush(heap, (ng + h(ni, nj), ng, nxt))
    return None


def simplify(path):
    """cells -> (list of ('seg', l, (i0,j0), (i1,j1)), list of via cells)."""
    segs, vias = [], []
    run = [path[0]]
    for a, b in zip(path, path[1:]):
        if a[0] != b[0]:
            vias.append((a[1], a[2]))
            if len(run) > 1:
                segs.append(run)
            run = [b]
        else:
            run.append(b)
    if len(run) > 1:
        segs.append(run)
    out = []
    for run in segs:
        pts = [run[0]]
        for k in range(1, len(run) - 1):
            a, b, c = run[k - 1], run[k], run[k + 1]
            if (b[1] - a[1], b[2] - a[2]) != (c[1] - b[1], c[2] - b[2]):
                pts.append(b)
        pts.append(run[-1])
        out.append((run[0][0], [(p[1], p[2]) for p in pts]))
    return out, vias


def width_for(net):
    if net in L.HIGH_CURRENT:
        return [0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15]
    if net in L.POWER_NETS:
        return [0.3, 0.25, 0.2, 0.15]
    return [0.15]


def pad_cap(d):
    """widest track that fits inside the pad (a wider track would touch the neighbouring pads of a fine-pitch part)."""
    return max(math.floor(min(d["w"], d["h"]) / 0.05 + 1e-9) * 0.05, 0.15)


def route(board, log=print, first=()):
    t0 = time.time()
    nets = list(board.nets)
    first = [n for n in first if n in nets and n != "GND"]
    order = first + [n for n in L.ROUTE_ORDER_FIRST if n in nets and n not in first]
    rest = [n for n in nets if n not in order and n != "GND"]

    def span(n):
        xs = [d["x"] for d in board.pads[n]]
        ys = [d["y"] for d in board.pads[n]]
        return (max(xs) - min(xs)) + (max(ys) - min(ys))

    sig = sorted([n for n in rest if n not in L.POWER_NETS], key=span)
    pwr = sorted([n for n in rest if n in L.POWER_NETS], key=span)
    plan = order + sig + pwr + ["GND"]          # GND last: its vias can go almost anywhere, signals cannot
    for net in plan:
        _route_net(board, net, log)
    _retry_unrouted(board, log)
    log(f"routing finished in {time.time() - t0:.0f} s; unrouted connections: {len(board.unrouted)}")


def _commit(board, net, layer_pts, vias, width):
    for l, pts in layer_pts:
        pm = [(i * RES, j * RES) for i, j in pts]
        board.tracks.append(dict(net=net, layer=l, pts=pm, width=width))
        for (x0, y0), (x1, y1) in zip(pm, pm[1:]):
            _line_mask(x0, y0, x1, y1, width, board.raw[net][l])
    for i, j in vias:
        x, y = i * RES, j * RES
        board.vias.append(dict(net=net, x=x, y=y))
        for l in (0, 1):
            _disk_mask(x, y, VIA_D / 2, board.raw[net][l])


def _route_net(board, net, log):
    pads = board.pads[net]
    if net == "GND":
        return _route_gnd(board, log)
    if len(pads) < 2:
        return
    dist = board.foreign_distance(net)
    widths = width_for(net)
    # tree: list of (l, x, y, cap) vertices; cap = widest track allowed to start there (pad width limit)
    cx = sum(d["x"] for d in pads) / len(pads)
    cy = sum(d["y"] for d in pads) / len(pads)
    todo = sorted(pads, key=lambda d: math.hypot(d["x"] - cx, d["y"] - cy))
    first = todo.pop(0)
    tree = [(l, first["x"], first["y"], pad_cap(first)) for l in board.layers_of(first)]
    while todo:
        tx = [t[1] for t in tree]
        ty = [t[2] for t in tree]
        todo.sort(key=lambda d: min(math.hypot(d["x"] - a, d["y"] - b) for a, b in zip(tx, ty)))
        tgt = todo.pop(0)
        done = False
        cap_at = {}
        for (l, x, y, cp) in tree:
            i, j = _ij(x, y)
            cap_at[(l, i, j)] = min(cp, cap_at.get((l, i, j), 9.0))
        for w in [w for w in widths if w <= pad_cap(tgt) + 1e-9] or [0.15]:
            free = [bytearray((dist[l] >= (w / 2 + CLR + HALF)).astype(np.uint8).tobytes()) for l in (0, 1)]
            viaok = bytearray(((np.minimum(dist[0], dist[1]) >= (VIA_D / 2 + CLR + HALF))).astype(np.uint8).tobytes())
            starts = []
            for (l, x, y, cp) in tree:
                if cp + 1e-9 < w:
                    continue                      # this vertex is a narrow pad: a wider track may not start there
                i, j = _ij(x, y)
                starts.append((l, i, j))
                free[l][j * NX + i] = 1
            if not starts:
                continue
            goals = set()
            ti, tj = _ij(tgt["x"], tgt["y"])
            for l in board.layers_of(tgt):
                goals.add((l, ti, tj))
                _open_pad(free[l], tgt)
            ii = [s[1] for s in starts] + [ti]
            jj = [s[2] for s in starts] + [tj]
            path = None
            for margin in (60, 200, NX):
                bbox = (max(min(ii) - margin, 0), min(max(ii) + margin, NX - 1), max(min(jj) - margin, 0), min(max(jj) + margin, NY - 1))
                path = astar(starts, goals, free, viaok, bbox)
                if path:
                    break
            if path:
                segs, vias = simplify(path)
                _commit(board, net, segs, vias, w)
                for l, pts in segs:
                    for (i, j) in pts:
                        tree.append((l, i * RES, j * RES, 9.0))
                for (i, j) in vias:
                    tree.append((0, i * RES, j * RES, 9.0))
                    tree.append((1, i * RES, j * RES, 9.0))
                for l in board.layers_of(tgt):
                    tree.append((l, tgt["x"], tgt["y"], pad_cap(tgt)))
                done = True
                break
        if not done:
            near = min(tree, key=lambda t: math.hypot(t[1] - tgt["x"], t[2] - tgt["y"]))
            board.unrouted.append(dict(net=net, a=(near[1], near[2]), b=(tgt["x"], tgt["y"]), pad=f"{tgt['ref']}.{tgt['name']}"))
            tree.append((board.layers_of(tgt)[0], tgt["x"], tgt["y"], pad_cap(tgt)))


def _open_pad(fr, d):
    x0, y0 = d["x"] - d["w"] / 2, d["y"] - d["h"] / 2
    x1, y1 = d["x"] + d["w"] / 2, d["y"] + d["h"] / 2
    i0, j0 = _ij(x0, y0)
    i1, j1 = _ij(x1, y1)
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            fr[j * NX + i] = 1


def _route_gnd(board, log):
    """Every GND pad gets a via to the In1.Cu ground plane: via on large pads (EP, shield, THT), else a short stub to a free via site."""
    pads = board.pads["GND"]
    dist = board.foreign_distance("GND")
    w = 0.2
    for d in sorted(pads, key=lambda d: d["x"]):
        x, y = d["x"], d["y"]
        i, j = _ij(x, y)
        ls = board.layers_of(d)
        big = min(d["w"], d["h"]) >= 1.2 or d["kind"] == "tht"
        if big:
            # via at the pad centre if it fits, else in the pad at an offset
            spots = [(x, y)] + [(x + dx, y + dy) for dx in (-0.6, 0.0, 0.6) for dy in (-0.6, 0.0, 0.6) if (dx or dy)]
            ok = None
            for sx, sy in spots:
                if abs(sx - x) <= d["w"] / 2 - 0.3 and abs(sy - y) <= d["h"] / 2 - 0.3 and min(dist[0][_ij(sx, sy)[1], _ij(sx, sy)[0]], dist[1][_ij(sx, sy)[1], _ij(sx, sy)[0]]) >= VIA_D / 2 + CLR + HALF:
                    ok = (sx, sy)
                    break
            if ok or d["kind"] == "tht":
                sx, sy = ok or (x, y)
                _commit(board, "GND", [], [(round(sx / RES), round(sy / RES))], w)
                continue
        # stub to the nearest via site
        free = [bytearray((dist[l] >= (w / 2 + CLR + HALF)).astype(np.uint8).tobytes()) for l in (0, 1)]
        viaok_np = np.minimum(dist[0], dist[1]) >= (VIA_D / 2 + CLR + HALF)
        viaok = bytearray(viaok_np.astype(np.uint8).tobytes())
        l0 = ls[0]
        _open_pad(free[l0], d)
        goals = set()
        r = int(4.5 / RES)
        for jj in range(max(j - r, 0), min(j + r, NY - 1) + 1):
            for ii in range(max(i - r, 0), min(i + r, NX - 1) + 1):
                dd = math.hypot((ii - i) * RES, (jj - j) * RES)
                if 0.8 <= dd <= 4.5 and viaok[jj * NX + ii] and free[l0][jj * NX + ii]:
                    goals.add((l0, ii, jj))
        # an existing GND via within reach is a better target than a new via (fewer vias, more routing channels)
        reuse = set()
        for v in board.vias:
            if v["net"] == "GND" and math.hypot(v["x"] - x, v["y"] - y) <= 4.0:
                vi, vj = _ij(v["x"], v["y"])
                reuse.add((l0, vi, vj))
        path = None
        bbox = (max(i - r - 5, 0), min(i + r + 5, NX - 1), max(j - r - 5, 0), min(j + r + 5, NY - 1))
        if reuse:
            for (_, vi, vj) in reuse:
                free[l0][vj * NX + vi] = 1
            path = astar([(l0, i, j)], reuse, free, viaok, bbox, via_cost=99)
            if path:
                segs, vias = simplify(path)
                _commit(board, "GND", segs, vias, w)          # keep the layer-change vias of the path
                continue
        if goals:
            path = astar([(l0, i, j)], goals, free, viaok, bbox, via_cost=99)
        if path:
            segs, vias = simplify(path)
            end = path[-1]
            _commit(board, "GND", segs, vias + [(end[1], end[2])], w)
        else:
            # last resort: via-in-pad (fab must fill / plug it) at the pad centre or slightly off-centre
            placed_via = False
            for dx, dy in ((0, 0), (0.2, 0), (-0.2, 0), (0, 0.2), (0, -0.2)):
                vi, vj = _ij(x + dx, y + dy)
                if min(dist[0][vj, vi], dist[1][vj, vi]) >= VIA_D / 2 + 0.10 + HALF and abs(dx) <= d["w"] / 2 and abs(dy) <= d["h"] / 2:
                    _commit(board, "GND", [], [(vi, vj)], w)
                    placed_via = True
                    break
            if not placed_via:
                board.unrouted.append(dict(net="GND", a=(x, y), b=(x, y), pad=f"{d['ref']}.{d['name']}"))


def _retry_unrouted(board, log):
    """second chance for failed connections: thinnest track, fab-minimum clearance, goal = any copper of the same net."""
    pending, board.unrouted = board.unrouted, []
    for u in pending:
        net = u["net"]
        tgt = next(d for d in board.pads[net] if f"{d['ref']}.{d['name']}" == u["pad"])
        dist = board.foreign_distance(net)
        w, clr = 0.15, 0.12
        free = [bytearray((dist[l] >= (w / 2 + clr + HALF)).astype(np.uint8).tobytes()) for l in (0, 1)]
        viaok = bytearray((np.minimum(dist[0], dist[1]) >= (VIA_D / 2 + clr + HALF)).astype(np.uint8).tobytes())
        ti, tj = _ij(tgt["x"], tgt["y"])
        starts = [(l, ti, tj) for l in board.layers_of(tgt)]
        for l in board.layers_of(tgt):
            _open_pad(free[l], tgt)
        goals = set()
        for l in (0, 1):
            ys, xs = np.nonzero(board.raw[net][l])
            for y, x in zip(ys, xs):
                if (abs(x - ti) > 6 or abs(y - tj) > 6) and free[l][y * NX + x]:
                    goals.add((l, int(x), int(y)))
        path = astar(starts, goals, free, viaok, (0, NX - 1, 0, NY - 1)) if goals else None
        if path:
            segs, vias = simplify(path)
            _commit(board, net, segs, vias, w)
            log(f"retry ok: {net} {u['pad']}")
        else:
            board.unrouted.append(u)
