"""Furniture + fixture symbols for presentation plans, laid out per room type.

Every symbol is built in a local frame (feet): width along x centred on 0,
depth along +y, back edge on y = 0 (against the wall). `place()` turns it to
a wall side (N/S/E/W = the wall it backs onto) and converts to metres.

Layout is automatic from the units plan (room type, size, doors, exterior
walls); a room can override with `furniture: {...}` keys in spec/units:
  bed: N|S|E|W      sofa: N|S|E|W      seats: 4|6|8      skip: true
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from . import geom as G
from .units import FT

ANG = {"S": 0.0, "N": 180.0, "W": -90.0, "E": 90.0}


# ------------------------------------------------------------------ symbols
def rbox(x0, y0, x1, y1, r=0.15):
    """Rounded rectangle (ft)."""
    r = min(r, (x1 - x0) / 2.01, (y1 - y0) / 2.01)
    return box(x0 + r, y0 + r, x1 - r, y1 - r).buffer(r, quad_segs=6)


def ellipse(cx, cy, rx, ry):
    return affinity.scale(Point(cx, cy).buffer(1, quad_segs=16), rx, ry)


def bed(w, l, pillows=2):
    s = [(box(-w / 2, 0, w / 2, l), "furn"), (box(-w / 2, 0, w / 2, 0.25), "fine")]
    pw = (w - 0.6) / pillows
    for k in range(pillows):
        x0 = -w / 2 + 0.3 + k * pw
        s.append((rbox(x0 + 0.05, 0.45, x0 + pw - 0.05, 1.85, 0.3), "fine"))
    yf = 0.36 * l
    s.append((LineString([(-w / 2, yf), (w / 2, yf)]), "fine"))
    # turned-back duvet corner
    s.append((LineString([(-w / 2, yf + 0.55), (-w / 2 + w * 0.55, yf + 0.55), (w / 2, yf + 1.4)]), "fine"))
    return s


def nightstand():
    return [(box(-0.75, 0, 0.75, 1.4), "furn"), (Point(0, 0.7).buffer(0.32), "fine")]


def sofa(L=7.0, D=3.0, n=3):
    s = [(rbox(-L / 2, 0, L / 2, D, 0.2), "furn"), (box(-L / 2 + 0.55, 0, L / 2 - 0.55, 0.65), "fine")]
    for k in (-1, 1):
        s.append((box(k * L / 2 - (0.55 if k > 0 else 0), 0, k * L / 2 + (0.55 if k < 0 else 0), D), "fine"))
    seat = (L - 1.1) / n
    for k in range(1, n):
        x = -L / 2 + 0.55 + k * seat
        s.append((LineString([(x, 0.65), (x, D)]), "fine"))
    return s


def armchair(W=2.7, D=2.7):
    return [(rbox(-W / 2, 0, W / 2, D, 0.25), "furn"), (box(-W / 2 + 0.4, 0, W / 2 - 0.4, 0.55), "fine"),
            (LineString([(-W / 2 + 0.4, 0.55), (-W / 2 + 0.4, D)]), "fine"),
            (LineString([(W / 2 - 0.4, 0.55), (W / 2 - 0.4, D)]), "fine")]


def chair():
    """Dining chair, back at y=0, 1.5 x 1.6 ft."""
    return [(rbox(-0.75, 0.15, 0.75, 1.6, 0.2), "furn"), (LineString([(-0.62, 0.3), (0.62, 0.3)]), "fine")]


def dining(n=6, L=None, W=3.0):
    """Table centred at the origin, long axis along x."""
    per_side = (n - 2) // 2 if n >= 6 else n // 2
    ends = 2 if n >= 6 else 0
    L = L or max(3.0, per_side * 2.2 + 0.4)
    s = [(rbox(-L / 2, -W / 2, L / 2, W / 2, 0.12), "furn")]
    xs = [(-L / 2 + (k + 0.5) * L / per_side) for k in range(per_side)]
    for x in xs:
        for side in (-1, 1):
            c = chair()
            # chair back away from the table
            ang = 0 if side < 0 else 180
            yb = -W / 2 - 1.15 if side < 0 else W / 2 + 1.15
            for g, st in c:
                s.append((affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), x, yb), st))
    if ends:
        for side in (-1, 1):
            for g, st in chair():
                g = affinity.rotate(g, -90 if side < 0 else 90, origin=(0, 0))
                s.append((affinity.translate(g, side * (L / 2 + 1.15), 0), st))
    return s


def round_table(r=1.8, n=4):
    s = [(Point(0, 0).buffer(r, quad_segs=16), "furn")]
    for k in range(n):
        a = 360 * k / n
        for g, st in chair():
            g = affinity.translate(g, 0, -(r + 1.2))
            s.append((affinity.rotate(g, a, origin=(0, 0)), st))
    return s


def coffee_table(r=1.3):
    return [(Point(0, 0).buffer(r, quad_segs=16), "furn")]


def rug(w, d):
    return [(box(-w / 2, -d / 2, w / 2, d / 2), "rug")]


def desk(W=4.5, D=2.0):
    s = [(box(-W / 2, 0, W / 2, D), "furn")]
    for g, st in chair():
        s.append((affinity.translate(affinity.rotate(g, 180, origin=(0, 0)), 0, D + 1.9), st))
    return s


def shelf(W=4.0, D=1.1):
    s = [(box(-W / 2, 0, W / 2, D), "furn")]
    for k in range(1, int(W / 0.9)):
        x = -W / 2 + k * W / int(W / 0.9)
        s.append((LineString([(x, 0.1), (x, D - 0.1)]), "fine"))
    return s


def plant(r=0.9):
    s = [(Point(0, 0).buffer(r * 0.45), "fine")]
    for k in range(9):
        a = 2 * math.pi * k / 9
        s.append((LineString([(0, 0), (r * math.cos(a), r * math.sin(a))]), "fine"))
    return s


# ------------------------------------------------------------------ placement
def place(shapes, x, y, side="S"):
    """Local symbol -> metres; back edge centred at (x, y) ft on wall `side`."""
    out = []
    for g, st in shapes:
        g = affinity.rotate(g, ANG[side], origin=(0, 0))
        g = affinity.translate(g, x, y)
        out.append((affinity.scale(g, FT, FT, origin=(0, 0)), st))
    return out


def place_c(shapes, x, y, ang=0.0):
    out = []
    for g, st in shapes:
        g = affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), x, y)
        out.append((affinity.scale(g, FT, FT, origin=(0, 0)), st))
    return out


def best_rect(poly, step=0.1):
    """Largest axis-aligned rectangle inside poly (ft in, ft out): (x0, y0, x1, y1)."""
    minx, miny, maxx, maxy = poly.bounds
    nx, ny = int((maxx - minx) / step) + 1, int((maxy - miny) / step) + 1
    xs = minx + (np.arange(nx) + 0.5) * step
    ys = miny + (np.arange(ny) + 0.5) * step
    X, Y = np.meshgrid(xs, ys)
    m = shapely.contains_xy(poly, X.ravel(), Y.ravel()).reshape(ny, nx)
    best, area = None, 0.0
    h = np.zeros(nx)
    for i in range(ny):
        h = np.where(m[i], h + 1, 0)
        stack = []
        for j in range(nx + 1):
            cur = h[j] if j < nx else 0
            start = j
            while stack and stack[-1][1] > cur:
                s0, hh = stack.pop()
                a = (j - s0) * hh
                if a > area:
                    area = a
                    best = (minx + s0 * step, miny + (i - hh + 1) * step, minx + j * step, miny + (i + 1) * step)
                start = s0
            stack.append((start, cur))
    return best


def _ft(g):
    return affinity.scale(g, 1 / FT, 1 / FT, origin=(0, 0))


def _side_pts(R, side, inset=0.0):
    x0, y0, x1, y1 = R
    return {"S": ((x0, y0 + inset), (x1, y0 + inset)), "N": ((x0, y1 - inset), (x1, y1 - inset)),
            "W": ((x0 + inset, y0), (x0 + inset, y1)), "E": ((x1 - inset, y0), (x1 - inset, y1))}[side]


def _depth(R, side):
    x0, y0, x1, y1 = R
    return (y1 - y0) if side in "NS" else (x1 - x0)


def _span(R, side):
    x0, y0, x1, y1 = R
    return (x1 - x0) if side in "NS" else (y1 - y0)


def _anchor(R, side, t=0.5, inset=0.0):
    a, b = _side_pts(R, side, inset)
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def _wallness(room_ft, ext_ft, R, side):
    a, b = _side_pts(R, side)
    ln = LineString([a, b])
    wall = ln.intersection(room_ft.exterior.buffer(0.6)).length / max(ln.length, 1e-6)
    ext = ln.intersection(ext_ft.buffer(0.8)).length / max(ln.length, 1e-6) if ext_ft is not None else 0
    return wall, ext


def _score(items_m, room_m, keep_m):
    u = unary_union([g if g.geom_type == "Polygon" else g.buffer(0.01) for g, st in items_m if st == "furn"])
    out = u.difference(room_m.buffer(0.02)).area
    clash = u.intersection(keep_m).area if keep_m is not None and not keep_m.is_empty else 0.0
    return out * 4 + clash


def _best(cands, room_m, keep_m):
    best = None
    for c in cands:
        s = _score(c, room_m, keep_m)
        if best is None or s < best[0] - 1e-9:
            best = (s, c)
    return best[1] if best else []


# ------------------------------------------------------------------ rooms
def layout(plan, ext_inner, door_keepout, unit_bedrooms):
    """[(geom_m, style)] for every room in a units plan."""
    out = []
    for r in plan.rooms:
        net = r.net if r.net is not None and not r.net.is_empty else r.poly
        net = max(G.as_polys(net), key=lambda g: g.area)
        fs = r.spec.get("furniture") or {}
        if fs.get("skip"):
            continue
        keep = door_keepout.get(id(r))
        nb = unit_bedrooms.get(r.unit, 2)
        out += room_items(r, net, ext_inner, keep, nb, plan, fs)
    out += fixture_symbols(plan)
    return out


def room_items(r, net, ext_inner, keep, nbr, plan, fs):
    room_ft = _ft(net)
    ext_ft = _ft(ext_inner.boundary) if ext_inner is not None else None
    R = best_rect(room_ft)
    if R is None:
        return []
    t = r.type
    if t in ("bedroom", "bedroom_primary"):
        return _bedroom(r, net, room_ft, R, keep, fs)
    if t == "living":
        return _living(net, room_ft, ext_ft, R, keep, fs)
    if t == "dining":
        return _dining(net, R, keep, nbr, fs)
    if t == "living_dining":
        return _living_dining(r, net, room_ft, ext_ft, R, keep, nbr, plan, fs)
    if t == "flex":
        return _flex(net, room_ft, ext_ft, R, keep)
    if t in ("closet", "coat"):
        return _closet(R)
    if t in ("linen", "storage"):
        return _shelves(R)
    if t == "commercial":
        return _cafe(net, R, keep)
    return []


def _bedroom(r, net, room_ft, R, keep, fs):
    side = fs.get("bed") or r.spec.get("bed", "N")
    big = r.type == "bedroom_primary"
    w, l = (5.0, 6.67) if big else (4.5, 6.25)
    cands = []
    for t in np.linspace(0.2, 0.8, 13):
        x, y = _anchor(R, side, t)
        items = place(bed(w, l), x, y, side)
        if _span(R, side) > w + 3.4:
            off = w / 2 + 0.85
            ax_ = (1, 0) if side in "NS" else (0, 1)
            for k in (-1, 1):
                items += place(nightstand(), x + k * off * ax_[0], y + k * off * ax_[1], side)
        cands.append(items)
    return _best(cands, net, keep)


def _sofa_side(room_ft, ext_ft, R, prefer=None):
    if prefer:
        return prefer
    best = None
    for s in "NSEW":
        wall, ext = _wallness(room_ft, ext_ft, R, s)
        sc = wall - 1.2 * ext + 0.02 * _span(R, s)
        if best is None or sc > best[0]:
            best = (sc, s)
    return best[1]


def _living_group(R, side, avoid=None):
    """Sofa on `side` of zone R, table, rug and chairs facing it."""
    D = _depth(R, side)
    span = _span(R, side)
    L = 7.0 if span >= 8.5 else 6.0
    x, y = _anchor(R, side, 0.5, 0.25)
    items = place(sofa(L), x, y, side)
    inward = {"S": (0, 1), "N": (0, -1), "W": (1, 0), "E": (-1, 0)}[side]
    cx, cy = x + inward[0] * (3.0 + 1.6 + 1.3), y + inward[1] * (3.0 + 1.6 + 1.3)
    items += place_c(coffee_table(), cx, cy)
    opp = {"S": "N", "N": "S", "W": "E", "E": "W"}[side]
    if D >= 11.5:
        dd = 3.0 + 1.6 + 2.6 + 1.4
        px, py = x + inward[0] * (dd + 2.7), y + inward[1] * (dd + 2.7)
        lat = (1, 0) if side in "NS" else (0, 1)
        for k in (-1, 1):
            items += place(armchair(), px + k * 1.6 * lat[0], py + k * 1.6 * lat[1], opp)
        rd = dd + 2.7 - 1.0
    else:
        lat = (1, 0) if side in "NS" else (0, 1)
        x0, y0, x1, y1 = R
        order = (-1, 1) if avoid in ("E", "N") else (1, -1)
        for sg in order:                # the side of the table that stays inside the zone, away from dining
            sx = cx + sg * lat[0] * (L / 2 + 2.2)
            sy = cy + sg * lat[1] * (L / 2 + 2.2)
            if x0 + 1.3 <= sx <= x1 - 1.3 and y0 + 1.3 <= sy <= y1 - 1.3:
                sd = {(1, 0): "E", (-1, 0): "W", (0, 1): "N", (0, -1): "S"}[(sg * lat[0], sg * lat[1])]
                items += place(armchair(), sx, sy, sd)
                break
        rd = 3.0 + 1.6 + 2.6 + 0.8
    rw = L + 1.0
    rcx, rcy = x + inward[0] * (0.9 + rd / 2), y + inward[1] * (0.9 + rd / 2)
    items += place_c(rug(rw, rd) if side in "NS" else rug(rd, rw), rcx, rcy)
    # a plant in the corner beside the sofa
    px, py = _anchor(R, side, 0.5, 1.1)
    lat = (1, 0) if side in "NS" else (0, 1)
    off = L / 2 + 1.2
    if span > L + 3.2:
        items += place_c(plant(), px + lat[0] * off, py + lat[1] * off)
    return items


def _living(net, room_ft, ext_ft, R, keep, fs):
    side0 = _sofa_side(room_ft, ext_ft, R, fs.get("sofa"))
    cands = [_living_group(R, s) for s in [side0] + [s for s in "NSEW" if s != side0]]
    # prefer the chosen wall unless it clashes badly
    first = cands[0]
    if _score(first, net, keep) < 0.15:
        return first
    return _best(cands, net, keep)


def _dining(net, R, keep, nbr, fs):
    x0, y0, x1, y1 = R
    n = int(fs.get("seats", 8 if nbr >= 3 else 6))
    long_x = (x1 - x0) >= (y1 - y0)
    Lz, Sz = (x1 - x0, y1 - y0) if long_x else (y1 - y0, x1 - x0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    tables = []
    for k in sorted({n, 6, 4}, reverse=True):
        if k > n:
            continue
        per = (k - 2) // 2 if k >= 6 else k // 2
        L = max(3.0, per * 2.2 + 0.4)
        need_L = L + (2 * 2.4 if k >= 6 else 1.0)
        if need_L <= Lz + 0.3 and 3.0 + 2 * 2.4 <= Sz + 0.6:
            tables.append(place_c(dining(k, L), cx, cy, 0 if long_x else 90))
            break
    if not tables:
        tables.append(place_c(round_table(), cx, cy))
    return _best(tables, net, keep)


def _living_dining(r, net, room_ft, ext_ft, R, keep, nbr, plan, fs):
    x0, y0, x1, y1 = R
    long_x = (x1 - x0) >= (y1 - y0)
    Lz = (x1 - x0) if long_x else (y1 - y0)
    k = next((q for q in plan.rooms if q.unit == r.unit and q.type == "kitchen"), None)
    kc = _ft(k.poly).centroid if k is not None else Point((x0 + x1) / 2, (y0 + y1) / 2)
    if Lz < 15:
        if Lz < 11:
            return _dining(net, R, keep, nbr, fs)
        return _with_dining(_living(net, room_ft, ext_ft, R, keep, fs), net, room_ft, keep, nbr, fs)
    liv = max(8.6, min(13.0, Lz - 8.0))     # dining keeps ~8 ft (4-6 seats)
    if long_x:
        zA, zB = (x0, y0, x0 + liv, y1), (x0 + liv, y0, x1, y1)
        near_k_first = abs(kc.x - x0) < abs(kc.x - x1)
    else:
        zA, zB = (x0, y0, x1, y0 + liv), (x0, y0 + liv, x1, y1)
        near_k_first = abs(kc.y - y0) < abs(kc.y - y1)
    if near_k_first:   # dining goes to the kitchen end
        if long_x:
            zB, zA = (x0, y0, x1 - liv, y1), (x1 - liv, y0, x1, y1)
        else:
            zB, zA = (x0, y0, x1, y1 - liv), (x0, y1 - liv, x1, y1)
    # sofa: a real wall of the living zone, never the open side facing dining
    open_side = {True: ("E" if not near_k_first else "W"), False: ("N" if not near_k_first else "S")}[long_x]
    sides = [s for s in "NSEW" if s != open_side]
    best = None
    for s in sides:
        wall, ext = _wallness(room_ft, ext_ft, zA, s)
        sc = wall - 1.2 * ext
        if best is None or sc > best[0]:
            best = (sc, s)
    side = fs.get("sofa") or best[1]
    items = _living_group(zA, side, avoid=open_side)
    items += _dining(net, zB, keep, nbr, fs)
    return items


def _with_dining(items, net, room_ft, keep, nbr, fs):
    """Add a dining table in what the living group leaves free (combined L/D rooms)."""
    used = unary_union([_ft(g) for g, s in items if s in ("furn", "rug") and g.geom_type == "Polygon"])
    free = room_ft.difference(used.buffer(2.0, join_style=2))
    if keep is not None and not keep.is_empty:
        free = free.difference(_ft(keep))
    if free.is_empty:
        return items
    free = max(G.as_polys(free), key=lambda q: q.area)
    R2 = best_rect(free)
    if R2 is None:
        return items
    w, h = R2[2] - R2[0], R2[3] - R2[1]
    if min(w, h) < 6.2 or max(w, h) < 6.8:
        return items
    seats = fs.get("seats", 6 if (min(w, h) >= 7.6 and max(w, h) >= 9.6) else 4)
    return items + _dining(net, R2, keep, nbr, {**fs, "seats": seats})


def _flex(net, room_ft, ext_ft, R, keep):
    cands = []
    for s in "NSEW":
        if _span(R, s) < 5:
            continue
        x, y = _anchor(R, s, 0.5, 0.0)
        items = place(desk(), x, y, s)
        opp = {"S": "N", "N": "S", "W": "E", "E": "W"}[s]
        if _span(R, opp) > 5:
            xx, yy = _anchor(R, opp, 0.5)
            items += place(shelf(), xx, yy, opp)
        cands.append(items)
    return _best(cands, net, keep) if cands else []


def _closet(R):
    x0, y0, x1, y1 = R
    out = []
    if (x1 - x0) >= (y1 - y0):
        ym = (y0 + y1) / 2
        out.append((LineString([(x0 + 0.2, ym), (x1 - 0.2, ym)]), "fine"))
        for x in np.arange(x0 + 0.4, x1 - 0.3, 0.45):
            out.append((LineString([(x - 0.12, ym - 0.75), (x + 0.12, ym + 0.75)]), "hair"))
    else:
        xm = (x0 + x1) / 2
        out.append((LineString([(xm, y0 + 0.2), (xm, y1 - 0.2)]), "fine"))
        for y in np.arange(y0 + 0.4, y1 - 0.3, 0.45):
            out.append((LineString([(xm - 0.75, y - 0.12), (xm + 0.75, y + 0.12)]), "hair"))
    return [(affinity.scale(g, FT, FT, origin=(0, 0)), st) for g, st in out]


def _shelves(R):
    x0, y0, x1, y1 = R
    out = [(box(x0 + 0.1, y0 + 0.1, x1 - 0.1, y1 - 0.1).exterior, "hair")]
    if (x1 - x0) >= (y1 - y0):
        for k in (1, 2):
            y = y0 + k * (y1 - y0) / 3
            out.append((LineString([(x0 + 0.1, y), (x1 - 0.1, y)]), "hair"))
    else:
        for k in (1, 2):
            x = x0 + k * (x1 - x0) / 3
            out.append((LineString([(x, y0 + 0.1), (x, y1 - 0.1)]), "hair"))
    return [(affinity.scale(g, FT, FT, origin=(0, 0)), st) for g, st in out]


def _cafe(net, R, keep):
    x0, y0, x1, y1 = R
    out = []
    for x in np.arange(x0 + 5, x1 - 3, 7.5):
        for y in np.arange(y0 + 5, y1 - 3, 7.5):
            out += place_c(round_table(1.3, 2), x, y, 90)
    keep_ = keep if keep is not None else Polygon()
    return [(g, s) for g, s in out if not g.intersects(keep_)]


# ------------------------------------------------------------------ fixtures
def _back_side(rect_m, room_m):
    """Wall side (N/S/E/W) a fixture rectangle is pushed against."""
    minx, miny, maxx, maxy = rect_m.bounds
    rx0, ry0, rx1, ry1 = room_m.bounds
    d = {"S": miny - ry0, "N": ry1 - maxy, "W": minx - rx0, "E": rx1 - maxx}
    return min(d, key=d.get)


def fixture_symbols(plan):
    out = []
    rooms = {id(r): r for r in plan.rooms}
    for r in plan.rooms:
        net = r.net if r.net is not None and not r.net.is_empty else r.poly
        mine = [(k, p) for k, p in plan.fixtures if not p.is_empty and r.poly.buffer(-0.02).intersects(p)
                and p.centroid.within(r.poly)]
        for kind, p in mine:
            if kind == "tread":
                continue
            b = _ft(p).bounds
            side = _back_side(p, net)
            if kind == "tub":
                out.append((p, "fix"))
                inner = rbox(b[0] + 0.25, b[1] + 0.25, b[2] - 0.25, b[3] - 0.25, 0.6)
                out.append((affinity.scale(inner, FT, FT, origin=(0, 0)), "fine"))
            elif kind == "wc":
                out += _wc(b, side)
            elif kind == "lav":
                out.append((p, "fix"))
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                w, h = b[2] - b[0], b[3] - b[1]
                e = ellipse(cx, cy, max(w, h) * 0.3 if w > h else min(w, h) * 0.3,
                            min(w, h) * 0.3 if w > h else max(w, h) * 0.3)
                out.append((affinity.scale(e, FT, FT, origin=(0, 0)), "fine"))
            elif kind == "counter":
                out.append((p, "fix"))
            elif kind == "range":
                out.append((p, "fix"))
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                hx, hy = (b[2] - b[0]) * 0.22, (b[3] - b[1]) * 0.22
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        rr = 0.33 if sx * sy > 0 else 0.26
                        out.append((affinity.scale(Point(cx + sx * hx, cy + sy * hy).buffer(rr), FT, FT,
                                                   origin=(0, 0)), "fine"))
            elif kind == "sink":
                w_, h_ = b[2] - b[0], b[3] - b[1]
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                if w_ >= h_:
                    g = [rbox(cx - w_ * 0.44, cy - h_ * 0.3, cx - 0.06, cy + h_ * 0.3, 0.15),
                         rbox(cx + 0.06, cy - h_ * 0.3, cx + w_ * 0.44, cy + h_ * 0.3, 0.15)]
                else:
                    g = [rbox(cx - w_ * 0.3, cy - h_ * 0.44, cx + w_ * 0.3, cy - 0.06, 0.15),
                         rbox(cx - w_ * 0.3, cy + 0.06, cx + w_ * 0.3, cy + h_ * 0.44, 0.15)]
                out += [(affinity.scale(x, FT, FT, origin=(0, 0)), "fine") for x in g]
            elif kind == "fridge":
                out.append((p, "fix"))
                out.append((affinity.scale(LineString([(b[0], b[1]), (b[2], b[3])]), FT, FT, origin=(0, 0)),
                            "hair"))
            elif kind == "wd":
                out.append((p, "fix"))
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                out.append((affinity.scale(Point(cx, cy).buffer(min(b[2] - b[0], b[3] - b[1]) * 0.32),
                                           FT, FT, origin=(0, 0)), "fine"))
        if r.type == "kitchen" and not any(k == "range" for k, _ in mine):
            out += _kitchen_appliances(r, net, [p for k, p in mine if k == "counter"])
    return out


def _wc(b, side):
    """Tank against `side`, bowl in front, inside rect b (ft)."""
    x0, y0, x1, y1 = b
    w, h = x1 - x0, y1 - y0
    shapes = []
    # local: width 1.7 along x, depth along +y
    tank = box(-0.85, 0, 0.85, 0.7)
    bowl = ellipse(0, 1.45, 0.62, 0.85)
    loc = [(tank, "fix"), (bowl, "fix")]
    if side in "NS":
        cx = (x0 + x1) / 2
        y = y0 if side == "S" else y1
    else:
        cx = x0 if side == "W" else x1
        y = (y0 + y1) / 2
    return place(loc, cx, y, side)


def _kitchen_appliances(r, net, counters):
    out = []
    if not counters:
        return out
    cs = sorted(counters, key=lambda p: -p.area)
    def along(p):
        b = _ft(p).bounds
        return (b[2] - b[0]) >= (b[3] - b[1]), b
    # sink: middle of the longest run
    lx, b = along(cs[0])
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    if lx:
        sink = [rbox(cx - 1.35, cy - 0.65, cx - 0.1, cy + 0.65, 0.15), rbox(cx + 0.1, cy - 0.65, cx + 1.35, cy + 0.65, 0.15)]
    else:
        sink = [rbox(cx - 0.65, cy - 1.35, cx + 0.65, cy - 0.1, 0.15), rbox(cx - 0.65, cy + 0.1, cx + 0.65, cy + 1.35, 0.15)]
    out += [(affinity.scale(g, FT, FT, origin=(0, 0)), "fine") for g in sink]
    # cooktop: second run, or a quarter along the first
    if len(cs) > 1:
        lx2, b2 = along(cs[1])
        ccx, ccy = (b2[0] + b2[2]) / 2, (b2[1] + b2[3]) / 2
    else:
        ccx, ccy = (b[0] + (b[2] - b[0]) * 0.8, cy) if lx else (cx, b[1] + (b[3] - b[1]) * 0.8)
    for dx in (-0.55, 0.55):
        for dy in (-0.45, 0.45):
            out.append((affinity.scale(Point(ccx + dx, ccy + dy).buffer(0.32 if dx * dy > 0 else 0.25),
                                       FT, FT, origin=(0, 0)), "fine"))
    return out
