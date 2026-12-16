"""Room-level unit plans (spec/units/<storey>.yaml).

Rooms are authored as rectangles or polygons in feet (drawing frame) and
clipped to the storey's interior (inside face of the exterior wall). From
them we derive:
  - partition / wet / demising walls on shared room edges (open-plan edges
    between living, dining, kitchen, hall and entry stay open)
  - door openings (`door: {to: <room id>, at: 0..1, w: ft}`)
  - fixtures (baths, kitchens, laundry) and furniture (beds, sofa, table)
  - net room areas, unit areas (MOH method), and MOH dimensional checks
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box as sbox
from shapely.ops import linemerge, unary_union

from . import geom as G
from .units import FT, L

# stairs are open to the rooms they land in (a guard/rail is implied on open sides)
OPEN_TYPES = {"living", "dining", "kitchen", "hall", "entry", "living_dining", "stair", "flex"}
WET_TYPES = {"bath", "half_bath", "kitchen", "laundry"}
# rooms whose every wall may carry pipes; a laundry only plumbs the wall it
# shares with another wet room (the stack), its other walls are partitions
PLUMBED = {"bath", "half_bath", "kitchen"}
CIRCULATION = {"hall", "entry"}
LABEL = {
    "bedroom_primary": "PRIMARY BR", "bedroom": "BEDROOM", "living": "LIVING", "dining": "DINING",
    "living_dining": "LIVING / DINING", "kitchen": "KITCHEN", "bath": "BATH", "half_bath": "1/2 BATH",
    "closet": "CL", "coat": "COAT", "linen": "LIN", "laundry": "W/D", "hall": "HALL", "entry": "ENTRY",
    "stair": "STAIR", "storage": "STORAGE", "mech": "MECH", "commercial": "COMMERCIAL", "trash": "TRASH",
    "fire_water": "FIRE / WATER", "boh": "BOH", "lobby": "LOBBY", "flex": "FLEX / STUDY", "restroom": "RESTROOM",
}


@dataclass
class Room:
    id: str
    type: str
    unit: str | None
    poly: Polygon                   # centreline polygon (m), clipped to interior
    spec: dict = field(default_factory=dict)
    net: Polygon | None = None      # clear polygon after walls


@dataclass
class Plan:
    storey: str
    rooms: list
    walls: list = field(default_factory=list)     # [(kind, Polygon, LineString, (room_a, room_b))]
    doors: list = field(default_factory=list)     # [dict]
    fixtures: list = field(default_factory=list)  # [(kind, Polygon)]
    furniture: list = field(default_factory=list)
    units: dict = field(default_factory=dict)     # id -> dict(type, bedrooms, rooms)
    report: dict = field(default_factory=dict)    # fit results (northstar.fit)


def _pt(p):
    return (L(p[0]), L(p[1]))


def _room_poly(r):
    if "rect" in r:
        x0, x1, y0, y1 = r["rect"]
        return sbox(min(L(x0), L(x1)), min(L(y0), L(y1)), max(L(x0), L(x1)), max(L(y0), L(y1)))
    return Polygon([_pt(p) for p in r["poly"]])


def thicknesses(spec):
    w = (spec.get("units") or {}).get("_walls") or {}
    d = {"partition": "4 1/2\"", "wet": "6 1/2\"", "demising": "8 1/2\""}
    d.update(w)
    return {k: L(v) for k, v in d.items()}


def build(ctx, st) -> Plan | None:
    data = (ctx.spec.get("units") or {}).get(st)
    if not data:
        return None
    interior = ctx.interior(st)
    T = thicknesses(ctx.spec)
    rooms = []
    units = {}
    for u in data.get("units", []):
        units[u["id"]] = {"type": u.get("type", ""), "bedrooms": int(u.get("bedrooms", 0)),
                          "duplex": u.get("duplex"), "accessible": u.get("accessible"), "rooms": []}
        for r in u.get("rooms", []):
            p = _room_poly(r).intersection(interior)
            p = max(G.as_polys(p), key=lambda g: g.area) if not p.is_empty else p
            if p.is_empty or p.area < 0.05:
                continue
            rm = Room(r["id"], r["type"], u["id"], p, r)
            rooms.append(rm)
            units[u["id"]]["rooms"].append(rm)
    for r in data.get("common", []):
        p = _room_poly(r).intersection(interior)
        p = max(G.as_polys(p), key=lambda g: g.area) if not p.is_empty else p
        if not p.is_empty:
            rooms.append(Room(r["id"], r["type"], None, p, r))
    # rooms authored inside other rooms (closets in bedrooms...) are cut out
    order = sorted(rooms, key=lambda r: r.poly.area)
    for i, small in enumerate(order):
        for big in order[i + 1:]:
            if big.poly.intersection(small.poly).area > 0.02:
                cut = big.poly.difference(small.poly)
                if not cut.is_empty:
                    big.poly = max(G.as_polys(cut), key=lambda g: g.area)
    plan = Plan(st, rooms, units=units)
    # ---------------------------------------------------------- walls
    ext = interior.boundary
    shared_all = []
    for i, a in enumerate(rooms):
        for b in rooms[i + 1:]:
            if not a.poly.buffer(0.02).intersects(b.poly):
                continue
            sh = a.poly.boundary.intersection(b.poly.boundary.buffer(0.02))
            lines = [g for g in getattr(sh, "geoms", [sh]) if g.geom_type in ("LineString", "MultiLineString")]
            sh = unary_union(lines) if lines else None
            if sh is not None and sh.geom_type == "MultiLineString":
                sh = linemerge(sh)
            if sh is None or sh.is_empty or sh.length < 0.1:
                continue
            shared_all.append(sh)
            same = a.unit == b.unit and a.unit is not None
            if same and a.type in OPEN_TYPES and b.type in OPEN_TYPES:
                continue
            if not same:
                kind = "demising"
            elif a.type in PLUMBED or b.type in PLUMBED or (a.type in WET_TYPES and b.type in WET_TYPES):
                kind = "wet"
            else:
                kind = "partition"
            for seg in getattr(sh, "geoms", [sh]):
                plan.walls.append((kind, seg.buffer(T[kind] / 2, cap_style=3), seg, (a.id, b.id)))
    # edges against unassigned interior (e.g. undesigned space) -> demising
    used = unary_union([r.poly for r in rooms]) if rooms else Polygon()
    if rooms:
        bnd = used.boundary.difference(ext.buffer(0.03))
        if shared_all:
            bnd = bnd.difference(unary_union(shared_all).buffer(0.03))
        for seg in getattr(bnd, "geoms", [bnd]):
            if seg.length > 0.3:
                plan.walls.append(("demising", seg.buffer(T["demising"] / 2, cap_style=3), seg, (None, None)))
    # authored extra walls (piers wrapping posts, partial walls)
    for w in data.get("extra_walls", []):
        seg = LineString([_pt(p) for p in w["line"]])
        kind = w.get("kind", "partition")
        plan.walls.append((kind, seg.buffer(T[kind] / 2, cap_style=3).intersection(interior), seg, ("pier", None)))
    # ---------------------------------------------------------- doors
    def lookup(r, rid):
        # same unit first, then common rooms, then anything with that id
        for pred in (lambda x: x.unit == r.unit, lambda x: x.unit is None, lambda x: True):
            for x in rooms:
                if x.id == str(rid) and x is not r and pred(x):
                    return x
        return None
    for r in rooms:
        for dspec in _door_specs(r):
            other = lookup(r, dspec["to"])
            if other is None:
                continue
            sh = r.poly.boundary.intersection(other.poly.boundary.buffer(0.02))
            parts = [g for g in getattr(sh, "geoms", [sh]) if g.geom_type == "LineString"]
            # ring start points split a shared edge in two; re-join before choosing
            sh = linemerge(parts) if len(parts) > 1 else (parts[0] if parts else sh)
            segs = [g for g in getattr(sh, "geoms", [sh]) if g.geom_type == "LineString" and g.length > 0.3]
            if not segs:
                continue
            seg = max(segs, key=lambda g: g.length)
            exempt = r.type in ("closet", "coat", "linen", "laundry", "storage")
            w = L(dspec.get("w", 2.833 if not exempt else 0))
            if not w:
                w = min(L(4.0), seg.length - 0.15) if r.type in ("closet", "laundry") else L(2.0)
            at = dspec.get("at", 0.5)
            s = max(w / 2 + 0.08, min(seg.length - w / 2 - 0.08, at * seg.length))
            c = np.array(seg.interpolate(s).coords[0])
            p0 = np.array(seg.coords[0])
            p1 = np.array(seg.coords[-1])
            d = G.unit(p1 - p0)
            plan.doors.append({"room": r.id, "to": other.id, "r": r, "o": other, "c": c, "d": d, "w": w,
                               "swing_into": dspec.get("swing", r.id), "seg": (p0, p1), "at": at,
                               "t": T[_wall_kind(r, other)], "exempt": exempt,
                               "kind": "bifold" if r.type in ("closet", "laundry") and w > L(3) else "swing"})
        ent = r.spec.get("entry")
        if ent:
            # unit entrance in the exterior wall: on the room edge nearest `at`
            at_pt = Point(*_pt(ent["at"])) if isinstance(ent, dict) and "at" in ent else r.poly.centroid
            bnd = r.poly.boundary.intersection(ext.buffer(0.03))
            segs = [g for g in getattr(bnd, "geoms", [bnd]) if g.geom_type == "LineString" and g.length > 0.6]
            if segs:
                seg = min(segs, key=lambda g: g.distance(at_pt))
                p0, p1 = np.array(seg.coords[0]), np.array(seg.coords[-1])
                w = L(ent.get("w", 3.0)) if isinstance(ent, dict) else L(3.0)
                at = seg.project(at_pt) / seg.length
                s = max(w / 2 + 0.1, min(seg.length - w / 2 - 0.1, at * seg.length))
                plan.doors.append({"room": r.id, "to": None, "r": r, "o": None, "w": w, "at": at,
                                   "c": np.array(seg.interpolate(s).coords[0]), "d": G.unit(p1 - p0),
                                   "seg": (p0, p1), "t": 0.0, "exempt": False, "kind": "swing",
                                   "swing_into": r.id, "entry": True})
    # ---------------------------------------------------------- net areas
    wall_union = unary_union([w[1] for w in plan.walls]) if plan.walls else Polygon()
    for r in rooms:
        r.net = r.poly.difference(wall_union)
    # ---------------------------------------------------------- fitted fixtures + door swings (D-038)
    from . import fit as F
    plan.report = _fit(ctx, plan, F.rules(ctx.spec), T)
    _fixtures(plan, T)
    # cut doors from walls
    if plan.doors:
        cutpolys = unary_union([Polygon(_door_rect(dr)) for dr in plan.doors if dr.get("o") is not None])
        plan.walls = [(k, poly.difference(cutpolys), seg, ab) for k, poly, seg, ab in plan.walls]
    return plan


def _wall_kind(a, b):
    if a.unit != b.unit or a.unit is None:
        return "demising"
    if a.type in PLUMBED or b.type in PLUMBED or (a.type in WET_TYPES and b.type in WET_TYPES):
        return "wet"
    return "partition"


def _ext_blocks(ctx, st):
    """Door / slider spans in the exterior wall (counters can't run across them)."""
    key = ("ext_blocks", st)
    if key not in ctx._cache:
        from .builders.envelope import opening_list
        out = []
        for o in opening_list(ctx):
            if o["storey"] != st or o["ty"].get("kind", "window") not in ("door", "slider"):
                continue
            d = G.unit(o["b"] - o["a"])
            out.append((o["a"] + d * o["u"], o["w"] / 2 + 0.1))
        ctx._cache[key] = out
    return ctx._cache[key]


def _fit(ctx, plan, R, T):
    """Kitchens, then baths jointly with their doors, then every other door."""
    from . import fit as F
    rep = {"kitchens": {}, "baths": {}, "doors": []}
    acc = {uid for uid, u in plan.units.items() if str(u.get("accessible", "")).upper() == "2A"}
    by_unit = {}
    for r in plan.rooms:
        by_unit.setdefault(r.unit, []).append(r)

    def net_of(r):
        g = r.net if r.net is not None and not r.net.is_empty else r.poly
        return max(G.as_polys(g), key=lambda p: p.area)

    def open_union(r, exclude=None):
        if r.unit is None or r.type not in OPEN_TYPES:
            return net_of(r)
        ps = [net_of(x) for x in by_unit[r.unit] if x.type in OPEN_TYPES and x is not exclude]
        return unary_union([p.buffer(0.06, join_style=2) for p in ps]).buffer(-0.06, join_style=2) if ps else None

    fixtures_in = {}

    def clear_of(r):
        base = open_union(r) if r.type in OPEN_TYPES and r.unit is not None else net_of(r)
        rooms_ = [x for x in by_unit.get(r.unit, [r])] if r.type in OPEN_TYPES else [r]
        fx = [g for x in rooms_ for g in fixtures_in.get(id(x), [])]
        return base.difference(unary_union(fx)) if fx else base

    ext_blocks = _ext_blocks(ctx, plan.storey)
    # ---- kitchens
    for r in plan.rooms:
        if r.type != "kitchen":
            continue
        nbr = plan.units.get(r.unit, {}).get("bedrooms", 2)
        blocks = list(ext_blocks)
        for d in plan.doors:
            if d["r"] is r or d["o"] is r:
                blocks.append((d["c"], d["w"] / 2 + 0.12))
        res = F.fit_kitchen(net_of(r), open_union(r), open_union(r, exclude=r) if r.unit else None,
                            blocks, nbr, R, accessible=r.unit in acc)
        rep["kitchens"][(r.unit, r.id)] = res
        for k, g in res["items"]:
            plan.fixtures.append((k, g))
            if k in ("counter", "fridge"):
                fixtures_in.setdefault(id(r), []).append(g)
    # ---- baths (fixtures + their doors, jointly)
    for r in plan.rooms:
        if r.type not in ("bath", "half_bath"):
            continue
        net = net_of(r)
        B = net.bounds
        ds = [d for d in plan.doors if d["r"] is r or d["o"] is r]
        specs, testers = [], []
        for d in ds:
            other = d["o"] if d["r"] is r else d["r"]
            specs.append((d, d["seg"], d["w"], d["t"], d["at"], True))
            testers.append(F.poly_tester(clear_of(other)))
        got, dres = F.fit_bath(B, r.type, specs, testers, R, accessible=r.unit in acc, net=net)
        ok_fx = got is not None
        if got is not None:
            fx, cl = got
            for kind, rect, side in fx:
                plan.fixtures.append((kind, sbox(*rect)))
                fixtures_in.setdefault(id(r), []).append(sbox(*rect))
        for d, (cfg, ok, why) in zip(ds, dres):
            _apply(d, cfg, r if cfg is not None and cfg.get("into_bath") else (d["o"] if d["r"] is r else d["r"]))
            d["ok"], d["why"], d["fitted"] = ok, why, True
        rep["baths"][(r.unit, r.id)] = dict(ok=ok_fx and all(x[1] for x in dres), fixtures=ok_fx,
                                            doors=[x[1] for x in dres], why="; ".join(x[2] for x in dres if x[2]))
    # ---- remaining doors
    for d in plan.doors:
        if d.get("fitted"):
            continue
        if d["exempt"] or d["kind"] == "bifold":
            d["ok"], d["why"] = True, "exempt"
            continue
        r, o = d["r"], d["o"]
        t_r = F.poly_tester(clear_of(r))
        t_o = (lambda rect: True) if o is None else F.poly_tester(clear_of(o))
        if o is None:
            # entrance: swings in; the gallery side is open
            seg = d["seg"]
            # the room edge can sit on the exterior face: offset the swing
            # and clearances to the net (interior) face via the wall depth t
            mid = (np.asarray(seg[0]) + np.asarray(seg[1])) / 2
            gap = Point(*mid).distance(r.net.boundary) if r.net is not None and not r.net.is_empty else 0.0
            cfgs = F.door_configs(seg, d["w"], 2 * min(gap, 1.0) + 0.1, R, d["at"], margin=0.1, limit=30)
        else:
            cfgs = F.door_configs(d["seg"], d["w"], d["t"], R, d["at"], limit=40)
        auth_into = r if d["swing_into"] == r.id else o
        clear_r = clear_of(r)
        clear_o = clear_of(o) if o is not None else None
        P_r = F.prepared.prep(clear_r.buffer(0.03, join_style=2))
        P_o = F.prepared.prep(clear_o.buffer(0.03, join_style=2)) if clear_o is not None else None

        def side_room(cfg):
            p = Point(*(cfg["c"] + cfg["n"] * (cfg["t"] / 2 + 0.12)))
            return r if r.poly.buffer(0.01).contains(p) else o

        cfgs.sort(key=lambda c: (round(c["dist"] / 0.3), side_room(c) is not auth_into, c["dist"]))
        found, why0 = None, None
        for cfg in cfgs:
            if cfg["kind"] != "swing":
                continue
            into = side_room(cfg)
            if into is None and o is None:
                continue
            Pi = P_r if into is r else P_o
            ts, tt = (t_r, t_o) if into is r else (t_o, t_r)

            def arc_ok(Hf, u, n, w, Pi=Pi):
                return Pi is not None and Pi.contains(F.sector(Hf, u, n, w))
            ok, why = F.door_ok(cfg, ts, tt, R, arc_tester=arc_ok)
            if why0 is None:
                why0 = why
            if ok:
                found = (cfg, into)
                break
        if found:
            _apply(d, found[0], found[1])
            d["ok"], d["why"] = True, ""
        else:
            d["ok"], d["why"] = False, why0 or "no position"
            d["into"] = auth_into
    for d in plan.doors:
        rep["doors"].append(dict(room=d["room"], to=d["to"], unit=d["r"].unit, ok=d.get("ok", True),
                                 why=d.get("why", ""), kind=d["kind"], exempt=d.get("exempt", False),
                                 entry=d.get("entry", False)))
    return rep


def _apply(d, cfg, into):
    if cfg is None:
        d["into"] = into
        return
    d["c"], d["d"] = np.asarray(cfg["c"]), np.asarray(cfg["u"])
    d["kind"] = cfg["kind"] if cfg["kind"] == "pocket" else d["kind"]
    d["into"] = into


def stair_runs(plan):
    """[(Room, dir, going_m, risers)] for stairs authored with `up`."""
    out = []
    for r in plan.rooms:
        if r.type != "stair":
            continue
        sp = r.spec
        total = int(sp.get("total_risers", 16))
        if sp.get("up"):
            n = int(sp.get("risers", total))
            out.append(dict(room=r, dir=sp["up"], going=L(sp.get("going", "10\"")), start=int(sp.get("from", 0)),
                            n=n, total=total))
        elif sp.get("landing") is not None:
            out.append(dict(room=r, dir=None, going=0, start=int(sp["landing"]), n=0, total=total))
    return out


def slab_openings(plan):
    """Floor openings at this storey: stair rooms authored with `opening: true`."""
    ps = [r.poly for r in plan.rooms if r.type == "stair" and r.spec.get("opening")]
    return unary_union(ps) if ps else None


def _door_rect(dr):
    c, d, w = dr["c"], dr["d"], dr["w"]
    n = np.array([-d[1], d[0]])
    return [c - d * w / 2 - n * 0.3, c + d * w / 2 - n * 0.3, c + d * w / 2 + n * 0.3, c - d * w / 2 + n * 0.3]


def _door_specs(r):
    d = r.spec.get("door")
    if d is None:
        return []
    return d if isinstance(d, list) else [d]


# ---------------------------------------------------------------- fixtures
def _rect_in(poly, side, depth, length=None, offset=0.0, at="start"):
    """A rectangle `depth` deep against side N/S/E/W of poly's bounding box."""
    minx, miny, maxx, maxy = poly.bounds
    if side in ("N", "S"):
        L_ = length or (maxx - minx)
        x0 = minx + offset if at == "start" else maxx - offset - L_
        y0, y1 = (maxy - depth, maxy) if side == "N" else (miny, miny + depth)
        return sbox(x0, y0, x0 + L_, y1)
    L_ = length or (maxy - miny)
    y0 = miny + offset if at == "start" else maxy - offset - L_
    x0, x1 = (maxx - depth, maxx) if side == "E" else (minx, minx + depth)
    return sbox(x0, y0, x1, y0 + L_)


def _fixtures(plan: Plan, T):
    for r in plan.rooms:
        net = r.net if r.net is not None and not r.net.is_empty else r.poly
        net = max(G.as_polys(net), key=lambda g: g.area) if not net.is_empty else net
        sp = r.spec
        if r.type in ("bath", "half_bath", "kitchen"):
            continue        # fitted in _fit (northstar.fit)
        elif r.type == "stair" and sp.get("up"):
            # treads: `up` = direction of travel going up (N/S/E/W), 10" goings
            d = sp["up"]
            minx, miny, maxx, maxy = r.poly.bounds
            g = L(sp.get("going", "10\""))
            n = int(sp.get("risers", 16)) - 1
            n = n if int(sp.get("from", 0)) + n + 1 >= int(sp.get("total_risers", 16)) else n + 1
            for i in range(n):
                if d in ("E", "W"):
                    x = minx + i * g if d == "E" else maxx - i * g
                    seg = LineString([(x, miny), (x, maxy)])
                else:
                    y = miny + i * g if d == "N" else maxy - i * g
                    seg = LineString([(minx, y), (maxx, y)])
                plan.fixtures.append(("tread", seg.buffer(0.004)))
        elif r.type == "laundry":
            c = np.array(net.centroid.coords[0])
            plan.fixtures.append(("wd", sbox(c[0] - L(1.3), c[1] - L(1.3), c[0] + L(1.3), c[1] + L(1.3))))
        elif r.type in ("bedroom", "bedroom_primary"):
            bw = sp.get("bed", "N")
            size = (L(5.0), L(6.67)) if r.type == "bedroom_primary" else (L(4.5), L(6.25))
            minx, miny, maxx, maxy = net.bounds
            cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
            w, l = size
            if bw == "N":
                bed = sbox(cx - w / 2, maxy - l, cx + w / 2, maxy)
            elif bw == "S":
                bed = sbox(cx - w / 2, miny, cx + w / 2, miny + l)
            elif bw == "E":
                bed = sbox(maxx - l, cy - w / 2, maxx, cy + w / 2)
            else:
                bed = sbox(minx, cy - w / 2, minx + l, cy + w / 2)
            plan.furniture.append(("bed", bed.intersection(net)))


# ---------------------------------------------------------------- analysis
def max_rect(poly, step=0.05):
    """Largest axis-aligned rectangle inside poly (rotated to poly's dominant
    edge direction). Returns (w, h) in metres, w >= h."""
    if poly is None or poly.is_empty:
        return (0.0, 0.0)
    poly = max(G.as_polys(poly), key=lambda g: g.area)
    # dominant direction = longest edge
    c = np.asarray(poly.exterior.coords)
    e = np.diff(c, axis=0)
    lens = np.hypot(e[:, 0], e[:, 1])
    angs = {0.0}
    for k in np.nonzero(lens > 1.5)[0]:
        angs.add(round(-math.degrees(math.atan2(e[k, 1], e[k, 0])) % 90, 1))
    best = (0.0, 0.0)
    for a in angs:
        P = affinity.rotate(poly, a, origin=poly.centroid)
        minx, miny, maxx, maxy = P.bounds
        nx, ny = int((maxx - minx) / step) + 1, int((maxy - miny) / step) + 1
        if nx * ny > 400000:
            step2 = math.sqrt((maxx - minx) * (maxy - miny) / 400000)
            nx, ny, st = int((maxx - minx) / step2) + 1, int((maxy - miny) / step2) + 1, step2
        else:
            st = step
        import shapely
        xs = minx + (np.arange(nx) + 0.5) * st
        ys = miny + (np.arange(ny) + 0.5) * st
        X, Y = np.meshgrid(xs, ys)
        m = shapely.contains_xy(P, X.ravel(), Y.ravel()).reshape(ny, nx)
        h = np.zeros(nx)
        for i in range(ny):
            h = np.where(m[i], h + 1, 0)
            stack = []
            for j in range(nx + 1):
                cur = h[j] if j < nx else 0
                start = j
                while stack and stack[-1][1] > cur:
                    s0, hh = stack.pop()
                    w = (j - s0) * st
                    hgt = hh * st
                    if w * hgt > best[0] * best[1]:
                        best = (max(w, hgt), min(w, hgt))
                    start = s0
                stack.append((start, cur))
    return best


def fits(poly, a, b, step=0.05):
    """Whether an a x b (m) clear rectangle fits, any orientation aligned with
    one of the room's walls. Sliding window over a rasterised room."""
    import shapely
    if poly is None or poly.is_empty:
        return False
    poly = max(G.as_polys(poly), key=lambda g: g.area)
    c = np.asarray(poly.exterior.coords)
    e = np.diff(c, axis=0)
    angs = {0.0} | {round(-math.degrees(math.atan2(v[1], v[0])) % 90, 1)
                    for v, l in zip(e, np.hypot(e[:, 0], e[:, 1])) if l > 1.0}
    for ang in angs:
        P = affinity.rotate(poly, ang, origin=poly.centroid)
        minx, miny, maxx, maxy = P.bounds
        nx, ny = int((maxx - minx) / step) + 1, int((maxy - miny) / step) + 1
        X, Y = np.meshgrid(minx + (np.arange(nx) + 0.5) * step, miny + (np.arange(ny) + 0.5) * step)
        m = shapely.contains_xy(P, X.ravel(), Y.ravel()).reshape(ny, nx).astype(np.int32)
        I = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        for (wa, wb) in ((a, b), (b, a)):
            kx, ky = int(math.ceil(wa / step - 0.4)), int(math.ceil(wb / step - 0.4))
            if kx > nx or ky > ny:
                continue
            tot = I[ky:, kx:] - I[:-ky, kx:] - I[ky:, :-kx] + I[:-ky, :-kx]
            if (tot >= kx * ky).any():
                return True
    return False


def max_rect_dims(poly, step=0.05):
    return max_rect(poly, step)


def unit_area(plan: Plan, uid):
    rooms = [r for r in plan.rooms if r.unit == uid]
    if not rooms:
        return 0.0
    u = unary_union([r.poly for r in rooms])
    dem = [w[1] for w in plan.walls if w[0] == "demising"]
    if dem:
        u = u.difference(unary_union(dem))
    return u.area


def room_sf(r):
    return (r.net.area if r.net is not None else r.poly.area) / (FT * FT)


def ftin(m):
    inches = int(round(m / 0.0254))
    return f"{inches // 12}'-{inches % 12}\""


def dims_str(r):
    W, H = max_rect(r.net)
    return f"{ftin(W)} x {ftin(H)}"


# ---------------------------------------------------------------- MOH checks
MOH_TARGET_SF = {0: 500, 1: 600, 2: 750, 3: 1000, 4: 1100}
MOH_ROOM = {               # clear rectangle (ft) and min SF
    "bedroom_primary": (12, 10, 120), "bedroom": (10, 10, 100), "living": (12, 12, 150),
    "dining": (10, 10, 100), "closet": (4, 2, 8), "coat": (3, 2, 6),
}


def moh_checks(plans: dict, spec) -> list:
    """Per-room and per-unit MOH Design Standards checks (Aug 2025).
    plans: {storey: Plan}. Returns [{unit, room, item, ok, detail}]."""
    out = []
    units = {}
    for st, plan in plans.items():
        for r in plan.rooms:
            if r.unit:
                units.setdefault(r.unit, []).append((st, r, plan))
    # duplex units share a base id (303A/303B -> 303)
    groups = {}
    for uid, rows in units.items():
        base = (spec_duplex_of(plans, uid) or uid)
        groups.setdefault(base, []).extend(rows)
    for base, rows in groups.items():
        plan0 = rows[0][2]
        meta = next((p.units[u] for st, r, p in rows for u in [r.unit] if u in p.units and p.units[u]["bedrooms"]),
                    plan0.units.get(rows[0][1].unit, {}))
        nbr = meta.get("bedrooms", 0)
        area = sum(unit_area(p, uid) for p in {id(p): p for _, _, p in rows}.values()
                   for uid in {r.unit for _, r, pp in rows if pp is p}) / (FT * FT)
        tgt = MOH_TARGET_SF.get(nbr, 0)
        out.append(dict(unit=base, room="", item=f"Unit size {nbr}BR target {tgt} SF +/-100", ok=abs(area - tgt) <= 100,
                        detail=f"{area:,.0f} SF ({area - tgt:+,.0f})"))
        types = [r.type for _, r, _ in rows]
        nbed = sum(t in ("bedroom", "bedroom_primary") for t in types)
        out.append(dict(unit=base, room="", item="Bedroom count", ok=nbed == nbr, detail=f"{nbed} of {nbr}"))
        full, half = types.count("bath"), types.count("half_bath")
        need = {0: (1, 0), 1: (1, 0), 2: (1, 0), 3: (1, 1), 4: (2, 0)}.get(nbr, (1, 0))
        okb = full == need[0] and (half >= need[1]) and not (nbr <= 2 and half > 0 and full > 1)
        out.append(dict(unit=base, room="", item=f"Baths ({need[0]} full + {need[1]} half)", ok=okb,
                        detail=f"{full} full, {half} half"))
        has_ld = any(t == "living_dining" for t in types)
        if nbr >= 3 and has_ld:
            out.append(dict(unit=base, room="", item="Living and dining distinct (family unit)", ok=False,
                            detail="combined living/dining in a 3+BR unit"))
        for st, r, plan in rows:
            if r.type in MOH_ROOM:
                a, b, sf = MOH_ROOM[r.type]
                W, H = max_rect(r.net)
                ok = fits(r.net, a * FT, b * FT) and room_sf(r) >= sf - 0.5
                out.append(dict(unit=base, room=f"{st} {r.id}", item=f"{LABEL.get(r.type, r.type)} {a}'x{b}' / {sf} SF",
                                ok=ok, detail=f"{ftin(W)} x {ftin(H)}, {room_sf(r):.0f} SF"))
            if r.type == "living_dining":
                W, H = max_rect(r.net)
                ok = room_sf(r) > 200 and fits(r.net, 12 * FT, 12 * FT) and nbr <= 2
                out.append(dict(unit=base, room=f"{st} {r.id}", item="Living/dining combined >200 SF, 12' clear",
                                ok=ok, detail=f"{ftin(W)} x {ftin(H)}, {room_sf(r):.0f} SF"))
            if r.type in ("bedroom", "bedroom_primary", "bath", "half_bath"):
                doors = [d for d in plan.doors if d["r"] is r and d["o"] is not None]
                okd = bool(doors) and all(d["o"].type in CIRCULATION | {"stair"} for d in doors)
                out.append(dict(unit=base, room=f"{st} {r.id}", item="Entered from circulation", ok=okd,
                                detail=", ".join(d["o"].type for d in doors) or "no door"))
    return out


def spec_duplex_of(plans, uid):
    for p in plans.values():
        if uid in p.units and p.units[uid].get("duplex"):
            return p.units[uid]["duplex"]
    return None
