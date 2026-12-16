"""Interior partitions + interior bearing line (glulam beam on posts).

Posts are placed along each bearing line so that no CLT span exceeds
`clt_max_span` and no beam span exceeds `post_max_spacing`. Posts are
snapped into partitions that stack on every storey where possible; any post
that cannot be hidden in a wall is flagged in the build report.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import box as sbox, LineString, Point
from shapely.ops import unary_union

from .. import geom as G
from ..model import Model
from ..units import FT, L, P, fmt_ftin
from .context import Ctx


def partitions(ctx: Ctx, st: str):
    """Interior walls on a storey: from the room-level unit plan
    (spec/units) when present, else the SD partitions traced from the PDF."""
    from .. import units_plan
    plan = units_plan_cached(ctx, st)
    if plan is not None:
        return unary_union([w[1] for w in plan.walls]) if plan.walls else None
    data = (ctx.spec.get("interiors") or {}).get(st) or {}
    polys = [G.polygon([P(xy) for xy in w["outline"]]) for w in data.get("walls", [])]
    return unary_union(polys) if polys else None


_PLANS = {}


def units_plan_cached(ctx, st):
    from .. import units_plan
    key = (id(ctx), st)
    if key not in _PLANS:
        _PLANS[key] = units_plan.build(ctx, st)
    return _PLANS[key]


def build_interiors(ctx: Ctx, model: Model):
    for st in ctx.outlines:
        g = partitions(ctx, st)
        if g is None:
            continue
        z0, z1, above = ctx.storey_span(st)
        top = z1 - (ctx.roof_clt if ctx.storey_above(st) is None else ctx.floor_T)
        g = g.intersection(G.inset(ctx.outlines[st], ctx.wall_T))
        mat = ((ctx.spec.get("interiors") or {}).get(st) or {}).get("material", "interior_partition")
        model.add("interiors", "partitions", "IfcWall", mat, G.extrude(g, z0, top), level=st)
        plan = units_plan_cached(ctx, st)
        if plan is None:
            continue
        from ..units_plan import stair_runs
        h = top - z0 + ctx.floor_T          # floor-to-floor
        import trimesh
        for f in stair_runs(plan):
            r = f["room"]
            minx, miny, maxx, maxy = r.poly.bounds
            rise = h / f["total"]
            if f["dir"] is None:           # landing block
                zt = z0 + f["start"] * rise
                model.add("interiors", "stairs", "IfcStair", "clt", G.extrude(r.poly, zt - 0.2, zt),
                          level=st, unit=r.unit)
                continue
            steps = []
            last = f["start"] + f["n"] >= f["total"]       # top riser lands on the floor above
            for i in range(f["n"] - 1 if last else f["n"]):
                d, g = f["dir"], f["going"]
                if d in ("E", "W"):
                    a = minx + i * g if d == "E" else maxx - (i + 1) * g
                    b = sbox(a, miny, a + g, maxy)
                else:
                    a = miny + i * g if d == "N" else maxy - (i + 1) * g
                    b = sbox(minx, a, maxx, a + g)
                zt = z0 + (f["start"] + i + 1) * rise
                steps.append(G.extrude(b, max(z0, zt - 0.25), zt))
            if steps:
                model.add("interiors", "stairs", "IfcStair", "clt", trimesh.util.concatenate(steps),
                          level=st, unit=r.unit)


def _line_geom(sp, line):
    """Bearing line -> LineString (m). {y, x_from, x_to} or {x, y_from, y_to}."""
    if "y" in line:
        y = gridval(sp, "y", line["y"])
        return LineString([(gridval(sp, "x", line["x_from"]), y), (gridval(sp, "x", line["x_to"]), y)])
    x = gridval(sp, "x", line["x"])
    return LineString([(x, gridval(sp, "y", line["y_from"])), (x, gridval(sp, "y", line["y_to"]))])


def _intervals(line, g):
    """Parametric intervals [(s0, s1)] where line lies inside polygon g."""
    if g is None or g.is_empty:
        return []
    inter = line.intersection(g)
    out = []
    for gg in getattr(inter, "geoms", [inter]):
        if gg.is_empty or gg.geom_type not in ("LineString", "MultiLineString"):
            continue
        for seg in getattr(gg, "geoms", [gg]):
            ss = [line.project(Point(c)) for c in seg.coords]
            out.append((min(ss), max(ss)))
    return out


def line_storeys(ctx, line_spec):
    return [st for st in ctx.outlines if st in (line_spec.get("storeys") or list(ctx.outlines))]


def post_layout(ctx, line_spec):
    """Post positions (parametric s along the line) shared by the line's storeys.
    `posts: [...]` (grid names or ft along the line's running axis) fixes them;
    otherwise they are chosen where interior walls stack."""
    sp = ctx.spec
    s = sp["structure"]["interior_support"]
    reach = L(s.get("beam_max_span", s["post_max_spacing"]))
    line = _line_geom(sp, line_spec)
    if line_spec.get("posts") is not None:
        ax = "x" if "y" in line_spec else "y"
        p0 = np.array(line.coords[0])
        out = []
        for v in line_spec["posts"]:
            c = gridval(sp, ax, v)
            q = (c, p0[1]) if ax == "x" else (p0[0], c)
            out.append(round(line.project(Point(q)), 3))
        return line, sorted(out)
    n = int(line.length / 0.05) + 1
    S = np.linspace(0, line.length, n)
    present = np.zeros(n)
    walled = np.zeros(n)
    for st in line_storeys(ctx, line_spec):
        inner = G.inset(ctx.outlines[st], ctx.structure_inner)
        on = np.zeros(n, bool)
        for a, b in _intervals(line, inner):
            on |= (S >= a) & (S <= b)
        w = np.zeros(n, bool)
        for a, b in _intervals(line, (partitions(ctx, st) or Point(0, 0).buffer(0)).buffer(0.03)):
            w |= (S >= a) & (S <= b)
        present += on
        walled += on & w
    score = np.where(present > 0, walled / np.maximum(present, 1), 0)
    exist = np.nonzero(present > 0)[0]
    if not len(exist):
        return line, []
    s0, s1 = S[exist[0]], S[exist[-1]]
    posts = []
    # interior line ends (not at an exterior wall) need a post
    for end in (s0, s1):
        p = line.interpolate(end)
        near_ext = any(G.inset(ctx.outlines[st], ctx.structure_inner).exterior.distance(p) < 0.3
                       for st in line_storeys(ctx, line_spec))
        if not near_ext:
            posts.append(end)
    cur = s0
    while s1 - cur > reach:
        win = (S > cur + 0.6) & (S <= cur + reach)
        full = np.nonzero(win & (score >= 0.999))[0]
        part = np.nonzero(win & (score >= 0.5))[0]
        if len(full):
            nxt = S[full[-1]]
        elif len(part):
            nxt = S[part[-1]]
        else:
            nxt = cur + L(s["post_max_spacing"])
        posts.append(float(nxt))
        cur = nxt
    return line, sorted(set(round(p, 3) for p in posts))


def build_bearing_lines(ctx: Ctx, model: Model):
    sp = ctx.spec
    s = sp["structure"]["interior_support"]
    post_w, post_d = (L(v) for v in s["post"]["size"])
    bw, bd = (L(v) for v in s["beam"]["size"])
    for li, line_spec in enumerate(s["bearing_lines"]):
        line, posts = post_layout(ctx, line_spec)
        d = G.unit(np.array(line.coords[-1]) - np.array(line.coords[0]))
        for st in line_storeys(ctx, line_spec):
            z0, z1, _ = ctx.storey_span(st)
            under = z1 - (ctx.roof_clt if ctx.storey_above(st) is None else ctx.floor_T)
            inner = G.inset(ctx.outlines[st], ctx.structure_inner)
            walls_here = partitions(ctx, st)
            for a, b in _intervals(line, inner):
                if b - a < 0.5:
                    continue
                here = [p for p in posts if a - 0.01 <= p <= b + 0.01]
                ss = sorted(set([a] + here + [b]))
                for k in range(len(ss) - 1):
                    pa, pb = line.interpolate(ss[k]), line.interpolate(ss[k + 1])
                    span = ss[k + 1] - ss[k]
                    depth = max(bd, span / 18.0)          # glulam rule of thumb: depth ~ span/18
                    model.add("structure", "beams", "IfcBeam", s["beam"]["material"],
                              G.segment_solid((pa.x, pa.y), (pb.x, pb.y), bw, under - depth, under, extend=0.05),
                              level=st, span=fmt_ftin(span), depth=fmt_ftin(depth), line=li)
                for p in here:
                    if p <= a + 0.05 or p >= b - 0.05:
                        if inner.exterior.distance(line.interpolate(p)) < 0.3:
                            continue
                    q = line.interpolate(p)
                    hidden = _in_wall(q.x, q.y, walls_here)
                    room = None if hidden else room_at(ctx, st, q)
                    model.add("structure", "posts", "IfcColumn", s["post"]["material"],
                              G.box3(q.x - post_w / 2, q.y - post_d / 2, z0, q.x + post_w / 2, q.y + post_d / 2,
                                     under - bd), level=st, in_wall=hidden, line=li, room=room)
                    if not hidden:
                        model.flag(f"POST NOT IN WALL: {st} at ({q.x / FT:.1f}', {q.y / FT:.1f}')"
                                   + (f" - exposed in {room}" if room else ""))


def gridval(sp, axis, v):
    if str(v) in sp["project"]["grids"][axis]:
        return sp.grid(axis, v)
    return L(v)


def bearing_segments(ctx):
    """[(storey, LineString)] support lines clipped to each storey interior."""
    sp = ctx.spec
    out = []
    for line_spec in sp["structure"]["interior_support"]["bearing_lines"]:
        line = _line_geom(sp, line_spec)
        for st in line_storeys(ctx, line_spec):
            inner = G.inset(ctx.outlines[st], ctx.structure_inner)
            seg = line.intersection(inner)
            for pc in getattr(seg, "geoms", [seg]):
                if not pc.is_empty and pc.geom_type == "LineString" and pc.length > 0.5:
                    out.append((st, pc))
    return out


def room_at(ctx, st, q):
    """'<unit> <room label>' containing point q on storey st (units plan)."""
    plan = units_plan_cached(ctx, st)
    if plan is None:
        return None
    from ..units_plan import LABEL
    for r in plan.rooms:
        if r.poly.buffer(0.15).contains(q):
            return f"{r.unit or ''} {LABEL.get(r.type, r.type).lower()}".strip()
    return None


def _in_wall(x, y, g, r=0.05):
    return g is not None and g.buffer(r).contains(Point(x, y))


