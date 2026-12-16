"""Annotated floor plans generated from the model + design-review analysis.

    python -m northstar.drawings      -> out/drawings/plans.pdf + plan_L*.png

Every plan is cut at 4'-0" above its level. Concerns from analysis.py are
drawn as located markers; "code" items get numbered callouts listed in the
side panel.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon as MPoly  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from . import analysis as A  # noqa: E402
from . import geom as G  # noqa: E402
from .units import FT, L, P, fmt_ftin  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out" / "drawings"
SHEET = (17.0, 11.0)          # tabloid landscape, inches
SCALE = 3 / 32 / 12           # 3/32" = 1'-0"  (paper inch per model inch)
CUT = L("4'-0\"")
SEV = {"code": "#d62728", "coord": "#ff7f0e", "info": "#1f77b4"}
MARK = {"fire_separation": "s", "stair": "D", "post": "X", "wet_stack": "o", "corner": "^", "pier": "v"}
KIND_LABEL = {
    "fire_separation": "Fire separation distance (IBC 705)",
    "stair": "Stair geometry (IBC 1011)",
    "post": "Bearing-line post falls in a room",
    "wet_stack": "Plumbing fixture not stacked",
    "corner": "Non-orthogonal straw-panel corner",
    "pier": "Narrow panel pier at corner/opening",
}


def ft(xy):
    return np.asarray(xy) / FT


def _fill(ax, geom, **kw):
    for p in G.as_polys(geom):
        ax.add_patch(MPoly(ft(np.asarray(p.exterior.coords)), closed=True, **kw))
        for h in p.interiors:
            ax.add_patch(MPoly(ft(np.asarray(h.coords)), closed=True, fc="white", ec=kw.get("ec", "none"),
                               lw=kw.get("lw", 0)))


def _line(ax, coords, **kw):
    c = ft(coords)
    ax.plot(c[:, 0], c[:, 1], **kw)


def frame_depth(ctx, o):
    from .builders.envelope import frame_depth as fd
    return fd(ctx, o)


def opening_rects(ctx, openings, st, z_cut):
    rects = []
    for o in openings:
        if o["storey"] != st:
            continue
        z0 = ctx.spec.level_z(st)
        if not (z0 + o["sill"] <= z0 + z_cut <= z0 + o["head"]):
            continue
        d = G.unit(o["b"] - o["a"])
        n = np.array([d[1], -d[0]])
        a = o["a"]
        u0, u1 = o["u"] - o["w"] / 2, o["u"] + o["w"] / 2
        c = [a + d * u0 + n * 0.05, a + d * u1 + n * 0.05,
             a + d * u1 - n * (ctx.wall_T + 0.05), a + d * u0 - n * (ctx.wall_T + 0.05)]
        rects.append((o, G.polygon(c), a, d, n, u0, u1))
    return rects


def draw_plan(ax, model, ctx, openings, concerns, st):
    sp = ctx.spec
    P_ = ctx.outlines[st]
    rects = opening_rects(ctx, openings, st, CUT)
    holes = unary_union([r[1] for r in rects]) if rects else None

    # site context: lot line, gallery/balconies below/above
    lot = sp["site"].get("lot")
    if lot:
        lp = G.polygon([P(p) for p in lot["points"]])
        _line(ax, np.asarray(lp.exterior.coords), color="#555", lw=0.8, ls=(0, (8, 3, 2, 3)))
    # floor below / above outlines (dashed) for context
    names = list(ctx.outlines)
    i = names.index(st)
    if i + 1 < len(names):
        for p in G.as_polys(ctx.outlines[names[i + 1]]):
            _line(ax, np.asarray(p.exterior.coords), color="#999", lw=0.6, ls="--")

    # walls: layered poche
    colors = {"cladding": "#4a5560", "sheathing": "#8b6b4a", "straw": "#e8d28a", "plaster": "#d9d2c5",
              "stud": "#c9b48f"}
    for name, mat, s, band in ctx.wall_bands(st):
        if mat is None:
            continue
        if holes is not None:
            band = band.difference(holes)
        _fill(ax, band, fc=colors.get(name, "#999"), ec="none", lw=0,
              hatch="...." if name == "straw" else None)
    for p in G.as_polys(P_):
        _line(ax, np.asarray(p.exterior.coords), color="black", lw=1.2)
    for p in G.as_polys(ctx.interior(st)):
        _line(ax, np.asarray(p.exterior.coords), color="black", lw=0.8)

    # openings
    for o, poly, a, d, n, u0, u1 in rects:
        kind = o["ty"].get("kind", "window")
        f_in = frame_depth(ctx, o)
        if kind == "door":
            hinge = a + d * u0 - n * f_in
            r = o["w"]
            th = np.linspace(0, math.pi / 2, 20)
            arc = [hinge + (d * math.cos(t) - n * math.sin(t)) * r for t in th]
            _line(ax, np.array(arc), color="black", lw=0.5)
            _line(ax, np.array([hinge, hinge - n * r]), color="black", lw=0.9)
        else:
            for off in (f_in - L("2\""), f_in - L("3\"")):
                _line(ax, np.array([a + d * u0 - n * off, a + d * u1 - n * off]), color="black", lw=0.5)
            if kind == "slider":
                m = (u0 + u1) / 2
                _line(ax, np.array([a + d * m - n * (f_in - L("1\"")), a + d * m - n * (f_in - L("4\""))]),
                      color="black", lw=0.5)

    # interiors
    from .builders.structure import partitions, units_plan_cached
    plan = units_plan_cached(ctx, st)
    if plan is not None:
        draw_rooms(ax, plan)
    g = partitions(ctx, st)
    if g is not None:
        _fill(ax, g.intersection(ctx.interior(st)), fc="#bdbdbd", ec="#333", lw=0.3)
    if plan is not None:
        draw_room_details(ax, ctx, plan)

    # structure: posts + beams (dashed, above)
    for e in model.elements:
        if e.level != st:
            continue
        if e.layer == "posts":
            b = e.mesh.bounds
            ax.add_patch(MPoly(ft([[b[0][0], b[0][1]], [b[1][0], b[0][1]], [b[1][0], b[1][1]], [b[0][0], b[1][1]]]),
                               closed=True, fc="#7a4f2a", ec="black", lw=0.4))
        if e.layer == "beams":
            b = e.mesh.bounds
            _line(ax, np.array([[b[0][0], (b[0][1] + b[1][1]) / 2], [b[1][0], (b[0][1] + b[1][1]) / 2]]),
                  color="#7a4f2a", lw=0.7, ls=(0, (6, 3)))

    # gallery deck / stairs / columns
    gl = sp["gallery"]
    deck = G.polygon([P(p) for p in gl["deck"]["outline"]])
    if st in gl["levels_served"]:
        _fill(ax, deck, fc="#efe6d8", ec="black", lw=0.6)
    elif st == "L1":
        _fill(ax, deck, fc="#f3f3f3", ec="#777", lw=0.5, ls="--")
    for s in gl["stairs"]:
        q = np.array([P(p) for p in s["footprint"]])
        ax.add_patch(MPoly(ft(q), closed=True, fc="none", ec="black", lw=0.6))
        w = q[1] - q[0]
        r = (q[3] - q[0] + q[2] - q[1]) / 2
        for k in range(1, 9):
            t = k / 9 * 0.68
            for side in (0.0, 0.5):
                p0 = q[0] + r * t + w * side
                _line(ax, np.array([p0, p0 + w * 0.5]), color="#555", lw=0.35)
        _line(ax, np.array([q[0] + w * 0.5, q[0] + w * 0.5 + r * 0.68]), color="black", lw=0.5)
        c = ft(q.mean(axis=0))
        ax.text(c[0], c[1], "UP" if st in ("L1", "L2") else "DN", fontsize=5, ha="center", va="center")
    cs = L(gl["columns"]["size"])
    for p in gl["columns"]["points"]:
        x, y = P(p)
        ax.add_patch(MPoly(ft([[x - cs / 2, y - cs / 2], [x + cs / 2, y - cs / 2], [x + cs / 2, y + cs / 2],
                               [x - cs / 2, y + cs / 2]]), closed=True, fc="black"))

    # balconies on this level
    for b in sp["balconies"]["balconies"]:
        if b["level"] == st:
            bp = G.polygon([P(p) for p in b["outline"]]).difference(P_)
            _fill(ax, bp, fc="#efe6d8", ec="black", lw=0.5)
    # terraces (roof of the storey below) at this level
    if i > 0:
        below = ctx.outlines[names[i - 1]]
        ter = below.difference(P_.buffer(0.02, join_style=2))
        for p in G.as_polys(G.inset(ter, ctx.wall_T)):
            if p.area > 1:
                _fill(ax, p, fc="#e6eef2", ec="#333", lw=0.4, hatch="++")

    # fixtures (legacy point list; the units plan draws its own)
    for f in ([] if plan is not None else (sp.get("fixtures") or {}).get("fixtures", {}).get(st, [])):
        x, y = ft(P(f["at"]))
        ax.add_patch(Circle((x, y), 0.9 if f["type"] == "WC" else 0.6, fc="white", ec="#333", lw=0.4))

    # rooms (legacy tags; the units plan labels its own rooms)
    for r in ([] if plan is not None else (sp.get("rooms") or {}).get("rooms", {}).get(st, [])):
        x, y = r["at"]
        ax.text(x, y + 1.4, r["name"], fontsize=5.2, ha="center", va="center")
        ax.text(x, y, r["id"], fontsize=5.2, ha="center", va="center",
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="black", lw=0.4))
        if r.get("area_sf"):
            ax.text(x, y - 1.4, f"{r['area_sf']:,.0f} SF", fontsize=4.6, ha="center", va="center")

    # grids
    gx = {k: sp.grid("x", k) / FT for k in sp["project"]["grids"]["x"]}
    gy = {k: sp.grid("y", k) / FT for k in sp["project"]["grids"]["y"]}
    y_top, y_bot = 16, -62
    for k, x in gx.items():
        ax.plot([x, x], [y_bot + 4, y_top - 4], color="#9a9a9a", lw=0.4, ls=(0, (10, 3, 2, 3)), zorder=0)
        for yy in (y_top, y_bot):
            ax.add_patch(Circle((x, yy), 2.0, fc="white", ec="black", lw=0.5, zorder=5))
            ax.text(x, yy, k, fontsize=6, ha="center", va="center", zorder=6)
    for k, y in gy.items():
        ax.plot([-14, 106], [y, y], color="#9a9a9a", lw=0.4, ls=(0, (10, 3, 2, 3)), zorder=0)
        for xx in (-16, 108):
            ax.add_patch(Circle((xx, y), 2.0, fc="white", ec="black", lw=0.5, zorder=5))
            ax.text(xx, y, k, fontsize=6, ha="center", va="center", zorder=6)
    # dimension string across the top
    xs = sorted(gx.values())
    yd = y_top - 5
    ax.plot([xs[0], xs[-1]], [yd, yd], color="black", lw=0.4)
    for x in xs:
        ax.plot([x, x], [yd - 0.6, yd + 0.6], color="black", lw=0.4)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        ax.text((x0 + x1) / 2, yd + 0.6, fmt_ftin((x1 - x0) * FT).replace(" 0/1", ""), fontsize=4.5, ha="center")

    # concerns
    numbered = []
    for c in concerns:
        if c["storey"] != st:
            continue
        x, y = ft(c["xy"])
        col = SEV[c["severity"]]
        if c["kind"] == "fire_separation" and c["severity"] == "info":
            ax.text(x, y, f"FSD {c['title'].split()[1]}", fontsize=4.2, color=col, ha="center", va="center",
                    rotation=0, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec=col, lw=0.3))
            continue
        ax.plot(x, y, MARK[c["kind"]], ms=5 if c["kind"] in ("corner", "pier") else 7, mfc="none" if
                c["severity"] != "code" else col, mec=col, mew=1.0, zorder=8, alpha=0.9)
        if c["severity"] == "code":
            numbered.append(c)
    # number code items
    for k, c in enumerate(numbered, 1):
        x, y = ft(c["xy"])
        ax.annotate(str(k), (x, y), xytext=(x + 5, y + 5), fontsize=6.5, color="white", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.25", fc=SEV["code"], ec="none"),
                    arrowprops=dict(arrowstyle="-", color=SEV["code"], lw=0.7), zorder=9)
    return numbered


ROOM_FILL = {
    "bedroom": "#dce9f5", "bedroom_primary": "#c9ddf0", "living": "#fbedd2", "dining": "#f8e2b8",
    "living_dining": "#fbedd2", "kitchen": "#f6d9c4", "bath": "#d5eedb", "half_bath": "#d5eedb",
    "laundry": "#d5eedb", "restroom": "#d5eedb", "closet": "#ececec", "coat": "#ececec", "linen": "#ececec",
    "storage": "#ececec", "hall": "#ffffff", "entry": "#f6f6f6", "stair": "#e4dcef", "flex": "#f1ead8",
    "commercial": "#f3dfe9", "trash": "#e4e4e4", "fire_water": "#e4e4e4", "boh": "#ececec",
}
SMALL = {"closet", "coat", "linen", "laundry", "storage", "boh"}


def draw_rooms(ax, plan):
    for r in plan.rooms:
        net = r.net if r.net is not None and not r.net.is_empty else r.poly
        _fill(ax, net, fc=ROOM_FILL.get(r.type, "#fafafa"), ec="none", lw=0, zorder=0.5)


def draw_room_details(ax, ctx, plan):
    from shapely.ops import polylabel
    from . import units_plan as U
    # fixtures / furniture / stair treads
    for kind, poly in plan.fixtures:
        if poly.is_empty:
            continue
        if kind == "tread":
            _fill(ax, poly, fc="#555", ec="none", lw=0)
        else:
            _fill(ax, poly, fc="white" if kind != "counter" else "#f4f4f4", ec="#444", lw=0.35)
    for kind, poly in plan.furniture:
        _fill(ax, poly, fc="none", ec="#9aa7b4", lw=0.35, ls="--")
    # doors: leaf + swing arc into the room that owns the door
    for d in plan.doors:
        c, u, w = np.asarray(d["c"]), np.asarray(d["d"]), d["w"]
        n = np.array([-u[1], u[0]])
        into = d.get("into") or d["r"]
        if not into.poly.contains(Point(*(c + n * 0.25))):
            n = -n
        if d.get("kind") == "bifold":
            for k in (-1, 1):
                a = c + u * k * w / 2
                _line(ax, np.array([a, c + u * k * w / 4 + n * w / 5, c]), color="#333", lw=0.4)
            continue
        if d.get("kind") == "pocket":
            _line(ax, np.array([c - u * w * 1.05, c - u * w * 0.05]), color="#333", lw=0.6)
            continue
        hinge = c - u * w / 2
        th = np.linspace(0, math.pi / 2, 16)
        arc = [hinge + (u * math.cos(t) + n * math.sin(t)) * w for t in th]
        _line(ax, np.array(arc), color="#333", lw=0.35)
        _line(ax, np.array([hinge, hinge + n * w]), color="black", lw=0.7)
    # labels
    for r in plan.rooms:
        if r.type == "stair" and r.spec.get("opening"):
            lab_pt = r.poly.centroid
            x, y = ft((lab_pt.x, lab_pt.y))
            ax.text(x, y, "OPEN TO BELOW", fontsize=3.6, ha="center", va="center", color="#555")
            continue
        net = r.net if r.net is not None and not r.net.is_empty else r.poly
        net = max(G.as_polys(net), key=lambda q: q.area)
        try:
            pt = polylabel(net, tolerance=0.05)
        except Exception:
            pt = net.representative_point()
        x, y = ft((pt.x, pt.y))
        sf = U.room_sf(r)
        name = U.LABEL.get(r.type, r.type.upper())
        if r.type in SMALL or sf < 30:
            ax.text(x, y, f"{name}\n{sf:.0f}", fontsize=3.2, ha="center", va="center", color="#333",
                    linespacing=0.95)
            continue
        W, H = U.max_rect(net)
        dims = f"{U.ftin(min(W, H))} x {U.ftin(max(W, H))}"
        ax.text(x, y + 0.9, f"{r.id}  {name}", fontsize=4.1, ha="center", va="center", weight="bold")
        ax.text(x, y - 0.3, f"{sf:,.0f} SF", fontsize=3.8, ha="center", va="center")
        if r.type not in ("hall", "entry", "stair"):
            ax.text(x, y - 1.3, dims, fontsize=3.3, ha="center", va="center", color="#555")
    # unit tags in each unit's main room
    pri = ["living_dining", "living", "commercial", "dining", "kitchen", "entry", "hall", "bedroom_primary"]
    for uid, u in plan.units.items():
        rs = sorted(u["rooms"], key=lambda r: (pri.index(r.type) if r.type in pri else 99, -r.poly.area))
        if not rs:
            continue
        r = rs[0]
        net = r.net if r.net is not None and not r.net.is_empty else r.poly
        net = max(G.as_polys(net), key=lambda q: q.area)
        b = net.bounds
        x, y = ft(((b[0] + b[2]) / 2, b[3] - L(1.6)))
        area = U.unit_area(plan, uid) / (FT * FT)
        tag = f"{uid}  {u['type']}" + (f"  (duplex {u['duplex']})" if u.get("duplex") else "") + f"  {area:,.0f} SF"
        ax.text(x, y, tag, fontsize=4.6, ha="center", va="center", weight="bold", zorder=7,
                bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="black", lw=0.5))


_MOH = {}


def moh_results(ctx):
    """(plans, rows) for all storeys with a units plan (cached per ctx)."""
    if id(ctx) not in _MOH:
        from .builders.structure import units_plan_cached
        from . import units_plan as U
        plans = {st: units_plan_cached(ctx, st) for st in ctx.outlines}
        plans = {k: v for k, v in plans.items() if v}
        _MOH[id(ctx)] = (plans, U.moh_checks(plans, ctx.spec) if plans else [])
    return _MOH[id(ctx)]


def unit_schedule(ctx):
    """[{unit, type, storeys, sf_by_storey, sf, target, fails}] (duplexes combined)."""
    from . import units_plan as U
    plans, rows = moh_results(ctx)
    units = {}
    for st, plan in plans.items():
        for uid, u in plan.units.items():
            key = u.get("duplex") or uid
            e = units.setdefault(str(key), dict(unit=str(key), ids=[], type=u["type"], bedrooms=0, sf={}))
            e["ids"].append(uid)
            e["bedrooms"] = max(e["bedrooms"], u["bedrooms"])
            e["sf"][st] = U.unit_area(plan, uid) / (FT * FT)
    for e in units.values():
        e["total"] = sum(e["sf"].values())
        e["target"] = U.MOH_TARGET_SF.get(e["bedrooms"])
        e["fails"] = [r for r in rows if str(r["unit"]) == e["unit"] and not r["ok"]]
        e["checks"] = [r for r in rows if str(r["unit"]) == e["unit"]]
    return units


def unit_panel(side, ctx, st, yy):
    import textwrap
    plans, rows = moh_results(ctx)
    if st not in plans:
        return yy
    sched = unit_schedule(ctx)
    here = [e for e in sched.values() if st in e["sf"]]
    yy -= 0.01
    side.text(0, yy, "UNITS ON THIS FLOOR  (Boston MOH Design Standards, Aug 2025)", fontsize=7.5,
              weight="bold", va="top")
    yy -= 0.026
    cols = (0, 0.13, 0.30, 0.47, 0.64, 0.80)
    for c, h in zip(cols, ("Unit", "Type", "This floor", "Unit total", "MOH target", "MOH checks")):
        side.text(c, yy, h, fontsize=5.6, weight="bold", va="top")
    yy -= 0.016
    for e in sorted(here, key=lambda e: e["unit"]):
        n_ok = sum(r["ok"] for r in e["checks"])
        tgt = f"{e['target']:,} +/-100" if e["target"] else "-"
        name = e["unit"] if len(e["ids"]) == 1 else f"{e['unit']} (A+B)"
        vals = (name, e["type"] if e["type"] else "-", f"{e['sf'][st]:,.0f} SF", f"{e['total']:,.0f} SF", tgt,
                f"{n_ok}/{len(e['checks'])} pass" if e["checks"] else "-")
        for c, v in zip(cols, vals):
            side.text(c, yy, v, fontsize=5.6, va="top",
                      color="#b00" if (c == cols[-1] and e["fails"]) else "black")
        yy -= 0.015
    fails = [r for r in rows if not r["ok"] and (r["room"].startswith(st + " ") or
             (r["room"] == "" and any(str(r["unit"]) == e["unit"] for e in here)))]
    if fails:
        yy -= 0.006
        side.text(0, yy, "MOH deviations (red = short of the standard):", fontsize=6, va="top", weight="bold",
                  color="#b00")
        yy -= 0.016
        for r in fails[:12]:
            t = textwrap.fill(f"{r['unit']} {r['room'].replace(st + ' ', '')}: {r['item']} - has {r['detail']}",
                              80)
            side.text(0.02, yy, t, fontsize=5.1, va="top", color="#600")
            yy -= 0.0105 * (t.count("\n") + 1) + 0.003
    rmk = (ctx.spec.get("units") or {}).get(st, {}).get("remarks")
    return yy


def stacking_sheet(model, ctx):
    """Overlay of all floors: wet rooms per storey + posts + bearing lines."""
    from .builders.structure import units_plan_cached
    from .units_plan import WET_TYPES
    fig = plt.figure(figsize=SHEET)
    plan_w_in, plan_h_in = 12.0, 8.9
    ax = fig.add_axes([0.3 / SHEET[0], 1.5 / SHEET[1], plan_w_in / SHEET[0], plan_h_in / SHEET[1]])
    span_x, span_y = plan_w_in / SCALE / 12, plan_h_in / SCALE / 12
    cx, cy = 46, -22
    ax.set_xlim(cx - span_x / 2, cx + span_x / 2)
    ax.set_ylim(cy - span_y / 2, cy + span_y / 2)
    ax.set_aspect("equal")
    ax.axis("off")
    names = list(ctx.outlines)
    cols = dict(zip(names, ("#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e")))
    hatch = dict(zip(names, ("////", "\\\\", "....", "xx", "--")))
    for st in names:
        for p in G.as_polys(ctx.outlines[st]):
            _line(ax, np.asarray(p.exterior.coords), color=cols[st], lw=0.6, ls="--" if st != "L1" else "-")
    for st in names:
        plan = units_plan_cached(ctx, st)
        if plan is None:
            continue
        for r in plan.rooms:
            if r.type in WET_TYPES | {"restroom"}:
                _fill(ax, r.poly, fc=cols[st], alpha=0.16, ec=cols[st], lw=0.6, hatch=hatch[st])
                c = r.poly.centroid
                x, y = ft((c.x, c.y))
                off = {"L1": (-1.1, 1.0), "L2": (1.1, 1.0), "L3": (-1.1, -1.0), "L4": (1.1, -1.0)}.get(st, (0, 0))
                ax.text(x + off[0] * 1.6, y + off[1] * 1.0, f"{st[-1]}{'K' if r.type == 'kitchen' else 'B' if 'bath' in r.type or r.type == 'restroom' else 'W'}",
                        fontsize=3.6, color=cols[st], ha="center", va="center", weight="bold")
            if r.type == "stair" and r.spec.get("up"):
                _fill(ax, r.poly, fc="none", ec="#555", lw=0.5, ls=":")
    seen = set()
    for e in model.elements:
        if e.layer == "posts":
            b = e.mesh.bounds
            key = (round(b[0][0], 2), round(b[0][1], 2))
            ok = e.props.get("in_wall")
            q = [[b[0][0], b[0][1]], [b[1][0], b[0][1]], [b[1][0], b[1][1]], [b[0][0], b[1][1]]]
            ax.add_patch(MPoly(ft(q), closed=True, fc="#7a4f2a" if ok else "none",
                               ec="#7a4f2a" if ok else "#d62728", lw=0.8, zorder=6))
            if not ok and (key, e.level) not in seen:
                c = ft(((b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2))
                ax.text(c[0] + 1.2, c[1] + 1.2 + 1.1 * names.index(e.level), e.level, fontsize=3.6, color="#d62728")
                seen.add((key, e.level))
        if e.layer == "beams":
            b = e.mesh.bounds
            if b[1][0] - b[0][0] > b[1][1] - b[0][1]:
                yy = (b[0][1] + b[1][1]) / 2
                _line(ax, np.array([[b[0][0], yy], [b[1][0], yy]]), color="#7a4f2a", lw=0.5, ls=(0, (6, 3)))
            else:
                xx = (b[0][0] + b[1][0]) / 2
                _line(ax, np.array([[xx, b[0][1]], [xx, b[1][1]]]), color="#7a4f2a", lw=0.5, ls=(0, (6, 3)))
    sp = ctx.spec
    gx = {k: sp.grid("x", k) / FT for k in sp["project"]["grids"]["x"]}
    gy = {k: sp.grid("y", k) / FT for k in sp["project"]["grids"]["y"]}
    for k, x in gx.items():
        ax.plot([x, x], [-58, 12], color="#9a9a9a", lw=0.4, ls=(0, (10, 3, 2, 3)), zorder=0)
        ax.add_patch(Circle((x, 14), 2.0, fc="white", ec="black", lw=0.5, zorder=5))
        ax.text(x, 14, k, fontsize=6, ha="center", va="center", zorder=6)
    for k, y in gy.items():
        ax.plot([-14, 106], [y, y], color="#9a9a9a", lw=0.4, ls=(0, (10, 3, 2, 3)), zorder=0)
        ax.add_patch(Circle((-16, y), 2.0, fc="white", ec="black", lw=0.5, zorder=5))
        ax.text(-16, y, k, fontsize=6, ha="center", va="center", zorder=6)
    side = fig.add_axes([12.6 / SHEET[0], 0.35 / SHEET[1], 4.1 / SHEET[0], 10.3 / SHEET[1]])
    side.axis("off")
    side.set_xlim(0, 1)
    side.set_ylim(0, 1)
    import textwrap
    yy = 0.98
    side.text(0, yy, "STACKING: PLUMBING + STRUCTURE", fontsize=9, weight="bold", va="top")
    yy -= 0.04
    for st in names:
        side.add_patch(MPoly([[0, yy - 0.012], [0.05, yy - 0.012], [0.05, yy], [0, yy]], closed=True,
                             fc=cols[st], alpha=0.3, ec=cols[st], hatch=hatch[st], lw=0.5))
        side.text(0.07, yy - 0.006, f"{st} wet rooms (B bath, K kitchen, W laundry)", fontsize=6, va="center")
        yy -= 0.022
    side.add_patch(MPoly([[0.015, yy - 0.012], [0.035, yy - 0.012], [0.035, yy], [0.015, yy]], closed=True,
                         fc="#7a4f2a"))
    side.text(0.07, yy - 0.006, "Glulam post hidden in a stacked wall", fontsize=6, va="center")
    yy -= 0.022
    side.add_patch(MPoly([[0.015, yy - 0.012], [0.035, yy - 0.012], [0.035, yy], [0.015, yy]], closed=True,
                         fc="none", ec="#d62728", lw=0.8))
    side.text(0.07, yy - 0.006, "Post exposed in a room (storey noted)", fontsize=6, va="center")
    yy -= 0.022
    side.plot([0, 0.05], [yy - 0.006] * 2, color="#7a4f2a", lw=0.8, ls=(0, (6, 3)))
    side.text(0.07, yy - 0.006, "Glulam bearing line (beam)", fontsize=6, va="center")
    yy -= 0.035
    notes = [
        "Wet rooms sit in the band between grid B and the porch wall (C) and repeat in the same bays on every "
        "floor: NW bath stack bay 1-2, center bath/kitchen stack bays 4-6, SE bath stack bay 7, SE kitchen "
        "stack bay 8-9. Duplex baths on L4 sit over L3 baths, laundries or kitchens.",
        "Walls perpendicular to the facade sit on grid lines 2, 3, 4, 6, 7 and 8 (and 45'-0\" near grid 5), so "
        "the posts on bearing line B are inside walls that repeat floor to floor.",
        "Remaining exposed posts are listed on the build report; they stand in open living/kitchen space "
        "(acceptable as expressed timber columns) or in the L1 commercial space.",
    ]
    wet = A.wet_stacking(ctx)
    if wet:
        notes.append("Fixtures not over a wet room below: " + "; ".join(f"{c['storey']} {c['title']}" for c in wet))
    else:
        notes.append("Every WC and tub on L2-L4 is over a wet room on the floor below (within 4').")
    for n_ in notes:
        t = textwrap.fill(n_, 78)
        side.text(0, yy, t, fontsize=5.8, va="top")
        yy -= 0.0115 * (t.count("\n") + 1) + 0.012
    tb = fig.add_axes([0.3 / SHEET[0], 0.3 / SHEET[1], 12.0 / SHEET[0], 1.0 / SHEET[1]])
    tb.axis("off")
    tb.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="square,pad=0", fc="none", ec="black", lw=0.8,
                                transform=tb.transAxes))
    p = ctx.spec["project"]["project"]
    tb.text(0.015, 0.68, f"{p['name'].upper()}  |  {p['address']}", fontsize=9, weight="bold", va="center")
    tb.text(0.015, 0.3, "STACKING DIAGRAM - all floors overlaid   |   generated from spec/ by northstar.drawings"
                        " - REVIEW SET, NOT FOR CONSTRUCTION", fontsize=6.5, va="center")
    tb.text(0.985, 0.5, f"P-{len(names) + 1:02d}", fontsize=18, weight="bold", ha="right", va="center")
    tb.text(0.86, 0.5, 'SCALE 3/32" = 1\'-0"\n(at 11x17)', fontsize=6.5, ha="center", va="center")
    return fig


def north_arrow(ax, ctx, x, y, size=5):
    th = math.radians(ctx.spec["project"]["site"]["plan_rotation_deg"])
    n = np.array([math.sin(-th) * -1, math.cos(th)])  # true north in drawing frame
    n = np.array([-math.sin(th), math.cos(th)])
    n = n / np.linalg.norm(n)
    tip = np.array([x, y]) + n * size
    ax.annotate("", xy=tip, xytext=(x, y), arrowprops=dict(arrowstyle="-|>", color="black", lw=1))
    ax.text(*(tip + n * 1.8), "N", ha="center", va="center", fontsize=7, weight="bold")


def sheet(model, ctx, openings, concerns, st, loss):
    fig = plt.figure(figsize=SHEET)
    # plan axes sized for exact scale
    plan_w_in, plan_h_in = 12.0, 8.9
    ax = fig.add_axes([0.3 / SHEET[0], 1.5 / SHEET[1], plan_w_in / SHEET[0], plan_h_in / SHEET[1]])
    span_x = plan_w_in / SCALE / 12
    span_y = plan_h_in / SCALE / 12
    cx, cy = 46, -22
    ax.set_xlim(cx - span_x / 2, cx + span_x / 2)
    ax.set_ylim(cy - span_y / 2, cy + span_y / 2)
    ax.set_aspect("equal")
    ax.axis("off")
    numbered = draw_plan(ax, model, ctx, openings, concerns, st)
    north_arrow(ax, ctx, cx + span_x / 2 - 8, cy + span_y / 2 - 12)

    # side panel
    side = fig.add_axes([12.6 / SHEET[0], 0.35 / SHEET[1], 4.1 / SHEET[0], 10.3 / SHEET[1]])
    side.axis("off")
    side.set_xlim(0, 1)
    side.set_ylim(0, 1)
    yy = 0.98
    side.text(0, yy, "AREAS OF POTENTIAL CONCERN", fontsize=9, weight="bold", va="top")
    yy -= 0.035
    for k, c in enumerate(numbered, 1):
        side.text(0, yy, str(k), fontsize=6.5, color="white", va="top", ha="center",
                  bbox=dict(boxstyle="circle,pad=0.2", fc=SEV["code"], ec="none"))
        import textwrap
        body = textwrap.fill(f"{c['title']}. {c['text']}", 70)
        side.text(0.06, yy, body, fontsize=5.6, va="top")
        yy -= 0.012 * (body.count("\n") + 1) + 0.014
    yy = unit_panel(side, ctx, st, yy)
    yy -= 0.01
    side.text(0, yy, "Located markers (this floor)", fontsize=7.5, weight="bold", va="top")
    yy -= 0.03
    from collections import Counter
    cnt = Counter((c["kind"], c["severity"]) for c in concerns if c["storey"] == st)
    for (kind, sev), n in sorted(cnt.items(), key=lambda kv: ["code", "coord", "info"].index(kv[0][1])):
        side.plot(0.02, yy - 0.006, MARK[kind], ms=6, mfc=SEV[sev] if sev == "code" else "none", mec=SEV[sev],
                  mew=1)
        lab = KIND_LABEL[kind] + (" - labels on walls" if kind == "fire_separation" and sev == "info" else "")
        side.text(0.06, yy, f"{lab}  ({n})", fontsize=6, va="top")
        yy -= 0.024
    # one-line explanations of coordination kinds
    expl = {
        "post": "Glulam bearing line at grid B/C needs a post where no partition stacks above/below.",
        "wet_stack": "WC/tub with no wet fixture within 4' on the floor below: horizontal drain in the CLT floor zone.",
        "corner": "Angled corners need a custom straw-panel corner detail (New Frameworks to confirm).",
        "pier": "Opening closer to a corner than one min. panel + wall depth: site-built infill.",
    }
    for kind, txt in expl.items():
        if any(c["kind"] == kind and c["storey"] == st for c in concerns):
            import textwrap
            t = textwrap.fill(f"{KIND_LABEL[kind]}: {txt}", 75)
            side.text(0, yy, t, fontsize=5.3, va="top", color="#444")
            yy -= 0.011 * (t.count("\n") + 1) + 0.008
    yy -= 0.01
    side.text(0, yy, "Envelope", fontsize=7.5, weight="bold", va="top")
    yy -= 0.025
    lay = ", ".join(f"{n} {fmt_ftin(d1 - d0)}" for n, d0, d1, m, s in ctx.layers)
    import textwrap
    t = textwrap.fill(f"Wall {fmt_ftin(ctx.wall_T)} ({lay}). Interior area lost vs the drawn 16\" wall on "
                      f"this floor: ~{dict(loss)[st]:,.0f} SF.", 75)
    side.text(0, yy, t, fontsize=5.6, va="top")
    yy -= 0.011 * (t.count("\n") + 1) + 0.02
    # legend swatches
    for lab, col, hatch in (("Cladding", "#4a5560", None), ("Straw panel 400 mm", "#e8d28a", "...."),
                            ("Clay plaster", "#d9d2c5", None), ("Partition", "#bdbdbd", None),
                            ("Gallery / balcony deck", "#efe6d8", None), ("Terrace", "#e6eef2", "++")):
        side.add_patch(MPoly([[0, yy - 0.012], [0.05, yy - 0.012], [0.05, yy], [0, yy]], closed=True, fc=col,
                             ec="black", lw=0.3, hatch=hatch))
        side.text(0.07, yy - 0.006, lab, fontsize=5.6, va="center")
        yy -= 0.02
    side.plot([0, 0.05], [yy - 0.006] * 2, color="#555", lw=0.8, ls=(0, (8, 3, 2, 3)))
    side.text(0.07, yy - 0.006, "Property line (A1.00)", fontsize=5.6, va="center")
    yy -= 0.02
    side.plot([0, 0.05], [yy - 0.006] * 2, color="#7a4f2a", lw=0.8, ls=(0, (6, 3)))
    side.text(0.07, yy - 0.006, "Glulam beam above / post", fontsize=5.6, va="center")

    # title block
    tb = fig.add_axes([0.3 / SHEET[0], 0.3 / SHEET[1], 12.0 / SHEET[0], 1.0 / SHEET[1]])
    tb.axis("off")
    tb.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="square,pad=0", fc="none", ec="black", lw=0.8,
                                transform=tb.transAxes))
    p = ctx.spec["project"]["project"]
    lv = ctx.spec.level_z(st) / FT + ctx.spec["project"].get("drawing_label_offset_ft", 0)
    tb.text(0.015, 0.68, f"{p['name'].upper()}  |  {p['address']}", fontsize=9, weight="bold", va="center")
    tb.text(0.015, 0.3, f"ANNOTATED FLOOR PLAN - {st} (EL. {lv:.0f}'-0\")   |   cut at 4'-0\"   |   "
                        f"generated from spec/ by northstar.drawings - REVIEW SET, NOT FOR CONSTRUCTION",
            fontsize=6.5, va="center")
    tb.text(0.985, 0.5, f"P-{list(ctx.outlines).index(st) + 1:02d}", fontsize=18, weight="bold", ha="right",
            va="center")
    tb.text(0.86, 0.5, 'SCALE 3/32" = 1\'-0"\n(at 11x17)', fontsize=6.5, ha="center", va="center")
    return fig


def main():
    from .build import build
    from .builders.envelope import opening_list
    import sys
    model, ctx = build()
    openings = opening_list(ctx)
    concerns = A.all_concerns(model, ctx, openings)
    if "--fsd" not in sys.argv:          # fire separation shown only on request
        concerns = [c for c in concerns if c["kind"] != "fire_separation"]
    loss = A.area_loss(ctx)
    OUT.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT / "plans.pdf") as pdf:
        for st in ctx.outlines:
            fig = sheet(model, ctx, openings, concerns, st, loss)
            pdf.savefig(fig)
            fig.savefig(OUT / f"plan_{st}.png", dpi=170)
            plt.close(fig)
        fig = stacking_sheet(model, ctx)
        pdf.savefig(fig)
        fig.savefig(OUT / "plan_stacking.png", dpi=170)
        plt.close(fig)
    _write_schedule(ctx)
    # summary for the report
    import json
    with open(OUT / "concerns.json", "w") as f:
        json.dump([{k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()} for c in concerns], f,
                  indent=1, default=float)
    print(f"{len(concerns)} concerns -> {OUT}")


def _write_schedule(ctx):
    """out/drawings/unit_schedule.md: every unit and room with type, SF, clear size, MOH result."""
    from . import units_plan as U
    plans, rows = moh_results(ctx)
    if not plans:
        return
    sched = unit_schedule(ctx)
    L_ = ["# Unit & room schedule", "",
          "Generated from spec/units/*.yaml by `python -m northstar.drawings`. Unit SF is measured to the inside "
          "face of the unit's exterior/demising walls including interior walls, closets and stairs (MOH method). "
          "Room SF is clear floor area inside the partitions; clear size is the largest clear rectangle.", "",
          "| Unit | Type | Floors | SF | MOH target | MOH checks |", "|---|---|---|---|---|---|"]
    for e in sorted(sched.values(), key=lambda e: e["unit"]):
        fl = " + ".join(f"{st} {v:,.0f}" for st, v in e["sf"].items())
        n_ok = sum(r["ok"] for r in e["checks"])
        L_.append(f"| {e['unit']} | {e['type'] or '-'} | {fl} | **{e['total']:,.0f}** | "
                  f"{(str(e['target']) + ' +/-100') if e['target'] else '-'} | "
                  f"{n_ok}/{len(e['checks'])} |" if e["checks"] else
                  f"| {e['unit']} | {e['type'] or '-'} | {fl} | **{e['total']:,.0f}** | - | - |")
    for st, plan in plans.items():
        L_ += ["", f"## {st}", "", "| Unit | Room | Type | SF | Clear size |", "|---|---|---|---|---|"]
        for r in sorted(plan.rooms, key=lambda r: (str(r.unit), r.id)):
            net = r.net if r.net is not None and not r.net.is_empty else r.poly
            W, H = U.max_rect(net)
            L_.append(f"| {r.unit or 'common'} | {r.id} | {U.LABEL.get(r.type, r.type)} | {U.room_sf(r):,.0f} | "
                      f"{U.ftin(min(W, H))} x {U.ftin(max(W, H))} |")
    L_ += ["", "## MOH deviations", "", "| Unit | Room | Standard | Provided |", "|---|---|---|---|"]
    for r in rows:
        if not r["ok"]:
            L_.append(f"| {r['unit']} | {r['room']} | {r['item']} | {r['detail']} |")
    (OUT / "unit_schedule.md").write_text("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
