"""Fast, simplified plan drawing for the option study: solid black walls,
window lines, door leaves + swings, fixtures, furniture, room labels.
Anything that fails a fit check is drawn in the accent colour."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polylabel, unary_union

from .. import furniture as F
from .. import geom as G
from .. import units_plan as U
from ..units import FT, P

ACC = "#c4512f"
TINT = {"bedroom": "#e9eef5", "bedroom_primary": "#e9eef5", "living": "#f6efe1", "dining": "#f6efe1",
        "living_dining": "#f6efe1", "kitchen": "#f6efe1", "flex": "#f6efe1", "bath": "#e6f0e8",
        "half_bath": "#e6f0e8", "laundry": "#e6f0e8", "hall": "#f2f2f2", "entry": "#f2f2f2", "stair": "#f2f2f2",
        "closet": "#ececec", "coat": "#ececec", "linen": "#ececec", "storage": "#ececec", "commercial": "#f3ebf2",
        "restroom": "#e6f0e8", "boh": "#ececec", "trash": "#ececec", "fire_water": "#ececec"}
SHORT = {"bedroom_primary": "BR", "bedroom": "BR", "living": "LIV", "dining": "DIN", "living_dining": "LIV/DIN",
         "kitchen": "KIT", "bath": "BA", "half_bath": "½BA", "laundry": "", "hall": "", "entry": "", "flex": "FLEX",
         "stair": "", "commercial": "COMMERCIAL", "closet": "", "coat": "", "linen": "", "storage": ""}
UNIT_COL = ["#6c8ebf", "#b5835a", "#7fa37f", "#a3779d", "#c2a14d", "#5f9ea0"]

EXTENT = (-8.0, 102.0, -50.0, 5.0)    # ft


def _ft(g):
    return affinity.scale(g, 1 / FT, 1 / FT, origin=(0, 0))


def _path(g):
    verts, codes = [], []
    for p in G.as_polys(g):
        for ring in [p.exterior, *p.interiors]:
            c = np.asarray(ring.coords)
            if len(c) < 3:
                continue
            verts += c.tolist()
            codes += [Path.MOVETO] + [Path.LINETO] * (len(c) - 2) + [Path.CLOSEPOLY]
    return Path(verts, codes) if verts else None


def fill(ax, g, fc, ec="none", lw=0.0, z=1.0, alpha=1.0):
    if g is None or g.is_empty:
        return
    pth = _path(g)
    if pth is not None:
        ax.add_patch(PathPatch(pth, fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha, joinstyle="miter"))


def segs_of(g):
    out = []
    for x in getattr(g, "geoms", [g]):
        if x.geom_type == "LineString":
            out.append(np.asarray(x.coords))
        elif x.geom_type in ("Polygon", "MultiPolygon"):
            for p in G.as_polys(x):
                out.append(np.asarray(p.exterior.coords))
                out += [np.asarray(i.coords) for i in p.interiors]
        elif hasattr(x, "geoms"):
            out += segs_of(x)
    return out


def draw(ctx, st, plan, out_png, deck=None, stairs=None, title=None, dpi=110, width_in=13.0,
         fails=None, show_furniture=True, unit_tags=None):
    from ..builders.envelope import opening_list
    from ..drawings import opening_rects
    x0, x1, y0, y1 = EXTENT
    h_in = width_in * (y1 - y0) / (x1 - x0)
    fig = plt.figure(figsize=(width_in, h_in), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    P_ = ctx.outlines[st]
    interior = ctx.interior(st)
    # gallery deck + stairs (context, light)
    for g in (deck or []):
        fill(ax, _ft(g.difference(P_)), "#fbfbfb", ec="#b8b8b8", lw=0.5, z=0.2)
    for g in (stairs or []):
        fill(ax, _ft(g), "#f4f4f4", ec="#b8b8b8", lw=0.5, z=0.2)
    fill(ax, _ft(P_), "white", z=0.3)
    # rooms
    if plan is not None:
        for r in plan.rooms:
            net = r.net if r.net is not None and not r.net.is_empty else r.poly
            fill(ax, _ft(net), TINT.get(r.type, "#f7f7f7"), z=0.5)
    # exterior walls with openings
    rects = opening_rects(ctx, opening_list(ctx), st, 1.2)
    holes = unary_union([r[1] for r in rects]) if rects else Polygon()
    ext = P_.difference(interior)
    fill(ax, _ft(ext.difference(holes)), "#111", z=3)
    glass = []
    for o, poly, a, d, n, u0, u1 in rects:
        kind = o["ty"].get("kind", "window")
        dep = ctx.depth_at(st, a + d * o["u"])
        pa, pb = a + d * u0, a + d * u1
        fill(ax, _ft(poly), "white", ec="#111", lw=0.35, z=3.1)
        mid = dep * 0.35
        glass.append(np.array([pa - n * mid, pb - n * mid]) / FT)
        if kind == "slider":
            glass.append(np.array([pa - n * (mid + 0.06), pb - n * (mid + 0.06)]) / FT)
        if kind == "door":
            hinge = pa - n * dep
            r = o["w"]
            th = np.linspace(0, math.pi / 2, 14)
            arc = np.array([hinge + (d * math.cos(t) - n * math.sin(t)) * r for t in th]) / FT
            glass.append(arc)
    ax.add_collection(LineCollection(glass, lw=0.6, colors="#333", zorder=3.2))
    if plan is None:
        fig.savefig(out_png, dpi=dpi, facecolor="white")
        plt.close(fig)
        return
    # interior walls
    walls = unary_union([w[1] for w in plan.walls]).intersection(interior) if plan.walls else Polygon()
    fill(ax, _ft(walls), "#111", z=3)
    # fixtures + furniture
    keep = {}
    for d in plan.doors:
        disc = Point(*d["c"]).buffer(d["w"] * 1.05)
        for r in (d["r"], d["o"]):
            if r is not None:
                keep[id(r)] = disc if id(r) not in keep else keep[id(r)].union(disc)
    nbr = {uid: u.get("bedrooms", 2) for uid, u in plan.units.items()}
    items = F.layout(plan, interior, keep, nbr) if show_furniture else F.fixture_symbols(plan)
    bad_rooms = set()
    rep = getattr(plan, "report", {}) or {}
    for (uid, rid), v in (rep.get("kitchens") or {}).items():
        if not v["ok"]:
            bad_rooms.add((uid, rid))
    for (uid, rid), v in (rep.get("baths") or {}).items():
        if not v["ok"]:
            bad_rooms.add((uid, rid))
    owner = {}
    for r in plan.rooms:
        if (r.unit, r.id) in bad_rooms:
            owner[id(r)] = r
    badg = unary_union([r.poly for r in plan.rooms if (r.unit, r.id) in bad_rooms]) if bad_rooms else None
    lines_fix, lines_fine, lines_bad = [], [], []
    for g, s in items:
        gf = _ft(g)
        bad = badg is not None and s in ("fix", "fine") and g.representative_point().within(badg)
        tgt = lines_bad if bad else (lines_fix if s in ("fix", "furn") else lines_fine)
        if gf.geom_type in ("Polygon", "MultiPolygon"):
            fill(ax, gf, "white", z=2.0)
        tgt += segs_of(gf if gf.geom_type not in ("Polygon", "MultiPolygon") else gf.boundary)
    ax.add_collection(LineCollection(lines_fine, lw=0.3, colors="#777", zorder=2.2))
    ax.add_collection(LineCollection(lines_fix, lw=0.45, colors="#444", zorder=2.3))
    ax.add_collection(LineCollection(lines_bad, lw=0.6, colors=ACC, zorder=2.4))
    for kind, p in plan.fixtures:
        if kind == "tread" and not p.is_empty:
            ax.add_collection(LineCollection(segs_of(_ft(p).boundary), lw=0.3, colors="#777", zorder=2.2))
    # doors
    ok_l, bad_l = [], []
    for d in plan.doors:
        c, u, w = np.asarray(d["c"]), np.asarray(d["d"]), d["w"]
        n = np.array([-u[1], u[0]])
        into = d.get("into") or d["r"]
        if into is not None and not into.poly.contains(Point(*(c + n * 0.25))):
            n = -n
        tgt = ok_l if d.get("ok", True) else bad_l
        if d.get("entry"):
            # in the thick exterior wall: hinge at the inside face
            pass
        if d.get("entry"):
            q = [c - u * w / 2, c + u * w / 2, c + u * w / 2 - n * 0.6, c - u * w / 2 - n * 0.6]
            fill(ax, _ft(Polygon(q).intersection(P_)), "white", z=3.05)
        else:
            fill(ax, _ft(Polygon(U._door_rect(d)).intersection(P_)), "white", z=3.05)
        if d.get("kind") == "bifold":
            for k in (-1, 1):
                a = c + u * k * w / 2
                tgt.append(np.array([a, c + u * k * w / 4 + n * w / 5, c]) / FT)
            continue
        if d.get("kind") == "pocket":
            tgt.append(np.array([c - u * w * 1.05, c - u * w * 0.05]) / FT)
            continue
        hinge = c - u * w / 2
        th = np.linspace(0, math.pi / 2, 14)
        tgt.append(np.array([hinge + (u * math.cos(t) + n * math.sin(t)) * w for t in th]) / FT)
        tgt.append(np.array([hinge, hinge + n * w]) / FT)
    ax.add_collection(LineCollection(ok_l, lw=0.4, colors="#222", zorder=3.3))
    ax.add_collection(LineCollection(bad_l, lw=0.9, colors=ACC, zorder=3.4))
    # labels
    for r in plan.rooms:
        lab = SHORT.get(r.type, "")
        if not lab or r.net is None or r.net.is_empty:
            continue
        net = max(G.as_polys(r.net), key=lambda g: g.area)
        pt = polylabel(_ft(net), 0.2)
        sf = U.room_sf(r)
        ax.text(pt.x, pt.y, f"{lab}\n{sf:.0f}", ha="center", va="center", fontsize=4.2, color="#555",
                zorder=4, linespacing=1.0)
    for uid, (xy, txt, col) in (unit_tags or {}).items():
        ax.text(xy[0], xy[1], txt, ha="center", va="center", fontsize=6.2, color=col, zorder=5,
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    if title:
        ax.text(x0 + 1, y1 - 1.5, title, fontsize=8, color="#222", va="top", zorder=5)
    fig.savefig(out_png, dpi=dpi, facecolor="white")
    plt.close(fig)


L_ENTRY = 1.625 * FT
