"""Presentation floor plans: clean, monochrome, lineweight hierarchy.

    python -m northstar.presentation            -> all storeys in spec/presentation.yaml
    python -m northstar.presentation L2         -> one storey
Outputs out/drawings/presentation/plan_<st>.pdf + .png.

Graphic style (weights, greys, stipple, trees, grid) lives in
spec/presentation.yaml. Geometry comes from the same sources as the model:
massing + envelope layers, openings, units plans, structure, gallery,
balconies and the site layers. The annotated review set is northstar.drawings.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PathCollection  # noqa: E402
from matplotlib.patches import Circle, PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from . import furniture as F  # noqa: E402
from . import geom as G  # noqa: E402
from .units import FT, L, P  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out" / "drawings" / "presentation"
CUT = L("4'-0\"")

Z = dict(ground=0, site=1, site_edge=1.5, trees=2, floor=3, below=3.5, overlay=3.7, grid=4, rug=4.5, furn=5,
         wall_in=7, wall_ext=8, straw=8.5, cutline=9, opening=9.5, post=10, title=20)


# ------------------------------------------------------------------ helpers
def _ft(g):
    return affinity.scale(g, 1 / FT, 1 / FT, origin=(0, 0))


def _path(geom):
    verts, codes = [], []
    for p in G.as_polys(geom):
        for ring in [p.exterior, *p.interiors]:
            c = np.asarray(ring.coords)
            if len(c) < 3:
                continue
            verts += c.tolist()
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(c) - 2) + [MPath.CLOSEPOLY]
    return MPath(verts, codes) if verts else None


def fill(ax, geom_ft, z, fc="white", ec="none", lw=0.0, **kw):
    if geom_ft is None or geom_ft.is_empty:
        return
    pth = _path(geom_ft)
    if pth is not None:
        ax.add_patch(PathPatch(pth, fc=fc, ec=ec, lw=lw, zorder=z, joinstyle="miter", **kw))


def _segs(g):
    if g is None or g.is_empty:
        return []
    t = g.geom_type
    if t in ("LineString", "LinearRing"):
        return [np.asarray(g.coords)]
    if t == "Polygon":
        return [np.asarray(r.coords) for r in [g.exterior, *g.interiors]]
    if hasattr(g, "geoms"):
        return [s for q in g.geoms for s in _segs(q)]
    return []


def lines(ax, g_ft, z, lw, color, ls="solid", cap="projecting", alpha=1.0):
    s = _segs(g_ft)
    if s:
        ax.add_collection(LineCollection(s, lw=lw, colors=color, linestyles=ls, zorder=z, capstyle=cap,
                                         joinstyle="miter", alpha=alpha))


def stipple(ax, geom_ft, density, size, color, z, seed=0):
    if geom_ft is None or geom_ft.is_empty or density <= 0:
        return
    import shapely
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = geom_ft.bounds
    n = int((x1 - x0) * (y1 - y0) * density)
    if n <= 0:
        return
    pts = np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)])
    m = shapely.contains_xy(geom_ft, pts[:, 0], pts[:, 1])
    pts = pts[m]
    ax.scatter(pts[:, 0], pts[:, 1], s=size, c=color, marker=".", lw=0, zorder=z)


def parallel_lines(poly_ft, spacing, angle_deg, offset=0.0):
    """Hatch lines across poly at angle, clipped."""
    if poly_ft.is_empty:
        return None
    c = poly_ft.centroid
    R = math.hypot(*(np.array(poly_ft.bounds[2:]) - poly_ft.bounds[:2])) / 2 + spacing
    ls = []
    for k in np.arange(-R + offset, R, spacing):
        ls.append([(-R, k), (R, k)])
    g = MultiLineString(ls)
    g = affinity.rotate(g, angle_deg, origin=(0, 0))
    g = affinity.translate(g, c.x, c.y)
    return g.intersection(poly_ft)


def long_axis_deg(poly_ft):
    r = poly_ft.minimum_rotated_rectangle
    c = np.asarray(r.exterior.coords)
    e = [(c[i + 1] - c[i]) for i in range(2)]
    v = max(e, key=lambda q: np.hypot(*q))
    return math.degrees(math.atan2(v[1], v[0]))


# ------------------------------------------------------------------ data
def load_posts(ctx):
    from .builders.structure import build_bearing_lines
    from .model import Model
    m = Model("posts")
    build_bearing_lines(ctx, m)
    out = {}
    for e in m.elements:
        if e.layer == "posts":
            b = e.mesh.bounds
            out.setdefault(e.level, []).append(box(b[0][0], b[0][1], b[1][0], b[1][1]))
    return out


def load_site(ctx):
    import json
    from .site.plan_layers import site_layers
    layers = site_layers(ctx)
    sc = Path(__file__).resolve().parents[1] / "out" / "site_scatter.json"
    scatter = json.loads(sc.read_text()) if sc.exists() else {}
    return layers, scatter


# ------------------------------------------------------------------ layers
class Sheet:
    def __init__(self, ctx, st, style, centre=None):
        self.ctx, self.st, self.S = ctx, st, style
        self.W, self.C = style["weights"], style["colours"]
        sh = style["sheet"]
        self.size = sh["size"]
        span_x = self.size[0] * sh["scale"] / 12
        span_y = self.size[1] * sh["scale"] / 12
        cx, cy = centre or sh["centre"]
        self.view = box(cx - span_x / 2, cy - span_y / 2, cx + span_x / 2, cy + span_y / 2)
        self.fig = plt.figure(figsize=self.size)
        ax = self.fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(cx - span_x / 2, cx + span_x / 2)
        ax.set_ylim(cy - span_y / 2, cy + span_y / 2)
        ax.set_aspect("equal")
        ax.axis("off")
        self.ax = ax

    # ---- site ------------------------------------------------------------
    def site(self, layers, scatter):
        ax, W, C, S = self.ax, self.W, self.C, self.S
        clip = self.view.buffer(4)

        def g(k):
            v = layers.get(k)
            return _ft(v).intersection(clip) if v is not None else None
        paved, road, side = g("paved"), g("road"), g("sidewalk")
        strip, beds, lawn, plaza = g("planting_strip"), g("planting_beds"), g("lawn"), g("paving")
        bldg, lot = g("buildings"), layers.get("lot")
        fill(ax, paved, Z["site"], fc=C["paving"])
        fill(ax, road, Z["site"], fc=C["road"])
        lines(ax, road, Z["site_edge"], W["site_edge"], C["site_edge"])
        fill(ax, side, Z["site"], fc=C["paving"])
        lines(ax, side, Z["site_edge"], W["site_edge"], C["site_edge"])
        # sidewalk score joints every 5 ft, across the walk
        for p in G.as_polys(side):
            if p.area > 50:
                lines(ax, parallel_lines(p, 5.0, long_axis_deg(p) + 90), Z["site_edge"], W["hairline"],
                      C["hairline"], cap="butt")
        for geom_, key in ((strip, "planting"), (beds, "planting"), (lawn, "lawn")):
            if geom_ is None:
                continue
            fill(ax, geom_, Z["site"], fc="white")
            st = S["stipple"][key]
            stipple(ax, geom_, st["density"], st["size"], C["ground_stipple"], Z["site"] + 0.1, seed=len(key))
            lines(ax, geom_, Z["site_edge"], W["hairline"], C["hairline"])
        if plaza is not None and not plaza.is_empty:
            fill(ax, plaza, Z["site"], fc=C["paving"])
            pv = L(S["decks"]["paver"]) / FT
            lines(ax, parallel_lines(plaza, pv, 0), Z["site_edge"], W["hairline"], C["hairline"], cap="butt")
            lines(ax, parallel_lines(plaza, pv * 2, 90), Z["site_edge"], W["hairline"], C["hairline"], cap="butt")
            lines(ax, plaza, Z["site_edge"], W["site_edge"], C["site_edge"])
        fill(ax, bldg, Z["site"] + 0.2, fc=C["neighbours"], ec=C["site_edge"], lw=W["site_edge"])
        if lot is not None:
            lines(ax, _ft(lot.exterior), Z["site_edge"], W["hairline"] * 1.5, "#777777",
                  ls=(0, (12, 3, 2, 3)), cap="butt")
        self.trees(scatter)

    def trees(self, scatter):
        ax, C, T = self.ax, self.C, self.S["trees"]
        for t in scatter.get("trees", []):
            x, y = t["x"] / FT, t["y"] / FT
            R = max(t["r"] / FT, T["min_canopy_ft"] / 2)
            if not self.view.buffer(R).contains(Point(x, y)):
                continue
            rng = np.random.default_rng(int(abs(x * 31 + y * 17)) % 2 ** 32)
            th = np.linspace(0, 2 * np.pi, 160)
            lobes = rng.integers(9, 15)
            ph = rng.uniform(0, 6.28)
            rr = R * (0.9 + 0.08 * np.abs(np.sin(lobes * th / 2 + ph)) + 0.025 * np.sin(3 * th + ph * 2))
            ring = np.column_stack([x + rr * np.cos(th), y + rr * np.sin(th)])
            ax.fill(ring[:, 0], ring[:, 1], fc=C["tree"], ec="none", alpha=T["canopy_alpha"], zorder=Z["trees"])
            ax.plot(ring[:, 0], ring[:, 1], color=C["tree"], lw=self.W["hairline"] * 2, alpha=T["edge_alpha"],
                    zorder=Z["trees"])
            # inner crown + branches for depth
            r2 = rr * rng.uniform(0.55, 0.7)
            ax.fill(x + r2 * np.cos(th + 0.4), y + r2 * np.sin(th + 0.4), fc=C["tree"], ec="none",
                    alpha=T["canopy_alpha"] * 0.5, zorder=Z["trees"])
            br = []
            for k in range(rng.integers(5, 8)):
                a = rng.uniform(0, 2 * np.pi)
                L_ = R * rng.uniform(0.45, 0.8)
                mid = (x + 0.5 * L_ * np.cos(a + 0.15), y + 0.5 * L_ * np.sin(a + 0.15))
                br.append([(x, y), mid, (x + L_ * np.cos(a), y + L_ * np.sin(a))])
            ax.add_collection(LineCollection(br, lw=self.W["hairline"], colors=C["tree"], alpha=0.8,
                                             zorder=Z["trees"]))
            ax.add_patch(Circle((x, y), 0.45, fc=C["tree"], ec="none", alpha=0.9, zorder=Z["trees"]))
        if T.get("shrubs"):
            discs = []
            for s in scatter.get("shrubs", []):
                x, y = s["x"] / FT, s["y"] / FT
                if self.view.contains(Point(x, y)):
                    discs.append(Point(x, y).buffer(max(0.9, 1.3 * s.get("s", 0.5) / FT), quad_segs=8))
            if discs:
                mass = unary_union(discs).buffer(0.3).buffer(-0.3)
                fill(ax, mass, Z["trees"] - 0.1, fc=C["tree"], alpha=T["shrub_alpha"])
                lines(ax, mass, Z["trees"] - 0.05, self.W["hairline"], C["tree"], alpha=T["shrub_edge_alpha"],
                      cap="butt")
                stipple(ax, mass, 1.2, 0.35, C["tree"], Z["trees"] - 0.05, seed=3)

    # ---- below the cut: terraces, gallery, balconies ----------------------
    def below(self):
        ctx, st, ax, W, C, S = self.ctx, self.st, self.ax, self.W, self.C, self.S
        sp = ctx.spec
        P_ = ctx.outlines[st]
        lb = ctx.storey_below(st)
        if lb:
            ter = ctx.outlines[lb].difference(P_.buffer(0.02, join_style=2))
            for p in G.as_polys(ter):
                if p.area < 1:
                    continue
                pf = _ft(p)
                fill(ax, pf, Z["below"], fc="white")
                inner = _ft(G.inset(p, ctx.wall_T)).intersection(pf)
                pv = L(S["decks"]["paver"]) / FT
                lines(ax, parallel_lines(inner, pv, 0), Z["below"], W["hairline"], C["hairline"], cap="butt")
                lines(ax, parallel_lines(inner, pv, 90), Z["below"], W["hairline"], C["hairline"], cap="butt")
                lines(ax, inner, Z["below"], W["site_edge"], C["furniture"])          # parapet inner face
                lines(ax, pf.boundary.difference(_ft(P_).buffer(0.05)), Z["below"], W["furniture"],
                      C["furniture"])                                                # roof edge
        gl = sp["gallery"]
        deck = _ft(G.polygon([P(p) for p in gl["deck"]["outline"]]))
        board = L(S["decks"]["board_spacing"]) / FT
        if st in gl["levels_served"] or st == "L1":
            dk = deck.difference(_ft(P_))
            fill(ax, dk, Z["below"], fc="white")
            for p in G.as_polys(dk):
                lines(ax, parallel_lines(p, board, long_axis_deg(p) + 90), Z["below"], W["hairline"] * 0.8,
                      C["hairline"], cap="butt")
            lines(ax, dk, Z["below"], W["furniture"], C["furniture"])
        for s in gl["stairs"]:
            q = np.array([P(p) for p in s["footprint"]]) / FT
            fp = Polygon(q)
            fill(ax, fp, Z["below"], fc="white")
            lines(ax, fp, Z["below"] + 0.1, W["furniture"], C["furniture"])
            w = q[1] - q[0]
            r = (q[3] - q[0] + q[2] - q[1]) / 2
            tr = []
            for k in range(1, 9):
                t = k / 9 * 0.68
                for side in (0.0, 0.5):
                    p0 = q[0] + r * t + w * side
                    tr.append([p0, p0 + w * 0.5])
            ax.add_collection(LineCollection(tr, lw=W["furniture_fine"], colors=C["furniture_fine"],
                                             zorder=Z["below"] + 0.1))
            lines(ax, LineString([q[0] + w * 0.5, q[0] + w * 0.5 + r * 0.68]), Z["below"] + 0.1,
                  W["furniture_fine"], C["furniture_fine"])
        cs = L(gl["columns"]["size"]) / FT
        for p in gl["columns"]["points"]:
            x, y = np.asarray(P(p)) / FT
            fill(ax, box(x - cs / 2, y - cs / 2, x + cs / 2, y + cs / 2), Z["post"], fc="black")
        for b in sp["balconies"]["balconies"]:
            if b["level"] != st:
                continue
            bp = _ft(G.polygon([P(p) for p in b["outline"]]).difference(P_))
            fill(ax, bp, Z["below"], fc="white")
            for p in G.as_polys(bp):
                lines(ax, parallel_lines(p, board, long_axis_deg(p) + 90), Z["below"], W["hairline"] * 0.8,
                      C["hairline"], cap="butt")
            lines(ax, bp, Z["below"] + 0.1, W["furniture"], C["furniture"])

    # ---- the cut ---------------------------------------------------------
    def building(self, posts, furnish=True):
        from .builders.envelope import frame_depth, opening_list
        from .builders.structure import partitions, units_plan_cached
        from .drawings import opening_rects
        ctx, st, ax, W, C, S = self.ctx, self.st, self.ax, self.W, self.C, self.S
        P_ = ctx.outlines[st]
        interior = ctx.interior(st)
        fill(ax, _ft(P_), Z["floor"], fc="white")
        rects = opening_rects(ctx, opening_list(ctx), st, CUT)
        holes = unary_union([r[1] for r in rects]) if rects else Polygon()
        ext = P_.difference(interior).difference(holes)
        part = partitions(ctx, st)
        part = part.intersection(interior) if part is not None else Polygon()

        # exterior wall: white, straw core with stipple; one cut line weight for all walls
        fill(ax, _ft(ext), Z["wall_ext"], fc="white")
        for name, mat, structural, band in ctx.wall_bands(st):
            if name != "straw":
                continue
            sf = _ft(band.difference(holes))
            sti = S["stipple"]["straw"]
            stipple(ax, sf, sti["density"], sti["size"], C["straw_stipple"], Z["straw"], seed=7)
            lines(ax, sf, Z["straw"], W["straw"], C["straw"], cap="butt")
        cut_ext = ext.boundary.difference(part.buffer(0.004, join_style=2))
        lines(ax, _ft(cut_ext), Z["cutline"], W["cut_exterior"], C["cut"])

        # interior walls (doors already cut out)
        fill(ax, _ft(part), Z["wall_in"], fc="white")
        cut_in = part.boundary.difference(ext.buffer(0.004, join_style=2))
        lines(ax, _ft(cut_in), Z["cutline"] - 0.1, W["cut_interior"], C["cut"])

        # openings in the exterior wall
        fdep = L(ctx.spec["glazing"]["frame_defaults"]["frame_depth"])
        for o, poly, a, d, n, u0, u1 in rects:
            kind = o["ty"].get("kind", "window")
            f_in = frame_depth(ctx, o)
            f_out = f_in - fdep
            depth = ctx.depth_at(st, a + d * o["u"])
            pa, pb = a + d * u0, a + d * u1
            seg = lambda off, s0=u0, s1=u1: [(a + d * s0 - n * off) / FT, (a + d * s1 - n * off) / FT]
            if kind == "door":
                hinge = pa - n * f_in
                r = o["w"]
                th = np.linspace(0, math.pi / 2, 24)
                arc = np.array([hinge + (d * math.cos(t) - n * math.sin(t)) * r for t in th]) / FT
                ax.plot(arc[:, 0], arc[:, 1], color=C["swing"], lw=W["door_swing"], ls=(0, (3, 2)),
                        zorder=Z["opening"])
                lf = np.array([hinge, hinge - n * r]) / FT
                ax.plot(lf[:, 0], lf[:, 1], color=C["door"], lw=W["door_leaf"], zorder=Z["opening"],
                        solid_capstyle="butt")
                lines(ax, LineString(seg(0.0)), Z["opening"], W["hairline"], C["hairline"], cap="butt")
                continue
            if kind == "slider":
                # two panels passing at the frame, one fixed, one sliding
                m, lap = (u0 + u1) / 2, L("2\"")
                t = L("1 3/4\"")
                p1 = Polygon([*seg(f_out + L("1/2\""), u0, m + lap), *seg(f_out + L("1/2\"") + t, u0, m + lap)[::-1]])
                p2 = Polygon([*seg(f_in - L("1/2\"") - t, m - lap, u1), *seg(f_in - L("1/2\""), m - lap, u1)[::-1]])
                for pp in (p1, p2):
                    fill(ax, pp, Z["opening"], fc="white", ec=C["glazing"], lw=W["glazing"])
                segs = [seg(f_out), seg(f_in)]
            else:
                segs = [seg(f_out), seg(f_in)]
                ax.add_collection(LineCollection([seg((f_out + f_in) / 2)], lw=W["hairline"], colors=C["glazing"],
                                                 zorder=Z["opening"], capstyle="butt"))
            ax.add_collection(LineCollection(segs, lw=W["glazing"], colors=C["glazing"], zorder=Z["opening"],
                                             capstyle="butt"))
            # exterior face (sill flashing) and the inside edge of the deep sill
            ax.add_collection(LineCollection([seg(0.0), seg(depth)], lw=W["hairline"], colors=C["hairline"],
                                             zorder=Z["opening"], capstyle="butt"))

        plan = units_plan_cached(ctx, st)
        if plan is not None:
            self.interior_doors(plan)
            if furnish:
                self.furnish(plan, interior)
            else:
                self.fixtures(plan)
        for p in posts.get(st, []):
            fill(ax, _ft(p), Z["post"], fc="black")

    def interior_doors(self, plan):
        ax, W, C = self.ax, self.W, self.C
        for d in plan.doors:
            c, u, w = np.asarray(d["c"]), np.asarray(d["d"]), d["w"]
            n = np.array([-u[1], u[0]])
            into = d.get("into") or d["r"]
            if not into.poly.contains(Point(*(c + n * 0.25))):
                n = -n
            if d.get("kind") == "bifold":
                zz = []
                for k in (-1, 1):
                    a = c + u * k * w / 2
                    zz.append(np.array([a, c + u * k * w / 4 + n * w / 9, c]) / FT)
                ax.add_collection(LineCollection(zz, lw=W["door_swing"] * 1.2, colors=C["door"],
                                                 zorder=Z["opening"]))
                continue
            if d.get("kind") == "pocket":
                lf = np.array([c - u * w * 1.05, c - u * w * 0.05]) / FT
                ax.plot(lf[:, 0], lf[:, 1], color=C["door"], lw=W["door_leaf"], zorder=Z["opening"],
                        solid_capstyle="butt")
                continue
            hinge = c - u * w / 2
            th = np.linspace(0, math.pi / 2, 24)
            arc = np.array([hinge + (u * math.cos(t) + n * math.sin(t)) * w for t in th]) / FT
            ax.plot(arc[:, 0], arc[:, 1], color=C["swing"], lw=W["door_swing"], ls=(0, (3, 2)), zorder=Z["opening"])
            lf = np.array([hinge, hinge + n * w]) / FT
            ax.plot(lf[:, 0], lf[:, 1], color=C["door"], lw=W["door_leaf"], zorder=Z["opening"],
                    solid_capstyle="butt")

    def furnish(self, plan, interior):
        ax, W, C = self.ax, self.W, self.C
        keep = {}
        for d in plan.doors:
            disc = Point(*d["c"]).buffer(d["w"] * 1.05)
            for r in (d["r"], d["o"]):
                keep[id(r)] = disc if id(r) not in keep else keep[id(r)].union(disc)
        nbr = {uid: u.get("bedrooms", 2) for uid, u in plan.units.items()}
        self._draw_items(F.layout(plan, interior, keep, nbr), plan)

    def fixtures(self, plan):
        self._draw_items(F.fixture_symbols(plan), plan)

    def _draw_items(self, items, plan):
        ax, W, C = self.ax, self.W, self.C
        sty = {"furn": (W["furniture"], C["furniture"]), "fix": (W["furniture"], C["furniture"]),
               "fine": (W["furniture_fine"], C["furniture_fine"]), "hair": (W["hairline"], C["hairline"]),
               "rug": (W["furniture_fine"], C["hairline"])}
        z = Z["furn"]
        for g, s in items:
            lw, col = sty[s]
            gf = _ft(g)
            if s == "rug":
                lines(ax, gf, Z["rug"], lw, col, cap="butt")
                lines(ax, gf.buffer(-0.35, join_style=2), Z["rug"], lw * 0.7, col, cap="butt")
                continue
            z += 0.0001
            if gf.geom_type in ("Polygon", "MultiPolygon"):
                fill(ax, gf, z, fc="white", ec=col, lw=lw)
            else:
                lines(ax, gf, z, lw, col, cap="round")
        for kind, p in plan.fixtures:
            if kind == "tread" and not p.is_empty:
                lines(ax, _ft(p).boundary, Z["furn"], W["furniture_fine"], C["furniture_fine"])


    # ---- analysis overlay ------------------------------------------------
    def analysis(self, plans, rows):
        from shapely.ops import polylabel
        from . import units_plan as U
        A, ax, st = self.S["analysis"], self.ax, self.st
        plan = plans.get(st)
        if plan is None:
            return []
        acc, ink, grey = A["accent"], A["ink"], A["grey"]
        cat = {t: (k, v["colour"]) for k, v in A["categories"].items() for t in v["types"]}
        base = {uid: (u.get("duplex") or uid) for uid, u in plan.units.items()}
        fails_room = {(r_["unit"], r_["room"]): r_ for r_ in rows if not r_["ok"] and r_["room"]}
        notes = []                                    # (n, unit, text)

        def note(unit, text):
            notes.append((len(notes) + 1, unit, text))
            return len(notes)

        def net_of(r):
            g = r.net if r.net is not None and not r.net.is_empty else r.poly
            return max(G.as_polys(g), key=lambda q: q.area)

        for r in plan.rooms:
            k, col = cat.get(r.type, (None, None))
            if col:
                fill(ax, _ft(net_of(r)), Z["overlay"], fc=col, ec="none", alpha=A["overlay_alpha"])

        # unit tags in each unit's main room
        pri = ["living_dining", "living", "commercial", "dining", "kitchen", "entry", "hall", "bedroom_primary"]
        tag_rooms = set()
        for uid, u in plan.units.items():
            rs = sorted(u["rooms"], key=lambda r: (pri.index(r.type) if r.type in pri else 99, -r.poly.area))
            if not rs:
                continue
            r = rs[0]
            tag_rooms.add(id(r))
            try:
                tp = polylabel(net_of(r), tolerance=0.05)
            except Exception:
                tp = net_of(r).representative_point()
            x, y = tp.x / FT, tp.y / FT + 2.4
            urows = [q for q in rows if q["unit"] == base[uid] and not q["room"]]
            size = next((q for q in urows if q["item"].startswith("Unit size")), None)
            sf = size["detail"].split(" SF")[0] if size else ""
            name = base[uid] + (f"  duplex" if u.get("duplex") else "")
            tag = f"{name}   {u['type']}   {sf} SF"
            ax.text(x, y, tag, fontsize=A["unit_pt"], weight="bold", ha="center",
                    va="center", color=ink, zorder=Z["title"], family="DejaVu Sans")
            bad = [q for q in urows if not q["ok"]]
            if size:
                tgt = size["item"].split("target ")[1]
                ok_txt = f"MOH {tgt}" + ("" if size["ok"] else f"  {size['detail'].split(' SF ')[1]}")
                ax.text(x, y - 1.5, ok_txt, fontsize=A["sub_pt"], ha="center", va="center",
                        color=grey if size["ok"] else acc, zorder=Z["title"], family="DejaVu Sans")
            nums = [note(base[uid], f"{q['item'].split(' target')[0]}: {q['detail']}") for q in bad]
            if nums:
                self._marker(x + len(tag) * A["unit_pt"] * 0.034 + 1.2, y, ",".join(map(str, nums)), acc)

        # room labels
        for r in plan.rooms:
            if r.type == "stair" and r.spec.get("opening"):
                continue
            net = net_of(r)
            try:
                pt = polylabel(net, tolerance=0.05)
            except Exception:
                pt = net.representative_point()
            x, y = pt.x / FT, pt.y / FT
            if id(r) in tag_rooms:
                y -= 1.4
            sf = U.room_sf(r)
            name = U.LABEL.get(r.type, r.type.upper())
            f = fails_room.get((base.get(r.unit, r.unit), f"{st} {r.id}"))
            col = acc if f else ink
            small = r.type in A["small_types"] or sf < 30
            if small:
                ax.text(x, y, A["short"].get(r.type, name), fontsize=A["small_pt"], ha="center", va="center",
                        color=col if f else grey, zorder=Z["title"], family="DejaVu Sans")
            else:
                ax.text(x, y + 0.75, name, fontsize=A["label_pt"], ha="center", va="center", color=col,
                        zorder=Z["title"], family="DejaVu Sans")
                W_, H_ = U.max_rect(net)
                sub = f"{sf:,.0f} SF" if r.type in ("hall", "entry", "stair") else \
                    f"{sf:,.0f} SF  \u00b7  {U.ftin(min(W_, H_))} x {U.ftin(max(W_, H_))}"
                ax.text(x, y - 0.75, sub, fontsize=A["sub_pt"], ha="center", va="center",
                        color=acc if f else grey, zorder=Z["title"], family="DejaVu Sans")
            if f:
                n = note(f["unit"], f"{r.id} {f['item']}: {f['detail']}")
                self._marker(x + (3.2 if small else 6.8), y + (0 if small else 0.75), str(n), acc)
        return notes

    def _marker(self, x, y, txt, col):
        self.ax.text(x, y, txt, fontsize=3.8, color="white", ha="center", va="center", weight="bold",
                     zorder=Z["title"] + 1, family="DejaVu Sans",
                     bbox=dict(boxstyle="circle,pad=0.22" if len(txt) < 3 else "round,pad=0.22", fc=col, ec="none"))

    def panel(self, plans, rows, notes):
        import textwrap
        A, fig = self.S["analysis"], self.fig
        x0 = A["panel_x_in"]
        w = self.size[0] - x0 - 0.35
        pax = fig.add_axes([x0 / self.size[0], 0.07, w / self.size[0], 0.88])
        pax.axis("off")
        H = 0.88 * self.size[1]
        pax.set_xlim(0, w)
        pax.set_ylim(0, H)
        ink, grey, acc = A["ink"], A["grey"], A["accent"]
        y = H - 0.1
        kw = dict(family="DejaVu Sans", va="top")
        names = {"L1": "Level 1", "L2": "Level 2", "L3": "Level 3", "L4": "Level 4"}
        pax.text(0, y, f"{names.get(self.st, self.st).upper()}  \u2014  UNITS & MOH CHECK", fontsize=7, weight="bold",
                 color=ink, **kw)
        y -= 0.22
        pax.text(0, y, "\n".join(textwrap.wrap(A["basis"], 62)), fontsize=4.6, color=grey, linespacing=1.3, **kw)
        y -= 0.45
        # legend
        for k, v in A["categories"].items():
            pax.add_patch(plt.Rectangle((0, y - 0.1), 0.16, 0.1, fc=v["colour"], ec="#b0b0b0", lw=0.3,
                                        alpha=min(1, A["overlay_alpha"] + 0.3)))
            pax.text(0.24, y - 0.05, v.get("label", k.title()), fontsize=5, color=ink, family="DejaVu Sans",
                     va="center")
            y -= 0.17
        y -= 0.15
        # unit table
        plan = plans[self.st]
        cols = [0, 0.66, 1.02, 1.6, 2.38]
        for c, h in zip(cols, ["UNIT", "TYPE", "AREA", "MOH TARGET", "\u0394"]):
            pax.text(c, y, h, fontsize=4.6, color=grey, weight="bold", **kw)
        y -= 0.16
        pax.plot([0, w], [y + 0.03, y + 0.03], color="#c8c8c8", lw=0.4)
        seen = []
        for uid, u in plan.units.items():
            b = u.get("duplex") or uid
            if b in seen:
                continue
            seen.append(b)
            size = next((q for q in rows if q["unit"] == b and q["item"].startswith("Unit size")), None)
            if not size:
                continue
            sf, d = size["detail"].split(" SF ")
            tgt = size["item"].split("target ")[1].replace(" SF", "")
            col = ink if size["ok"] else acc
            vals = [b + (" (duplex)" if u.get("duplex") else ""), u["type"], f"{sf} SF", tgt + " SF",
                    d.strip("()")]
            for c, v in zip(cols, vals):
                pax.text(c, y, v, fontsize=5, color=col if c in (cols[2], cols[4]) else ink, **kw)
            y -= 0.17
        y -= 0.2
        pax.text(0, y, "DEVIATIONS ON THIS LEVEL", fontsize=4.6, color=grey, weight="bold", **kw)
        y -= 0.18
        if not notes:
            pax.text(0, y, "None: every room and unit on this level meets the MOH minimums.", fontsize=5,
                     color=ink, **kw)
        for n, unit, text in notes:
            lines_ = textwrap.wrap(f"{unit}  {text}", 56)
            pax.text(0.08, y - 0.005, str(n), fontsize=3.8, color="white", ha="center", weight="bold",
                     family="DejaVu Sans", va="top",
                     bbox=dict(boxstyle="circle,pad=0.2", fc=acc, ec="none"))
            pax.text(0.24, y, "\n".join(lines_), fontsize=4.8, color=ink, linespacing=1.3, **kw)
            y -= 0.12 * len(lines_) + 0.09
        y -= 0.15
        for t in A.get("notes", []):
            ls = textwrap.wrap(t, 62)
            pax.text(0, y, "\n".join(ls), fontsize=4.4, color=grey, linespacing=1.3, **kw)
            y -= 0.11 * len(ls) + 0.08

    # ---- grid, title -----------------------------------------------------
    def grid(self, overrun=None):
        ax, W, C, Gs = self.ax, self.W, self.C, self.S["grid"]
        sp = self.ctx.spec
        allp = unary_union(list(self.ctx.outlines.values()))
        b = np.asarray(_ft(allp).bounds)
        ov = Gs["overrun_ft"] if overrun is None else overrun
        rb = Gs["bubble_radius_ft"]
        x0, y0, x1, y1 = b[0] - ov, b[1] - ov, b[2] + ov, b[3] + ov
        ls = (0, (14, 3, 2, 3))
        for k in sp["project"]["grids"]["x"]:
            x = sp.grid("x", k) / FT
            ax.plot([x, x], [y0, y1], color=C["grid"], lw=W["grid"], ls=ls, zorder=Z["grid"])
            if "top" in Gs["sides"]:
                self._bubble(x, y1 + rb, k)
            if "bottom" in Gs["sides"]:
                self._bubble(x, y0 - rb, k)
        for k in sp["project"]["grids"]["y"]:
            y = sp.grid("y", k) / FT
            ax.plot([x0, x1], [y, y], color=C["grid"], lw=W["grid"], ls=ls, zorder=Z["grid"])
            if "left" in Gs["sides"]:
                self._bubble(x0 - rb, y, k)
            if "right" in Gs["sides"]:
                self._bubble(x1 + rb, y, k)

    def _bubble(self, x, y, k):
        Gs, C, W = self.S["grid"], self.C, self.W
        self.ax.add_patch(Circle((x, y), Gs["bubble_radius_ft"], fc="white", ec=C["bubble"], lw=W["grid"] * 1.2,
                                 zorder=Z["title"]))
        self.ax.text(x, y, str(k), fontsize=Gs["font_pt"], ha="center", va="center", color=C["bubble"],
                     zorder=Z["title"] + 0.1, family="DejaVu Sans")

    def title(self):
        T = self.S["title"]
        fig, ax = self.fig, self.ax
        names = {"L1": "Level 1", "L2": "Level 2", "L3": "Level 3", "L4": "Level 4"}
        x0, y0 = ax.get_xlim()[0] + 4, ax.get_ylim()[0] + 4
        band = fig.add_axes([0, 0, 1, 0.055])
        band.axis("off")
        band.add_patch(plt.Rectangle((0, 0), 1, 1, fc="white", ec="none", transform=band.transAxes))
        band.text(0.018, 0.5, f"{T['text'].upper()}", fontsize=7.5, weight="bold", va="center",
                  family="DejaVu Sans", color="#222")
        band.text(0.115, 0.5, f"{names.get(self.st, self.st).upper()} PLAN", fontsize=7.5, va="center",
                  family="DejaVu Sans", color="#555")
        scale = self.S["sheet"]["scale"]
        band.text(0.19, 0.5, "1/8\" = 1'-0\"" if scale == 96 else f"1:{scale}", fontsize=6.5, va="center",
                  family="DejaVu Sans", color="#777")
        if T.get("show_scale_bar"):
            # graphic scale 0-4-8-16 ft, drawn in sheet inches
            in_per_ft = 12 / scale
            sx = 0.245 * self.size[0]
            hgt = 0.05
            for i, (a, b) in enumerate([(0, 4), (4, 8), (8, 16)]):
                band.add_patch(plt.Rectangle(((sx + a * in_per_ft) / self.size[0], 0.42),
                                             (b - a) * in_per_ft / self.size[0], hgt / (0.055 * self.size[1]),
                                             fc="black" if i % 2 == 0 else "white", ec="black", lw=0.3,
                                             transform=band.transAxes))
            for v in (0, 4, 8, 16):
                band.text((sx + v * in_per_ft) / self.size[0], 0.2, str(v), fontsize=4.5, ha="center",
                          va="center", family="DejaVu Sans", color="#555")
            band.text((sx + 16 * in_per_ft) / self.size[0] + 0.006, 0.2, "FT", fontsize=4.5, va="center",
                      family="DejaVu Sans", color="#555")
        if T.get("show_north"):
            th = math.radians(self.ctx.spec["project"]["site"]["plan_rotation_deg"])
            n = np.array([-math.sin(th), math.cos(th)])
            cx = 0.41
            asp = self.size[0] / (0.055 * self.size[1])
            band.add_patch(Circle((cx, 0.5), 0.011, transform=band.transAxes, fc="none", ec="#444", lw=0.4))
            band.annotate("", xy=(cx + n[0] * 0.016, 0.5 + n[1] * 0.016 * asp), xytext=(cx - n[0] * 0.011,
                          0.5 - n[1] * 0.011 * asp), xycoords=band.transAxes,
                          arrowprops=dict(arrowstyle="-|>,head_width=0.12,head_length=0.35", color="#222", lw=0.5))
            band.text(cx + n[0] * 0.026, 0.5 + n[1] * 0.026 * asp, "N", fontsize=5, ha="center", va="center",
                      transform=band.transAxes, family="DejaVu Sans", color="#222")


def render(ctx, st, posts=None, site=None, mode="presentation", moh=None):
    style = ctx.spec["presentation"]
    A = style.get("analysis", {})
    s = Sheet(ctx, st, style, centre=A.get("centre") if mode == "analysis" else None)
    if posts is None:
        posts = load_posts(ctx)
    if (style.get("site") or {}).get("show", True):
        if site is None:
            site = load_site(ctx)
        s.site(*site)
    s.below()
    s.building(posts, furnish=(mode != "analysis" or A.get("furniture", False)))
    s.grid(A.get("grid_overrun_ft") if mode == "analysis" else None)
    if mode == "analysis":
        plans, rows = moh
        notes = s.analysis(plans, rows)
        s.panel(plans, rows, notes)
    s.title()
    return s.fig


def main(argv=None):
    from . import spec as S
    from . import units_plan as U
    from .builders.context import Ctx
    argv = sys.argv[1:] if argv is None else argv
    sp = S.load()
    ctx = Ctx.build(sp)
    sts = [a for a in argv if a in ctx.outlines] or sp["presentation"]["sheet"]["storeys"]
    modes = ["analysis"] if "--analysis" in argv else ["presentation", "analysis"] if "--both" in argv \
        else ["presentation"]
    OUT.mkdir(parents=True, exist_ok=True)
    show_site = (sp["presentation"].get("site") or {}).get("show", True)
    site, posts = (load_site(ctx) if show_site else None), load_posts(ctx)
    plans = {s_: p for s_ in ctx.outlines if (p := U.build(ctx, s_)) is not None}
    moh = (plans, U.moh_checks(plans, sp))
    for st in sts:
        for mode in modes:
            fig = render(ctx, st, posts, site, mode=mode, moh=moh)
            stem = f"plan_{st}" if mode == "presentation" else f"analysis_{st}"
            fig.savefig(OUT / f"{stem}.pdf")
            fig.savefig(OUT / f"{stem}.png", dpi=sp["presentation"]["sheet"]["dpi"])
            plt.close(fig)
            print(f"{mode} plan {st} -> {OUT / stem}")


if __name__ == "__main__":
    main()
