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

Z = dict(ground=0, site=1, site_edge=1.5, trees=2, floor=3, below=3.5, grid=4, rug=4.5, furn=5,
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
    def __init__(self, ctx, st, style):
        self.ctx, self.st, self.S = ctx, st, style
        self.W, self.C = style["weights"], style["colours"]
        sh = style["sheet"]
        self.size = sh["size"]
        span_x = self.size[0] * sh["scale"] / 12
        span_y = self.size[1] * sh["scale"] / 12
        cx, cy = sh["centre"]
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
    def building(self, posts):
        from .builders.envelope import opening_list
        from .builders.structure import partitions, units_plan_cached
        from .drawings import opening_rects
        ctx, st, ax, W, C, S = self.ctx, self.st, self.ax, self.W, self.C, self.S
        P_ = ctx.outlines[st]
        interior = G.inset(P_, ctx.wall_T)
        fill(ax, _ft(P_), Z["floor"], fc="white")
        rects = opening_rects(ctx, opening_list(ctx), st, CUT)
        holes = unary_union([r[1] for r in rects]) if rects else Polygon()
        ext = P_.difference(interior).difference(holes)
        part = partitions(ctx, st)
        part = part.intersection(interior) if part is not None else Polygon()

        # exterior wall: white, straw core with stipple, heavy cut lines
        fill(ax, _ft(ext), Z["wall_ext"], fc="white")
        try:
            _, d0, d1, _, _ = ctx.layer("straw")
            straw = G.ring(P_, d0, d1).difference(holes)
            sf = _ft(straw)
            sti = S["stipple"]["straw"]
            stipple(ax, sf, sti["density"], sti["size"], C["straw_stipple"], Z["straw"], seed=7)
            lines(ax, sf, Z["straw"], W["straw"], C["straw"], cap="butt")
        except KeyError:
            pass
        cut_ext = ext.boundary.difference(part.buffer(0.004, join_style=2))
        lines(ax, _ft(cut_ext), Z["cutline"], W["cut_exterior"], C["cut"])

        # interior walls (doors already cut out)
        fill(ax, _ft(part), Z["wall_in"], fc="white")
        cut_in = part.boundary.difference(ext.buffer(0.004, join_style=2))
        lines(ax, _ft(cut_in), Z["cutline"] - 0.1, W["cut_interior"], C["cut"])

        # openings in the exterior wall
        f_in = ctx.structure_inner
        for o, poly, a, d, n, u0, u1 in rects:
            kind = o["ty"].get("kind", "window")
            pa, pb = a + d * u0, a + d * u1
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
                lines(ax, LineString([pa / FT, pb / FT]), Z["opening"], W["hairline"], C["hairline"], cap="butt")
                continue
            segs = []
            for off in (f_in - L("1 1/2\""), f_in - L("3 1/2\"")):
                segs.append([(pa - n * off) / FT, (pb - n * off) / FT])
            if kind == "slider":
                m = (u0 + u1) / 2
                segs = [[(pa - n * (f_in - L("1 1/2\""))) / FT, (a + d * (m + 0.1) - n * (f_in - L("1 1/2\""))) / FT],
                        [(a + d * (m - 0.1) - n * (f_in - L("3 1/2\""))) / FT, (pb - n * (f_in - L("3 1/2\""))) / FT]]
            ax.add_collection(LineCollection(segs, lw=W["glazing"], colors=C["glazing"], zorder=Z["opening"],
                                             capstyle="butt"))
            # sill (exterior face) and stool (interior face)
            ax.add_collection(LineCollection([[pa / FT, pb / FT],
                                              [(pa - n * ctx.wall_T) / FT, (pb - n * ctx.wall_T) / FT]],
                                             lw=W["hairline"], colors=C["hairline"], zorder=Z["opening"],
                                             capstyle="butt"))

        plan = units_plan_cached(ctx, st)
        if plan is not None:
            self.interior_doors(plan)
            self.furnish(plan, interior)
        for p in posts.get(st, []):
            fill(ax, _ft(p), Z["post"], fc="black")

    def interior_doors(self, plan):
        ax, W, C = self.ax, self.W, self.C
        for d in plan.doors:
            c, u, w = np.asarray(d["c"]), np.asarray(d["d"]), d["w"]
            n = np.array([-u[1], u[0]])
            if not d["r"].poly.contains(Point(*(c + n * 0.25))):
                n = -n
            if d.get("kind") == "bifold":
                zz = []
                for k in (-1, 1):
                    a = c + u * k * w / 2
                    zz.append(np.array([a, c + u * k * w / 4 + n * w / 9, c]) / FT)
                ax.add_collection(LineCollection(zz, lw=W["door_swing"] * 1.2, colors=C["door"],
                                                 zorder=Z["opening"]))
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
        items = F.layout(plan, interior, keep, nbr)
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

    # ---- grid, title -----------------------------------------------------
    def grid(self):
        ax, W, C, Gs = self.ax, self.W, self.C, self.S["grid"]
        sp = self.ctx.spec
        allp = unary_union(list(self.ctx.outlines.values()))
        b = np.asarray(_ft(allp).bounds)
        ov = Gs["overrun_ft"]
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


def render(ctx, st, posts=None, site=None):
    style = ctx.spec["presentation"]
    s = Sheet(ctx, st, style)
    if site is None:
        site = load_site(ctx)
    if posts is None:
        posts = load_posts(ctx)
    s.site(*site)
    s.below()
    s.building(posts)
    s.grid()
    s.title()
    return s.fig


def main(argv=None):
    from . import spec as S
    from .builders.context import Ctx
    argv = sys.argv[1:] if argv is None else argv
    sp = S.load()
    ctx = Ctx.build(sp)
    sts = [a for a in argv if a in ctx.outlines] or sp["presentation"]["sheet"]["storeys"]
    OUT.mkdir(parents=True, exist_ok=True)
    site, posts = load_site(ctx), load_posts(ctx)
    for st in sts:
        fig = render(ctx, st, posts, site)
        fig.savefig(OUT / f"plan_{st}.pdf")
        fig.savefig(OUT / f"plan_{st}.png", dpi=sp["presentation"]["sheet"]["dpi"])
        plt.close(fig)
        print(f"presentation plan {st} -> {OUT}")


if __name__ == "__main__":
    main()
