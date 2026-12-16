"""Shared build context: resolved spec values used by several builders."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .. import geom as G

from ..geom import polygon
from ..spec import Spec
from ..units import L, P


@dataclass
class Ctx:
    spec: Spec
    outlines: dict = field(default_factory=dict)      # storey -> shapely geometry (m)
    parts: dict = field(default_factory=dict)         # storey -> [(name, Polygon)]
    layers: list = field(default_factory=list)        # [(name, d0, d1, material, structural)]
    wall_T: float = 0.0
    floor_T: float = 0.0
    roof_T: float = 0.0                                # build-up above roof CLT
    roof_clt: float = 0.0
    cladding: str = ""
    alt_layers: list = field(default_factory=list)    # balcony-wall assembly (same tuple form)
    alt_T: float = 0.0
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def build(cls, spec: Spec) -> "Ctx":
        c = cls(spec)
        for st, plist in spec["massing"]["storeys"].items():
            ps = [(p["name"], polygon([P(xy) for xy in p["points"]])) for p in plist]
            c.parts[st] = ps
            c.outlines[st] = unary_union([p for _, p in ps])
        env = spec["envelope"]
        asm = env["assemblies"][env["default_assembly"]]
        ctypes = env["cladding_types"]
        if asm["cladding"] not in ctypes:
            raise KeyError(f"envelope.yaml: cladding '{asm['cladding']}' is not one of {sorted(ctypes)}")
        clad = ctypes[asm["cladding"]]
        c.cladding = asm["cladding"]
        d = 0.0
        for lay in asm["layers"]:
            t = L(clad["thickness"]) if lay["thickness"] == "CLADDING" else L(lay["thickness"])
            mat = lay.get("material")
            if mat == "CLADDING":
                mat = clad["material"]
            c.layers.append((lay["name"], d, d + t, mat, bool(lay.get("structural"))))
            d += t
        c.wall_T = d
        # walls that bound a balcony deck use a thinner framed assembly
        alt = env.get("balcony_wall_assembly")
        if alt:
            d = 0.0
            for lay in env["assemblies"][alt]["layers"]:
                t = L(clad["thickness"]) if lay["thickness"] == "CLADDING" else L(lay["thickness"])
                mat = lay.get("material")
                if mat == "CLADDING":
                    mat = clad["material"]
                c.alt_layers.append((lay["name"], d, d + t, mat, bool(lay.get("structural"))))
                d += t
            c.alt_T = d
        st = spec["structure"]
        c.floor_T = sum(L(x["thickness"]) for x in st["floors"]["assembly"])
        ra = st["roof"]["assembly"]
        c.roof_clt = sum(L(x["thickness"]) for x in ra if x.get("structural"))
        c.roof_T = sum(L(x["thickness"]) for x in ra if not x.get("structural"))
        return c

    # convenience
    def layer(self, name):
        for x in self.layers:
            if x[0] == name:
                return x
        raise KeyError(name)

    @property
    def structure_face(self) -> float:
        """Depth (from outline) of the outer face of the structural layer."""
        for name, d0, d1, mat, s in self.layers:
            if s:
                return d0
        return 0.0

    @property
    def structure_inner(self) -> float:
        for name, d0, d1, mat, s in self.layers:
            if s:
                return d1
        return self.wall_T

    def storey_span(self, st):
        z0 = self.spec.level_z(st)
        above = self.spec.level_above(st)
        z1 = self.spec.level_z(above) if above else z0 + L(10)
        return z0, z1, above

    def storey_above(self, st):
        a = self.spec.level_above(st)
        return a if a in self.outlines else None

    def storey_below(self, st):
        names = list(self.outlines)
        i = names.index(st)
        return names[i - 1] if i > 0 else None


    # ---- per-edge wall assemblies (balcony walls) ------------------------
    def _pieces(self, st):
        """Outline edges split into pieces: (a, b, n_in, kind, ext_a, ext_b).
        kind 'alt' where the edge bounds a balcony deck on this storey."""
        key = ("pieces", st)
        if key in self._cache:
            return self._cache[key]
        P_ = self.outlines[st]
        decks = []
        if self.alt_layers:
            for b in (self.spec.get("balconies") or {}).get("balconies", []):
                if b["level"] == st:
                    decks.append(polygon([P(p) for p in b["outline"]]))
        dz = unary_union(decks).buffer(0.03) if decks else None
        out = []
        for poly in G.as_polys(P_):
            for ring in [poly.exterior, *poly.interiors]:
                c = np.asarray(ring.coords)
                for i in range(len(c) - 1):
                    a, b = c[i], c[i + 1]
                    ln = np.linalg.norm(b - a)
                    if ln < 1e-6:
                        continue
                    u = (b - a) / ln
                    n = np.array([-u[1], u[0]])
                    m = (a + b) / 2
                    if not P_.contains(Point(*(m + n * 0.01))):
                        n = -n
                    cuts = []
                    if dz is not None:
                        ov = LineString([a, b]).intersection(dz)
                        for g in getattr(ov, "geoms", [ov]):
                            if g.geom_type == "LineString" and g.length > 0.15:
                                t = sorted(float(np.dot(np.asarray(q) - a, u)) for q in g.coords)
                                cuts.append((max(0.0, t[0]), min(ln, t[-1])))
                    cuts.sort()
                    pos = 0.0
                    for t0, t1 in cuts:
                        if t0 - pos > 1e-3:
                            out.append((a + u * pos, a + u * t0, n, "main", pos < 1e-3, False))
                        out.append((a + u * t0, a + u * t1, n, "alt", t0 < 1e-3, ln - t1 < 1e-3))
                        pos = t1
                    if ln - pos > 1e-3:
                        out.append((a + u * pos, b, n, "main", pos < 1e-3, True))
        self._cache[key] = out
        return out

    def _strips(self, st, kind, depth):
        if depth <= 0:
            return Polygon()
        ps = []
        for a, b, n, k, ea, eb in self._pieces(st):
            if k != kind:
                continue
            u = G.unit(b - a)
            a2 = a - u * (depth if ea else 0.0)
            b2 = b + u * (depth if eb else 0.0)
            ps.append(Polygon([a2, b2, b2 + n * depth, a2 + n * depth]))
        return unary_union(ps).intersection(self.outlines[st]) if ps else Polygon()

    def alt_territory(self, st):
        """Part of the wall zone that belongs to balcony walls (empty if none)."""
        key = ("terr", st)
        if key not in self._cache:
            alt = self._strips(st, "alt", self.wall_T)
            self._cache[key] = alt.difference(self._strips(st, "main", self.wall_T)) if not alt.is_empty else alt
        return self._cache[key]

    def interior(self, st):
        """Inside face of the exterior walls (m), honouring thinner balcony walls."""
        key = ("int", st)
        if key not in self._cache:
            P_ = self.outlines[st]
            base = G.inset(P_, self.wall_T)
            T = self.alt_territory(st)
            if not T.is_empty:
                gain = T.difference(self._strips(st, "alt", self.alt_T))
                base = base.difference(T).union(gain)
                base = base.buffer(0.002, join_style=2).buffer(-0.002, join_style=2)
                base = unary_union([q for q in G.as_polys(base) if q.area > 0.05])
            self._cache[key] = base
        return self._cache[key]

    def wall_bands(self, st):
        """[(name, material, structural, band)] for every assembly layer on a storey."""
        key = ("bands", st)
        if key in self._cache:
            return self._cache[key]
        P_ = self.outlines[st]
        T = self.alt_territory(st)
        out = {}
        for name, d0, d1, mat, s in self.layers:
            band = G.ring(P_, d0, d1)
            if not T.is_empty:
                band = band.difference(T)
            out[name] = [mat, s, band]
        if not T.is_empty:
            for name, d0, d1, mat, s in self.alt_layers:
                band = self._strips(st, "alt", d1).difference(self._strips(st, "alt", d0)).intersection(T)
                if name in out and out[name][0] == mat:
                    out[name][2] = out[name][2].union(band)
                else:
                    out[name + ("" if name not in out else "_balcony")] = [mat, s, band]
        res = [(k, v[0], v[1], v[2]) for k, v in out.items()]
        self._cache[key] = res
        return res

    def depth_at(self, st, xy):
        """Wall depth (m) of the exterior wall at plan point xy on the outline."""
        q = np.asarray(xy, float)
        for a, b, n, k, ea, eb in self._pieces(st):
            if k != "alt":
                continue
            if LineString([a, b]).distance(Point(*q)) < 0.08:
                return self.alt_T
        return self.wall_T
