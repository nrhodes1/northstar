"""Design checks run on every build. Each returns {name, status, detail}.

Add a check: write a function `check_xxx(model, ctx) -> dict | list[dict]`
and list it in CHECKS. Constraint values come from spec/code.yaml.
"""
from __future__ import annotations

import math

from northstar.units import FT, L, fmt_ftin

SF = FT * FT


def _r(name, ok, detail, warn=False):
    return {"name": name, "status": "pass" if ok else ("warn" if warn else "fail"), "detail": detail}


def check_guards(model, ctx):
    code = ctx.spec["code"]["guards"]
    g = ctx.spec["gallery"]["guardrail"]
    h = L(g["height"])
    gap = L(g["picket"]["spacing"])
    return [
        _r("Guard height (IBC 1015.3)", h >= L(code["min_height"]) - 1e-4,
           f"{fmt_ftin(h)} vs min {code['min_height']}"),
        _r("Guard openings (IBC 1015.4)", gap < L(code["max_opening"]),
           f"clear {fmt_ftin(gap)} vs < {code['max_opening']}"),
    ]


def check_stairs(model, ctx):
    sp = ctx.spec
    code = sp["code"]["stairs"]
    sd = sp["gallery"]["stair_detail"]
    out = []
    import numpy as np
    from northstar.units import P
    for s in sp["gallery"]["stairs"]:
        q = [np.array(P(p)) for p in s["footprint"]]
        W = np.linalg.norm(q[1] - q[0])
        R = np.linalg.norm(((q[3] - q[0]) + (q[2] - q[1])) / 2)
        sw = min(L(sd["width"]), W / 2)
        H = L(10)
        n = math.ceil(H / L(sd["riser_max"]))
        n += n % 2
        per = n // 2
        tread = (R - sw) / (per - 1)
        out.append(_r(f"Stair {s['name']} riser (IBC 1011.5.2)", H / n <= L(code["max_riser"]) + 1e-4,
                      f"{n} risers @ {fmt_ftin(H / n)}"))
        out.append(_r(f"Stair {s['name']} tread (IBC 1011.5.2)", tread >= L(code["min_tread"]) - 1e-3,
                      f"{per - 1} treads @ {fmt_ftin(tread)} in a {fmt_ftin(R)} footprint"))
        out.append(_r(f"Stair {s['name']} width (IBC 1011.2)", sw >= L(code["min_width"]) - 1e-4,
                      f"{fmt_ftin(sw)} (44\" required if occupant load ≥ 50)", warn=True))
    return out


def check_height(model, ctx):
    sp = ctx.spec
    top = max(e.mesh.bounds[1][2] for e in model.elements if e.system in ("envelope", "roof"))
    zmax = L(sp["code"]["zoning"]["max_height"])
    bmax = L(sp["code"]["building"]["max_height"])
    roof = sp.level_z("ROOF")
    return [
        _r("Stories (IBC 504.4)", len(ctx.outlines) <= sp["code"]["building"]["max_stories"],
           f"{len(ctx.outlines)} stories"),
        _r("Building height to roof (IBC 504.3)", roof <= bmax, f"{fmt_ftin(roof)} vs {fmt_ftin(bmax)}"),
        _r("Zoning height to roof (verify district)", roof <= zmax,
           f"{fmt_ftin(roof)} to roof, {fmt_ftin(top)} to top of PV/parapet vs {fmt_ftin(zmax)}", warn=True),
    ]


def check_wwr(model, ctx):
    glass = sum(e.mesh.area / 2 for e in model.elements if e.system == "glazing" and e.layer == "glass")
    wall = 0.0
    for st, g in ctx.outlines.items():
        z0, z1, _ = ctx.storey_span(st)
        wall += g.length * (z1 - z0)
    wwr = glass / wall if wall else 0
    lim = ctx.spec["code"]["energy"]["max_window_wall_ratio"]
    return _r("Window-to-wall ratio (energy)", wwr <= lim,
              f"{wwr:.1%} (glass {glass / SF:,.0f} SF / wall {wall / SF:,.0f} SF) vs {lim:.0%}", warn=True)


def check_posts(model, ctx):
    posts = [e for e in model.elements if e.layer == "posts"]
    bad = [e for e in posts if not e.props.get("in_wall")]
    return _r("Interior posts concealed in stacked walls", not bad,
              f"{len(posts) - len(bad)}/{len(posts)} posts inside partitions", warn=True)


def check_clt_span(model, ctx):
    """CLT span between supports, per span direction. Floor plates span in Y
    by default; `structure.interior_support.span_zones` can set X for parts
    of the plan (e.g. the wings). Supports = exterior walls + bearing lines
    perpendicular to the span."""
    import numpy as np
    from shapely.geometry import LineString, Point
    from northstar.builders.structure import bearing_segments
    from northstar.units import P
    from northstar import geom as G
    sp = ctx.spec
    s_ = sp["structure"]["interior_support"]
    mx = L(s_["clt_max_span"])
    zones = [(G.polygon([P(p) for p in z["poly"]]), z["dir"]) for z in s_.get("span_zones", [])]
    segs = bearing_segments(ctx)
    worst, where = 0.0, None
    for st, g in ctx.outlines.items():
        inner = g.buffer(-ctx.structure_inner, join_style=2)
        minx, miny, maxx, maxy = inner.bounds
        lines = [ln for s0, ln in segs if s0 == st]
        for x in np.arange(minx + 0.15, maxx, 0.3):
            for y in np.arange(miny + 0.15, maxy, 0.3):
                pt = Point(x, y)
                if not inner.contains(pt):
                    continue
                d = next((dd for zp, dd in zones if zp.contains(pt)), "y")
                if d == "y":
                    cut = LineString([(x, miny - 1), (x, maxy + 1)])
                else:
                    cut = LineString([(minx - 1, y), (maxx + 1, y)])
                piece = cut.intersection(inner)
                cand = [pp for pp in getattr(piece, "geoms", [piece]) if pp.geom_type == "LineString"
                        and pp.distance(pt) < 1e-6]
                if not cand:
                    continue
                pc = cand[0]
                k = 1 if d == "y" else 0
                ends = sorted(c[k] for c in pc.coords)
                sup = [ends[0], ends[-1]]
                for ln in lines:
                    x_ = ln.intersection(pc)
                    for q in getattr(x_, "geoms", [x_]):
                        if q.geom_type == "Point":
                            sup.append(q.coords[0][k])
                sup.sort()
                v = pt.coords[0][k]
                lo = max(c for c in sup if c <= v + 1e-6)
                hi = min(c for c in sup if c >= v - 1e-6)
                span = hi - lo
                if span > worst:
                    worst, where = span, (st, x, y, d)
    st, x, y, d = where
    return _r("CLT span between supports", worst <= mx + 1e-3,
              f"worst {fmt_ftin(worst)} ({d}-span) at {st} ({x / FT:.0f}', {y / FT:.0f}') (limit {fmt_ftin(mx)})",
              warn=True)


def check_openings_hosted(model, ctx):
    from northstar.builders.envelope import opening_list
    ol = opening_list(ctx)
    far = [o for o in ol if o["dist"] > 0.5]
    return _r("Openings sit in exterior walls", not far, f"{len(ol) - len(far)}/{len(ol)} hosted")


def check_fire_separation(model, ctx):
    from northstar import analysis as A
    from northstar.builders.envelope import opening_list
    cs = A.fire_separation(ctx, opening_list(ctx))
    bad = [c for c in cs if c["severity"] == "code"]
    if not cs:
        return _r("Fire separation openings (IBC 705.8)", True, "no facades within 20' of an interior lot line")
    detail = "; ".join(f"{c['storey']}: {c['title']}" for c in bad) or f"{len(cs)} facades checked, all within limits"
    return _r("Fire separation openings (IBC 705.8)", not bad, detail)


CHECKS = [check_fire_separation, check_guards, check_stairs, check_height, check_wwr, check_posts, check_clt_span,
          check_openings_hosted]


def run_all(model, ctx):
    out = []
    for c in CHECKS:
        try:
            r = c(model, ctx)
        except Exception as e:  # keep the build going
            r = _r(c.__name__, False, f"check error: {e}")
        out += r if isinstance(r, list) else [r]
    return out
