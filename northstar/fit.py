"""Rule-based fitting for room-level unit plans (D-038).

Three solvers, all reading their clearances from spec/accessibility.yaml:

  doors    every swing door gets a position along its wall, a hinge side and
           a swing direction such that the swing stays inside the room, clear
           of fixtures, and BOTH sides have an ADA 404.2.4 maneuvering
           clearance for their approach (pull side = the side the door swings
           toward). Baths fall back to a pocket door when no swing works.
  baths    tub / WC / lav placed against the walls without overlaps, WC
           centreline 18" to a wall or the tub and 15" to anything else,
           a 30"x48" clear floor in front of every fixture, and a clear
           floor outside the door swing (FHA Type B). Group 2A units also
           need a 60" turning circle.
  kitchens one-wall / L / galley / U layouts (a counter on an open edge is a
           peninsula), fridge at a free end, range with landings, sink.
           Usable counter (excluding range and fridge) must meet the
           per-bedroom minimum, with 40" aisles in front of every run.

Everything here works in metres on axis-aligned rectangles where it can
(numeric, fast) and falls back to shapely for irregular rooms.
"""
from __future__ import annotations

import math

import numpy as np
from shapely import prepared
from shapely.geometry import LineString, Point, Polygon, box as sbox
from shapely.ops import unary_union

from . import geom as G
from .units import L

IN = 0.0254
TOL = 0.008

OPEN = {"living", "dining", "kitchen", "hall", "entry", "living_dining", "stair", "flex"}


# ------------------------------------------------------------------ rules
def rules(spec):
    a = spec.get("accessibility") or {}
    d, b, k = a.get("doors") or {}, a.get("baths") or {}, a.get("kitchens") or {}

    def appr(side, default):
        rows = (d.get("approaches") or {}).get(side) or {}
        out = [(n, L(v["depth"]), L(v.get("beyond_hinge", 0)), L(v.get("beyond_latch", 0))) for n, v in rows.items()]
        return out or default

    pair = lambda v, dflt: tuple(L(x) for x in (v or dflt))
    return dict(
        leaf=L(d.get("leaf", "2'-10\"")),
        pull=appr("pull", [("front", 60 * IN, 0, 18 * IN)]),
        push=appr("push", [("front", 48 * IN, 0, 0)]),
        exempt=set(d.get("exempt") or []),
        swing_out_of=set(d.get("swing_out_of") or []),
        dstep=L(d.get("search_step", "2\"")),
        tub=pair(b.get("tub"), ["5'-0\"", "2'-6\""]),
        wc=pair(b.get("wc"), ["1'-8\"", "2'-4\""]),
        lav=pair(b.get("lav"), ["2'-0\"", "1'-9\""]),
        wc_side=L(b.get("wc_centre_side", "1'-6\"")),
        wc_other=L(b.get("wc_centre_other", "1'-3\"")),
        clear=pair(b.get("clear_floor"), ["2'-6\"", "4'-0\""]),
        turn=L(b.get("turning_2A", "5'-0\"")),
        bstep=L(b.get("step", "3\"")),
        cd=L(k.get("counter_depth", "2'-0\"")),
        range=L(k.get("range", "2'-6\"")),
        fridge=pair(k.get("fridge"), ["3'-0\"", "2'-6\""]),
        sink=L(k.get("sink", "2'-9\"")),
        land_r=L(k.get("landing_range", "2'-0\"")),
        land_r2=L(k.get("landing_range_other", "1'-0\"")),
        land_f=L(k.get("landing_fridge", "1'-6\"")),
        min_lf={int(n): L(v) for n, v in (k.get("min_counter") or {2: "10'-0\""}).items()},
        aisle=L(k.get("aisle", "3'-4\"")),
        aisle_u2a=L(k.get("aisle_U_2A", "5'-0\"")),
        pgap=L(k.get("peninsula_gap", "3'-0\"")),
    )


def min_lf(R, nbr):
    keys = sorted(R["min_lf"])
    best = R["min_lf"][keys[0]]
    for n in keys:
        if nbr >= n:
            best = R["min_lf"][n]
    return best


# ------------------------------------------------------------------ rects
def ov(a, b, tol=TOL):
    return a[0] < b[2] - tol and b[0] < a[2] - tol and a[1] < b[3] - tol and b[1] < a[3] - tol


def inside(a, B, tol=TOL):
    return a[0] >= B[0] - tol and a[1] >= B[1] - tol and a[2] <= B[2] + tol and a[3] <= B[3] + tol


NORMAL = {"S": (0, 1), "N": (0, -1), "W": (1, 0), "E": (-1, 0)}


def _span(B, side):
    return (B[0], B[2]) if side in "NS" else (B[1], B[3])


def place(B, side, c, w, dp):
    """Rect of width w (along the wall) and depth dp against `side` of B, centred at c."""
    if side == "S":
        return (c - w / 2, B[1], c + w / 2, B[1] + dp)
    if side == "N":
        return (c - w / 2, B[3] - dp, c + w / 2, B[3])
    if side == "W":
        return (B[0], c - w / 2, B[0] + dp, c + w / 2)
    return (B[2] - dp, c - w / 2, B[2], c + w / 2)


def front_rect(B, side, a0, a1, d0, d1):
    """Rect between along-coords a0..a1 and depths d0..d1 off `side` of B."""
    if side == "S":
        return (a0, B[1] + d0, a1, B[1] + d1)
    if side == "N":
        return (a0, B[3] - d1, a1, B[3] - d0)
    if side == "W":
        return (B[0] + d0, a0, B[0] + d1, a1)
    return (B[2] - d1, a0, B[2] - d0, a1)


def _positions(lo, hi, step, limit):
    if hi < lo - 1e-9:
        return []
    n = int((hi - lo) / step + 1e-9) + 1
    xs = [lo + i * step for i in range(n)]
    if xs[-1] < hi - 1e-6:
        xs.append(hi)
    if len(xs) > limit:
        idx = np.unique(np.linspace(0, len(xs) - 1, limit).round().astype(int))
        xs = [xs[i] for i in idx]
    return xs


# ------------------------------------------------------------------ baths
def _clear_options(B, side, a0, a1, dp, fixtures, R, parallel_only=False, within=None):
    """30x48 clear floors in front of a fixture spanning a0..a1 on `side`."""
    cw, cl = R["clear"]
    c = (a0 + a1) / 2
    lo, hi = _span(B, side)
    out = []
    shapes = [(cl, cw)] if parallel_only else [(cw, cl), (cl, cw)]
    for along, deep in shapes:
        if within:
            starts = [within[0], within[1] - along]
        else:
            starts = [c - along / 2, a0, a1 - along, c - along + 0.03, c - 0.03]
        for s in starts:
            s = min(max(s, lo), hi - along)
            if s > c + 1e-6 or s + along < c - 1e-6:
                continue
            if within and (s < within[0] - TOL or s + along > within[1] + TOL):
                continue
            r = front_rect(B, side, s, s + along, dp, dp + deep)
            if inside(r, B) and not any(ov(r, f) for f in fixtures):
                out.append(r)
    return out


def _wc_spacing_ok(B, side, c, dp, others, R):
    """WC centreline to obstructions within the WC's depth band."""
    lo, hi = _span(B, side)
    left, right = (c - lo, True), (hi - c, True)          # (distance, is wall/tub)
    band = front_rect(B, side, lo, hi, 0.0, dp)
    for kind, f, _ in others:
        if not ov(f, band):
            continue
        f0, f1 = (f[0], f[2]) if side in "NS" else (f[1], f[3])
        if f1 <= c + TOL:
            dd = c - f1
            if dd < left[0]:
                left = (dd, kind == "tub")
        elif f0 >= c - TOL:
            dd = f0 - c
            if dd < right[0]:
                right = (dd, kind == "tub")
        else:
            return False
    s, o = R["wc_side"] - TOL, R["wc_other"] - TOL
    return (left[0] >= s and left[1] and right[0] >= o) or (right[0] >= s and right[1] and left[0] >= o)


def bath_layouts(B, kind, R, limit=14):
    """Yield (fixtures, clears) for a rectangular bath B = (x0, y0, x1, y1)."""
    tl, td = R["tub"]
    ww, wd = R["wc"]
    lw, ld = R["lav"]
    step = R["bstep"]
    tubs = [None]
    if kind == "bath":
        tubs = []
        for side in "SNWE":
            lo, hi = _span(B, side)
            if hi - lo < tl - TOL:
                continue
            for c in sorted({lo + tl / 2, hi - tl / 2}):
                tubs.append(("tub", place(B, side, c, tl, td), side))
    for tub in tubs:
        fixed = [tub] if tub else []
        tub_clears = []
        if tub:
            lo_t, hi_t = (tub[1][0], tub[1][2]) if tub[2] in "NS" else (tub[1][1], tub[1][3])
            tub_clears = _clear_options(B, tub[2], lo_t, hi_t, td, [], R, parallel_only=True,
                                        within=(lo_t, hi_t))
            if not tub_clears:
                continue
        for ws in "SNWE":
            lo, hi = _span(B, ws)
            for c in _positions(lo + R["wc_other"], hi - R["wc_other"], step, limit):
                wc = ("wc", place(B, ws, c, ww, wd), ws)
                if not inside(wc[1], B) or any(ov(wc[1], f[1]) for f in fixed):
                    continue
                for ls in "SNWE":
                    lo2, hi2 = _span(B, ls)
                    for c2 in _positions(lo2 + lw / 2, hi2 - lw / 2, step, limit):
                        lav = ("lav", place(B, ls, c2, lw, ld), ls)
                        fx = fixed + [wc, lav]
                        if any(ov(lav[1], f[1]) for f in fixed + [wc]):
                            continue
                        if not _wc_spacing_ok(B, ws, c, wd, [f for f in fx if f is not wc], R):
                            continue
                        # clear floors may overlap each other and run under the lav (knee
                        # space); the tub's may hold the lav / WC (ANSI 1004.11.3.1.3)
                        hard = [f[1] for f in fixed] + [wc[1]]
                        wc_cl = _clear_options(B, ws, c - ww / 2, c + ww / 2, wd, [f[1] for f in fixed], R)
                        if not wc_cl:
                            continue
                        lav_cl = _clear_options(B, ls, c2 - lw / 2, c2 + lw / 2, ld, hard, R)
                        if not lav_cl:
                            continue
                        yield fx, tub_clears + wc_cl + lav_cl


# ------------------------------------------------------------------ doors
def _local_rect(H, u, n, s0, s1, q0, q1):
    pts = [H + u * s + n * q for s in (s0, s1) for q in (q0, q1)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _arc_hits(H, u, n, w, rect):
    """Does the quarter disc (hinge H, leaf from u to n, radius w) hit rect?"""
    pts = [np.array([x, y]) - H for x in (rect[0], rect[2]) for y in (rect[1], rect[3])]
    ss = [float(p @ u) for p in pts]
    qs = [float(p @ n) for p in pts]
    s0, s1 = max(min(ss), 0.0), min(max(ss), w)
    q0, q1 = max(min(qs), 0.0), min(max(qs), w)
    if s0 >= s1 - TOL or q0 >= q1 - TOL:
        return False
    return math.hypot(s0, q0) < w - TOL


def sector(H, u, n, w, k=12):
    th = np.linspace(0, math.pi / 2, k)
    return Polygon([tuple(H)] + [tuple(H + (u * math.cos(t) + n * math.sin(t)) * w) for t in th])


def door_configs(seg, w, t, R, at=0.5, pocket=False, margin=None, limit=48):
    """Candidate door placements on wall centreline seg (a, b), nearest the
    authored position first."""
    a, b = np.asarray(seg[0], float), np.asarray(seg[1], float)
    Lseg = float(np.linalg.norm(b - a))
    d = (b - a) / Lseg
    nrm = np.array([-d[1], d[0]])
    m = (margin if margin is not None else 0.1) + w / 2
    if Lseg < 2 * m - 1e-6:
        return []
    s_auth = min(max(at * Lseg, m), Lseg - m)
    ss = sorted(_positions(m, Lseg - m, R["dstep"], 2000), key=lambda s: abs(s - s_auth))[:limit]
    out = []
    for s in ss:
        c = a + d * s
        for hs in (-1, 1):                       # hinge toward a or toward b
            u = d * -hs                          # hinge -> latch
            H = c - u * w / 2
            for side in (1, -1):
                out.append(dict(c=c, u=u, H=H, n=nrm * side, w=w, t=t, kind="swing", s=s, dist=abs(s - s_auth)))
        if pocket and (s - 1.5 * w >= -0.05 * w or s + 1.5 * w <= Lseg + 0.05 * w):
            out.append(dict(c=c, u=d, H=c - d * w / 2, n=nrm, w=w, t=t, kind="pocket", s=s,
                            dist=abs(s - s_auth)))
    return out


def side_ok(cfg, tester, role, toward):
    """Maneuvering clearance on one side. role: pull | push | pocket;
    toward: +1 = the cfg['n'] side, -1 = the other side."""
    H, u, n, w, t = cfg["H"], cfg["u"], cfg["n"] * toward, cfg["w"], cfg["t"]
    if role == "pocket":
        opts = [(0.0, w, 48 * IN), (-22 * IN, w, 42 * IN), (0.0, w + 22 * IN, 42 * IN)]
        return any(tester(_local_rect(H, u, n, s0, s1, t / 2, t / 2 + dep)) for s0, s1, dep in opts)
    rows = cfg["_R"][role]
    return any(tester(_local_rect(H, u, n, -bh, w + bl, t / 2, t / 2 + dep)) for _, dep, bh, bl in rows)


def door_ok(cfg, tester_swing, tester_other, R, arc_tester=None):
    """Check a door config. tester_*(rect) -> bool says whether an axis-aligned
    rect (m) is clear floor on that side (swing side = cfg['n']). -> (ok, why)"""
    cfg["_R"] = R
    if cfg["kind"] == "pocket":
        if not side_ok(cfg, tester_swing, "pocket", 1) or not side_ok(cfg, tester_other, "pocket", -1):
            return False, "pocket clearance"
        return True, ""
    if arc_tester is not None and not arc_tester(cfg["H"] + cfg["n"] * cfg["t"] / 2, cfg["u"], cfg["n"], cfg["w"]):
        return False, "swing blocked"
    if not side_ok(cfg, tester_swing, "pull", 1):
        return False, "pull side"
    if not side_ok(cfg, tester_other, "push", -1):
        return False, "push side"
    return True, ""


def poly_tester(poly):
    if poly is None or poly.is_empty:
        return lambda r: False
    P = prepared.prep(poly.buffer(0.02, join_style=2))
    cache = {}

    def f(r):
        k = tuple(round(v, 3) for v in r)
        if k not in cache:
            cache[k] = P.contains(sbox(*r))
        return cache[k]
    return f


# ------------------------------------------------------------------ kitchens
def _edges(poly):
    poly = poly.simplify(0.05)
    c = list(poly.exterior.coords)
    if poly.exterior.is_ccw is False:
        c = c[::-1]
    for i in range(len(c) - 1):
        a, b = np.array(c[i]), np.array(c[i + 1])
        Ls = float(np.linalg.norm(b - a))
        if Ls < 0.3:
            continue
        d = (b - a) / Ls
        yield a, b, d, np.array([-d[1], d[0]]), Ls   # ccw ring: left normal points inward


def _strip(a, d, n, s0, s1, dep):
    p0, p1 = a + d * s0, a + d * s1
    return Polygon([tuple(p0), tuple(p1), tuple(p1 + n * dep), tuple(p0 + n * dep)])


def kitchen_runs(net, open_other, blocks, R):
    """Counter runs along the kitchen's edges. open_other: union of same-unit
    open rooms (not the kitchen). blocks: [(LineString-ish centre, half_width)]
    door / slider spans along walls. Returns run dicts."""
    runs = []
    cd = R["cd"]
    for a, b, d, n, Ls in _edges(net):
        mid = (a + b) / 2
        is_open = open_other is not None and open_other.buffer(0.05).contains(Point(*(mid - n * 0.12)))
        # blocked intervals
        iv = []
        for (p, hw) in blocks:
            q = np.asarray(p) - a
            s = float(q @ d)
            if abs(float(q @ n)) < 0.45 and -hw < s < Ls + hw:
                iv.append((s - hw, s + hw))
        iv.sort()
        free, cur = [], 0.0
        for s0, s1 in iv:
            if s0 > cur:
                free.append((cur, s0))
            cur = max(cur, s1)
        if cur < Ls:
            free.append((cur, Ls))
        for s0, s1 in free:
            if s1 - s0 < 0.6:
                continue
            if is_open:
                # peninsula: from either end, leaving a passage at the other
                for keep_a in (True, False):
                    if s1 - s0 - R["pgap"] < 1.2:
                        continue
                    t0, t1 = (s0, s1 - R["pgap"]) if keep_a else (s0 + R["pgap"], s1)
                    runs.append(dict(a=a, d=d, n=n, s0=t0, s1=t1, open=True,
                                     strip=_strip(a, d, n, t0, t1, cd)))
            else:
                runs.append(dict(a=a, d=d, n=n, s0=s0, s1=s1, open=False, strip=_strip(a, d, n, s0, s1, cd)))
    return runs


def _end_pts(r):
    return r["a"] + r["d"] * r["s0"], r["a"] + r["d"] * r["s1"]


def _adjacent(r1, r2):
    if abs(float(r1["d"] @ r2["d"])) < 0.95:
        e1, e2 = _end_pts(r1), _end_pts(r2)
        return any(np.linalg.norm(p - q) < 0.2 for p in e1 for q in e2)
    return False


def _opposite(r1, r2):
    if float(r1["d"] @ r2["d"]) < -0.9 or float(r1["d"] @ r2["d"]) > 0.9:
        if float(r1["n"] @ r2["n"]) < -0.9:
            gap = float((r2["a"] - r1["a"]) @ r1["n"])
            # overlap along the run direction
            p = [float((x - r1["a"]) @ r1["d"]) for x in _end_pts(r2)]
            o = min(r1["s1"], max(p)) - max(r1["s0"], min(p))
            return gap, o
    return None, 0


def kitchen_layouts(runs, R):
    walls = [r for r in runs if not r["open"]]
    out = [("one-wall", [r]) for r in walls]
    for i, r1 in enumerate(runs):
        for r2 in runs[i + 1:]:
            if r1["open"] and r2["open"]:
                continue
            if _adjacent(r1, r2):
                out.append(("L" if not (r1["open"] or r2["open"]) else "L+peninsula", [r1, r2]))
            else:
                gap, o = _opposite(r1, r2)
                if gap is not None and o > 1.0 and not (r1["open"] and r2["open"]):
                    out.append(("galley", [r1, r2]))
    n = len(runs)
    for j, r2 in enumerate(runs):
        if r2["open"]:
            continue
        for i in range(n):
            for k in range(i + 1, n):
                if j in (i, k):
                    continue
                r1, r3 = runs[i], runs[k]
                if not (_adjacent(r1, r2) and _adjacent(r2, r3)) or _adjacent(r1, r3):
                    continue
                if r1["open"] and r3["open"]:
                    continue
                out.append(("U", [r1, r2, r3]))
    return out


def _place_appliances(lay, R, free_space):
    """fridge at a free end of a wall run, range with landings, sink.
    Returns (items, lf) or None."""
    kind, rs = lay
    cd = R["cd"]
    fw, fdp = R["fridge"]
    strips = unary_union([r["strip"] for r in rs])
    total = strips.area / cd
    # corner squares: positions along each run that fall inside another run's strip
    def busy(r, s0, s1):
        seg = _strip(r["a"], r["d"], r["n"], s0 + 0.01, s1 - 0.01, cd * 0.5)
        return any(seg.intersects(o["strip"]) for o in rs if o is not r)
    best = None
    ends = []
    for r in rs:
        if r["open"]:
            continue
        for at_start in (True, False):
            s0, s1 = (r["s0"], r["s0"] + fw) if at_start else (r["s1"] - fw, r["s1"])
            if s1 - s0 > r["s1"] - r["s0"] or busy(r, s0, s1):
                continue
            ends.append((r, s0, s1))
    for (fr, f0, f1) in ends or [(None, 0, 0)]:
        for rr in rs:
            if rr["open"]:
                continue
            lo, hi = rr["s0"], rr["s1"]
            if rr is fr:
                lo, hi = (f1, hi) if f0 <= rr["s0"] + 1e-6 else (lo, f0)
            # corners are not landings
            occ = [(o0, o1) for o0, o1 in _corner_spans(rr, rs, cd)]
            for s in _positions(lo + R["land_r2"], hi - R["range"] - R["land_r2"], 0.0762, 60):
                g0, g1 = s, s + R["range"]
                if any(g0 < o1 - 0.01 and o0 + 0.01 < g1 for o0, o1 in occ):
                    continue
                left = _free_len(rr, lo, g0, occ, toward=-1)
                right = _free_len(rr, g1, hi, occ, toward=1)
                if max(left, right) < R["land_r"] - 0.01 or min(left, right) < R["land_r2"] - 0.01:
                    continue
                lf = total - (f1 - f0 if fr is not None else 0) - R["range"]
                cand = (lf, fr, f0, f1, rr, g0, g1)
                if best is None or (fr is not None and best[1] is None):
                    best = cand
                break
            if best is not None and best[1] is not None:
                break
        if best is not None and best[1] is not None:
            break
    if best is None:
        return None
    lf, fr, f0, f1, rr, g0, g1 = best
    items = []
    fridge = _strip(fr["a"], fr["d"], fr["n"], f0, f1, fdp) if fr is not None else None
    rng = _strip(rr["a"], rr["d"], rr["n"], g0, g1, cd)
    counters = strips.difference(fridge) if fridge is not None else strips
    # sink: longest free stretch on the longest run, away from the range
    sink = None
    for r in sorted(rs, key=lambda r: -(r["s1"] - r["s0"])):
        for s in _positions(r["s0"] + 0.3, r["s1"] - R["sink"] - 0.3, 0.0762, 80):
            cand = _strip(r["a"], r["d"], r["n"], s + 0.02, s + R["sink"] - 0.02, cd * 0.9)
            if cand.intersects(rng.buffer(0.25)) or (fridge is not None and cand.intersects(fridge.buffer(0.3))):
                continue
            if any(cand.intersects(o["strip"]) for o in rs if o is not r):
                continue
            sink = cand
            break
        if sink is not None:
            break
    items.append(("counter", counters))
    if fridge is not None:
        items.append(("fridge", fridge))
    items.append(("range", rng))
    if sink is not None:
        items.append(("sink", sink))
    return items, lf, fridge is not None


def _corner_spans(r, rs, cd):
    out = []
    for o in rs:
        if o is r:
            continue
        inter = r["strip"].intersection(o["strip"])
        if inter.area > 1e-4:
            xs = [float((np.array(p) - r["a"]) @ r["d"]) for p in inter.exterior.coords]
            out.append((min(xs), max(xs)))
    return out


def _free_len(r, s0, s1, occ, toward):
    """Free counter length between s0..s1 measured from the range outward."""
    if s1 <= s0:
        return 0.0
    if toward > 0:
        stop = min([o0 for o0, o1 in occ if o0 >= s0 - 0.01] + [s1])
        return max(0.0, stop - s0)
    stop = max([o1 for o0, o1 in occ if o1 <= s1 + 0.01] + [s0])
    return max(0.0, s1 - stop)


def fit_kitchen(net, open_union, open_other, blocks, nbr, R, accessible=False, obstacles=None):
    """Best kitchen layout. Returns dict(items, lf, need, ok, layout, notes)."""
    need = min_lf(R, nbr)
    runs = kitchen_runs(net, open_other, blocks, R)
    lays = kitchen_layouts(runs, R)
    cands = []
    space = open_union if open_union is not None else net
    for lay in lays:
        kind, rs = lay
        placed = _place_appliances(lay, R, space)
        if placed is None:
            continue
        items, lf, has_fridge = placed
        # aisles: 40" (60" U in 2A) in front of each run, clear of the other runs
        aisle = R["aisle_u2a"] if (accessible and kind == "U") else R["aisle"]
        fridge_g = next((g for k, g in items if k == "fridge"), None)
        aisle_ok = True
        for r in rs:
            solid = unary_union([o["strip"] for o in rs if o is not r] + (obstacles or []) +
                                ([fridge_g] if fridge_g is not None and not fridge_g.intersects(r["strip"]) else []))
            front = _strip(r["a"], r["d"], r["n"], r["s0"] + R["cd"], r["s1"] - R["cd"], R["cd"] + aisle) \
                if len(rs) > 1 else _strip(r["a"], r["d"], r["n"], r["s0"], r["s1"], R["cd"] + aisle)
            front = front.difference(r["strip"])
            if front.is_empty:
                continue
            if front.difference(space.buffer(0.03)).area > 0.03 or front.intersection(solid).area > 0.03:
                aisle_ok = False
                break
        ok = lf >= need - 0.03 and aisle_ok and has_fridge
        rank = (not ok, len(rs) + (1 if "peninsula" in kind else 0), -lf)
        cands.append((rank, dict(items=items, lf=lf, need=need, ok=ok, layout=kind, aisle=aisle_ok,
                                 fridge=has_fridge)))
    if not cands:
        return dict(items=[], lf=0.0, need=need, ok=False, layout="none", aisle=False, fridge=False)
    cands.sort(key=lambda c: c[0])
    return cands[0][1]


# ------------------------------------------------------------------ bath + door
def fit_bath(B, kind, doors, testers_other, R, accessible=False, net=None):
    """Joint search: fixture layout + door config(s) for a rectangular bath.
    doors: [(door_dict, seg, w, t, at, _)]. Door configs are first filtered on
    the side away from the bath (layout-independent), then each fixture
    layout is tried against the survivors. -> ((fixtures, clears), [(cfg, ok, why)])"""
    layouts = []
    for fx, cl in bath_layouts(B, kind, R):
        layouts.append((fx, cl))
        if len(layouts) >= 1500:
            break
    if not layouts:
        return None, [(None, False, "fixtures do not fit")] * len(doors)
    pre = []
    for (dd, seg, w, t, at, _), tst in zip(doors, testers_other):
        keep = []
        for cfg in door_configs(seg, w, t, R, at, pocket=True):
            cfg["_R"] = R
            cfg["into_bath"] = inside(_local_rect(cfg["H"], cfg["u"], cfg["n"], 0.05, w - 0.05,
                                                  t / 2 + 0.02, t / 2 + 0.1), B)
            if cfg["kind"] == "pocket":
                ok = side_ok(cfg, tst, "pocket", -1 if cfg["into_bath"] else 1)
            elif cfg["into_bath"]:
                ok = side_ok(cfg, tst, "push", -1)
            else:
                Hf = cfg["H"] + cfg["n"] * t / 2
                ok = tst(_local_rect(Hf, cfg["u"], cfg["n"], 0, w, 0, w)) and side_ok(cfg, tst, "pull", 1)
            if ok:
                keep.append(cfg)
        pre.append(keep)
    turn = R["turn"]
    netp = net if net is not None else sbox(*B)
    best = None
    for fx, cl in layouts:
        rects = [f[1] for f in fx]
        hard = [f[1] for f in fx if f[0] != "lav"]
        if accessible:
            free = netp.difference(unary_union([sbox(*r) for r in rects]))
            if free.buffer(-turn / 2 + 0.01).is_empty:
                continue

        def t_bath(r, hard=hard):
            return inside(r, B) and not any(ov(r, f) for f in hard)

        res = []
        for keep in pre:
            found = None
            for cfg in keep:
                w, t = cfg["w"], cfg["t"]
                if cfg["kind"] == "pocket":
                    ok = side_ok(cfg, t_bath, "pocket", 1 if cfg["into_bath"] else -1)
                elif cfg["into_bath"]:
                    Hf = cfg["H"] + cfg["n"] * t / 2
                    ok = (inside(_local_rect(Hf, cfg["u"], cfg["n"], 0, w, 0, w), B)
                          and not any(_arc_hits(Hf, cfg["u"], cfg["n"], w, f) for f in rects)
                          and side_ok(cfg, t_bath, "pull", 1)
                          and any(not _arc_hits(Hf, cfg["u"], cfg["n"], w, c) for c in cl))
                else:
                    ok = side_ok(cfg, t_bath, "push", -1)
                if ok:
                    found = cfg
                    break
            res.append(found)
        score = sum(10 if c is None else (3 if c["kind"] == "pocket" else 0) + c["dist"] for c in res)
        if best is None or score < best[0]:
            best = (score, fx, cl, res)
        if score < 0.5 or (best[0] < 10 and len(layouts) > 300 and score == best[0]):
            break
    if best is None:
        return None, [(None, False, "no layout with turning circle")] * len(doors)
    _, fx, cl, res = best
    why = lambda k: "" if res[k] is not None else ("no compliant door (outside clearance)" if not pre[k]
                                                   else "no compliant door (inside clearance)")
    return (fx, cl), [(c, c is not None, why(k)) for k, c in enumerate(res)]
