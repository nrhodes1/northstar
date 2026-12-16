"""Parametric unit templates for the option study (D-039).

Every template returns {storey: unit_dict} in the spec/units format (rooms in
feet, drawing frame). Band lines come from spec/options.yaml; the bar is laid
out north -> south as bedroom band | 4' hall | wet/entry band on the porch.
Templates take a few layout parameters (`VARIANTS`) that the study searches;
fixtures, kitchens and door swings are then fitted by northstar.fit.
"""
from __future__ import annotations

from shapely.geometry import box
from shapely.ops import unary_union


class Bands:
    def __init__(self, opts, st, dy):
        b = opts["bands"]
        self.st, self.dy = st, dy
        self.yN = b["y_north"]
        self.yB = b[st]["bed"]
        self.yH = b[st]["hall"]
        self.yC = b["y_c"]
        self.nx = (b.get("notch_x") or {}).get(st, -5.0)
        self.cd = opts.get("closet_depth", 2.4)
        self.dz = opts.get("door_zone", 4.75)
        self.jog = opts["courtyard"]["jog_x"]

    @property
    def yD(self):
        return self.yC - self.dy


def R(id_, type_, x0, x1, y0, y1, **kw):
    d = {"id": id_, "type": type_, "rect": [round(min(x0, x1), 3), round(max(x0, x1), 3),
                                            round(max(y0, y1), 3), round(min(y0, y1), 3)]}
    d.update(kw)
    return d


def SB(B, id_, type_, x0, x1, ytop, **kw):
    """A room from ytop down to the porch wall: deep (dy) where the porch face
    moved (x in 23..jog), else the original face line."""
    x0, x1 = min(x0, x1), max(x0, x1)
    g = box(x0, B.yC, x1, ytop)
    lo, hi = max(x0, 23.0), min(x1, B.jog)
    if B.dy > 0 and hi > lo:
        if lo <= x0 + 1e-6 and hi >= x1 - 1e-6:
            return R(id_, type_, x0, x1, ytop, B.yD, **kw)
        g = unary_union([g, box(lo, B.yD, hi, B.yC)]).simplify(0.002)
    if g.geom_type != "Polygon" or len(g.exterior.coords) <= 5:
        b = g.bounds
        return R(id_, type_, b[0], b[2], b[3], b[1], **kw)
    d = {"id": id_, "type": type_, "poly": [[round(x, 3), round(y, 3)] for x, y in list(g.exterior.coords)[:-1]]}
    d.update(kw)
    return d


def unit(uid, nbr, rooms, typ=None, **kw):
    nbr = int(nbr)
    u = {"id": uid, "type": typ or (f"{nbr}BR" if nbr else "Studio"), "bedrooms": nbr, "rooms": rooms}
    u.update({k: v for k, v in kw.items() if v is not None})
    return u


def _bedrooms(B, xs, live_east, door_to="H", first_primary=True, closet_min=4.0):
    """Bedrooms between consecutive xs (west -> east); closet on the side away
    from the living end, the door zone toward it."""
    out = []
    n = len(xs) - 1
    order = range(n) if live_east else range(n - 1, -1, -1)
    for k, i in enumerate(order):
        a, b = xs[i], xs[i + 1]
        t = "bedroom_primary" if (k == 0 and first_primary) else "bedroom"
        cw = (b - a) - B.dz
        rid = f"BR{k + 1}"
        out.append(R(rid, t, a, b, B.yN, B.yB, door={"to": door_to}, bed="N"))
        if cw >= closet_min:
            ca, cb = (a, a + cw) if live_east else (b - cw, b)
            if live_east and ca < B.nx + 1.0:          # west balcony notch: closet starts past it
                ca = B.nx + 1.0
                cb = max(cb, min(ca + closet_min + 0.75, b - 3.5))
            out.append(R(f"CL{k + 1}", "closet", ca, cb, B.yB + B.cd, B.yB, door={"to": rid}))
    return out


# =========================================================================
# bar flat: bedrooms | (dining) | living along the bar, wet core + entry on
# the porch, kitchen under the living room
# =========================================================================
def bar_flat(uid, B, x0, x1, nbr, live="E", bath_w=8.5, k_mode="S", bed_w=None, s_lo=None,
             entry="before_k", acc=None, entry_w=5.5):
    east = live == "E"
    W = x1 - x0
    X = (lambda u: x0 + u) if east else (lambda u: x1 - u)
    bed_ws = bed_w or {1: [10.5], 2: [11.5, 10.5], 3: [11.5, 10.5, 10.5], 4: [11.5, 10.5, 10.5, 10.5]}[nbr]
    ub = sum(bed_ws)
    dn = 10.75 if nbr >= 3 else 0.0
    ul = ub + dn
    if W - ul < 12.4:
        return None
    rooms = []
    us = [0.0]
    for w in bed_ws:
        us.append(us[-1] + w)
    xs = sorted(X(u) for u in us)
    rooms += _bedrooms(B, xs, east)
    s0 = 0.0 if s_lo is None else s_lo
    hall_lo = s0 if s_lo is not None else 0.0
    # west / east balcony notch: a hall nook at the slider
    if s_lo is not None:
        rooms.append(R("H3", "hall", X(0), X(s0), B.yH, B.yC))
    rooms.append(R("H", "hall", X(max(0.0, hall_lo - 4.0) if s_lo is not None else 0.0), X(ul), B.yB, B.yH))
    if dn:
        rooms.append(R("DN", "dining", X(ub), X(ul), B.yN, B.yB))
    liv_t = "living" if nbr >= 3 else "living_dining"
    if k_mode == "S":
        rooms.append(R("LV", liv_t, X(ul), X(W), B.yN, B.yH))
        ky = B.yH
    else:
        rooms.append(R("LV", liv_t, X(ul), X(W), B.yN, B.yB))
        ky = B.yB
    # wet band
    k1 = W
    if entry == "before_k":
        e0, e1 = ul - entry_w, ul
        k0 = ul
        s_end = e0
    elif entry == "k_start":
        e0, e1 = ul, ul + entry_w
        k0 = e1
        s_end = ul
    else:                      # k_end: entry by the far party wall
        e0, e1 = W - entry_w, W
        k0, k1 = ul, W - entry_w
        s_end = ul
    ex = sorted((X(e0), X(e1)))
    if ex[0] < 23.6 or ex[1] > 68.6:
        return None             # the entrance has to be on the porch face
    rooms.append(SB(B, "EN", "entry", X(e0), X(e1), B.yH if entry == "before_k" else ky,
                    entry={"at": [round((ex[0] + ex[1]) / 2, 2), round(B.yD - 1.6, 2)]}))
    rooms.append(SB(B, "K", "kitchen", X(k0), X(k1), ky))
    seq = [("BA", "bath", bath_w, "H")]
    if nbr >= 4:
        seq.append(("BA2", "bath", 8.0, "H"))
    elif nbr >= 3:
        seq.append(("HB", "half_bath", 5.5, "H"))
    seq.append(("WD", "laundry", 3.5, "H"))
    need = sum(s[2] for s in seq)
    room_ = s_end - s0
    if room_ < need - 0.01 and nbr <= 1:
        seq = [x for x in seq if x[0] != "WD"]          # 1BR: stacked W/D goes in the kitchen
        need = sum(s[2] for s in seq)
    if room_ < need - 0.01:
        return None
    left = room_ - need
    if left >= 3.0:
        seq.append(("CO", "coat", min(3.5, left), "EN" if entry == "before_k" else "H"))
        left -= min(3.5, left)
    if left >= 2.5:
        seq.insert(0, ("LIN", "linen", left, "H"))
        left = 0
    u = s0 + left
    for rid, t, w, to in seq:
        kw = {"door": {"to": to}}
        rooms.append(SB(B, rid, t, X(u), X(u + w), B.yH, **kw))
        u += w
    return unit(uid, nbr, rooms, accessible=acc)


# =========================================================================
# wing flats: bedrooms in the bar, living/kitchen in the wing
# =========================================================================
def west_flat(uid, B, bath_w=9.5, k_pos="east", acc=None):
    """2BR: bar x -5..23 + NW wing, entered from the gallery on the wing face."""
    nx = B.nx
    rooms = [
        R("BR2", "bedroom", -5, 11.5, B.yN, B.yB, door={"to": "H"}, bed="N"),
        R("CL2", "closet", nx + 0.2, 11.5 - B.dz, B.yB + B.cd, B.yB, door={"to": "BR2"}),
        R("BR1", "bedroom_primary", 11.5, 23, B.yN, B.yB, door={"to": "H"}, bed="N"),
        R("CL1", "closet", 11.5 + B.dz, 23, B.yB + B.cd, B.yB, door={"to": "BR1"}),
        R("H", "hall", nx, 23, B.yB, B.yH),
        R("H3", "hall", -5, 3.5, B.yH, B.yC),
        R("WD", "laundry", 3.5, 7.5, B.yH, B.yC, door={"to": "H"}),
        R("BA", "bath", 7.5, 7.5 + bath_w, B.yH, B.yC, door={"to": "H"}),
    ]
    xw = 7.5 + bath_w
    if 19.0 - xw >= 2.5:
        rooms.append(R("LIN", "linen", xw, 19.0, B.yH, B.yC, door={"to": "H"}))
    rooms.append(R("H2", "hall", min(xw, 19.0), 23, B.yH, B.yC))
    rooms.append(R("EN", "entry", 15, 23, B.yC, -31.5, entry={"at": [22.0, -29.0]}))
    if k_pos == "east":
        rooms += [R("K", "kitchen", 15, 23, -31.5, -48), R("LV", "living_dining", -5, 15, B.yC, -48)]
    elif k_pos == "north":
        rooms += [R("K", "kitchen", 1, 15, B.yC, -32.5),
                  {"id": "LV", "type": "living_dining",
                   "poly": [[-5, B.yC], [1, B.yC], [1, -32.5], [15, -32.5], [15, -31.5], [23, -31.5], [23, -48],
                            [-5, -48]]}]
    else:   # west
        rooms += [R("K", "kitchen", -5, 4.5, B.yC, -37),
                  {"id": "LV", "type": "living_dining",
                   "poly": [[4.5, B.yC], [15, B.yC], [15, -31.5], [23, -31.5], [23, -48], [-5, -48], [-5, -37],
                            [4.5, -37]]}]
    return unit(uid, 2, rooms, accessible=acc)


def east_flat(uid, B, bath_w=8.0, k_pos="north", acc=None):
    """2BR: bar x 69..95 + SE wing, entered from the gallery on the wing face."""
    rooms = [
        R("BR1", "bedroom_primary", 69, 80.0, B.yN, B.yB, door={"to": "H"}, bed="N"),
        R("CL1", "closet", 69, 80.0 - B.dz, B.yB + B.cd, B.yB, door={"to": "BR1"}),
        R("BR2", "bedroom", 80.0, 96, B.yN, B.yB, door={"to": "H", "at": 0.6}, bed="N"),
        R("CL2", "closet", 80.0, 84.25, B.yB + B.cd, B.yB, door={"to": "BR2"}),
        R("H", "hall", 69, 96, B.yB, B.yH),
        R("H2", "hall", 69, 73, B.yH, B.yC),
        R("BA", "bath", 73, 73 + bath_w, B.yH, min(B.yC, B.yH - 6.25), door={"to": "H"}),
    ]
    xw = 73 + bath_w
    rooms.append(R("WD", "laundry", xw, xw + 3.5, B.yH, B.yC, door={"to": "H"}))
    if 88.0 - (xw + 3.5) >= 2.5:
        rooms.append(R("LIN", "linen", xw + 3.5, 88.0, B.yH, B.yC, door={"to": "H"}))
    rooms.append(R("H4", "hall", 88.0, 96, B.yH, B.yC))
    rooms.append(R("EN", "entry", 69, 76, B.yC, -31.0, entry={"at": [70.0, -28.5]}))
    if k_pos == "north":
        rooms += [R("K", "kitchen", 76, 89, B.yC, -32.0),
                  {"id": "LV", "type": "living_dining",
                   "poly": [[69, -31.0], [76, -31.0], [76, -32.0], [89, -32.0], [89, B.yC], [100, B.yC], [100, -48],
                            [69, -48]]}]
    else:   # east (along the slanted east face)
        rooms += [R("K", "kitchen", 88, 100, B.yC, -36.5),
                  {"id": "LV", "type": "living_dining",
                   "poly": [[76, B.yC], [88, B.yC], [88, -36.5], [100, -36.5], [100, -48], [69, -48], [69, -31.0],
                            [76, -31.0]]}]
    return unit(uid, 2, rooms, accessible=acc)


# =========================================================================
# duplexes (lower on L3, upper in an L4 bar)
# =========================================================================
def dnw(uid, B3, B4, nbr=4, k_pos="west", k_x=4.5):
    """NW wing duplex: L3 wing = living + kitchen + stair; L4 bar_nw (bar +
    wing) = bedrooms + baths (the 1/2 bath sits upstairs so the entry and
    living room keep their width)."""
    yC, yS = B3.yC, -28.4
    liv = "living" if nbr >= 3 else "living_dining"
    lower = [
        R("PAN", "storage", -5, 1.5, yC, yS, door={"to": "LV"}),
        R("ST", "stair", 1.5, 14, yC, yS, up="W", risers=16),
        R("EN", "entry", 14, 23, yC, -32.0, entry={"at": [22.0, -29.5]}),
    ]
    if k_pos == "west":
        lower += [R("K", "kitchen", -5, k_x, yS, -48),
                  {"id": "LV", "type": liv,
                   "poly": [[k_x, yS], [14, yS], [14, -32.0], [23, -32.0], [23, -48], [k_x, -48]]}]
    else:
        lower += [R("K", "kitchen", 12, 23, -32.0, -48),
                  {"id": "LV", "type": liv,
                   "poly": [[-5, yS], [14, yS], [14, -32.0], [12, -32.0], [12, -48], [-5, -48]]}]
    yB, yH = B4.yB, B4.yH
    up = [
        R("BR1", "bedroom_primary", -5, 11.5, B4.yN, yB, door={"to": "H"}, bed="N"),
        R("CL1", "closet", 1.0, 11.5 - B4.dz, yB + B4.cd, yB, door={"to": "BR1"}),
        R("BR2", "bedroom", 11.5, 23, B4.yN, yB, door={"to": "H"}, bed="N"),
        R("CL2", "closet", 11.5 + B4.dz, 23, yB + B4.cd, yB, door={"to": "BR2"}),
        R("H", "hall", -5, 23, yB, yH),
        R("LND", "hall", -5, 1.5, B4.yC, yS),
        R("ST", "stair", 1.5, 14, B4.yC, yS, opening=True),
        R("H3", "hall", -5, 1.0, yH, B4.yC),
        {"id": "H2", "type": "hall", "poly": [[19, yH], [23, yH], [23, yS], [17.5, yS], [17.5, B4.yC], [19, B4.yC]]},
        R("WD", "laundry", 14, 17.5, B4.yC, yS, door={"to": "H2"}),
    ]
    if nbr >= 4:
        up += [R("BA1", "bath", 1.0, 10.0, yH, B4.yC, door={"to": "H"}),
               R("BA2", "bath", 10.0, 19, yH, B4.yC, door={"to": "H"}),
               R("BR3", "bedroom", 8.5, 23, yS, -48, door={"to": "H2"}, bed="S"),
               R("BR4", "bedroom", -5, 8.5, yS, -48, door={"to": "LND"}, bed="E")]
    else:
        up += [R("BA1", "bath", 1.0, 10.0, yH, B4.yC, door={"to": "H"}),
               R("HB", "half_bath", 10.0, 15.5, yH, B4.yC, door={"to": "H"}),
               R("LIN", "linen", 15.5, 19, yH, B4.yC, door={"to": "H"}),
               R("BR3", "bedroom", -5, 23, yS, -48, door={"to": "H2"}, bed="S")]
    tag = f"{nbr}BR duplex"
    return {"L3": unit(uid + "A", nbr, lower, typ=tag, duplex=uid),
            "L4": unit(uid + "B", nbr, up, typ=tag, duplex=uid)}


def dc(uid, B3, B4, k_w=7.6):
    """Centre duplex under L4 bar_center (x 34.5..57.5). A U-stair (two 3'
    flights, landing on the porch wall) at the east end keeps the porch band
    free for 1/2 bath + entry below and the full bath above; living/dining
    takes the west 15', kitchen over the stair foot on the party wall."""
    x0, x1 = 34.5, 57.5
    sx0, sx1 = 49.9, 55.9                       # inside L4 bar_center (55.9)
    yD3, yD4 = B3.yD, B4.yD
    run = 7 * 10 / 12.0                         # 8 risers per flight
    top3 = yD3 + 3.0 + run
    top4 = yD4 + 3.0 + run
    xm = x1 - k_w
    lower = [{"id": "LV", "type": "living_dining",
              "poly": [[x0, B3.yN], [xm, B3.yN], [xm, top3 + 3.5], [sx0, top3 + 3.5], [sx0, B3.yH], [x0, B3.yH]]},
             R("K", "kitchen", xm, x1, B3.yN, top3 + 3.5),
             R("H2", "hall", sx0, x1, top3 + 3.5, top3),
             R("ST1", "stair", sx0 + 3.0, sx1, top3, yD3 + 3.0, up="S", risers=8),
             R("LND", "stair", sx0, sx1, yD3 + 3.0, yD3, landing=8),
             R("ST2", "stair", sx0, sx0 + 3.0, yD3 + 3.0, top3, up="N", risers=8, **{"from": 8}),
             R("STO", "storage", sx1, x1, top3, yD3),
             SB(B3, "CO", "storage", x0, 38.9, B3.yH, door={"to": "LV"}),
             SB(B3, "HB", "half_bath", 38.9, 44.4, B3.yH, door={"to": "EN"}),
             SB(B3, "EN", "entry", 44.4, xm, B3.yH, entry={"at": [47.1, round(yD3 - 1.6, 2)]})]
    yB4 = max(B4.yB, top4 + 3.25)               # top landing in front of BR2
    up = [R("BR1", "bedroom_primary", x0, 45.5, B4.yN, B4.yB, door={"to": "H"}, bed="N"),
          R("CL1", "closet", x0, 45.5 - B4.dz, B4.yB + B4.cd, B4.yB, door={"to": "BR1"}),
          R("BR2", "bedroom", 45.5, x1, B4.yN, yB4, door={"to": "H", "at": 0.2}, bed="N"),
          R("CL2", "closet", 45.5 + B4.dz, x1, yB4 + B4.cd, yB4, door={"to": "BR2"}),
          {"id": "H", "type": "hall", "poly": [[x0, B4.yB], [45.5, B4.yB], [45.5, yB4], [x1, yB4], [x1, top4],
                                               [sx0, top4], [sx0, B4.yH], [x0, B4.yH]]},
          R("OP", "stair", sx0, x1, top4, yD4, opening=True),
          SB(B4, "WD", "laundry", x0, 41.4, B4.yH, door={"to": "H"}),
          SB(B4, "BA", "bath", 41.4, sx0, B4.yH, door={"to": "H"})]
    return {"L3": unit(uid + "A", 2, lower, typ="2BR duplex", duplex=uid),
            "L4": unit(uid + "B", 2, up, typ="2BR duplex", duplex=uid)}


DSE_ST = (70.5, 74.5, 84.5, -21.27)      # x of the first flight, landing, top; north edge of the run


def dse(uid, B3, B4, bath_w=8.0, k_pos="east"):
    """SE wing duplex (L3 wing + a turning stair in the bar's wet band, up
    into L4 bar_se: 2 bedrooms + bath)."""
    yC = B3.yC
    xa, xb, xc, yt = DSE_ST
    lower = [
        R("ST1", "stair", xa, xb, yC, -27.6, up="N", risers=4),
        R("LND", "stair", xa, xb, yt, yC, landing=4),
        R("ST2", "stair", xb, xc, yt, yC, up="E", risers=12, **{"from": 4}),
        R("EN", "entry", 69, 77, -27.6, -31.5, entry={"at": [70.0, -29.5]}),
        R("HB", "half_bath", 69, 76.5, -31.5, -38.5, door={"to": "EN"}),
    ]
    if k_pos == "east":
        lower += [R("K", "kitchen", 89, 100, yC, -35.0),
                  {"id": "LV", "type": "living_dining",
                   "poly": [[69, -27.6], [69, yC], [89, yC], [89, -35.0], [100, -35.0], [100, -48], [69, -48],
                            [69, -38.5], [76.5, -38.5], [76.5, -31.5], [77, -31.5], [77, -27.6]]}]
    else:
        lower += [R("K", "kitchen", 77, 89, -27.6, -34.0),
                  {"id": "LV", "type": "living_dining",
                   "poly": [[74.5, yC], [100, yC], [100, -48], [69, -48], [69, -38.5], [76.5, -38.5], [76.5, -34.0],
                            [89, -34.0], [89, -27.6], [74.5, -27.6]]}]
    yB, yH = B4.yB, B4.yH
    up = [R("BR1", "bedroom_primary", 69, 81.5, B4.yN, yB, door={"to": "H"}, bed="N"),
          R("CL1", "closet", 69, 81.5 - B4.dz, yB + B4.cd, yB, door={"to": "BR1"}),
          R("BR2", "bedroom", 81.5, 96, B4.yN, yB, door={"to": "H", "at": 0.15}, bed="N"),
          R("CL2", "closet", 81.5 + B4.dz, 96, yB + B4.cd, yB, door={"to": "BR2"}),
          R("H", "hall", 69, xc, yB, yH),
          R("BA", "bath", xc, 96, yB, yt, door={"to": "H"}),
          R("WD", "laundry", 69, 72.5, yH, yt, door={"to": "H2"}),
          R("LIN", "linen", 72.5, 76, yH, yt, door={"to": "H2"}),
          R("H2", "hall", 76, xc, yH, yt),
          R("STO", "storage", 69, xb, yt, B4.yC, door={"to": "H2"}),
          R("OP", "stair", xb, xc, yt, B4.yC, opening=True),
          R("LND", "hall", xc, 96, yt, B4.yC)]
    return {"L3": unit(uid + "A", 2, lower, typ="2BR duplex", duplex=uid),
            "L4": unit(uid + "B", 2, up, typ="2BR duplex", duplex=uid)}


def e_bar(uid, B, bath_w=8.5, k_w=8.5, acc=None):
    """L3 2BR in the east bar (x 57.5..95) over the SE duplex: living on the
    porch at grid 6-7, bedrooms east; leaves the duplex stair zone free."""
    xa, xb, xc, yt = DSE_ST
    xl = 70.5
    xe = 57.5 + k_w                       # kitchen on the party wall, entry beside it
    rooms = [R("LV", "living_dining", 57.5, xl, B.yN, B.yB),
             R("H2", "hall", xe, xl, B.yB, B.yH),
             R("BR1", "bedroom_primary", xl, 81.5, B.yN, B.yB, door={"to": "H"}, bed="N"),
             R("CL1", "closet", xl + B.dz, 81.5, B.yB + B.cd, B.yB, door={"to": "BR1"}),
             R("BR2", "bedroom", 81.5, 96, B.yN, B.yB, door={"to": "H", "at": 0.6}, bed="N"),
             R("CL2", "closet", 81.5, 85.75, B.yB + B.cd, B.yB, door={"to": "BR2"}),
             R("H", "hall", xl - 0.01, 96, B.yB, B.yH),
             R("EN", "entry", xe, xl, B.yH, B.yC, entry={"at": [round((xe + xl) / 2, 2), -26.4]}),
             R("K", "kitchen", 57.5, xe, B.yB, B.yC),
             R("WD", "laundry", xl, xl + 3.5, B.yH, yt, door={"to": "H"}),
             R("LIN", "linen", xl + 3.5, xc, B.yH, yt, door={"to": "H"}),
             R("BA", "bath", xc, 96, B.yH, B.yC, door={"to": "H"})]
    return unit(uid, 2, rooms, accessible=acc)


def dse_big(uid, B3, B4, bath_w=8.0):
    """SE duplex taking the whole east bar on L3: lower = bedroom + bath +
    living/dining/kitchen (bar + wing); upper bar_se = 2 bedrooms -> 3BR."""
    yN, yB, yH, yC = B3.yN, B3.yB, B3.yH, B3.yC
    lower = [R("BR3", "bedroom", 69, 80.5, yN, yB, door={"to": "H"}, bed="N"),
             R("CL3", "closet", 69, 80.5 - B3.dz, yB + B3.cd, yB, door={"to": "BR3"}),
             R("DN", "dining", 80.5, 96, yN, -10.5),
             R("H", "hall", 69, 84.5, yB, yH),
             R("BA", "bath", 69, 69 + bath_w, yH, yC, door={"to": "H"}),
             R("ST", "stair", 69 + bath_w, 69 + bath_w + 12.5, yH, -22.6, up="E", risers=16),
             R("HB", "half_bath", 69 + bath_w, 69 + bath_w + 5, -22.6, yC, door={"to": "LV"}),
             R("K", "kitchen", 84.5, 96, -10.5, yC),
             R("EN", "entry", 69, 77, yC, -31.5, entry={"at": [70.0, -28.5]}),
             {"id": "LV", "type": "living",
              "poly": [[77, yC], [69 + bath_w + 5, yC], [69 + bath_w + 5, -22.6], [84.5, -22.6], [84.5, yC], [100, yC],
                       [100, -48], [69, -48], [69, -31.5], [77, -31.5]]}]
    yB4, yH4 = B4.yB, B4.yH
    up = [R("BR1", "bedroom_primary", 69, 80.5, B4.yN, yB4, door={"to": "H"}, bed="N"),
          R("CL1", "closet", 69, 80.5 - B4.dz, yB4 + B4.cd, yB4, door={"to": "BR1"}),
          R("BR2", "bedroom", 80.5, 96, B4.yN, yB4, door={"to": "H"}, bed="N"),
          R("CL2", "closet", 80.5 + B4.dz, 92, yB4 + B4.cd, yB4, door={"to": "BR2"}),
          R("H", "hall", 69, 96, yB4, yH4),
          R("BA2", "bath", 69, 69 + bath_w, yH4, B4.yC, door={"to": "H"}),
          R("OP", "stair", 69 + bath_w, 69 + bath_w + 12.5, yH4, -22.6, opening=True),
          R("WD", "laundry", 69 + bath_w, 69 + bath_w + 4, -22.6, B4.yC, door={"to": "LND"}),
          R("LND", "hall", 69 + bath_w + 12.5, 96, yH4, B4.yC),
          R("LIN", "linen", 69 + bath_w + 4, 69 + bath_w + 12.5, -22.6, B4.yC, door={"to": "LND"})]
    return {"L3": unit(uid + "A", 3, lower, typ="3BR duplex", duplex=uid),
            "L4": unit(uid + "B", 3, up, typ="3BR duplex", duplex=uid)}


# -------------------------------------------------------------------------
# search spaces (each template's layout parameters)
# -------------------------------------------------------------------------
VARIANTS = {
    "bar_flat": dict(bath_w=[8.5, 9.5, 10.5], k_mode=["S", "SH"], entry=["before_k", "k_start", "k_end"]),
    "west_flat": dict(bath_w=[9.0, 10.0, 11.5], k_pos=["east", "north", "west"]),
    "east_flat": dict(bath_w=[8.5, 9.5, 10.5], k_pos=["north", "east"]),
    "dnw": dict(k_pos=["west", "east"], k_x=[3.5, 5.0]),
    "dc": dict(k_w=[7.6, 9.1, 10.6]),
    "bar_flat_live": ["E", "W"],
    "dse": dict(bath_w=[7.5, 8.5], k_pos=["east", "north"]),
    "e_bar": dict(bath_w=[8.5], k_w=[7.5, 8.0]),
    "dse_big": dict(bath_w=[8.0, 9.0]),
}
