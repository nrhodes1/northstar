"""Courtyard offset: a copy of the spec with the porch (C) face pushed dy ft
into the courtyard between the west wing and grid `jog_x` (D-039)."""
from __future__ import annotations

import copy

from ..spec import Spec

Y_C = -26.499


def _slide(p, q, y):
    """Point on line p->q at ordinate y."""
    (x0, y0), (x1, y1) = p, q
    t = (y - y0) / (y1 - y0)
    return [round(x0 + (x1 - x0) * t, 3), round(y, 3)]


def push_face(points, dy, x_lo, jog_x):
    """Outline points: the C-face run (y == Y_C) between the west corner and
    jog_x moves to Y_C - dy; the west corner slides along the wing face."""
    if dy <= 0:
        return points
    pts = [list(p) for p in points]
    n = len(pts)
    out = []
    for i, p in enumerate(pts):
        on_c = abs(p[1] - Y_C) < 0.01 and x_lo - 1 <= p[0] <= jog_x + 12
        if not on_c:
            out.append(p)
            continue
        prv, nxt = pts[i - 1], pts[(i + 1) % n]
        if p[0] < jog_x - 0.5:
            # west corner of the face: slide along the wing face (the neighbour off the face)
            other = nxt if abs(nxt[1] - Y_C) > 0.01 else prv
            q = _slide(other, p, Y_C - dy)
            # keep ring order: corner on the wing side, then the face
            if other is prv:
                out.append(q)
            else:
                out.append(q)
        else:
            # east end of the face (at the wing / beyond the jog): insert the jog
            if abs(prv[1] - Y_C) < 0.01 and prv[0] < p[0]:      # walking east along the face
                out += [[jog_x, Y_C - dy], [jog_x, Y_C], p]
            elif abs(nxt[1] - Y_C) < 0.01 and nxt[0] < p[0]:    # walking west along the face
                out += [p, [jog_x, Y_C], [jog_x, Y_C - dy]]
            else:
                out.append(p)
    return out


def variant(spec: Spec, dy: float, jog_x: float = 57.5) -> Spec:
    d = copy.deepcopy(spec.data)
    if dy > 0:
        for st, parts in d["massing"]["storeys"].items():
            for part in parts:
                if st == "L4":
                    if part["name"] == "bar_center":
                        pts = part["points"]
                        # slanted SW edge keeps its line; south face moves
                        a, b = pts[4], pts[3]          # (33.459,-12.333) -> (36.513,-26.499)
                        pts[3] = _slide(a, b, Y_C - dy)
                        pts[2] = [pts[2][0], round(Y_C - dy, 3)]
                    continue
                part["points"] = push_face(part["points"], dy, 23.0, jog_x)
        g = d["gallery"]
        deck = g["deck"]["outline"]
        new = []
        for p in deck:
            x, y = p
            if abs(y - Y_C) < 0.01 and x < jog_x:              # inner west corner
                new.append(_slide([22.58, -35.46], p, Y_C - dy))
            elif abs(y - Y_C) < 0.01:                            # inner east corner (at the SE wing)
                new.append(p)
            elif 33 < x < jog_x:                                 # outer edge between the stairs
                new.append([x, round(y - dy, 3)])
            else:
                new.append(p)
        # inner edge jogs at jog_x like the wall
        i = next(k for k, p in enumerate(new) if abs(p[1] - Y_C) < 0.01 and p[0] > jog_x)
        new[i:i] = [[jog_x, round(Y_C - dy, 3)], [jog_x, Y_C]]
        new = [new[0]] + new[1:]
        g["deck"]["outline"] = new
        cols = []
        for x, y in g["columns"]["points"]:
            if abs(y + 26.75) < 0.01 and x < jog_x:
                cols.append([x, round(y - dy, 3)])
            elif 33 < x < jog_x and y < -30 and y > -36:
                cols.append([x, round(y - dy, 3)])
            else:
                cols.append([x, y])
        g["columns"]["points"] = cols
        # openings on the moved face move with it (doors / windows on the porch wall)
        for st, rows in (d.get("openings", {}).get("openings") or {}).items():
            for o in rows or []:
                x, y = o["at"]
                if abs(y - Y_C) < 0.05 and 23.0 < x < jog_x:
                    o["at"] = [x, round(y - dy, 3)]
    # unit entrances are generated per option: drop the base design's unit
    # doors (L1 lobby / commercial doors in the NW wing stay)
    ops = d.get("openings", {}).get("openings") or {}
    for st, rows in ops.items():
        ops[st] = [o for o in rows or [] if not (o.get("type") == "D1" and st != "L4"
                                                  and not (st == "L1" and o["at"][0] < 23.7))]
    return Spec(data=d, root=spec.root)
