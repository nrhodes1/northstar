"""Option study driver: solve every unit slot (template + variant search),
assemble the floors, check and draw them (D-039)."""
from __future__ import annotations

import copy
import itertools
import json
import time
from pathlib import Path

from shapely.geometry import Polygon
from shapely.ops import unary_union

from .. import units_plan as U
from ..builders.context import Ctx
from ..units import FT, P
from ..geom import polygon
from . import templates as T
from .geometry import variant

STOREYS = ["L1", "L2", "L3", "L4"]


class World:
    """Spec + context for one courtyard offset."""

    def __init__(self, spec, dy):
        self.dy = dy
        self.spec = variant(spec, dy, spec["options"]["courtyard"]["jog_x"])
        self.ctx = Ctx.build(self.spec)
        self.opts = spec["options"]
        self.B = {st: T.Bands(self.opts, st, dy) for st in STOREYS}
        self.common = {st: copy.deepcopy((spec["units"].get(st) or {}).get("common") or []) for st in STOREYS}
        self.cache = {}

    def build(self, units_by_st, common=True):
        """{storey: [unit dicts]} -> {storey: Plan}"""
        sp = self.ctx.spec.data
        saved = sp.get("units")
        out = {}
        try:
            sp["units"] = dict(saved or {})
            for st in STOREYS:
                us = units_by_st.get(st) or []
                if not us and not (common and self.common[st]):
                    continue
                sp["units"][st] = {"storey": st, "units": us, "common": self.common[st] if common else []}
                out[st] = U.build(self.ctx, st)
        finally:
            sp["units"] = saved
        return out


# ------------------------------------------------------------------ scoring
def unit_checks(plans, spec):
    """Per unit: fit results + MOH rows."""
    moh = U.moh_checks(plans, spec)
    res = {}
    for st, p in plans.items():
        rep = p.report
        for uid, u in p.units.items():
            base = u.get("duplex") or uid
            r = res.setdefault(base, dict(kit=[], bath=[], doors=[], moh=[], sf=0.0, nbr=u["bedrooms"],
                                          type=u["type"], storeys=[], acc=u.get("accessible")))
            r["storeys"].append(st)
            r["kit"] += [v for (uu, _), v in rep["kitchens"].items() if uu == uid]
            r["bath"] += [v for (uu, _), v in rep["baths"].items() if uu == uid]
            r["doors"] += [d for d in rep["doors"] if d["unit"] == uid and not d["exempt"]]
    for row in moh:
        if row["unit"] in res:
            res[row["unit"]]["moh"].append(row)
    for base, r in res.items():
        size = next((x for x in r["moh"] if x["item"].startswith("Unit size")), None)
        r["sf"] = float(size["detail"].split(" SF")[0].replace(",", "")) if size else 0.0
        r["kit_ok"] = bool(r["kit"]) and all(k["ok"] for k in r["kit"])
        r["bath_ok"] = bool(r["bath"]) and all(b["ok"] for b in r["bath"])
        r["door_fail"] = sum(not d["ok"] for d in r["doors"])
        r["moh_fail"] = [x for x in r["moh"] if not x["ok"]]
    return res


def score(r):
    s = 0.0
    s += 0 if r["kit_ok"] else 6 + max(0.0, max((k["need"] - k["lf"]) / FT for k in r["kit"]) if r["kit"] else 10)
    s += 6 * sum(not b["ok"] for b in r["bath"]) + (0 if r["bath"] else 10)
    s += 2.5 * r["door_fail"]
    for x in r["moh_fail"]:
        if x["item"].startswith("Unit size"):
            tgt = U.MOH_TARGET_SF.get(r["nbr"], 0)
            s += max(0.0, abs(r["sf"] - tgt) - 100) / 40
        else:
            s += 2.0
    return s


def solve(world, tmpl, kwargs, storeys):
    """Best variant of a template slot -> (units_by_st, check row, score)."""
    key = (tmpl, json.dumps(kwargs, sort_keys=True))
    if key in world.cache:
        return world.cache[key]
    fn = getattr(T, tmpl)
    space = {k: v for k, v in T.VARIANTS.get(tmpl, {}).items() if k not in kwargs}
    if tmpl == "bar_flat" and "live" not in kwargs:
        space["live"] = T.VARIANTS["bar_flat_live"]
    names = list(space)
    best = None
    for combo in itertools.product(*[space[n] for n in names]) if names else [()]:
        kw = dict(kwargs)
        kw.update(dict(zip(names, combo)))
        args = kw.pop("_args", [])
        Bs = [world.B[s] for s in storeys]
        try:
            got = fn(args[0], *Bs, *args[1:], **kw)
        except Exception as e:      # a template that cannot place its rooms
            print(f"  ! {tmpl} {kw}: {e}")
            got = None
        if got is None:
            continue
        ubs = got if isinstance(got, dict) and "rooms" not in got else {storeys[0]: got}
        plans = world.build({st: [u] for st, u in ubs.items()}, common=False)
        chk = unit_checks(plans, world.spec)
        row = next(iter(chk.values()))
        sc = score(row)
        if best is None or sc < best[2]:
            best = (ubs, row, sc, dict(zip(names, combo)))
        if sc == 0:
            break
    world.cache[key] = best
    return best


# ------------------------------------------------------------------ catalog
def slot(tmpl, uid, storeys, *args, **kw):
    kw["_args"] = [uid, *args]
    return (tmpl, storeys, kw)


def assemble(world, slots):
    units_by_st = {st: [] for st in STOREYS}
    picks = []
    for tmpl, storeys, kw in slots:
        got = solve(world, tmpl, kw, storeys)
        if got is None:
            picks.append((tmpl, kw["_args"][0], None))
            continue
        ubs, row, sc, var = got
        for st, u in ubs.items():
            units_by_st[st].append(u)
        picks.append((tmpl, kw["_args"][0], var))
    plans = world.build(units_by_st)
    return plans, picks, units_by_st
