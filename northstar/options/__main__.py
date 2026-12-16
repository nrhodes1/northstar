"""python -m northstar.options [--out out/options] [--jobs 3]

Builds every combination of courtyard offset x L1/L2/L3 schemes (spec/
options.yaml), fits and checks each, draws the four levels and writes
out/options/catalog.json + the comparison page."""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
from pathlib import Path

from shapely.geometry import Point
from shapely.ops import unary_union

from ..geom import polygon
from ..spec import load
from ..units import FT, P
from . import render as RD
from . import study as S

ROOT = Path(__file__).resolve().parents[2]


def _slots(spec, lvl, key):
    out = []
    for sl in spec["options"]["schemes"][lvl][key]["slots"]:
        kw = dict(sl.get("kw") or {})
        out.append(S.slot(sl["t"], sl["id"], sl["at"], *[float(a) for a in sl.get("args", [])], **kw))
    return out


def run_world(args):
    dy, combos, outdir = args
    spec = load()
    w = S.World(spec, dy)
    from ..analysis import wet_stacking
    from ..builders import structure as STR
    deck = [polygon([P(p) for p in w.spec["gallery"]["deck"]["outline"]])]
    stairs = [polygon([P(p) for p in s["footprint"]]) for s in w.spec["gallery"]["stairs"]]
    balconies = [(b["level"], polygon([P(p) for p in b["outline"]])) for b in w.spec["balconies"]["balconies"]
                 if "outline" in b] if "balconies" in w.spec.get("balconies", {}) else []
    results = []
    for oid, (k1, k2, k3) in combos:
        slots = _slots(spec, "L1", k1) + _slots(spec, "L2", k2) + _slots(spec, "L3", k3)
        plans, picks, ubs = S.assemble(w, slots)
        chk = S.unit_checks(plans, w.spec)
        # wet stacking through the cached-plan hook
        for k in [k for k in STR._PLANS if k[0] == id(w.ctx)]:
            del STR._PLANS[k]
        for st, p in plans.items():
            STR._PLANS[(id(w.ctx), st)] = p
        wet = [x for x in wet_stacking(w.ctx)]
        # balconies per unit
        bal = {}
        for st, p in plans.items():
            for lvl, g in balconies:
                if lvl != st:
                    continue
                best = None
                for r in p.rooms:
                    if r.unit and r.poly.distance(g) < 0.9:
                        best = r.unit
                if best:
                    base = p.units[best].get("duplex") or best
                    bal[base] = True
        # unit tags at the unit's biggest room
        tags = {}
        for st, p in plans.items():
            t = {}
            for uid, u in p.units.items():
                base = u.get("duplex") or uid
                r = chk.get(base)
                rooms = [x for x in p.rooms if x.unit == uid]
                if not rooms or r is None:
                    continue
                big = max(rooms, key=lambda x: x.poly.area if x.type not in ("hall", "stair") else 0)
                c = big.poly.representative_point()
                ok = r["kit_ok"] and r["bath_ok"] and r["door_fail"] == 0
                lab = f"{base} · {r['nbr']}BR{' dup' if u.get('duplex') else ''} · {r['sf']:,.0f} SF"
                if r.get("acc"):
                    lab += " · 2A"
                t[uid] = ((c.x / FT, c.y / FT + 2.6), lab, "#2b2b2b" if ok else RD.ACC)
            tags[st] = t
        imgs = {}
        for st in S.STOREYS:
            fn = f"{oid}_{st}.png"
            RD.draw(w.ctx, st, plans.get(st), str(outdir / fn), deck=deck if st != "L4" else None,
                    stairs=stairs if st != "L4" else None, unit_tags=tags.get(st), dpi=100, width_in=12.0)
            imgs[st] = fn
        units = []
        for base, r in sorted(chk.items()):
            units.append(dict(id=base, type=r["type"], nbr=r["nbr"], sf=round(r["sf"]), storeys=r["storeys"],
                              acc=r.get("acc"), kit_ok=r["kit_ok"],
                              kit=[dict(lf=round(k["lf"] / FT, 1), need=round(k["need"] / FT, 1), layout=k["layout"])
                                   for k in r["kit"]],
                              bath_ok=r["bath_ok"], baths=len(r["bath"]), door_fail=r["door_fail"],
                              doors=len(r["doors"]), balcony=bool(bal.get(base)),
                              moh_fail=[f"{x['room']} {x['item']}: {x['detail']}".strip() for x in r["moh_fail"]],
                              score=round(S.score(r), 1)))
        results.append(dict(id=oid, dy=dy, schemes=[k1, k2, k3], units=units, picks=[list(p) for p in picks],
                            wet=[x["title"] + f" ({x['storey']})" for x in wet], images=imgs))
        print(f"  {oid} dy={dy} {k1}{k2}{k3} units={len(units)} score={sum(u['score'] for u in units):.1f}",
              flush=True)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "out" / "options"))
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args(argv)
    spec = load()
    o = spec["options"]
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    keys = [sorted(o["schemes"][l]) for l in ("L1", "L2", "L3")]
    jobs, n = [], 0
    for dy in o["courtyard"]["offsets"]:
        combos = []
        for k in itertools.product(*keys):
            n += 1
            combos.append((f"c{n:02d}", k))
        jobs.append((float(dy), combos, outdir))
    with mp.Pool(min(a.jobs, len(jobs))) as pool:
        res = [r for rs in pool.map(run_world, jobs) for r in rs]
    names = {l: {k: v["name"] for k, v in o["schemes"][l].items()} for l in ("L1", "L2", "L3")}
    (outdir / "catalog.json").write_text(json.dumps(dict(options=res, scheme_names=names), indent=1))
    print(f"{len(res)} options -> {outdir}")


if __name__ == "__main__":
    main()
