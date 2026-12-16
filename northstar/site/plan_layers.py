"""2D site layers in the drawing frame for plan drawings (cached).

Runs the same site builders as `northstar.site.build`, but records the 2D
outline of each ground surface instead of draping it on the terrain.
    road, sidewalk, planting_strip, paving, planting_beds, buildings, lot
"""
from __future__ import annotations

import pickle
from pathlib import Path

from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache" / "site_plan_layers.pkl"


class _Rec:
    """Model stand-in: keeps 2D geometry handed to add() via the patched drape."""
    def __init__(self):
        self.layers = {}

    def add(self, system, layer, ifc, material, mesh, level=None, id=None, **props):
        if isinstance(mesh, tuple) and mesh and mesh[0] == "2D":
            self.layers.setdefault(layer.split("/")[-1], []).append(mesh[1])

    def flag(self, *a, **k):
        pass

    def curve(self, *a, **k):
        pass


def site_layers(ctx, refresh=False):
    if CACHE.exists() and not refresh:
        return pickle.loads(CACHE.read_bytes())
    from . import context as ctxb, data, terrain
    from .build import our_lot
    sd = data.load(ctx.spec)
    lot = our_lot(sd, ctx)
    grade = terrain.graded(sd, ctx, lot)
    real_drape = terrain.drape
    terrain.drape = lambda g, *a, **k: ("2D", g)
    try:
        foot = ctxb.build_context(sd, ctx, _Rec(), lot, grade)
        rec = _Rec()
        terrain.build_ground(sd, ctx, rec, lot, foot)
        terrain.build_lot_landscape(sd, ctx, rec, grade, lot, {"trees": [], "shrubs": [], "boulders": []})
    finally:
        terrain.drape = real_drape
    out = {k: unary_union(v) for k, v in rec.layers.items()}
    out["buildings"] = foot
    out["lot"] = lot
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_bytes(pickle.dumps(out))
    return out
