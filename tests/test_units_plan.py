"""Room-level unit plans (spec/units) and MOH checks."""
import pytest

from northstar import spec as specmod
from northstar import units_plan as U
from northstar.builders.context import Ctx


@pytest.fixture(scope="module")
def plans():
    ctx = Ctx.build(specmod.load())
    return ctx, {st: U.build(ctx, st) for st in ctx.outlines}


def test_every_storey_has_a_plan(plans):
    ctx, p = plans
    assert all(p[st] is not None for st in ctx.outlines)


def test_bedrooms_and_baths_open_off_circulation(plans):
    ctx, p = plans
    rows = U.moh_checks(p, ctx.spec)
    bad = [r for r in rows if r["item"] == "Entered from circulation" and not r["ok"]]
    assert not bad, bad


def test_unit_areas_positive_and_rooms_typed(plans):
    ctx, p = plans
    for st, plan in p.items():
        for uid in plan.units:
            assert U.unit_area(plan, uid) > 0
        for r in plan.rooms:
            assert r.type in U.LABEL, (st, r.id, r.type)


def test_duplex_stairs_have_openings_above(plans):
    ctx, p = plans
    assert U.stair_runs(p["L3"]) and U.slab_openings(p["L4"]) is not None
