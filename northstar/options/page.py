"""Side-by-side comparison page for the option study (D-039).

python -m northstar.options.page  ->  out/options/page/index.html + img/
Reads out/options/catalog.json; shows the `show` best options (spec/options.yaml).
"""
from __future__ import annotations

import collections
import html
import json
import re
from pathlib import Path

from PIL import Image

from ..spec import load

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "out" / "options"
OUT = SRC / "page"
LEVELS = ("L1", "L2", "L3", "L4")


def mix(units):
    c = collections.Counter()
    for u in units:
        k = f"{u['nbr']}BR" + (" dup" if "duplex" in u["type"] else "")
        c[k] += 1
    order = sorted(c, key=lambda k: (int(k[0]), "dup" in k))
    return " · ".join(f"{c[k]}×{k}" for k in order)


def short(m):
    """'L2 LV Living/dining combined >200 SF, 12' clear: 12'-2" x 12'-2", 195 SF' -> compact."""
    m = re.sub(r"Living/dining combined >200 SF, 12' clear", "LD <200 SF / 12' clear", m)
    m = re.sub(r"Unit size (\dBR) target (\d+) SF \+/-100", r"size vs \2", m)
    m = re.sub(r"PRIMARY BR 12'x10' / 120 SF", "primary BR 12x10", m)
    m = re.sub(r"BEDROOM 10'x10' / 100 SF", "BR 10x10", m)
    m = re.sub(r"LIVING 12'x12' / 150 SF", "living 12x12", m)
    m = re.sub(r"CL 4'x2' / 8 SF", "closet 4x2", m)
    m = re.sub(r"DINING 10'x10' / 100 SF", "dining 10x10", m)
    return m


def unit_row(u):
    k = u["kit"][0] if u["kit"] else None
    issues = []
    if not u["kit_ok"]:
        issues.append(f"kitchen {k['lf']:.0f}/{k['need']:.0f} LF" if k and k["lf"] else "kitchen: no run")
    if not u["bath_ok"]:
        issues.append("bath fit")
    if u["door_fail"]:
        issues.append(f"{u['door_fail']} door{'s' if u['door_fail'] > 1 else ''}")
    issues += [short(m) for m in u["moh_fail"]]
    return dict(id=u["id"], t=u["type"].replace(" duplex", " dup"), sf=u["sf"], acc=u.get("acc"),
                kit=(f"{k['lf']:.0f} LF {k['layout']}" if k else "—"), ok=not issues, issues=issues)


def summary(o):
    us = o["units"]
    n = len(us)
    kit = sum(u["kit_ok"] for u in us)
    bath = sum(u["bath_ok"] for u in us)
    doors = sum(u["door_fail"] for u in us)
    moh = sum(len(u["moh_fail"]) for u in us)
    sf = sum(u["sf"] for u in us)
    clean = sum(1 for u in us if u["kit_ok"] and u["bath_ok"] and not u["door_fail"] and not u["moh_fail"])
    return dict(n=n, kit=kit, bath=bath, doors=doors, moh=moh, sf=sf, clean=clean, mix=mix(us),
                wet=len(o["wet"]), score=round(sum(u["score"] for u in us), 1))


def quantize(src, dst, width=900):
    im = Image.open(src).convert("RGB")
    h = round(im.height * width / im.width)
    im = im.resize((width, h), Image.LANCZOS).quantize(colors=48, method=Image.MEDIANCUT, dither=Image.NONE)
    im.save(dst, optimize=True)


def main():
    spec = load()
    show = int(spec["options"].get("show", 30))
    cat = json.loads((SRC / "catalog.json").read_text())
    names = cat["scheme_names"]
    opts = sorted(cat["options"], key=lambda o: sum(u["score"] for u in o["units"]))
    total = len(opts)
    opts = opts[:show]
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    rows = []
    for rank, o in enumerate(opts, 1):
        imgs = {}
        for lv in LEVELS:
            fn = o["images"][lv]
            quantize(SRC / fn, OUT / "img" / fn)
            imgs[lv] = f"img/{fn}"
        rows.append(dict(rank=rank, id=o["id"], dy=o["dy"], schemes=o["schemes"], sum=summary(o),
                         units=[unit_row(u) for u in o["units"]], wet=o["wet"], img=imgs))
    data = dict(rows=rows, names=names, total=total, shown=len(rows))
    tpl = (Path(__file__).with_name("page_template.html")).read_text()
    (OUT / "index.html").write_text(tpl.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
    print(f"{len(rows)} of {total} options -> {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
