"""Check the exported drawing.dxf against where the trace says the three views should be.

Needs ezdxf:   python3 -m venv .venv && .venv/bin/pip install ezdxf     (then use .venv/bin/python)

Usage: python check_dxf.py trace.json expect.json out1/drawing.dxf

It computes the union rectangle of the three views from the trace (view centre +/- half the projected size at the
chosen scale) and compares it with the extents of the entities in the DXF. If the TechDraw view origin is the
bounding-box centre, the two rectangles agree. A constant offset means the origin is somewhere else (e.g. centroid).
"""
import json
import sys

import ezdxf
from ezdxf import bbox

from tools import SCALE_VALUES


def expected_rects(trace, expect):
    calls = trace["calls"]
    scale = SCALE_VALUES[[c for c in calls if c["tool"] == "create_drawing"][0]["args"]["scale"]]
    dx, dy, dz = expect["bbox_lengths"]
    size = {"front": (dx, dz), "top": (dx, dy), "right": (dy, dz)}
    out = {}
    for c in calls:
        if c["tool"] == "add_view":
            d, x, y = c["args"]["direction"], c["args"]["x"], c["args"]["y"]
            w, h = size[d][0] * scale, size[d][1] * scale
            out[d] = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    return out


def compare(trace_p, expect_p, dxf_p):
    """Returns (ok, message, diff) for one drawing."""
    rects = expected_rects(json.load(open(trace_p)), json.load(open(expect_p)))
    exp = (min(r[0] for r in rects.values()), min(r[1] for r in rects.values()),
           max(r[2] for r in rects.values()), max(r[3] for r in rects.values()))
    msp = ezdxf.readfile(dxf_p).modelspace()
    ext = bbox.extents(msp)
    if not ext.has_data:
        return False, "DXF has no measurable extents", None
    got = (ext.extmin.x, ext.extmin.y, ext.extmax.x, ext.extmax.y)
    diff = tuple(round(g - e, 2) for g, e in zip(got, exp))
    return all(abs(d) < 1.5 for d in diff), f"diff (xmin,ymin,xmax,ymax) = {diff}", diff


def batch(root):
    import os
    from collections import Counter
    ok_c, bad = Counter(), []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        t, e, x = (os.path.join(d, f) for f in ("trace.json", "expect.json", "drawing.dxf"))
        if not (os.path.isfile(t) and os.path.isfile(e)):
            continue
        fam = name.split("-")[0]
        if not os.path.isfile(x):
            ok_c[(fam, "no dxf")] += 1
            bad.append((name, "no drawing.dxf"))
            continue
        try:
            ok, msg, _ = compare(t, e, x)
        except Exception as ex:
            ok, msg = False, f"error: {ex}"
        ok_c[(fam, "pass" if ok else "fail")] += 1
        if not ok:
            bad.append((name, msg))
    print("per family:", dict(ok_c))
    for b in bad[:15]:
        print("FAIL", *b)
    print(f"{len(bad)} drawings failed the layout check")
    sys.exit(1 if bad else 0)


def main(trace_p, expect_p, dxf_p):
    rects = expected_rects(json.load(open(trace_p)), json.load(open(expect_p)))
    exp = (min(r[0] for r in rects.values()), min(r[1] for r in rects.values()),
           max(r[2] for r in rects.values()), max(r[3] for r in rects.values()))
    msp = ezdxf.readfile(dxf_p).modelspace()
    n = len(msp)
    ext = bbox.extents(msp)
    if not ext.has_data:
        print(f"DXF has {n} entities but no measurable extents")
        sys.exit(1)
    got = (ext.extmin.x, ext.extmin.y, ext.extmax.x, ext.extmax.y)
    diff = tuple(g - e for g, e in zip(got, exp))
    print(f"DXF entities: {n}")
    print(f"expected union rect (xmin,ymin,xmax,ymax): {tuple(round(v, 2) for v in exp)}")
    print(f"DXF extents                              : {tuple(round(v, 2) for v in got)}")
    print(f"difference (DXF - expected)              : {tuple(round(v, 2) for v in diff)}")
    if all(abs(d) < 1.5 for d in diff):
        print("PASS: views are where the trace says (within 1.5 mm)")
        return
    same_shift = abs(diff[0] - diff[2]) < 1.5 and abs(diff[1] - diff[3]) < 1.5
    if same_shift:
        print(f"FAIL: everything is shifted by about ({diff[0]:.1f}, {diff[1]:.1f}) mm -> view origin is not the bbox centre,"
              " or the DXF has an offset")
    else:
        print("FAIL: sizes differ too (a view missing/failed, wrong scale, or different projection)")
    sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1] == "--batch":
        batch(sys.argv[2])
    else:
        main(*sys.argv[1:4])
