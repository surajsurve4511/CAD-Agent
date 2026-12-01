"""Re-validate every row of a generated dataset without FreeCAD.

Checks: tool schema + call order, JSON parse of the completion, drawing layout (views inside the free area of
the sheet, no overlaps, scale is a standard one and is the largest that fits when the prompt doesn't state it),
and that the views in the completion match the layout stored in meta.

Usage: python validate_dataset.py data/train.jsonl [data/val.jsonl ...]
"""
import json
import sys
from collections import Counter

from generate_dataset import GAP, MARGIN, SHEETS, TITLE_H, fit_scales
from tools import SCALE_VALUES, validate_trace


def rects(dx, dy, dz, s, views):
    sz = {"front": (dx * s, dz * s), "top": (dx * s, dy * s), "right": (dy * s, dz * s)}
    return {v: (views[v][0] - sz[v][0] / 2, views[v][1] - sz[v][1] / 2,
                views[v][0] + sz[v][0] / 2, views[v][1] + sz[v][1] / 2) for v in views}


def overlap(a, b, gap=0.0):
    return not (a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1])


def check_row(row):
    errs = []
    calls = json.loads(row["completion"][0]["content"])["calls"]
    errs += validate_trace(calls)
    m = row["meta"]
    dx, dy, dz = m["expected"]["bbox_lengths"]
    d = m["drawing"]
    sw, sh = SHEETS[d["paper"]]
    s = SCALE_VALUES[d["scale"]]
    cd = [c for c in calls if c["tool"] == "create_drawing"][0]["args"]
    if (cd["paper"], cd["projection"], cd["scale"]) != (d["paper"], d["projection"], d["scale"]):
        errs.append("create_drawing does not match meta")
    views = {c["args"]["direction"]: (c["args"]["x"], c["args"]["y"]) for c in calls if c["tool"] == "add_view"}
    if views != {k: tuple(v) for k, v in d["views"].items()}:
        errs.append("views do not match meta layout")
    if d["scale"] not in fit_scales(dx, dy, dz, d["paper"]):
        errs.append("scale does not fit the sheet")
    R = rects(dx, dy, dz, s, views)
    for v, r in R.items():
        if r[0] < MARGIN - 0.1 or r[2] > sw - MARGIN + 0.1 or r[1] < TITLE_H - 0.1 or r[3] > sh - MARGIN + 0.1:
            errs.append(f"{v} view leaves the usable area: {tuple(round(x, 1) for x in r)}")
    names = list(R)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if overlap(R[names[i]], R[names[j]], gap=GAP - 0.6):
                errs.append(f"{names[i]} and {names[j]} views are closer than the gap")
    # projection rule: first angle -> right view left of front, top below front; third angle the opposite
    f, t, r_ = views["front"], views["top"], views["right"]
    if d["projection"] == "first":
        if not (r_[0] < f[0] and t[1] < f[1]):
            errs.append("first-angle arrangement violated")
    else:
        if not (r_[0] > f[0] and t[1] > f[1]):
            errs.append("third-angle arrangement violated")
    if m["expected"]["volume_mm3"] <= 0:
        errs.append("non-positive expected volume")
    return errs


def main(paths):
    bad = 0
    fams, scales, papers, projs, lens = Counter(), Counter(), Counter(), Counter(), []
    total = 0
    for path in paths:
        for line in open(path):
            row = json.loads(line)
            total += 1
            e = check_row(row)
            if e:
                bad += 1
                if bad <= 10:
                    print("FAIL", row["id"], e[:3])
            m = row["meta"]
            fams[m["family"]] += 1
            scales[m["drawing"]["scale"]] += 1
            papers[m["drawing"]["paper"]] += 1
            projs[m["drawing"]["projection"]] += 1
            lens.append(len(row["completion"][0]["content"]))
    print(f"rows: {total}  failed: {bad}")
    print("families:", dict(fams))
    print("scales:  ", dict(scales))
    print("paper:   ", dict(papers), " projection:", dict(projs))
    print(f"completion chars: mean {sum(lens) / len(lens):.0f}, max {max(lens)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
